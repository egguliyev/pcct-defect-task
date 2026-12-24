"""Thermomechanical strain, fatigue damage and defective-pixel (DP) maps.

Chain: cycle family (dT_asic, dT_top) -> layer temperatures at the bond
-> in-plane mismatch strain -> shear gamma(DNP) = mismatch * DNP / h
-> characteristic life eta = n_ref * (gamma / gamma_ref)^-m  (strain-based Coffin-Manson)
-> Miner damage per year -> Weibull-scattered failure time per pixel.
"""
import numpy as np
from params import MAT, GEO, Scenario, CycleFamily


def pixel_dnp_mm(geo=GEO):
    """Distance from the module centre (neutral point) for each pixel, shape (n_pix, n_pix)."""
    c = (np.arange(geo.n_pix) - (geo.n_pix - 1) / 2) * geo.pitch_mm
    x, y = np.meshgrid(c, c, indexing="ij")
    return np.hypot(x, y)


def bond_temperatures(cf: CycleFamily, mat=MAT, geo=GEO):
    """Temperature rises (K) of ASIC, CZT bottom (anode, at the bond), CZT mean.

    1D series conduction from ASIC through the bond into the CZT: the share of the
    ASIC-to-top drop taken by the bond is R_bond / (R_bond + R_czt).
    """
    r_czt = geo.czt_mm * 1e-3 / mat.k_czt
    r_bond = geo.bond_um * 1e-6 / (mat.k_epoxy * mat.bond_fill)
    f_bond = r_bond / (r_bond + r_czt)
    drop = cf.dT_asic - cf.dT_top
    t_bot = cf.dT_asic - f_bond * drop
    t_mean = 0.5 * (t_bot + cf.dT_top)
    return dict(asic=cf.dT_asic, czt_bottom=t_bot, czt_mean=t_mean, czt_top=cf.dT_top, bond_share=f_bond)


def mismatch_strain(cf: CycleFamily, mech_bc: str, mat=MAT, geo=GEO):
    """In-plane mismatch strain between CZT anode surface and ASIC for one cycle."""
    t = bond_temperatures(cf, mat, geo)
    t_czt = t["czt_bottom"] if mech_bc == "free_warp" else t["czt_mean"]
    return mat.alpha_czt * t_czt - mat.alpha_si * t["asic"]


def shear_map(cf, mech_bc, mat=MAT, geo=GEO):
    """Cyclic shear strain amplitude (range) in the bond for each pixel."""
    return np.abs(mismatch_strain(cf, mech_bc, mat, geo)) * pixel_dnp_mm(geo) / (geo.bond_um * 1e-3)


def gamma_ref(s: Scenario, mat=MAT, geo=GEO):
    """Corner-pixel shear under the reference scan cycle (first family)."""
    return shear_map(s.cycles[0], s.mech_bc, mat, geo).max()


def damage_rate(s: Scenario, mat=MAT, geo=GEO):
    """Normalised Miner damage per year for each pixel (1.0 = characteristic life)."""
    g0 = s.gamma0
    d = np.zeros((geo.n_pix, geo.n_pix))
    for cf in s.cycles:
        g = shear_map(cf, s.mech_bc, mat, geo)
        with np.errstate(divide="ignore"):
            eta = s.n_ref * (g / g0) ** (-s.m_cm)
        d += cf.per_year / eta
    return d


def sample_detector(s: Scenario, rng, mat=MAT, geo=GEO):
    """One random detector: per-pixel failure time (years), manufacturing flag, error draws.

    Returns dict of arrays with shape (n_mod, n_pix_z, n_pix_x): index [module, row(z), column(x)].
    """
    rate = damage_rate(s, mat, geo)                      # (z, x) per module, same for all modules
    shape = (geo.n_mod, geo.n_pix, geo.n_pix)
    u = rng.weibull(s.beta, size=shape)                  # damage at failure, Weibull(beta), scale 1
    with np.errstate(divide="ignore"):
        t_fail = np.where(rate[None] > 0, u / rate[None], np.inf)
    manuf = rng.random(shape) < s.p_manufacturing
    lo, hi = s.unstable_err
    err = np.exp(rng.uniform(np.log(lo), np.log(hi), size=shape)) * rng.choice([-1.0, 1.0], size=shape)
    return dict(t_fail=t_fail, manuf=manuf, err=err)


def state_at(det, years, s: Scenario):
    """Pixel state at a given age: 0 good, 1 unstable (residual gain error), 2 dead."""
    t = det["t_fail"]
    dead = det["manuf"] | (t <= years)
    unstable = (~dead) & (years >= (1.0 - s.unstable_frac) * t)
    st = np.zeros(t.shape, dtype=np.int8)
    st[unstable] = 1
    st[dead] = 2
    return st


def dp_fraction_curve(s: Scenario, years, n_real=50, seed=0, mat=MAT, geo=GEO):
    """DP fraction (dead) and unstable fraction vs years over n_real random detectors."""
    rng = np.random.default_rng(seed)
    dead = np.zeros((n_real, len(years)))
    unst = np.zeros_like(dead)
    for r in range(n_real):
        det = sample_detector(s, rng, mat, geo)
        for k, y in enumerate(years):
            st = state_at(det, y, s)
            dead[r, k] = np.mean(st == 2)
            unst[r, k] = np.mean(st == 1)
    return dead, unst


def expected_dead_fraction(s: Scenario, years, mat=MAT, geo=GEO):
    """Analytic expectation (no sampling) of the dead fraction, for calibration and sweeps."""
    rate = damage_rate(s, mat, geo)
    years = np.atleast_1d(years)
    out = []
    for y in years:
        f = 1.0 - np.exp(-(rate * y) ** s.beta)
        out.append(s.p_manufacturing + (1 - s.p_manufacturing) * f.mean())
    return np.array(out)


def calibrate_n_ref(s: Scenario, target_frac, at_years, mat=MAT, geo=GEO):
    """n_ref that gives the target expected dead fraction at the given age (bisection in log space)."""
    from dataclasses import replace
    lo, hi = 1e2, 1e12
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        f = expected_dead_fraction(replace(s, n_ref=mid), [at_years], mat, geo)[0]
        if f > target_frac:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)
