"""Model parameters for the conductive-epoxy interconnect reliability study.

Every value carries a short note on where it comes from. Values marked
ASSUMPTION are not taken from a measurement or a cited source and are swept
in the sensitivity study.
"""
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Materials:
    alpha_czt: float = 4.5e-6     # 1/K, CdZnTe CTE (paper Table 1)
    alpha_si: float = 2.6e-6      # 1/K, silicon CTE (paper Table 1)
    alpha_epoxy: float = 45e-6    # 1/K, Ag-filled epoxy CTE (paper Table 1)
    k_czt: float = 1.0            # W/m/K, CZT thermal conductivity (~1 W/m/K)
    k_epoxy: float = 2.5          # W/m/K, Ag-filled epoxy (ASSUMPTION, typical 1-5)
    bond_fill: float = 0.16       # epoxy contact area / pixel area (ASSUMPTION, ~150 um pad at 330 um)


@dataclass(frozen=True)
class Geometry:
    n_mod: int = 48               # modules along the arc
    n_pix: int = 50               # pixels per module edge (50 x 50)
    pitch_mm: float = 0.33        # pixel pitch
    czt_mm: float = 2.0           # CZT thickness
    bond_um: float = 15.0         # epoxy bond-line height h
    sid_mm: float = 595.0         # source-isocentre distance
    sdd_mm: float = 1085.6        # source-detector distance
    # Fan angle follows from 48 x 50 x 0.33 mm on an arc of radius SDD:
    # 792 mm / 1085.6 mm = 0.7296 rad = 41.8 deg (the preprint's 49.2 deg was inconsistent).


@dataclass(frozen=True)
class CycleFamily:
    name: str
    per_year: float               # cycles per year
    dT_asic: float                # ASIC temperature rise from idle (K)
    dT_top: float                 # CZT top (cathode) temperature rise from idle (K)


@dataclass(frozen=True)
class Scenario:
    """Thermal and fatigue inputs. The reference values are:
    - scan cycles: ASIC rises 20 K while the CZT top stays near idle, i.e. the
      measured 20 K ASIC-to-CZT-top gradient (author's measurement);
    - 13,500 scan cycles per year (30 scans/day x 300 days x 1.5 cycles/scan, ASSUMPTION);
    - 300 power cycles per year with a uniform 15 K swing (ASSUMPTION).
    """
    cycles: tuple = (
        CycleFamily("scan", 13500.0, 20.0, 0.0),
        CycleFamily("power", 300.0, 15.0, 15.0),
    )
    mech_bc: str = "free_warp"    # 'free_warp' (CZT bottom follows its own temperature) or 'flat' (CZT mean temperature)
    m_cm: float = 2.0             # Coffin-Manson exponent, eta ~ gamma^-m (|c| ~ 0.5, ASSUMPTION; swept 1.5-3)
    beta: float = 2.5             # Weibull shape (wear-out, ASSUMPTION from preprint; swept 1.5-3)
    n_ref: float = 1.0e6          # characteristic life (cycles) of a CORNER pixel under the reference scan cycle.
                                  # Unknown for Ag-epoxy at this geometry -> the main swept parameter.
    p_manufacturing: float = 0.003  # dead pixels at delivery (0.3%, preprint value, ASSUMPTION)
    unstable_frac: float = 0.2    # last fraction of life in which a bond is electrically unstable (ASSUMPTION)
    unstable_err: tuple = (0.0005, 0.05)  # residual gain error of an unstable pixel after calibration, log-uniform (ASSUMPTION)
    detect_thr: float = 0.005     # residual error above which calibration flags a pixel as bad (ASSUMPTION; swept 0.1-2%)
    gamma0: float = 0.0277        # absolute shear (range) at which n_ref is defined: corner pixel, reference
                                  # scan cycle, free-warp BC. Kept fixed when inputs are swept so the
                                  # fatigue law itself does not move.


REFERENCE = Scenario()
MAT = Materials()
GEO = Geometry()


def with_(s: Scenario, **kw) -> Scenario:
    return replace(s, **kw)
