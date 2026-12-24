"""Independent check: Poisson counts -> log -> correction -> full rebin/FBP -> template, versus the exact formula."""
import numpy as np, json, sys
from multiprocessing import Pool
import observer as o, maps
def run(a):
    pat, frac, r, diam, mode, seed = a
    rng = np.random.default_rng(seed); t = o.Task(r, diam); z0 = 59
    bad = maps.make(pat, frac, rng); (M, P, b, g, Ms) = o.correction(bad, z0, mode); sr, vr = t.score(M, P)
    contrast = 3.29*np.sqrt(t.v0)/t.d0       # intact d' = 3.29
    S = o.sphere_proj(r, diam)*contrast; ne = o.N_SLICE+2*o.MARGIN
    base = o.MU_WATER*2*np.sqrt(np.clip(o.R_WATER**2-o._s**2, 0, None))
    angs = np.arange(16)*2*np.pi/16 if r > 0 else [0.]
    x0, y0 = o.roi_xy(0.); full = np.zeros((o.SC.n_views, o.SC.n_ch))
    def stat(q):  # q (views, NCH, ne) -> template outputs at all angles
        c = (Ms@q.reshape(o.SC.n_views, o.NCH, ne).transpose(2, 1, 0).reshape(ne*o.NCH, -1)).reshape(o.N_SLICE, o.NCH, -1).mean(0).T
        full[:, o.C0:o.C1] = c; X = []; Y = []
        for an in angs:
            X.append(np.cos(an)*(x0+r)-np.sin(an)*y0); Y.append(np.sin(an)*(x0+r)+np.cos(an)*y0)
        im = o.recon_roi(full, np.concatenate(X), np.concatenate(Y)).reshape(len(angs), -1); return im@t.w
    sig = stat(S)[0]
    n = 14 if r > 0 else 60; T = []
    for _ in range(n):
        cnt = rng.poisson(o.N0*np.exp(-base)[None, :, None], (o.SC.n_views, o.NCH, ne))
        T.append(stat(-np.log(np.maximum(cnt, .5)/o.N0)-base[None, :, None]))
    T = np.array(T); sd = np.sqrt(T.var(0, ddof=1).mean()); m = T.size-(len(angs))
    res = dict(pattern=pat, frac=frac, r=r, diam=diam, mode=mode, d_exact=3.29*sr/vr, d_mc=float(sig/sd), se=float(sig/sd/np.sqrt(2*m)))
    print(res, flush=True); return res
if __name__ == '__main__':
    J = [('single', 1e-5, 40., .5, 'row', 1), ('block 3x3', .04, 40., .5, 'row', 2), ('row 1x9', .04, 20., .5, 'row', 3), ('column 9x1', .08, 20., 1., 'row', 4),
         ('edge fatigue', .08, 40., .5, '2d', 5), ('block 3x3', .08, 10., 1., '2d', 6), ('edge fatigue', .04, 60., 3., 'row', 7), ('row 1x9', .08, 60., 1., '2d', 8),
         ('single', .08, 10., .5, 'row', 9), ('block 3x3', .08, 0., 1., 'row', 10)]
    with Pool(2) as p: json.dump(p.map(run, J, 1), open('results/validate.json', 'w'), indent=1)
