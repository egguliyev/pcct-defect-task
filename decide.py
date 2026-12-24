import numpy as np, json, observer as o, maps, sweep
from scipy.stats import norm
R = np.load('results/sweep.npy'); rho = R[:, 6]/R[:, 7]; p, f, k, z, m, t = R[:, :6].astype(int).T; out = {}
# map-level pass/fail: any off-centre location with >10% d' loss
for mm, mn in ((0, 'row'), (1, '2d')):
  for d in ((0, 1, 2) if mm == 0 else (0, 1)):
    s = (m == mm)&(t//5 == d)&(t%5 > 0); mid = (p*240+f*40+k)[s]; n = 1200
    w = np.full(n, 9.); np.minimum.at(w, mid, rho[s]); q = np.zeros(n); np.maximum.at(q, mid, R[s, 12]); fr = np.zeros(n); fr[mid] = R[s, 8]; pat = np.arange(n)//240; fail = w < .9
    lf = np.zeros(n); np.maximum.at(lf, mid, R[s, 11])
    for nm, x in (('fraction', fr), ('slice fraction', lf), ('task-weighted', q)):
        miss = rej = 0; per = []
        for pp in range(5):
            tr, te = pat != pp, pat == pp; lim = np.quantile(x[tr&fail], .05)
            a, b = (x[te&fail] < lim).sum(), (x[te&~fail] >= lim).sum(); miss += a; rej += b; per.append((int(a), int((te&fail).sum()), int(b), int((te&~fail).sum()), round(float(lim), 4)))
        auc = np.mean(x[fail][:, None] > x[~fail][None])+.5*np.mean(x[fail][:, None] == x[~fail][None])
        out[f'{mn}|{o.DIAMS[d]}|{nm}'] = dict(miss=miss/fail.sum(), reject=rej/(~fail).sum(), auc=float(auc), nfail=int(fail.sum()), per=per); print(mn, o.DIAMS[d], nm, out[f'{mn}|{o.DIAMS[d]}|{nm}'])
# spread at fixed fraction 4 and 8 %: variance explained by location (z,r)
json.dump(out, open('results/decide.json', 'w'), default=float)
# full-reconstruction check of gain-error offset
T = o.Task(20., .5); rng = np.random.default_rng(3); x, y = o.roi_xy(20.); v = []
for _ in range(90):
    q = np.zeros((o.SC.n_views, o.SC.n_ch)); q[:, o.C0:o.C1] = -np.log1p(.003*rng.standard_normal((6, o.NCH))).mean(0); v.append(o.recon_roi(q, x, y)@T.w)
print('offset sd per 0.3%: recon', np.std(v, ddof=1)/np.sqrt(T.v0), '+-', np.std(v)/np.sqrt(T.v0)/np.sqrt(180), 'formula', .3*json.load(open('results/analysis.json'))['drift'][2]['sd_per_pct_pixel'])
