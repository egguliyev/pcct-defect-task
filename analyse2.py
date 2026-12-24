import numpy as np, json, observer as o, maps, sweep
R = np.load('results/sweep.npy'); C = dict(p=0,f=1,k=2,z=3,m=4,t=5,s=6,v=7,mf=8,comp=9,gap=10,lf=11,q=12,qg=13,qe=14)
c = lambda n: R[:, C[n]]
rho = c('s')/c('v'); loss = 1-rho; tz = np.load('results/tasks.npz'); out = {}
mp = (c('p')*1000+c('f')*100+c('k')).astype(int)
# --- share of variance at fixed fraction explained by pattern / position
MODELS = {'Global fraction': ['mf'], 'Global fraction + component size + gap': ['mf', 'mf*comp', 'mf*gap'], 'Slice fraction': ['lf'],
          'Task-weighted fraction': ['q'], 'Task-weighted fraction + gap': ['q', 'qe']}
def X(names, s):
    cols = []
    for n in names:
        v = np.ones(s.sum())
        for q in n.split('*'): v = v*R[s, C[q]]
        cols.append(v)
    return np.stack(cols, 1)
rng = np.random.default_rng(1)
for m, mn in ((0, 'row'), (1, '2d')):
    base = (c('m') == m)&(c('t')%5 > 0); res = {}; err = {}
    for name, cols in MODELS.items():
        P, Y, G, PT = [], [], [], []
        for p in range(5):
            tr, te = base&(c('p') != p), base&(c('p') == p)
            b = np.linalg.lstsq(X(cols, tr), loss[tr], rcond=None)[0]
            P.append(X(cols, te)@b); Y.append(loss[te]); G.append(mp[te]); PT.append(np.full(te.sum(), p))
        P, Y, G, PT = map(np.concatenate, (P, Y, G, PT)); e = np.abs(P-Y); err[name] = (e, G)
        res[name] = dict(mae=e.mean(), p95=np.percentile(e, 95), max=e.max(), r2=1-((P-Y)**2).sum()/((Y-Y.mean())**2).sum(),
                         by=[float(e[PT == p].mean()) for p in range(5)])
        allb = np.linalg.lstsq(X(cols, base), loss[base], rcond=None)[0]; res[name]['coef'] = allb.tolist()
    ids = np.unique(mp); bm = {n: np.array([np.bincount(np.searchsorted(ids, G), e)/np.bincount(np.searchsorted(ids, G))])[0] for n, (e, G) in err.items()}
    dif = bm['Global fraction']-bm['Task-weighted fraction + gap']; bs = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]
    res['diff_ci'] = [dif.mean(), *np.percentile(bs, [2.5, 97.5])]; dif = bm['Global fraction']-bm['Global fraction + component size + gap']
    bs = [dif[rng.integers(0, len(dif), len(dif))].mean() for _ in range(2000)]; res['diff_ci_global'] = [dif.mean(), *np.percentile(bs, [2.5, 97.5])]
    out[mn] = res
    print(mn); [print('  ', k, {a: (np.round(b, 4).tolist()) for a, b in v.items()} if isinstance(v, dict) else np.round(v, 4)) for k, v in res.items()]
# --- worst location per map, critical fraction
crit = {}
for iso in (0, 1):
  for m, mn in ((0, 'row'), (1, '2d')):
    for d in range(3):
        for p in range(5):
            W = np.zeros((6, sweep.N))
            for f in range(6):
                s = (c('m') == m)&(c('p') == p)&(c('f') == f)&(c('t')//5 == d)&(c('t')%5 >= (0 if iso else 1))
                np_ = np.full(sweep.N, 9.); np.minimum.at(np_, c('k')[s].astype(int), rho[s]); W[f] = np_
            med = np.median(W, 1); lf = np.log(sweep.FR)
            fc = float(np.exp(np.interp(-.9, -med, lf))) if med.min() < .9 else None
            crit[f'{"iso" if iso else "off"}|{mn}|{o.DIAMS[d]}|{maps.PATTERNS[p]}'] = dict(median_worst=med.tolist(), pfail=(W < .9).mean(1).tolist(), f50=fc)
for k, v in crit.items(): print(k, np.round(v['median_worst'], 3), v['pfail'], None if v['f50'] is None else round(v['f50']*100, 2))
out['crit'] = crit
# --- residual gain error: offset of the fixed-threshold observer, in units of its own SD
dr = []
for t in range(15):
    A1, v0 = tz['A1'][t], tz['v0'][t]; z = 0.01/np.sqrt(v0)
    pix = z*np.sqrt((A1**2).sum()/6); col = z*np.sqrt((A1**2).sum()); mod = z*np.sqrt((A1.reshape(14, 50).sum(1)**2).sum()); 
    s10 = np.sqrt((1.6449/1.2816)**2-1)
    dr.append(dict(diam=o.DIAMS[t//5], r=o.RADII[t%5], sd_per_pct_pixel=pix, sd_per_pct_column=col, sd_per_pct_module=mod, tol_pixel=s10/pix, tol_column=s10/col, tol_module=s10/mod, counts=1/(s10/pix/100)**2))
    print({k: round(float(v), 4) for k, v in dr[-1].items()})
out['drift'] = dr
json.dump(out, open('results/analysis.json', 'w'), indent=1, default=float)
# noise level
print('info limit at 8%', np.sqrt(.92))
s = (c('p') == 0)&(c('f') == 5)&(c('m') == 0)&(c('t')%5 > 0); print('single 8% mean', rho[s].mean(), 'sig', c('s')[s].mean(), 'sd', c('v')[s].mean())
for p in range(5):
  for m in (0,1):
    s = (c('p') == p)&(c('f') == 5)&(c('m') == m)&(c('t')%5 > 0); print(maps.PATTERNS[p], m, 'sd over positions', rho[s].std().round(4), 'corr q', np.corrcoef(c('q')[s], loss[s])[0,1].round(3), 'maxgap', c('gap')[s].max(), 'comp med/max', np.median(c('comp')[s]), c('comp')[s].max())
