import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import observer as o, maps, sweep
from scipy.stats import norm
CAT = ["#257de0", "#f47230", "#00b894", "#8a5cd6", "#1a1a1a"]; MK = 'osD^v'
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "legend.frameon": False})
R = np.load('results/sweep.npy'); p, f, k, z, m, t = R[:, :6].astype(int).T; rho = R[:, 6]/R[:, 7]; FR = np.array(sweep.FR)*100; A = json.load(open('results/analysis.json')); P = maps.PATTERNS
# 1 maps + observer weight
fig, ax = plt.subplots(3, 2, figsize=(3.45, 4.6)); rng = np.random.default_rng(4)
for i, a in enumerate(ax.flat[:5]):
    b = maps.make(P[i], .04, rng)[50:100, 350:450]; a.imshow(b, cmap='Greys', aspect='equal', interpolation='nearest'); a.set_title(f'({"abcde"[i]}) {P[i]}', loc='left', fontsize=7); a.grid(False); a.axvline(49.5, color=CAT[1], lw=.8); a.set_xticks([0, 50, 99]); a.set_yticks([0, 49]); a.set_xlabel('Channel'); a.set_ylabel('Row')
a = ax.flat[5]; W = np.load('results/tasks.npz')['W']; x = o._s
for j, c in ((1, CAT[0]), (2, CAT[1]), (3, CAT[2])): a.plot(x, W[j].sum(0)*100, color=c, lw=1.2, label=f'r = {o.RADII[j]:.0f} mm')
a.set_xlim(-50, 50); a.set_title('(f) signal per channel', loc='left', fontsize=7); a.set_xlabel('Position at isocentre (mm)'); a.set_ylabel('Share (%)'); a.set_ylim(0, 7); a.legend(fontsize=6, loc='upper center')
fig.tight_layout(); fig.savefig('figs/fig1.png', dpi=300)
# 2 rho vs fraction
fig, ax = plt.subplots(2, 1, figsize=(3.45, 4.7), sharex=True)
for mm in (0, 1):
    a = ax[mm]
    for i in range(5):
        q = np.array([[np.mean(v), *np.percentile(v, [5, 95])] for v in (rho[(p == i)&(f == j)&(m == mm)&(t > 0)&(t < 5)] for j in range(6))])
        xx = FR*(1+.05*(i-2)); a.errorbar(xx, q[:, 0], yerr=[q[:, 0]-q[:, 1], q[:, 2]-q[:, 0]], color=CAT[i], marker=MK[i], ms=4, lw=1.3, elinewidth=.9, capsize=2, label=P[i])
    a.plot(FR, np.sqrt(1-FR/100), color='#777', ls='--', lw=1, label=r'$\sqrt{1-f}$'); a.set_xscale('log'); a.set_xticks(FR); a.set_xticklabels([f'{v:g}' for v in FR]); a.minorticks_off(); a.set_xlabel('Masked fraction (%)')
    a.set_title(('(a) In-row interpolation', '(b) Two-direction interpolation')[mm], loc='left', fontsize=7)
ax[0].set_ylabel("Relative detectability $d'/d'_0$"); ax[1].set_ylabel("Relative detectability $d'/d'_0$"); ax[1].set_ylim(ax[0].get_ylim()); ax[0].legend(fontsize=6.5, loc='lower left'); fig.tight_layout(); fig.savefig('figs/fig2.png', dpi=300)
# 3 held-out prediction
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.5), sharey=True, sharex=True); s = (m == 1)&(t%5 > 0); mf, comp, gap, q = R[:, 8], R[:, 9], R[:, 10], R[:, 12]
for a, X, ti in zip(ax, (np.c_[mf], np.c_[q]), ('(a) Global fraction', '(b) Task-weighted')):
    for i in range(5):
        c = np.linalg.lstsq(X[s&(p != i)], 1-rho[s&(p != i)], rcond=None)[0]; te = np.flatnonzero(s&(p == i))[::11]
        a.plot(X[te]@c*100, (1-rho[te])*100, MK[i], color=CAT[i], ms=1.8, alpha=.45, mew=0, label=P[i], rasterized=True)
    a.plot([0, 22], [0, 22], color='#555', lw=.8); a.set_title(ti, loc='left', fontsize=7); a.set_xlabel("Predicted loss (%)")
ax[0].set_ylabel("Exact loss of $d'$ (%)"); ax[1].legend(fontsize=6, markerscale=3, loc='upper left', handletextpad=.1, borderaxespad=0); fig.tight_layout(); fig.savefig('figs/fig3.png', dpi=300)
# 4 probability a map fails somewhere
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
for mm, a in enumerate(ax):
    for i in range(5): a.plot(FR, np.array(A['crit'][f'off|{("row", "2d")[mm]}|0.5|{P[i]}']['pfail'])*100, color=CAT[i], marker=MK[i], ms=4, lw=1.3, label=P[i])
    a.set_xscale('log'); a.set_xticks(FR); a.set_xticklabels([f'{v:g}' for v in FR]); a.minorticks_off(); a.set_xlabel('Masked fraction (%)'); a.set_title(('(a) In-row', '(b) Two-direction')[mm], loc='left', fontsize=7)
ax[0].set_ylabel('Maps with a failing location (%)'); ax[0].legend(fontsize=5.8, loc='upper left', handlelength=1.4, borderaxespad=0); fig.tight_layout(); fig.savefig('figs/fig4.png', dpi=300)
# 5 gain error
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.2)); g = np.geomspace(.01, 2, 200)
for j, c in zip((1, 2, 4), CAT):
    D = A['drift'][j]; sd = D['sd_per_pct_pixel']*g
    ax[0].plot(g, norm.sf(1.6449/np.sqrt(1+sd**2))*100, color=c, lw=1.6, label=f'r = {o.RADII[j]:.0f} mm'); ax[1].plot(g, norm.cdf(1.6451/np.sqrt(1+sd**2))*100, color=c, lw=1.6)
for a, ti, yl in zip(ax, ('(a) Mean FPR', '(b) Mean sensitivity'), ('FPR (%)', 'Sensitivity (%)')): a.set_xscale('log'); a.set_xlabel('Pixel gain error, SD (%)'); a.set_title(ti, loc='left', fontsize=7); a.set_ylabel(yl)
ax[0].axhline(10, color='#777', ls=':', lw=1); ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig('figs/fig5.png', dpi=300)
V = json.load(open('results/validate.json')); d = np.array([(v['d_mc']-v['d_exact'])/v['se'] for v in V]); print('val n', len(V), 'max|z|', abs(d).max(), 'chi2', (d**2).sum(), 'mean ratio', np.mean([v['d_mc']/v['d_exact'] for v in V]))
for mm in (0, 1): print([(P[i], *(rho[(p == i)&(f == 4)&(m == mm)&(t > 0)&(t < 5)].mean().round(3), *np.percentile(rho[(p == i)&(f == 4)&(m == mm)&(t > 0)&(t < 5)], [5]).round(3))) for i in range(5)])
for i in range(5):
  s = (p == i)&(f == 4)&(m == 0)&(t == 2); print(P[i], 'row pos means r=20 .5mm', [rho[s&(z == zz)].mean().round(3) for zz in range(9)])
