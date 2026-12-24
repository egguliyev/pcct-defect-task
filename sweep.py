"""Score 5 patterns x 6 fractions x N maps x 9 slice positions x 15 tasks x 2 corrections."""
import numpy as np, sys
from multiprocessing import Pool
from scipy.ndimage import label
import observer as o, maps
FR = [.0025, .005, .01, .02, .04, .08]; N = 40; Z0 = [47+6*k for k in range(9)]
def tasks(): return [o.Task(r, d) for d in o.DIAMS for r in o.RADII]
TS = None
def feats(bad, sb):
    lab, n = label(bad); comp = np.bincount(lab.ravel())[1:].max() if n else 0
    return sb.mean(), comp
def job(a):
    ip, jf, k = a; rng = np.random.default_rng([ip, jf, k, 2027]); bad = maps.make(maps.PATTERNS[ip], FR[jf], rng); out = []
    lab, n = label(bad); comp = np.bincount(lab.ravel())[1:].max()
    for iz, z0 in enumerate(Z0):
        for im, mode in enumerate(('row', '2d')):
            M, P, b, g, _ = o.correction(bad, z0, mode)
            for it, t in enumerate(TS):
                s, v = t.score(M, P)
                out.append((ip, jf, k, iz, im, it, s, v, bad.mean(), comp, g.max(), b.mean(), (t.W*b).sum(), (t.W*b*g).sum(), (t.W*b*np.maximum(g-1, 0)).sum()))
    return out
if __name__ == '__main__':
    TS = tasks(); np.savez('results/tasks.npz', contrast=[3.29*np.sqrt(t.v0)/t.d0/o.MU_WATER*1000 for t in TS],
        A1=[t.A1 for t in TS], v0=[t.v0 for t in TS], W=[t.W for t in TS])
    J = [(i, j, k) for i in range(5) for j in range(6) for k in range(N)]
    with Pool(2) as p: R = [r for x in p.imap_unordered(job, J, 8) for r in x]
    np.save('results/sweep.npy', np.array(R)); print(len(R))
