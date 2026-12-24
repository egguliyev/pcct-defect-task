"""Recompute gap features from the seeded maps: run length measured on real pixels only (map border is not a gap)."""
import numpy as np, sweep, maps, observer as o
R = np.load('results/sweep.npy'); W = np.load('results/tasks.npz')['W']
def runs(bad):
    out = np.zeros(bad.shape, int)
    for i, row in enumerate(bad):
        d = np.diff(np.r_[0, row.astype(int), 0]); 
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)): out[i, a:b] = b-a
    return out
G = {}
for p in range(5):
  for f in range(6):
    for k in range(sweep.N):
        bad = maps.make(maps.PATTERNS[p], sweep.FR[f], np.random.default_rng([p, f, k, 2027])); r = runs(bad); r2 = np.minimum(r, runs(bad.T).T)
        for z, z0 in enumerate(sweep.Z0):
            b = r[z0:z0+6]; b2 = r2[z0:z0+6]
            G[p, f, k, z] = (r.max(), (W*np.maximum(b-1, 0)).sum((1, 2)), r2.max(), (W*np.maximum(b2-1, 0)).sum((1, 2)))
key = R[:, :6].astype(int)
for i, (p, f, k, z, m, t) in enumerate(key):
    g = G[p, f, k, z]; R[i, 10] = g[2*m]; R[i, 14] = g[2*m+1][t]
np.save('results/sweep.npy', R)
