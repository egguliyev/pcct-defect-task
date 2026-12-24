"""Defect maps with exactly matched masked fraction. Map = 3 x 14 modules of 50 x 50 pixels."""
import numpy as np
from params import GEO, REFERENCE
from reliability import damage_rate, gamma_ref
from dataclasses import replace
NZ, NC = 150, 700
_rate = np.tile(damage_rate(replace(REFERENCE, gamma0=float(gamma_ref(REFERENCE)))), (3, 14))
SHAPES = {'single': (1, 1), 'block 3x3': (3, 3), 'row 1x9': (1, 9), 'column 9x1': (9, 1)}
PATTERNS = list(SHAPES)+['edge fatigue']
def make(pattern, frac, rng):
    n = int(round(frac*NZ*NC)); bad = np.zeros((NZ, NC), bool)
    if pattern == 'edge fatigue':
        t = rng.weibull(2.5, (NZ, NC))/_rate
        bad.ravel()[np.argpartition(t.ravel(), n)[:n]] = True; return bad
    a, b = SHAPES[pattern]
    while bad.sum() < n:
        i, j = rng.integers(0, NZ-a+1), rng.integers(0, NC-b+1)
        # keep one pixel clear around existing defects so component size stays as designed
        if bad[max(i-1, 0):i+a+1, max(j-1, 0):j+b+1].any(): continue
        bad[i:i+a, j:j+b] = True
    return bad
