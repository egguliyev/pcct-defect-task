# Task-weighted defect maps for photon-counting CT detectors

Code and results for the manuscript "Task-Weighted Defect Maps for Reliability Qualification of
Photon-Counting CT Detectors: A Simulation Study" (E. Guliyev, Rad Detect AI).

Needs Python 3.10+, NumPy, SciPy, Matplotlib. Two processes are used by default.

| Order | Script | Output | Time (2 cores) |
| --- | --- | --- | --- |
| 1 | `sweep.py` | `results/sweep.npy`, `results/tasks.npz`: all map scores and observer weights | ~9 min |
| 2 | `fixgap.py` | rewrites the gap columns of `sweep.npy` (run lengths that ignore the map border); required | ~2 min |
| 3 | `validate.py` | `results/validate.json`: Poisson + full-reconstruction check of 10 conditions | ~15 min |
| 4 | `analyse2.py` | `results/analysis.json`: withheld-pattern prediction, critical fractions, gain tolerance | ~1 min |
| 5 | `decide.py` | `results/decide.json`: pass-criterion test | ~2 min |
| 6 | `figs.py` | `figs/fig1-5.png` | <1 min |

`observer.py` holds the scanner, tasks, correction and exact observer; `maps.py` the defect patterns.
`ct.py`, `params.py`, `reliability.py` come from the epoxy-fatigue study (pcct-epoxy-reliability).
Seeds are fixed, so the maps are reproducible. `sweep.npy` columns: pattern, fraction index, map, slice,
correction (0 in-row, 1 two-direction), task, signal ratio, noise ratio, masked fraction, largest component,
longest gap, slice fraction, q, (unused), q-weighted gap.
