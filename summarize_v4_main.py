import numpy as np

CELLS = [(N, r) for N in (9, 16) for r in (0.9, 1.0, 1.1, 1.2)]
SEEDS = [80_000 + s for s in range(40)]
ZERO = 1e-12
ALPHA, MIN_EFF = 0.05, 0.01
B = 10_000


def hl(d):
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj
