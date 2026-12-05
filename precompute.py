"""Pre-compute the exact noisy distributions (density-matrix simulation) for every depth and noise scale.
Usage: python precompute.py 1e-3        -> writes cache_p2_1e-3.npz"""
import sys, numpy as np, time
from core import *
p2 = float(sys.argv[1]); K = 10; SCALES = (1, 3, 5, 7)
prob = Problem(); ideal = Backend(prob); noisy = Backend(prob, make_noise(p1=p2 / 10, p2=p2))
out = {}; t0 = time.time()
for k in range(1, K + 1):
    circ = evolution_circuit(prob, k)
    out[f'ideal_{k}_pos'], out[f'ideal_{k}_mom'] = ideal.distributions(circ)
    for s in SCALES:
        out[f'n_{k}_{s}_pos'], out[f'n_{k}_{s}_mom'] = noisy.distributions(circ, s)
    print(f'k={k} done ({time.time()-t0:.0f}s)', flush=True)
np.savez(f'cache_p2_{sys.argv[1]}.npz', **out)
