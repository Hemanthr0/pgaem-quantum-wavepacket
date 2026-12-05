"""
Study: shot noise + tolerance sweep + noise-level sweep.
Requires cache files from precompute.py (python precompute.py 5e-4 1e-3 2e-3 4e-3, one at a time).
Usage: python study.py
"""
import json, numpy as np
from core import *

SHOTS, TRIALS, K = 4000, 30, 10
prob = Problem()
E0 = prob.energy(abs(prob.psi0) ** 2, abs(np.fft.fft(prob.psi0) / np.sqrt(prob.N)) ** 2)

def load(p2):
    z = np.load(f'cache_p2_{p2}.npz')
    table = {(k, s): (z[f'n_{k}_{s}_pos'], z[f'n_{k}_{s}_mom']) for k in range(1, K + 1) for s in (1, 3, 5, 7)}
    ideal = {k: (z[f'ideal_{k}_pos'], z[f'ideal_{k}_mom']) for k in range(1, K + 1)}
    return table, ideal

def evaluate(p2, shots, tol, trials=TRIALS):
    """Mean/std over shot-noise trials of TVD, energy error, and cost for each method, for each depth k."""
    table, ideal = load(p2)
    methods = ['unmitigated', 'fixed_linear_13', 'fixed_richardson_135', 'fixed_richardson_1357',
               'adaptive_blind', 'adaptive_shot_aware', 'ideal_sampled']
    acc = {m: {k: dict(tvd=[], dE=[], cost=[]) for k in range(1, K + 1)} for m in methods}
    for t in range(trials):
        be = ReplayBackend(prob, table, shots=shots, seed=1000 + t)
        for k in range(1, K + 1):
            ip, im = ideal[k]; Eref = prob.energy(ip, im)
            def rec(name, pos, mom, cost):
                acc[name][k]['tvd'].append(tvd(pos, ip)); acc[name][k]['dE'].append(abs(prob.energy(pos, mom) - Eref))
                acc[name][k]['cost'].append(cost)
            be.n_exec = 0; p, m = be.distributions(k, 1); rec('unmitigated', p, m, be.n_exec)
            be.n_exec = 0; p, m = zne_fixed(be, k, (1, 3), 'linear'); rec('fixed_linear_13', p, m, be.n_exec)
            be.n_exec = 0; p, m = zne_fixed(be, k, (1, 3, 5), 'richardson'); rec('fixed_richardson_135', p, m, be.n_exec)
            be.n_exec = 0; p, m = zne_fixed(be, k, (1, 3, 5, 7), 'richardson'); rec('fixed_richardson_1357', p, m, be.n_exec)
            be.n_exec = 0; (p, m), _ = zne_adaptive(be, k, E0, tol=tol); rec('adaptive_blind', p, m, be.n_exec)
            be.n_exec = 0; (p, m), _ = zne_adaptive(be, k, E0, tol=tol, shots=shots); rec('adaptive_shot_aware', p, m, be.n_exec)
            # shot-noise floor: ideal distribution measured with the same number of shots
            sp = be._sample(ip); sm = be._sample(im); rec('ideal_sampled', sp, sm, 2)
    summ = {m: {k: {q: (float(np.mean(v)), float(np.std(v))) for q, v in d.items()} for k, d in kd.items()} for m, kd in acc.items()}
    return summ

if __name__ == '__main__':
    out = {}
    # ---- 1) main shot-noise study (p2 = 1e-3, tol = 3%)
    out['main'] = evaluate('1e-3', SHOTS, 0.03)
    # ---- 2) tolerance sweep (p2 = 1e-3)
    out['tol_sweep'] = {str(tol): evaluate('1e-3', SHOTS, tol, trials=15) for tol in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)}
    # ---- 3) noise-level sweep (tol = 3%)
    out['noise_sweep'] = {p2: evaluate(p2, SHOTS, 0.03, trials=15) for p2 in ('5e-4', '1e-3', '2e-3', '4e-3')}
    out['meta'] = dict(shots=SHOTS, trials=TRIALS, E0=E0)
    json.dump(out, open('study_results.json', 'w'))
    # console summary at k = 6 and 10
    for k in (3, 6, 10):
        print(f'\n--- main study, depth k={k} (shots={SHOTS}, {TRIALS} trials) ---')
        for m, d in out['main'].items():
            x = d[k] if k in d else d[str(k)]
            print(f"{m:24s} TVD {x['tvd'][0]:.4f} +/- {x['tvd'][1]:.4f}   |dE| {x['dE'][0]:.4f}   circuits {x['cost'][0]:.1f}")
