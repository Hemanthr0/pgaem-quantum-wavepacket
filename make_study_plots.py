import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = json.load(open('study_results.json')); K = range(1, 11); meta = R['meta']
def get(S, m, q='tvd', i=0): return np.array([S[m][str(k)][q][i] for k in K])
sty = {'unmitigated': ('Unmitigated', 'tab:red', 'o'), 'fixed_linear_13': ('Fixed linear (1,3)', 'tab:purple', 'v'),
       'fixed_richardson_135': ('Fixed Richardson (1,3,5)', 'tab:orange', 's'),
       'fixed_richardson_1357': ('Fixed Richardson (1,3,5,7)', 'tab:green', '^'),
       'adaptive_blind': ('Adaptive', 'tab:blue', 'D'), 'adaptive_shot_aware': ('Adaptive, shot-aware', 'navy', 'P')}
# 1) error vs depth with shot noise (mean +/- std over trials) and shot-noise floor
S = R['main']; fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for m, (l, c, mk) in sty.items():
    mu, sd = get(S, m), get(S, m, i=1); ax[0].plot(K, mu, marker=mk, color=c, label=l); ax[0].fill_between(K, mu - sd, mu + sd, color=c, alpha=.12)
ax[0].plot(K, get(S, 'ideal_sampled'), 'k--', label='Shot-noise floor (ideal circuit)')
ax[0].set_xlabel('Trotter steps (depth)'); ax[0].set_ylabel('TVD of position distribution'); ax[0].set_yscale('log'); ax[0].grid(alpha=.3)
ax[0].set_title(f"Error vs depth ({meta['shots']} shots, {meta['trials']} trials, mean ± std)"); ax[0].legend(fontsize=7)
for m, (l, c, mk) in sty.items():
    if m != 'unmitigated': ax[1].plot(K, get(S, m, 'cost'), marker=mk, color=c, label=l)
ax[1].set_xlabel('Trotter steps (depth)'); ax[1].set_ylabel('Circuit executions per estimate'); ax[1].set_title('Cost'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig('figures/study_shot_noise.png', dpi=140); plt.close()
# 2) Pareto: tolerance sweep, averaged over depths
avg = lambda s, m, q='tvd': float(np.mean(get(s, m, q)))
plt.figure(figsize=(6.5, 4.6)); T = R['tol_sweep']; tols = list(T)
for m, key in [('adaptive_blind', 'Adaptive'), ('adaptive_shot_aware', 'Adaptive, shot-aware')]:
    c = sty[m][1]; xs = [avg(T[t], m, 'cost') for t in tols]; ys = [avg(T[t], m) for t in tols]
    plt.plot(xs, ys, '-', color=c, marker=sty[m][2], label=key + ' (tolerance sweep)')
    if m == 'adaptive_shot_aware':
        for t, x, y in zip(tols, xs, ys): plt.annotate(f'{float(t):g}', (x, y), fontsize=7, xytext=(3, 4), textcoords='offset points')
ref = T['0.03']
for m in ['fixed_linear_13', 'fixed_richardson_135', 'fixed_richardson_1357']:
    plt.scatter(avg(ref, m, 'cost'), avg(ref, m), s=70, color=sty[m][1], marker=sty[m][2], label=sty[m][0], zorder=5)
plt.xlabel('Mean circuits per estimate'); plt.ylabel('Mean TVD (depths 1-10)'); plt.grid(alpha=.3); plt.legend(fontsize=7)
plt.title('Cost-accuracy trade-off (CX error 1e-3); labels = tolerance'); plt.tight_layout(); plt.savefig('figures/study_tolerance_pareto.png', dpi=140); plt.close()
# 3) noise sweep
N = R['noise_sweep']; ps = list(N); w = 0.13; x = np.arange(len(ps)); plt.figure(figsize=(8, 4.4))
for i, m in enumerate(sty):
    plt.bar(x + (i - 2.5) * w, [avg(N[p], m) for p in ps], w, color=sty[m][1], label=sty[m][0])
plt.xticks(x, [f'CX error {p}' for p in ps]); plt.ylabel('Mean TVD (depths 1-10)'); plt.yscale('log'); plt.legend(fontsize=7, ncol=2)
plt.title('Best fixed recipe changes with noise level; adaptive tracks it'); plt.grid(alpha=.3, axis='y'); plt.tight_layout(); plt.savefig('figures/study_noise_sweep.png', dpi=140); plt.close()
