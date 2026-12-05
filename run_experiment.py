"""Main experiment: compare unmitigated, fixed ZNE and physics-guided adaptive ZNE vs circuit depth."""
import numpy as np, json, sys
from core import *

def run(p2, p1, tol, K=10, n_qubits=4):
    prob = Problem(n_qubits=n_qubits)
    ideal = Backend(prob)
    noisy = Backend(prob, make_noise(p1=p1, p2=p2))
    E0 = prob.energy(abs(prob.psi0) ** 2, abs(np.fft.fft(prob.psi0) / np.sqrt(prob.N)) ** 2)
    rows = []
    for k in range(1, K + 1):
        circ = evolution_circuit(prob, k)
        ip, im = ideal.distributions(circ)
        ref = dict(pos=ip, E=prob.energy(ip, im), x=prob.mean_x(ip))
        def score(pos, mom):
            return dict(tvd=tvd(pos, ref['pos']), dE=abs(prob.energy(pos, mom) - ref['E']),
                        dx=abs(prob.mean_x(pos) - ref['x']))
        noisy.n_exec = 0
        up, um = noisy.distributions(circ); c_un = noisy.n_exec
        r = dict(k=k, cx=int(circ.count_ops()['cx']), unmitigated=score(up, um), cost_unmitigated=c_un)
        noisy.n_exec = 0
        fp, fm = zne_fixed(noisy, circ, (1, 3, 5), 'richardson'); c_fx = noisy.n_exec
        r['fixed_zne'] = score(fp, fm); r['cost_fixed'] = c_fx
        noisy.n_exec = 0
        f7p, f7m = zne_fixed(noisy, circ, (1, 3, 5, 7), 'richardson'); c_f7 = noisy.n_exec
        r['fixed_zne_7'] = score(f7p, f7m); r['cost_fixed_7'] = c_f7
        noisy.n_exec = 0
        (ap, am), info = zne_adaptive(noisy, circ, E0, tol=tol); c_ad = noisy.n_exec
        r['adaptive'] = score(ap, am); r['cost_adaptive'] = c_ad; r['adaptive_info'] = info
        rows.append(r)
        print(f"k={k:2d} cx={r['cx']:4d} | TVD unmit {r['unmitigated']['tvd']:.3f}  fixed3 {r['fixed_zne']['tvd']:.3f}  fixed4 {r['fixed_zne_7']['tvd']:.3f}  "
              f"adaptive {r['adaptive']['tvd']:.3f} | cost {c_un}/{c_fx}/{c_ad} | {info['kind']} scales={info['scales']}")
    return rows

if __name__ == '__main__':
    p2 = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
    tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03
    rows = run(p2=p2, p1=p2 / 10, tol=tol)
    json.dump(dict(p2=p2, tol=tol, rows=rows), open('results.json', 'w'), indent=1)
