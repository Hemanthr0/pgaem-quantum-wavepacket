"""
Physics-Guided Adaptive Error Mitigation (PG-AEM) for quantum wave-packet simulation.

Pieces:
  1. Classical reference: Crank-Nicolson solver (your original project)
  2. Quantum circuit: split-step (Trotter) evolution using QFT, on n qubits
  3. Noise: depolarizing noise on 1q/2q gates (Qiskit Aer, density matrix)
  4. Zero-noise extrapolation via global unitary folding
  5. Adaptive controller guided by energy conservation
"""
import numpy as np
from scipy.linalg import solve
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate, DiagonalGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# ----------------------------------------------------------------- physics setup
class Problem:
    """1D wave packet in a harmonic well, hbar = m = 1, periodic box of length L."""
    def __init__(self, n_qubits=4, L=16.0, omega=0.4, x0=-3.0, sigma=1.2, p0=0.0, dt=0.4):
        self.n, self.N, self.L, self.dt = n_qubits, 2 ** n_qubits, L, dt
        self.dx = L / self.N
        self.x = -L / 2 + self.dx * np.arange(self.N)
        k = np.fft.fftfreq(self.N, d=self.dx) * 2 * np.pi
        self.p = k                                   # momentum grid (FFT ordering)
        self.V = 0.5 * omega ** 2 * self.x ** 2      # potential
        self.T = 0.5 * self.p ** 2                   # kinetic (diagonal in momentum space)
        psi = np.exp(-(self.x - x0) ** 2 / (4 * sigma ** 2) + 1j * p0 * self.x)
        self.psi0 = psi / np.linalg.norm(psi)

    # observables from probability distributions (position / momentum basis)
    def energy(self, p_pos, p_mom):
        return float(np.dot(self.V, p_pos) + np.dot(self.T, p_mom))

    def mean_x(self, p_pos):
        return float(np.dot(self.x, p_pos))

# ----------------------------------------------------------------- classical reference
def crank_nicolson(L=16.0, M=800, omega=0.4, x0=-3.0, sigma=1.2, p0=0.0, dt=0.01, t_final=4.0):
    """Fine-grid Crank-Nicolson solver (Dirichlet boundaries). Returns x grid, final psi."""
    x = np.linspace(-L / 2, L / 2, M)
    dx = x[1] - x[0]
    V = 0.5 * omega ** 2 * x ** 2
    psi = np.exp(-(x - x0) ** 2 / (4 * sigma ** 2) + 1j * p0 * x)
    psi /= np.sqrt(np.sum(abs(psi) ** 2) * dx)
    main = 1.0 / dx ** 2 + V
    off = -0.5 / dx ** 2 * np.ones(M - 1)
    H = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    A = np.eye(M) + 0.5j * dt * H
    B = np.eye(M) - 0.5j * dt * H
    Ainv_B = solve(A, B)
    for _ in range(int(round(t_final / dt))):
        psi = Ainv_B @ psi
    return x, psi

# ----------------------------------------------------------------- quantum circuits
BASIS = ['u', 'cx']

def evolution_circuit(prob: Problem, steps: int):
    """Split-step evolution: V/2 [F T F^dag V]^steps with last V halved.  Noiseless initial state."""
    n = prob.n
    qc = QuantumCircuit(n)
    Vphase = lambda f: DiagonalGate(list(np.exp(-1j * prob.V * prob.dt * f)))
    # T is diagonal in momentum space; QFTGate ordering is un-shifted so use FFT-ordered p grid
    Tphase = DiagonalGate(list(np.exp(-1j * prob.T * prob.dt)))
    qc.append(Vphase(0.5), range(n))
    for s in range(steps):
        qc.append(QFTGate(n).inverse(), range(n))   # position -> momentum
        qc.append(Tphase, range(n))
        qc.append(QFTGate(n), range(n))             # momentum -> position
        qc.append(Vphase(1.0 if s < steps - 1 else 0.5), range(n))
    return transpile(qc, basis_gates=BASIS, optimization_level=1)

def momentum_readout(prob: Problem):
    qc = QuantumCircuit(prob.n)
    qc.append(QFTGate(prob.n).inverse(), range(prob.n))
    return transpile(qc, basis_gates=BASIS, optimization_level=1)

def fold(circ: QuantumCircuit, scale: int):
    """Global unitary folding: C -> C (C^dag C)^k, noise scale = 2k+1 (scale must be odd)."""
    assert scale % 2 == 1
    out = circ.copy()
    for _ in range((scale - 1) // 2):
        out.barrier()
        out.compose(circ.inverse(), inplace=True)
        out.barrier()
        out.compose(circ, inplace=True)
    return out

def make_noise(p1=5e-4, p2=1e-2):
    nm = NoiseModel(basis_gates=BASIS + ['barrier'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ['u'])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ['cx'])
    return nm

class Backend:
    def __init__(self, prob, noise_model=None):
        self.prob = prob
        self.noisy = noise_model is not None
        self.sim = AerSimulator(method='density_matrix', noise_model=noise_model, fusion_enable=False)
        self.mom = momentum_readout(prob)
        self.n_exec = 0       # circuit-execution counter (cost accounting)

    def _run(self, circ):
        n = self.prob.n
        qc = QuantumCircuit(n)
        qc.set_statevector(Statevector(self.prob.psi0))
        qc.compose(circ, inplace=True)
        qc.save_probabilities()
        res = self.sim.run(qc).result()
        self.n_exec += 1
        return np.array(res.data()['probabilities'])

    def distributions(self, circ, scale=1):
        """Returns (position probs, momentum probs) of the (folded) circuit."""
        c = fold(circ, scale) if scale > 1 else circ
        p_pos = self._run(c)
        cm = c.copy(); cm.compose(fold(self.mom, scale) if scale > 1 else self.mom, inplace=True)
        p_mom_raw = self._run(cm)
        # QFT^dag readout puts momentum index k in FFT order already (k -> bin k)
        return p_pos, p_mom_raw

# ----------------------------------------------------------------- mitigation
def _clean(p):
    p = np.clip(p, 0, None)
    return p / p.sum()

def extrapolate(scales, dists, kind):
    """Zero-noise extrapolation of a probability vector. kind in linear|richardson|quad."""
    s = np.asarray(scales, float)
    D = np.asarray(dists)
    if kind == 'linear':
        deg = 1
    elif kind == 'quad':
        deg = 2
    elif kind == 'richardson':
        deg = len(s) - 1
    else:
        raise ValueError(kind)
    deg = min(deg, len(s) - 1)
    coef = np.polynomial.polynomial.polyfit(s, D, deg)   # shape (deg+1, N)
    return _clean(coef[0])

def energy_of(prob, pair):
    return prob.energy(*pair)

def zne_fixed(backend, circ, scales=(1, 3, 5), kind='richardson'):
    prob = backend.prob
    pos, mom = zip(*[backend.distributions(circ, s) for s in scales])
    return _clean(extrapolate(scales, pos, kind)), _clean(extrapolate(scales, mom, kind))

def zne_adaptive(backend, circ, E0, tol=0.03, max_scale=7, shots=None, z=2.0):
    """
    Physics-guided adaptive ZNE.
      * Start cheap with scales (1,3).
      * Physical check: |E_mitigated - E0| / E0 (energy must be conserved).
      * If the check passes -> stop (saves circuits).  Otherwise add a larger noise scale and
        choose, among candidate extrapolators, the one that best conserves energy.
      * Shot-aware mode (shots given): the tolerance is widened by z * sigma_E, where sigma_E is the
        statistical uncertainty of the extrapolated energy, so the controller does not chase shot noise.
    """
    prob = backend.prob
    scales = [1, 3]
    pos, mom = [], []
    for s in scales:
        p_, m_ = backend.distributions(circ, s)
        pos.append(p_); mom.append(m_)
    while True:
        cands, resid, sigma = {}, {}, {}
        kinds = ['linear'] if len(scales) == 2 else ['linear', 'quad', 'richardson']
        for kind in kinds:
            cp, cm = _clean(extrapolate(scales, pos, kind)), _clean(extrapolate(scales, mom, kind))
            cands[kind] = (cp, cm)
            resid[kind] = abs(energy_of(prob, (cp, cm)) - E0) / E0
            w = zne_weights(scales, kind)
            var = sum(wi ** 2 * energy_var(prob, pos[i], mom[i], shots) for i, wi in enumerate(w))
            sigma[kind] = np.sqrt(var) / E0
        best = min(resid, key=resid.get)
        thresh = tol + (z * sigma[best] if shots else 0.0)
        if resid[best] < thresh or scales[-1] >= max_scale:
            return cands[best], dict(scales=list(scales), kind=best, resid=resid[best], sigma=sigma[best])
        nxt = scales[-1] + 2
        p_, m_ = backend.distributions(circ, nxt)
        scales.append(nxt); pos.append(p_); mom.append(m_)

# ----------------------------------------------------------------- shot noise utilities
def zne_weights(scales, kind):
    """Linear weights w such that extrapolated value at zero noise = sum_i w_i * data_i."""
    s = np.asarray(scales, float)
    deg = {'linear': 1, 'quad': 2, 'richardson': len(s) - 1}[kind]
    deg = min(deg, len(s) - 1)
    V = np.vander(s, deg + 1, increasing=True)
    return np.linalg.pinv(V)[0]

def energy_var(prob, pos, mom, shots):
    """Variance of the energy estimate E = <V> + <T> from `shots` samples per basis."""
    if not shots:
        return 0.0
    vV = pos @ prob.V ** 2 - (pos @ prob.V) ** 2
    vT = mom @ prob.T ** 2 - (mom @ prob.T) ** 2
    return float(vV + vT) / shots

class ReplayBackend:
    """Replays pre-computed exact (noisy) distributions and adds finite-shot sampling."""
    def __init__(self, prob, table, shots=None, seed=0):
        self.prob, self.table, self.shots = prob, table, shots
        self.rng = np.random.default_rng(seed)
        self.n_exec = 0
    def _sample(self, p):
        if not self.shots:
            return p
        p = np.clip(p, 0, None); p = p / p.sum()
        return self.rng.multinomial(self.shots, p) / self.shots
    def distributions(self, k, scale=1):
        pos, mom = self.table[(k, scale)]
        self.n_exec += 2                      # one position + one momentum circuit
        return self._sample(pos), self._sample(mom)

# ----------------------------------------------------------------- metrics
def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())
