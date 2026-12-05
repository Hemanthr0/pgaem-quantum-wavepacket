# Physics-Guided Adaptive Error Mitigation for Quantum Wave-Packet Simulation

Simulates a 1D wave packet in a harmonic well on a 4-qubit quantum circuit (16 grid points) under
simulated gate noise and finite-shot sampling, and mitigates the noise with zero-noise extrapolation (ZNE).
An adaptive controller uses a physical invariant (energy conservation) to decide how many noise levels to run
and which extrapolation to trust.

## Method
1. **Classical reference**: Crank-Nicolson solver (`crank_nicolson` in `core.py`), fine grid.
2. **Quantum circuit**: split-step (Trotter) evolution: potential phase, QFT, kinetic phase, inverse QFT.
   Matches the classical split-step to ~1e-15 (`validate_circuit.py`).
3. **Noise**: depolarizing errors on 1-qubit (p1 = p2/10) and CX (p2) gates, Qiskit Aer density-matrix simulation,
   plus optional finite-shot (multinomial) sampling of the measured distributions.
4. **ZNE**: global unitary folding C -> C (C^dag C)^k at noise scales 1, 3, 5, 7; polynomial extrapolation of
   the position and momentum distributions.
5. **Adaptive controller** (`zne_adaptive`): start with scales (1, 3). Check the extrapolated energy against the known
   initial energy E0 (conserved for a time-independent Hamiltonian). If the relative error is below `tol`, stop;
   otherwise add a larger scale and pick, among linear / quadratic / Richardson extrapolators, the one that best
   conserves energy. The controller never sees the ideal circuit's output.
   **Shot-aware mode**: the tolerance is widened by 2 sigma_E, where sigma_E is the statistical uncertainty of the
   extrapolated energy (propagated analytically through the extrapolation weights), so the controller does not chase shot noise.

## Run
```
pip install -r requirements.txt
python validate_circuit.py                 # circuit vs classical check
python run_experiment.py 1e-3 0.03         # noiseless-readout experiment (first study)
python make_plots.py
# shot-noise study + sweeps
for p in 5e-4 1e-3 2e-3 4e-3; do python precompute.py $p; done   # one at a time, ~5 s each
python study.py                            # 30 shot-noise trials + tolerance sweep + noise sweep
python make_study_plots.py                 # writes figures/study_*.png
```

## Study 1: exact probabilities (no shot noise), CX error 1e-3, tol 3%
| Steps | Unmitigated TVD | Fixed ZNE (1,3,5) | Fixed ZNE (1,3,5,7) | Adaptive | Circuits fixed3 / fixed4 / adaptive |
|---|---|---|---|---|---|
| 1 | 0.036 | 0.0003 | 0.0000 | 0.0031 | 6 / 8 / 4 |
| 6 | 0.199 | 0.034 | 0.015 | 0.015 | 6 / 8 / 8 |
| 10 | 0.300 | 0.103 | 0.065 | 0.065 | 6 / 8 / 8 |

Reading: adaptive matches the best fixed baseline at depth and saves circuits at shallow depth.

## Study 2: with shot noise (4000 shots per circuit, 30 trials, mean ± std)
![Shot-noise study](figures/study_shot_noise.png)

Key observations (CX error 1e-3):
- Shot noise adds an unavoidable floor (TVD about 0.012-0.015 even for the ideal circuit).
- **More noise levels is not always better.** Higher-order extrapolation amplifies statistical noise: at depth 6,
  fixed Richardson (1,3,5,7) is worse than (1,3,5) (0.062 vs 0.055). At depth 3, even the cheap linear (1,3) extrapolation
  is the best fixed choice.
- The adaptive controller is competitive with the best fixed recipe at each depth tested, but it is not uniformly better
  (at depth 3 it is slightly worse than linear (1,3) and uses more circuits).

## Study 3: tolerance sweep and noise sweep
![Cost-accuracy trade-off](figures/study_tolerance_pareto.png)
![Noise sweep](figures/study_noise_sweep.png)

Mean TVD over depths 1-10 (15 trials each, tol = 3%):

| CX error | Unmitigated | Linear (1,3) | Richardson (1,3,5) | Richardson (1,3,5,7) | Adaptive | Adaptive, shot-aware |
|---|---|---|---|---|---|---|
| 5e-4 | 0.098 | 0.038 | 0.042 | 0.055 | 0.034 | 0.034 |
| 1e-3 | 0.176 | 0.082 | 0.060 | 0.071 | 0.055 | 0.055 |
| 2e-3 | 0.295 | 0.191 | 0.146 | 0.130 | 0.127 | 0.128 |
| 4e-3 | 0.436 | 0.355 | 0.313 | 0.290 | 0.289 | 0.290 |

Main finding: **the best fixed recipe depends on the noise level** (cheap linear at low noise, more noise levels at high
noise), and the adaptive controller lands at or slightly below the best fixed recipe at every noise level without being
told which regime it is in. Differences between adaptive and the best fixed recipe are small (roughly 0-10%), so treat this as
"tracks the best choice", not "beats everything". The shot-aware variant uses fewer circuits (about 5.0 to 7.8 versus 7.1 to 8.0
on average) at similar accuracy. In the tolerance sweep at CX error 1e-3, shot-aware with tol = 5% reaches mean TVD 0.0545 with
6.1 circuits, versus 0.0601 with 6 circuits for fixed Richardson (1,3,5).

## Limitations
- Simulated depolarizing noise, not a calibrated device model; no readout or thermal-relaxation errors.
- Idealized (noiseless) state preparation.
- Only 4 qubits / 16 grid points; one potential (harmonic well).
- The energy check uses the known initial energy; small Trotter error means E is conserved only approximately.
- ZNE for Hamiltonian simulation is an active research area; this is a benchmark study, not a claim of a new method.

## Possible extensions
Second invariant (parity), barrier/tunneling potential, readout-error mitigation, thermal-relaxation noise, real IBM hardware.
