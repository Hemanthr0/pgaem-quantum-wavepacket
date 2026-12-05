# Physics-Guided Adaptive Error Mitigation for Quantum Wave-Packet Simulation

Simulates a 1D wave packet in a harmonic well on a 4-qubit quantum circuit (16 grid points) under
simulated gate noise, and mitigates the noise with zero-noise extrapolation (ZNE) whose strategy is
chosen adaptively using a physical invariant (energy conservation).

## Method
1. **Classical reference** – Crank–Nicolson solver (`crank_nicolson` in `core.py`) on a fine grid.
2. **Quantum circuit** – split-step (Trotter) evolution: diagonal potential phase, QFT, diagonal
   kinetic phase, inverse QFT. Matches the classical split-step to ~1e-15 (`validate_circuit.py`).
3. **Noise** – depolarizing error on 1-qubit (p1) and CX (p2) gates, Qiskit Aer density-matrix simulation.
4. **ZNE** – global unitary folding C -> C (C†C)^k at noise scales 1,3,5,7; polynomial extrapolation of
   the position and momentum probability distributions.
5. **Adaptive controller** (`zne_adaptive`) – start with scales (1,3). Check the extrapolated energy
   against the known initial energy E0 (conserved for time-independent H). If the error is below `tol`
   stop; else add a larger scale and pick, among linear / quadratic / Richardson extrapolators, the one that
   best conserves energy. No ideal-circuit information is used by the controller.

## Run
```
pip install -r requirements.txt
python validate_circuit.py
python run_experiment.py 1e-3 0.03   # CX error, energy tolerance
python make_plots.py   # then move the PNGs into figures/
```

## Figures
![Error vs depth](figures/error_vs_depth.png)
![Circuit cost](figures/cost_vs_depth.png)
![Wave-packet snapshot](figures/wavepacket_snapshot.png)

## Results (CX error 1e-3, 1q error 1e-4, tol 3%)
| Steps | CX gates | TVD fixed ZNE(1,3,5) | TVD fixed ZNE(1,3,5,7) | TVD adaptive | circuits fixed3 / fixed4 / adaptive |
|---|---|---|---|---|---|
| 1 | 78 | 0.0003 | 0.0000 | 0.0031 | 6 / 8 / 4 |
| 3 | 206 | 0.0049 | 0.0014 | 0.0049 | 6 / 8 / 6 |
| 6 | 398 | 0.0341 | 0.0154 | 0.0154 | 6 / 8 / 8 |
| 10 | 654 | 0.1029 | 0.0645 | 0.0645 | 6 / 8 / 8 |

Unmitigated TVD grows from 0.036 (1 step) to 0.300 (10 steps).

**Honest reading:** at deep circuits the adaptive method matches the best fixed baseline (it escalates to
4 scales), and at shallow depth it saves up to 50% of circuit executions at the cost of slightly higher
(but still tiny) error. So the benefit is a better cost/accuracy trade-off, not lower error everywhere.

## Limitations
- Exact density-matrix probabilities (no shot noise) and idealized state preparation.
- Simple depolarizing noise, not a calibrated device model.
- Energy conservation is a coarse guide; ZNE for Hamiltonian simulation is an active research area.

## Next steps
Add shot noise, tolerance sweeps, other potentials (barrier/tunneling), parity as a second invariant,
thermal-relaxation + readout noise, and a run on real IBM hardware.
