import numpy as np
from core import *
prob = Problem(n_qubits=4)
ideal = Backend(prob)
K=10
circ = evolution_circuit(prob,K)
pos,mom = ideal.distributions(circ)
# exact spectral split-step for reference
psi = prob.psi0.copy()
Vh=np.exp(-0.5j*prob.V*prob.dt); Tf=np.exp(-1j*prob.T*prob.dt)
psi=Vh*psi
for s in range(K):
    psi=np.fft.ifft(Tf*np.fft.fft(psi))
    psi=(np.exp(-1j*prob.V*prob.dt) if s<K-1 else Vh)*psi
print("pos match", np.abs(pos-abs(psi)**2).max())
ph=np.fft.fft(psi)/np.sqrt(prob.N); print("mom match", np.abs(mom-abs(ph)**2).max())
print("cx count", dict(circ.count_ops()), "depth", circ.depth())
print("E0", prob.energy(abs(prob.psi0)**2, abs(np.fft.fft(prob.psi0)/np.sqrt(prob.N))**2), "E_K", prob.energy(pos,mom))
print("<x> ideal", prob.mean_x(pos))
x,psic = crank_nicolson(t_final=K*prob.dt)
dx=x[1]-x[0]; print("<x> CN fine", np.sum(x*abs(psic)**2)*dx)
