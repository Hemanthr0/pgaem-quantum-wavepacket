import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import *
d=json.load(open('results.json')); R=d['rows']; k=[r['k'] for r in R]
fig,ax=plt.subplots(1,3,figsize=(15,4.2))
labs=[('unmitigated','Unmitigated','tab:red','o'),('fixed_zne','Fixed ZNE (1,3,5)','tab:orange','s'),
      ('fixed_zne_7','Fixed ZNE (1,3,5,7)','tab:green','^'),('adaptive','Physics-guided adaptive','tab:blue','D')]
for a,(m,t) in zip(ax,[('tvd','TVD of position distribution'),('dE','|Energy error|'),('dx','|<x> error|')]):
    for key,l,c,mk in labs: a.plot(k,[r[key][m] for r in R],marker=mk,color=c,label=l)
    a.set_xlabel('Trotter steps (circuit depth)'); a.set_title(t); a.set_yscale('log'); a.grid(alpha=.3)
ax[0].legend(fontsize=8); plt.suptitle(f"Error vs depth (cx error={d['p2']}, tol={d['tol']})"); plt.tight_layout(); plt.savefig('error_vs_depth.png',dpi=140)
# cost plot
plt.figure(figsize=(5.5,4)); 
for key,l,c,mk in [('cost_unmitigated','Unmitigated','tab:red','o'),('cost_fixed','Fixed (1,3,5)','tab:orange','s'),('cost_fixed_7','Fixed (1,3,5,7)','tab:green','^'),('cost_adaptive','Adaptive','tab:blue','D')]:
    plt.plot(k,[r[key] for r in R],marker=mk,color=c,label=l)
plt.xlabel('Trotter steps'); plt.ylabel('Circuit executions'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig('cost_vs_depth.png',dpi=140)
# wave packet snapshot at k=8: ideal vs noisy vs mitigated
prob=Problem(); K=8; circ=evolution_circuit(prob,K)
ideal=Backend(prob); noisy=Backend(prob,make_noise(1e-4,1e-3))
E0=prob.energy(abs(prob.psi0)**2,abs(np.fft.fft(prob.psi0)/np.sqrt(prob.N))**2)
ip,_=ideal.distributions(circ); up,_=noisy.distributions(circ); (ap,am),_=zne_adaptive(noisy,circ,E0,0.03)
plt.figure(figsize=(6.5,4)); w=0.27; x=prob.x
plt.bar(x-w,ip,w,label='Ideal (noiseless)',color='k'); plt.bar(x,up,w,label='Noisy',color='tab:red'); plt.bar(x+w,ap,w,label='Adaptive ZNE',color='tab:blue')
plt.xlabel('x'); plt.ylabel('probability'); plt.title(f'Wave-packet after {K} steps'); plt.legend(); plt.tight_layout(); plt.savefig('wavepacket_snapshot.png',dpi=140)
