# PROTOTYPE (not a project module): diagnosis of eq. 24/52, variant 'warm'.
import sys, warnings, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))); sys.path.insert(0, __import__('os').path.dirname(__file__))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import pseudo, proto_sweep as sweep, proto_entry as entry
from pseudo import coherence, local_to_remote_rates, refresh_from_neighbour, PseudoMachineWarning

def run(spec, warm_it=30, mode="uniform", tol=1e-7, maxit=200):
    _, _, _, Mu, Md, sol = entry.run(spec, mode, maxit=warm_it)
    B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    for it in range(1, maxit + 1):
        for b in range(1, B):
            refresh_from_neighbour(Mu[b], Mu[b-1])
            r = local_to_remote_rates(Mu[b], *coherence(Mu[b], Mu[b-1], Md[b-1], sol[b-1]))
            Mu[b].set_local_to_remote(r); sol[b] = sweep.solve(Mu[b], Md[b], Ns[b], mode)
        for b in range(B-2, -1, -1):
            refresh_from_neighbour(Md[b], Md[b+1])
            r = local_to_remote_rates(Md[b], *coherence(Md[b], Md[b+1], Mu[b+1], sol[b+1]))
            Md[b].set_local_to_remote(r); sol[b] = sweep.solve(Mu[b], Md[b], Ns[b], mode)
        P = np.array([s.PR for s in sol])
        if np.ptp(P) < tol: break
    return it, P, [s.nbar for s in sol]

if __name__ == "__main__":
    from generators import serial_line_from_pr
    warnings.simplefilter("error", PseudoMachineWarning)
    p=[0.0125,0.005,0.02,0.01,0.01]; r=[0.2,0.05,0.2,0.1,0.08]; N=[15,20,10,15]
    MU={1:[1.111,1.667,1,1.428,1.25],2:[1.25,1.111,1.667,1,1.428],3:[1.428,1.25,1.111,1.667,1],
        4:[1,1.428,1.25,1.111,1.667],5:[1.667,1,1.428,1.25,1.111],6:[2,10,3,1,5]}
    PAPER={1:(0.85809,[11.946,18.618,1.1042,2.4878]),2:(0.8603,[13.954,15.1,9.1302,1.3258]),
           3:(0.8606,[14.345,17.721,5.1168,12.173]),4:(0.89852,[2.2772,7.9159,5.3552,1.0629]),
           5:(0.88146,[14.645,3.9722,4.241,7.3645]),6:(0.89796,[14.652,19.868,9.7999,0.21471])}
    for c in MU:
        try:
            it,P,nb = run(serial_line_from_pr(MU[c],p,r,N))
            print(f"case {c}: it={it} P={P.mean():.5f} paper={PAPER[c][0]} nbar={np.round(nb,4)} paper={PAPER[c][1]}")
        except Exception as e: print(c, type(e).__name__, str(e)[:150])
    for name,rr,Pp,nbp in (("line1",[0.5,0.4,0.3,0.2,0.1],1.014,[2.8688,2.4573,1.3352,0.7765]),
                           ("line2",[0.1,0.2,0.3,0.4,0.5],0.985,[1.8937,1.0998,0.4183,0.2051])):
        try:
            it,P,nb = run(serial_line_from_pr([1.13,1.14,1.15,1.2,1.25],[0.01]*5,rr,[4]*4))
            print(f"{name}: it={it} P={P.mean():.5f} paper={Pp} nbar={np.round(nb,4)} paper={nbp}")
        except Exception as e: print(name, type(e).__name__, str(e)[:150])
