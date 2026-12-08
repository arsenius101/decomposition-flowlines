# Hypothesis H + eq. 12/13 restricted to the opposite pseudo-machine in its LOCAL state
# (the sum over (i,j')d / (j,i)u of CG eq. 12/13 dropped), eq. 14 (flow form) kept consistent.
import os, pickle, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import pseudo, cg_frozen_onset as H
from cg_literal_zeroed import PAPER
from run_des_reference import CASES

orig = pseudo.coherence
def coh_local(pm, nb, opp, sol):
    pl, pr = orig(pm, nb, opp, sol)
    bnd = sol.p0 if pm.side == "u" else sol.pN.T
    pr2 = np.array([bnd[r.cause, r.local] for r in pm.remote])
    for i in range(pm.n_local):
        if pm.mu_local[i] > 0:
            pl[i] += sum((pr[n] - pr2[n]) * r.mu for n, r in enumerate(pm.remote) if r.local == i) / pm.mu_local[i]
    return pl, pr2
H.coherence = coh_local

if __name__ == "__main__":
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    warnings.simplefilter("error", pseudo.PseudoMachineWarning)
    for name, spec in CASES.items():
        try:
            Mu, Md, rec, h, it, mr = H.run(spec)
        except Exception as e:
            print(f"{name} | {type(e).__name__}: {str(e)[:140]}"); continue
        P = h[-1]; Pp, nbp = PAPER[name]; d = des[name]
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | spread {np.ptp(P):.1e} | paper {Pp} | e(P) vs DES {100*(P.mean()-d.P)/d.P:+.2f}% | "
              f"nbar {np.round([x.sol.nbar for x in rec], 3)} paper {nbp} | {it} sweeps | min rate {mr:.2e}")
