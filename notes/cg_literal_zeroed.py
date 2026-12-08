# DIAGNOSTIC ONLY (not a method to adopt): CG equations applied literally (eqs. 12-14 with the
# flow form of eq. 14, eqs. 17-24 / 46-52, uniform psi, no boundary rule); a negative rate from
# eq. 24/52 is set to zero and COUNTED. Question: does this reproduce the digits published by CG?
import os, pickle, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial, coherence, local_to_remote_rates, refresh_from_neighbour
import clean_compare as cc
from run_des_reference import CASES

PAPER = {"levantesi1": (0.85809, [11.946, 18.618, 1.1042, 2.4878]), "levantesi2": (0.8603, [13.954, 15.1, 9.1302, 1.3258]),
         "levantesi3": (0.8606, [14.345, 17.721, 5.1168, 12.173]), "levantesi4": (0.89852, [2.2772, 7.9159, 5.3552, 1.0629]),
         "levantesi5": (0.88146, [14.645, 3.9722, 4.241, 7.3645]), "levantesi6": (0.89796, [14.652, 19.868, 9.7999, 0.21471]),
         "sec8_line1": (1.014, [2.8688, 2.4573, 1.3352, 0.7765]), "sec8_line2": (0.985, [1.8937, 1.0998, 0.4183, 0.2051])}

def run(spec, its=300, tol=1e-9):
    solve = cc.make_solver("uniform")
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    zeroed = []; hist = []
    def upd(pm, nb, opp, rec_nb, b, it):
        refresh_from_neighbour(pm, nb)
        r = local_to_remote_rates(pm, *coherence(pm, nb, opp, rec_nb.sol), warn=False)
        neg = r < 0
        if neg.any():
            zeroed.append((it, f"{pm.side}{pm.buffer}", int(neg.sum()), float(r[neg].min())))
        pm.set_local_to_remote(np.where(neg, 0.0, r))
        rec[b] = solve(Mu[b], Md[b], Ns[b])
    for it in range(1, its + 1):
        for b in range(1, B): upd(Mu[b], Mu[b-1], Md[b-1], rec[b-1], b, it)
        for b in range(B-2, -1, -1): upd(Md[b], Md[b+1], Mu[b+1], rec[b+1], b, it)
        hist.append([x.sol.PR for x in rec])
        if it > 1 and np.abs(np.subtract(hist[-1], hist[-2])).max() < tol: break
    return np.array(hist), it, zeroed, np.array([x.sol.nbar for x in rec])

if __name__ == "__main__":
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    print("case | P blocks min..max | P paper | diff mean-paper | nbar model | nbar paper | sweeps | zeroed (last sweep)")
    for name, spec in CASES.items():
        h, it, z, nb = run(spec)
        P = h[-1]; Pp, nbp = PAPER[name]
        last = [x for x in z if x[0] == it]
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {Pp} | {P.mean()-Pp:+.5f} | {np.round(nb,3)} | {nbp} | {it} | "
              f"{sum(x[2] for x in last)} in {sorted({x[1] for x in last})}")
