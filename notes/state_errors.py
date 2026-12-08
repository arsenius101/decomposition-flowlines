# Per pseudo-machine state: probability in the DES vs in the decomposition
# (CG rows + boundary rule + entry-frequency rates, prototype notes/three_machine_entry.py).
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from cg_balance_check import des_block_tables
from three_machine_entry import decompose
from three_machine_rule import make_solver
from run_des_reference import CASES
from pseudo import build_serial

CLS = ("empty", "interior", "full")
if __name__ == "__main__":
    data = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    solve = make_solver(1e4)
    for name in (sys.argv[1:] or data.keys()):
        spec = CASES[name]
        Mu0, Md0 = build_serial(spec)
        T = des_block_tables(spec, Mu0, Md0, data[name].joint)
        Mu, Md, rec, h = decompose(solve, its=60, spec=spec)
        print(f"\n== {name}: P blocks {np.round(h[-1], 4)}  DES {data[name].P:.4f}")
        errs = []
        for b, r in enumerate(rec):
            M = np.stack([r.sol.p0, r.sol.p_int, r.sol.pN], axis=-1)
            for side, pm, ax in (("Mu", Mu[b], (1, 2)), ("Md", Md[b], (0, 2))):
                des_m, mod_m = T[b].sum(axis=ax), M.sum(axis=ax)
                for s, txt in enumerate(pm.describe()):
                    errs.append((mod_m[s] - des_m[s], f"block {b} {side}{b} {txt}", des_m[s], mod_m[s]))
            # boundary cells (joint of both pseudo-machines at empty / full buffer)
            for c in (0, 2):
                for iu in range(Mu[b].size):
                    for jd in range(Md[b].size):
                        e = M[iu, jd, c] - T[b][iu, jd, c]
                        if abs(e) > 0.01:
                            errs.append((e, f"block {b} B{b+1} {CLS[c]}: Mu[{Mu[b].describe()[iu]}] x Md[{Md[b].describe()[jd]}]",
                                         T[b][iu, jd, c], M[iu, jd, c]))
        for e, txt, d, m in sorted(errs, key=lambda x: -abs(x[0]))[:8]:
            print(f"  {e:+.4f}  DES {d:.4f} model {m:.4f}  {txt}")
