# Same clean comparison as clean_compare.py, for the variant WITH the boundary-consistency rule.
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import clean_compare as cc
from three_machine_rule import make_solver as rule_solver

CLS = cc.CLS
if __name__ == "__main__":
    import three_machine as tm
    from run_des_reference import CASES
    cases = {"3M": (tm.SPEC, tm.des_reference())}
    dj = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    cases.update({k: (CASES[k], dj[k]) for k in CASES})
    verbose = sys.argv[1:] or ["3M", "levantesi2", "levantesi3"]
    s = rule_solver(1e4)
    cc.make_solver = lambda mode: (lambda pu, pd, N: s(pu, pd, N))
    print("case | P blocks min..max | spread | e(P) vs DES | max e(nbar)/N | max |cell err| | sweeps")
    for name, (spec, des) in cases.items():
        Mu, Md, rec, h, it = cc.run(spec)
        P = h[-1]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
        Tm, Td = cc.model_tables(Mu, Md, rec), cc.des_tables(spec, des.joint)
        err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-des.P)/des.P:+.2f}% | "
              f"{np.abs(100*(nb-des.nbar)/N).max():.2f}% | {err:.4f} | {it}")
        if name in verbose:
            for b, (a, d) in enumerate(zip(Tm, Td)):
                for iu, jd, c in np.argwhere(np.abs(a - d) > 0.005):
                    print(f"     B{b+1} {CLS[c]:>8} M{b+1}={iu} M{b+2}={jd}: DES {d[iu,jd,c]:.4f} model {a[iu,jd,c]:.4f} ({a[iu,jd,c]-d[iu,jd,c]:+.4f})")
