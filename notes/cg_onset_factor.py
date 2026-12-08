# CG equations applied literally, nothing clipped, block solved with the boundary rule and the
# filling/draining-speed onset factor (fill_variant.fill_psi): passage blocking -> starvation
# (and vice versa) is impossible when the slowed rate does not exceed the cause's rate.
import os, pickle, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import cg_no_block_starve as base
from fill_variant import solve as fill_solve
from pseudo import PseudoMachineWarning
import clean_compare as cc
from cg_literal_zeroed import PAPER

base.solve = fill_solve
if __name__ == "__main__":
    import three_machine as tm
    from run_des_reference import CASES
    cases = {"3M": (tm.SPEC, tm.des_reference())}
    dj = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    cases.update({k: (CASES[k], dj[k]) for k in CASES})
    warnings.simplefilter("error", PseudoMachineWarning)
    print("case | P blocks min..max | spread | e(P) vs DES | max e(nbar)/N | max |cell err| | P paper | sweeps | min rate")
    for name, (spec, des) in cases.items():
        try:
            Mu, Md, rec, h, it, mr = base.run(spec)
        except Exception as e:
            print(f"{name} | {type(e).__name__}: {str(e)[:150]}"); continue
        P = h[-1]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
        Tm, Td = cc.model_tables(Mu, Md, rec), cc.des_tables(spec, des.joint)
        err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-des.P)/des.P:+.2f}% | "
              f"{np.abs(100*(nb-des.nbar)/N).max():.2f}% | {err:.4f} | {PAPER.get(name, ('-',))[0]} | {it} | {mr:.2e}")
