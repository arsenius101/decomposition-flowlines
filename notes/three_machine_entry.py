# Three-machine case: CG rows + boundary rule + local->remote rate = measured entry frequency / pi_local.
import copy, os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import pseudo, three_machine as tm
from three_machine_rule import make_solver
from pseudo import build_serial, coherence, refresh_from_neighbour, update_from_block

def entry_update(pm, nb, opp, rec):
    """CG rows (eqs. 17-22) and lam_SR = entry frequency / pi_local."""
    tmp = copy.deepcopy(pm)
    d = update_from_block(tmp, nb, opp, rec, warn=False)          # only for d["entry"]
    refresh_from_neighbour(pm, nb)                                 # CG rows (constant ones untouched)
    pi_L, _ = coherence(pm, nb, opp, rec.sol)
    pm.set_local_to_remote(d["entry"] / np.array([pi_L[r.local] for r in pm.remote]))

def decompose(solve, its=80, spec=None):
    spec = spec or tm.SPEC
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    hist = []
    for _ in range(its):
        for b in range(1, B):
            entry_update(Mu[b], Mu[b-1], Md[b-1], rec[b-1]); rec[b] = solve(Mu[b], Md[b], Ns[b])
        for b in range(B-2, -1, -1):
            entry_update(Md[b], Md[b+1], Mu[b+1], rec[b+1]); rec[b] = solve(Mu[b], Md[b], Ns[b])
        hist.append([r.sol.PR for r in rec])
    return Mu, Md, rec, np.array(hist)

if __name__ == "__main__":
    des = tm.des_reference(); t0, t1 = tm.des_blocks(des.joint)
    print(f"DES: P = {des.P:.5f} +- {des.P_ci:.5f}, nbar = {np.round(des.nbar, 4)} +- {np.round(des.nbar_ci, 4)}")
    for big in (0.0, 1e4):
        Mu, Md, rec, h = decompose(make_solver(big))
        m0, m1 = tm.model_blocks(rec)
        print(f"[rule big={big:g}] P {np.round(h[-1], 5)} (change {np.abs(h[-1]-h[-2]).max():.1e}) "
              f"nbar {[round(r.sol.nbar, 4) for r in rec]}  max|cell err| b0 {np.abs(m0-t0).max():.4f} b1 {np.abs(m1-t1).max():.4f}")
        if big:
            tm.show("block 0 (B1)", t0, m0, ["M1 up", "M1 down"], ["M2 up", "M2 down", "M2 blk-part", "M2 blk-comp"])
            tm.show("block 1 (B2)", t1, m1, ["M2 up", "M2 down", "M2 st-part", "M2 st-comp"], ["M3 up", "M3 down"])
