# Three-machine case with the boundary-consistency rule (proto_bconsist.consistent_psi).
import os, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import pseudo, three_machine as tm
from proto_bconsist import consistent_psi
from bbsolver import solve_block

def make_solver(big):
    def solve(pu, pd, N, psi_mode="uniform", **kw):
        psu, psd = consistent_psi(pu, pd, big=big)
        lu, ld = pu.rates(), pd.rates()
        sol = solve_block(pu.mu, lu, pd.mu, ld, N, psi_u=psu, psi_d=psd, warn=False)
        return pseudo.BlockRecord(sol, pu.mu.copy(), lu, pd.mu.copy(), ld, psu, psd, float(N))
    return solve

if __name__ == "__main__":
    des = tm.des_reference(); t0, t1 = tm.des_blocks(des.joint)
    print(f"DES: P = {des.P:.5f} +- {des.P_ci:.5f}, nbar = {np.round(des.nbar, 4)}")
    for big in (1e3, 1e4, 1e5):
        tm.solve_pseudo_block = make_solver(big)
        for rows in ("cg", "measured"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", pseudo.PseudoMachineWarning)
                    Mu, Md, rec, h = tm.decompose(rows)
            except Exception as e:
                print(f"[big={big:g} {rows}] {type(e).__name__}: {str(e)[:120]}"); continue
            m0, m1 = tm.model_blocks(rec)
            print(f"[big={big:g} {rows}] P {np.round(h[-1], 5)} (change {np.abs(h[-1]-h[-2]).max():.1e}) "
                  f"nbar {[round(r.sol.nbar, 4) for r in rec]}  max|cell err| b0 {np.abs(m0-t0).max():.4f} b1 {np.abs(m1-t1).max():.4f}")
            if big == 1e4:
                tm.show("block 0 (B1)", t0, m0, ["M1 up", "M1 down"], ["M2 up", "M2 down", "M2 blk-part", "M2 blk-comp"])
