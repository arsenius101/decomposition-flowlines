# Three-machine diagnostic case: M2 fast, often starved by M1 and blocked by M3.
# Compares every block probability of the decomposition with the DES joint distribution.
import os, pickle, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from generators import serial_line_from_pr
from spec import SimSettings
from pseudo import (build_serial, solve_pseudo_block, update_from_block, coherence,
                    local_to_remote_rates, refresh_from_neighbour, PseudoMachineWarning)

# No two rates equal: with mu1 = mu3 and N1 = N2 the content B1 + B2 is conserved while
# M1 and M3 are up (degenerate case, first attempt), which no block decomposition can represent.
SPEC = serial_line_from_pr([1.0, 1.5, 1.15], [0.01, 0.012, 0.009], [0.1, 0.12, 0.08], [5, 6],
                           name="3M diagnostic")
CLS = ("empty", "interior", "full")

def des_reference(path=os.path.join(HERE, "three_machine_des_v2.pkl")):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from des_adapter import simulate
    res = simulate(SPEC, SimSettings(), record_joint=True); res.runs = None
    pickle.dump(res, open(path, "wb")); return res

def des_blocks(J):
    """DES joint -> block 0 table [s1, Md0 state, class B1], block 1 table [Mu1 state, s3, class B2]."""
    t0 = np.zeros((2, 4, 3)); t1 = np.zeros((4, 2, 3))
    for (s1, s2, s3, c1, c2), p in J.items():
        md0 = (2 + s3) if (s2 == 0 and c2 == 2) else s2      # remote (M3 s3, up) = index 2 + s3
        mu1 = (2 + s1) if (s2 == 0 and c1 == 0) else s2      # remote (M1 s1, up) = index 2 + s1
        t0[s1, md0, c1] += p; t1[mu1, s3, c2] += p
    return t0, t1

def model_blocks(rec):
    out = []
    for r in rec:
        s = r.sol
        out.append(np.stack([s.p0, s.p_int, s.pN], axis=-1))
    return out

def decompose(rows="measured", its=60):
    Mu, Md = build_serial(SPEC); Ns = [5, 6]
    rec = [solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False) for b in range(2)]
    hist = []
    for _ in range(its):
        if rows == "measured":
            update_from_block(Mu[1], Mu[0], Md[0], rec[0])
        else:
            refresh_from_neighbour(Mu[1], Mu[0])
            Mu[1].set_local_to_remote(local_to_remote_rates(Mu[1], *coherence(Mu[1], Mu[0], Md[0], rec[0].sol)))
        rec[1] = solve_pseudo_block(Mu[1], Md[1], 6, warn=False)
        if rows == "measured":
            update_from_block(Md[0], Md[1], Mu[1], rec[1])
        else:
            refresh_from_neighbour(Md[0], Md[1])
            Md[0].set_local_to_remote(local_to_remote_rates(Md[0], *coherence(Md[0], Md[1], Mu[1], rec[1].sol)))
        rec[0] = solve_pseudo_block(Mu[0], Md[0], 5, warn=False)
        hist.append([r.sol.PR for r in rec])
    return Mu, Md, rec, np.array(hist)

def show(name, des_t, mod_t, row_names, col_names):
    print(f"--- {name}: probability (DES | model | model-DES), rows {row_names}, cols {col_names}")
    for c in range(3):
        print(f"  buffer {CLS[c]}:")
        for i, rn in enumerate(row_names):
            cells = " ".join(f"{des_t[i, j, c]:.4f}|{mod_t[i, j, c]:.4f}|{mod_t[i, j, c]-des_t[i, j, c]:+.4f}"
                             for j in range(des_t.shape[1]))
            print(f"    {rn:>10}: {cells}")

if __name__ == "__main__":
    des = des_reference()
    t0, t1 = des_blocks(des.joint)
    print(f"DES: P = {des.P:.5f} +- {des.P_ci:.5f}, nbar = {np.round(des.nbar, 4)} +- {np.round(des.nbar_ci, 4)}, "
          f"total joint mass {sum(des.joint.values()):.6f}")
    for rows in ("measured", "cg"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", PseudoMachineWarning)
                Mu, Md, rec, h = decompose(rows)
        except Exception as e:
            print(f"[{rows}] {type(e).__name__}: {e}"); continue
        m0, m1 = model_blocks(rec)
        print(f"\n[{rows} rows] P blocks {np.round(h[-1], 5)} (last change {np.abs(h[-1]-h[-2]).max():.1e}), "
              f"nbar {[round(r.sol.nbar, 4) for r in rec]}")
        show("block 0 (B1)", t0, m0, ["M1 up", "M1 down"],
             ["M2 up", "M2 down", "M2 blk-part", "M2 blk-comp"])
        show("block 1 (B2)", t1, m1, ["M2 up", "M2 down", "M2 st-part", "M2 st-comp"], ["M3 up", "M3 down"])
