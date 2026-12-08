# Effective transition rates out of each state of a pseudo-machine: DES (from the transitions
# between joint configurations) vs model (variant B, in the pseudo-machine's own block).
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial
from cg_balance_check import pseudo_states
from criterion_eval import variant_A, variant_B
from run_des_reference import CASES


def des_rows(spec, des, side, b):
    Mu0, Md0 = build_serial(spec); K = len(spec.machines)
    pm = (Mu0 if side == "u" else Md0)[b]
    idx = lambda key: pseudo_states(Mu0, Md0, key, K)[0 if side == "u" else 1][b]
    time = np.zeros(pm.size); flow = np.zeros((pm.size, pm.size))
    for k, p in des.joint.items():
        time[idx(k)] += p
    for (k1, k2), f in des.joint_trans.items():
        a, c = idx(k1), idx(k2)
        if a != c:
            flow[a, c] += f
    return pm, time, flow


def model_rows(pm, rec, side):
    s = rec.sol
    if side == "d":
        L, psi = rec.lam_d.copy(), rec.psi_d.copy()     # psi at empty buffer, indexed by Mu state
        P_body = (s.p_int + s.pN).T; P_bnd = s.p0.T     # [state of pm, state of other]
    else:
        L, psi = rec.lam_u.copy(), rec.psi_u.copy()     # psi at full buffer, indexed by Md state
        P_body = (s.p_int + s.p0); P_bnd = s.pN
    np.fill_diagonal(L, 0)
    time = P_body.sum(1) + P_bnd.sum(1)
    flow = P_body.sum(1)[:, None] * L
    for o in range(psi.shape[0]):
        G = psi[o].copy(); np.fill_diagonal(G, 0)
        flow += P_bnd[:, o][:, None] * G
    return time, flow


if __name__ == "__main__":
    data = pickle.load(open(os.path.join(HERE, "des_trans.pkl"), "rb"))
    name = sys.argv[1] if len(sys.argv) > 1 else "levantesi5"
    targets = [t.split(":") for t in (sys.argv[2:] or ["d:1", "d:2"])]
    v = os.environ.get("VARIANT", "C")
    if v == "C":
        from hazard_variant import run as run_C
        run = lambda spec: run_C(spec)
    else:
        run = variant_B if v == "B" else variant_A
    spec = CASES[name]; des = data[name]
    Mu, Md, rec, h, it = run(spec)
    print(f"== {name}, variant {os.environ.get('VARIANT', 'C')}: P blocks {np.round(h[-1], 4)} DES {des.P:.4f}")
    for side, b in targets:
        b = int(b)
        pm0, td, fd = des_rows(spec, des, side, b)
        pm = (Mu if side == "u" else Md)[b]
        tm_, fm = model_rows(pm, rec[b], side)
        names = pm.describe()
        print(f"\n -- {'Mu' if side=='u' else 'Md'}{b} (machine M{pm.machine+1}) in its own block {b}")
        for r in range(pm.size):
            if td[r] < 1e-4 and tm_[r] < 1e-4:
                continue
            print(f"  {names[r]:<55} time DES {td[r]:.4f} model {tm_[r]:.4f} | total exit rate DES {fd[r].sum()/max(td[r],1e-12):.4f} model {fm[r].sum()/max(tm_[r],1e-12):.4f}")
            for s_ in np.argsort(-(fd[r] / max(td[r], 1e-12) + fm[r] / max(tm_[r], 1e-12)))[:4]:
                rd, rm = fd[r, s_] / max(td[r], 1e-12), fm[r, s_] / max(tm_[r], 1e-12)
                if max(rd, rm) > 1e-4:
                    print(f"      -> {names[s_]:<52} DES {rd:.4f}  model {rm:.4f}")
