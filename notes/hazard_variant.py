# Variant C: like B (boundary rule + filling-speed onset factor), but the local->remote rate is a
# hazard measured entirely in the neighbouring block: entries into the remote group / exposure of
# the real machine in local state i there (weighted with the onset factor).
import copy, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial, refresh_from_neighbour, update_from_block
from fill_variant import solve, onset_factor


def exposure_nb(pm, opp, rec_nb):
    """Exposure of local state i of the real machine in the neighbouring block (per remote state)."""
    s = rec_nb.sol
    W = np.zeros(pm.n_remote)
    if pm.side == "u":     # neighbour block: Mu(k-1) x Md(k-1)=opp; machine is opp; starvation side = x=0
        body = (s.p_int + s.pN); edge = s.p0; mu_other = rec_nb.mu_u
    else:                  # neighbour block: Mu(k+1)=opp x Md(k+1); blocking side = x=N
        body = (s.p_int + s.p0).T; edge = s.pN.T; mu_other = rec_nb.mu_d
    for n, r in enumerate(pm.remote):
        i, mi = r.local, pm.mu_local[r.local]
        for so in range(opp.size):
            if opp.local_index(so) != i:
                continue
            ms = opp.mu[so]
            f = 1.0 if so < opp.n_local else onset_factor(ms, mi, r.mu)
            W[n] += body[:, so].sum() * f
            for a, ma in enumerate(mu_other):          # at the boundary only where it does not bind
                if ma >= ms:
                    W[n] += edge[a, so] * f
    return W


def run(spec, its=300, tol=1e-6):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    def upd(pm, nb, opp, rec_nb, b):
        E = update_from_block(copy.deepcopy(pm), nb, opp, rec_nb, warn=False)["entry"]
        refresh_from_neighbour(pm, nb)
        W = exposure_nb(pm, opp, rec_nb)
        pm.set_local_to_remote(np.where(W > 0, E / np.where(W > 0, W, 1), 0.0))
        rec[b] = solve(Mu[b], Md[b], Ns[b])
    hist = []
    for it in range(1, its + 1):
        for b in range(1, B): upd(Mu[b], Mu[b-1], Md[b-1], rec[b-1], b)
        for b in range(B-2, -1, -1): upd(Md[b], Md[b+1], Mu[b+1], rec[b+1], b)
        hist.append([r.sol.PR for r in rec])
        if it > 1 and np.abs(np.subtract(hist[-1], hist[-2])).max() < tol: break
    return Mu, Md, rec, np.array(hist), it


if __name__ == "__main__":
    from cg_literal_zeroed import PAPER
    from run_des_reference import CASES
    import clean_compare as cc
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    dj = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    print("case | spread | spread<=1e-3 | e(P) ours / CG | e(nbar)/N ours / CG | max cell err | sweeps")
    for name, spec in CASES.items():
        Mu, Md, rec, h, it = run(spec)
        P = h[-1]; d = des[name]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
        Pp, nbp = PAPER[name]
        Tm, Td = cc.model_tables(Mu, Md, rec), cc.des_tables(spec, dj[name].joint)
        err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
        print(f"{name} | {np.ptp(P):.1e} | {'ok' if np.ptp(P) <= 1e-3 else 'NO'} | {100*(P.mean()-d.P)/d.P:+.2f}% / {100*(Pp-d.P)/d.P:+.2f}% | "
              f"{np.abs(100*(nb-d.nbar)/N).max():.2f}% / {np.abs(100*(np.array(nbp)-d.nbar)/N).max():.2f}% | {err:.4f} | {it}")
