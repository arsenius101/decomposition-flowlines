# CG equations applied literally (eqs. 12-14 flow form, 17-24 / 46-52), nothing clipped, with the
# assumption "no direct passage between blocking and starvation" implemented in the block as:
#  (H)    a slowed pseudo-machine cannot start a remote phenomenon at that boundary
#         (local->remote frozen when the other machine slows it down);
#  (rule) a remote state that does not bind at a boundary is left at once (no "starved and
#         blocked" state), proto_bconsist.consistent_psi.
import os, pickle, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from bbsolver import solve_block
from pseudo import (BlockRecord, build_serial, coherence, local_to_remote_rates,
                    refresh_from_neighbour, PseudoMachineWarning)
from proto_bconsist import consistent_psi
from cg_literal_zeroed import PAPER
import clean_compare as cc


def nbs_psi(pu, pd, big=1e4):
    psi_u, psi_d = consistent_psi(pu, pd, big=big)
    for j, mj in enumerate(pd.mu):
        for n, r in enumerate(pu.remote):
            if mj < pu.mu_local[r.local]:
                psi_u[j][r.local, pu.n_local + n] = 0.0
    for i, mi in enumerate(pu.mu):
        for n, r in enumerate(pd.remote):
            if mi < pd.mu_local[r.local]:
                psi_d[i][r.local, pd.n_local + n] = 0.0
    return psi_u, psi_d


def solve(pu, pd, N):
    psu, psd = nbs_psi(pu, pd); lu, ld = pu.rates(), pd.rates()
    sol = solve_block(pu.mu, lu, pd.mu, ld, N, psi_u=psu, psi_d=psd, warn=False)
    return BlockRecord(sol, pu.mu.copy(), lu, pd.mu.copy(), ld, psu, psd, float(N))


def run(spec, its=300, tol=1e-9):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    hist, minrate = [], np.inf
    def upd(pm, nb, opp, rec_nb, b):
        nonlocal minrate
        refresh_from_neighbour(pm, nb)
        r = local_to_remote_rates(pm, *coherence(pm, nb, opp, rec_nb.sol))
        minrate = min(minrate, r.min(initial=np.inf))
        pm.set_local_to_remote(r)
        rec[b] = solve(Mu[b], Md[b], Ns[b])
    for it in range(1, its + 1):
        for b in range(1, B): upd(Mu[b], Mu[b-1], Md[b-1], rec[b-1], b)
        for b in range(B-2, -1, -1): upd(Md[b], Md[b+1], Mu[b+1], rec[b+1], b)
        hist.append([x.sol.PR for x in rec])
        if it > 1 and np.abs(np.subtract(hist[-1], hist[-2])).max() < tol: break
    return Mu, Md, rec, np.array(hist), it, minrate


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
            Mu, Md, rec, h, it, mr = run(spec)
        except Exception as e:
            print(f"{name} | {type(e).__name__}: {str(e)[:150]}"); continue
        P = h[-1]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
        Tm, Td = cc.model_tables(Mu, Md, rec), cc.des_tables(spec, des.joint)
        err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-des.P)/des.P:+.2f}% | "
              f"{np.abs(100*(nb-des.nbar)/N).max():.2f}% | {err:.4f} | {PAPER.get(name, ('-',))[0]} | {it} | {mr:.2e}")
