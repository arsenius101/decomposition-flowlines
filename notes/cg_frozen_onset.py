# Hypothesis H: in the CG block solver, at a boundary the slowed pseudo-machine cannot start
# a remote phenomenon of the other side (a starved machine cannot become blocked, a blocked
# machine cannot become starved): its local->remote transitions are 0 at that boundary.
# All other rates: CG eq. 1 (uniform psi). CG equations applied literally, nothing clipped:
# a negative rate makes bbsolver reject the block and is reported.
import os, pickle, sys, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from bbsolver import solve_block
from pseudo import (BlockRecord, block_psi, build_serial, coherence, local_to_remote_rates,
                    refresh_from_neighbour, PseudoMachineWarning)
from cg_literal_zeroed import PAPER
from run_des_reference import CASES


def frozen_psi(pu, pd):
    psi_u, psi_d = block_psi(pu, pd, "uniform")
    psi_u, psi_d = psi_u.copy(), psi_d.copy()
    for j, mj in enumerate(pd.mu):                      # full buffer, Mu slowed when mj < mu_u
        for n, r in enumerate(pu.remote):
            if mj < pu.mu_local[r.local]:
                psi_u[j][r.local, pu.n_local + n] = 0.0
    for i, mi in enumerate(pu.mu):                      # empty buffer, Md slowed when mi < mu_d
        for n, r in enumerate(pd.remote):
            if mi < pd.mu_local[r.local]:
                psi_d[i][r.local, pd.n_local + n] = 0.0
    return psi_u, psi_d


def solve(pu, pd, N):
    psu, psd = frozen_psi(pu, pd); lu, ld = pu.rates(), pd.rates()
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
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    warnings.simplefilter("error", PseudoMachineWarning)
    print("case | P blocks min..max | spread | P paper | mean-paper | e(P) vs DES | nbar | nbar paper | sweeps | min rate")
    for name, spec in CASES.items():
        try:
            Mu, Md, rec, h, it, mr = run(spec)
        except Exception as e:
            print(f"{name} | {type(e).__name__}: {str(e)[:150]}"); continue
        P = h[-1]; Pp, nbp = PAPER[name]; d = des[name]
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {Pp} | {P.mean()-Pp:+.5f} | "
              f"{100*(P.mean()-d.P)/d.P:+.2f}% | {np.round([x.sol.nbar for x in rec], 3)} | {nbp} | {it} | {mr:.2e}")
