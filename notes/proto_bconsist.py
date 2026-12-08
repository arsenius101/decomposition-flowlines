# PROTOTYPE: boundary-consistency rule for remote states (rejected in both combinations).
"""Boundary consistency: a remote state that does not bind at a boundary is left at once."""
import sys, time, warnings, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import pseudo
from pseudo import (build_serial, block_psi, coherence, local_to_remote_rates, refresh_from_neighbour,
                    update_from_block, BlockRecord, PseudoMachineWarning)
from bbsolver import solve_block

def consistent_psi(pu, pd, mode="uniform", big=1e4, tol=1e-9):
    psi_u, psi_d = block_psi(pu, pd, mode)
    psi_u, psi_d = psi_u.copy(), psi_d.copy()
    scale = big * max(pu.rates().sum(1).max(), pd.rates().sum(1).max(), 1.0)
    for i, mi in enumerate(pu.mu):                 # empty buffer, Mu in state i
        for n, r in enumerate(pd.remote):
            if r.mu > mi + tol:                    # Md blocked at r.mu but Mk starved at mi < r.mu
                psi_d[i][pd.n_local + n, r.local] += scale
    for j, mj in enumerate(pd.mu):                 # full buffer, Md in state j
        for n, r in enumerate(pu.remote):
            if r.mu > mj + tol:                    # Mu starved at r.mu but Mk blocked at mj < r.mu
                psi_u[j][pu.n_local + n, r.local] += scale
    return psi_u, psi_d

def solve(pu, pd, N, big):
    psu, psd = consistent_psi(pu, pd, big=big)
    lu, ld = pu.rates(), pd.rates()
    sol = solve_block(pu.mu, lu, pd.mu, ld, N, psi_u=psu, psi_d=psd, warn=False)
    return BlockRecord(sol, pu.mu.copy(), lu, pd.mu.copy(), ld, psu, psd, float(N))

def run(spec, rows="cg", big=1e4, tol=1e-8, maxit=200):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b], big) for b in range(B)]
    mr = np.inf
    for it in range(1, maxit + 1):
        Pold = np.array([r.sol.PR for r in rec])
        for b in range(1, B):
            if rows == "cg":
                refresh_from_neighbour(Mu[b], Mu[b-1])
                rr = local_to_remote_rates(Mu[b], *coherence(Mu[b], Mu[b-1], Md[b-1], rec[b-1].sol))
                Mu[b].set_local_to_remote(rr)
            else:
                rr = update_from_block(Mu[b], Mu[b-1], Md[b-1], rec[b-1])["min_rate"]
            mr = min(mr, np.min(rr))
            rec[b] = solve(Mu[b], Md[b], Ns[b], big)
        for b in range(B-2, -1, -1):
            if rows == "cg":
                refresh_from_neighbour(Md[b], Md[b+1])
                rr = local_to_remote_rates(Md[b], *coherence(Md[b], Md[b+1], Mu[b+1], rec[b+1].sol))
                Md[b].set_local_to_remote(rr)
            else:
                rr = update_from_block(Md[b], Md[b+1], Mu[b+1], rec[b+1])["min_rate"]
            mr = min(mr, np.min(rr))
            rec[b] = solve(Mu[b], Md[b], Ns[b], big)
        P = np.array([r.sol.PR for r in rec])
        if np.ptp(P) < tol and np.max(np.abs(P - Pold)) < tol: break
    return it, P, [r.sol.nbar for r in rec], mr, (Mu, Md, rec)

if __name__ == "__main__":
    import pickle, os
    sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
    from run_des_reference import CASES
    des = pickle.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'des_reference.pkl'), 'rb'))
    PAPER = {"levantesi1": 0.85809, "levantesi2": 0.8603, "levantesi3": 0.8606, "levantesi4": 0.89852,
             "levantesi5": 0.88146, "levantesi6": 0.89796, "sec8_line1": 1.014, "sec8_line2": 0.985}
    rows = sys.argv[1] if len(sys.argv) > 1 else "cg"
    big = float(sys.argv[2]) if len(sys.argv) > 2 else 1e4
    warnings.simplefilter("error", PseudoMachineWarning)
    for name, spec in CASES.items():
        N = np.array([b.N for b in spec.buffers]); d = des[name]
        try:
            it, P, nb, mr, _ = run(spec, rows, big)
            en = 100 * (np.array(nb) - d.nbar) / N
            print(f"{name}: it={it} ptp={np.ptp(P):.1e} P={P.mean():.5f} paper={PAPER[name]} "
                  f"eDES={100*(P.mean()-d.P)/d.P:+.2f}% (CI {100*d.P_ci/d.P:.2f}%) e_nbar/N={np.round(en,2)} minrate={mr:.2e}")
        except Exception as e:
            print(name, type(e).__name__, str(e)[:160])
