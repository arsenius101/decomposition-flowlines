# Entry-frequency variant WITHOUT the boundary rule; comparison with the DES on quantities
# that do not depend on how remote states are interpreted: for each buffer, probability of
# (state of upstream machine, state of downstream machine, buffer empty/interior/full).
import copy, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from bbsolver import solve_block
from pseudo import (BlockRecord, block_psi, build_serial, coherence, refresh_from_neighbour,
                    update_from_block)


def make_solver(mode):
    def solve(pu, pd, N):
        psu, psd = block_psi(pu, pd, mode)
        lu, ld = pu.rates(), pd.rates()
        sol = solve_block(pu.mu, lu, pd.mu, ld, N, psi_u=psu, psi_d=psd, warn=False)
        return BlockRecord(sol, pu.mu.copy(), lu, pd.mu.copy(), ld, psu, psd, float(N))
    return solve


def entry_update(pm, nb, opp, rec):
    """CG rows (eqs. 17-22 / 46-51); lam_SR = measured entry frequency / pi_local (eq. 14, flow form)."""
    e = update_from_block(copy.deepcopy(pm), nb, opp, rec, warn=False)["entry"]
    refresh_from_neighbour(pm, nb)
    pi_L, _ = coherence(pm, nb, opp, rec.sol)
    pm.set_local_to_remote(e / np.array([pi_L[r.local] for r in pm.remote]))


def run(spec, mode="uniform", its=200, tol=1e-9):
    solve = make_solver(mode)
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    hist = []
    for it in range(1, its + 1):
        for b in range(1, B):
            entry_update(Mu[b], Mu[b-1], Md[b-1], rec[b-1]); rec[b] = solve(Mu[b], Md[b], Ns[b])
        for b in range(B-2, -1, -1):
            entry_update(Md[b], Md[b+1], Mu[b+1], rec[b+1]); rec[b] = solve(Mu[b], Md[b], Ns[b])
        hist.append([r.sol.PR for r in rec])
        if it > 1 and np.abs(np.subtract(hist[-1], hist[-2])).max() < tol:
            break
    return Mu, Md, rec, np.array(hist), it


def model_tables(Mu, Md, rec):
    """Block b -> table [state of up machine, state of down machine, class]."""
    out = []
    for b, r in enumerate(rec):
        lu, ld = Mu[b].local_of_state, Md[b].local_of_state
        T = np.zeros((Mu[b].n_local, Md[b].n_local, 3))
        for c, M in enumerate((r.sol.p0, r.sol.p_int, r.sol.pN)):
            for iu in range(Mu[b].size):
                for jd in range(Md[b].size):
                    T[lu[iu], ld[jd], c] += M[iu, jd]
        out.append(T)
    return out


def des_tables(spec, joint):
    K = len(spec.machines)
    out = [np.zeros((len(spec.machines[b].mu), len(spec.machines[b+1].mu), 3)) for b in range(K - 1)]
    for key, p in joint.items():
        for b in range(K - 1):
            out[b][key[b], key[b+1], key[K + b]] += p
    return out


CLS = ("empty", "interior", "full")
if __name__ == "__main__":
    import three_machine as tm
    from run_des_reference import CASES
    cases = {"3M": (tm.SPEC, tm.des_reference())}
    dj = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    cases.update({k: (CASES[k], dj[k]) for k in CASES})
    verbose = sys.argv[1:] or ["3M", "levantesi2"]
    for mode in ("uniform", "own_only"):
        print(f"\n######## psi mode: {mode}")
        print("case | P blocks min..max | spread | e(P) vs DES | max e(nbar)/N | max |cell err| | sweeps | time")
        for name, (spec, des) in cases.items():
            t = time.time()
            Mu, Md, rec, h, it = run(spec, mode)
            P = h[-1]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
            Tm, Td = model_tables(Mu, Md, rec), des_tables(spec, des.joint)
            err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
            print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-des.P)/des.P:+.2f}% "
                  f"(CI {100*des.P_ci/des.P:.2f}) | {np.abs(100*(nb-des.nbar)/N).max():.2f}% | {err:.4f} | {it} | {time.time()-t:.1f}s")
            if name in verbose and mode == "uniform":
                for b, (a, d) in enumerate(zip(Tm, Td)):
                    big = np.argwhere(np.abs(a - d) > 0.005)
                    for iu, jd, c in big:
                        print(f"     B{b+1} {CLS[c]:>8} M{b+1}={iu} M{b+2}={jd}: DES {d[iu,jd,c]:.4f} model {a[iu,jd,c]:.4f} ({a[iu,jd,c]-d[iu,jd,c]:+.4f})")
