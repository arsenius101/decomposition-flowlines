# Variant "fill": CG rows + boundary-consistency rule + entry frequencies, with
#  (a) local->remote transitions slowed at the boundary by the filling/draining speed of the
#      buffer that causes them: factor = clip((mu_eff - mu_cause) / (mu_i - mu_cause), 0, 1)
#      (inference; equals CG eq. 1 for complete causes, mu_cause = 0);
#  (b) lam_SR = measured entry frequency / exposure in the pseudo-machine's own block,
#      the exposure weighted with the same factor (so entries in the block = measured entries).
import copy, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from bbsolver import solve_block
from pseudo import BlockRecord, block_psi, build_serial, refresh_from_neighbour, update_from_block
from proto_bconsist import consistent_psi
import clean_compare as cc


def onset_factor(mu_eff, mu_i, mu_cause):
    return float(np.clip((mu_eff - mu_cause) / (mu_i - mu_cause), 0.0, 1.0)) if mu_i > mu_cause else 0.0


def fill_psi(pu, pd, big=1e4):
    """Uniform psi + boundary rule, then local->remote rows rescaled with onset_factor."""
    psi_u, psi_d = consistent_psi(pu, pd, big=big)
    # full buffer: Mu slowed to mu_d[j]
    for j, mj in enumerate(pd.mu):
        for n, r in enumerate(pu.remote):
            i = r.local; mi = pu.mu_local[i]
            if mj < mi:
                psi_u[j][i, pu.n_local + n] = pu.lam_SR[i, n] * onset_factor(mj, mi, r.mu)
    # empty buffer: Md slowed to mu_u[i]
    for i_u, mi_u in enumerate(pu.mu):
        for n, r in enumerate(pd.remote):
            i = r.local; mi = pd.mu_local[i]
            if mi_u < mi:
                psi_d[i_u][i, pd.n_local + n] = pd.lam_SR[i, n] * onset_factor(mi_u, mi, r.mu)
    return psi_u, psi_d


def solve(pu, pd, N):
    psu, psd = fill_psi(pu, pd)
    lu, ld = pu.rates(), pd.rates()
    sol = solve_block(pu.mu, lu, pd.mu, ld, N, psi_u=psu, psi_d=psd, warn=False)
    return BlockRecord(sol, pu.mu.copy(), lu, pd.mu.copy(), ld, psu, psd, float(N))


def exposure(pm, rec_own):
    """Weighted time in local state r.local, in the pseudo-machine's own block, per remote state."""
    s = rec_own.sol
    W = np.zeros(pm.n_remote)
    for n, r in enumerate(pm.remote):
        i, mi = r.local, pm.mu_local[r.local]
        if pm.side == "u":
            free = s.p_int[i].sum() + s.p0[i].sum()
            W[n] = free + sum(s.pN[i, j] * (onset_factor(mj, mi, r.mu) if mj < mi else 1.0)
                              for j, mj in enumerate(rec_own.mu_d))
        else:
            free = s.p_int[:, i].sum() + s.pN[:, i].sum()
            W[n] = free + sum(s.p0[a, i] * (onset_factor(ma, mi, r.mu) if ma < mi else 1.0)
                              for a, ma in enumerate(rec_own.mu_u))
    return W


def run(spec, its=300, tol=1e-9):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]

    def upd(pm, nb, opp, rec_nb, b):
        E = update_from_block(copy.deepcopy(pm), nb, opp, rec_nb, warn=False)["entry"]
        refresh_from_neighbour(pm, nb)
        W = exposure(pm, rec[b])
        pm.set_local_to_remote(np.where(W > 0, E / np.where(W > 0, W, 1), 0.0))
        rec[b] = solve(Mu[b], Md[b], Ns[b])

    hist = []
    for it in range(1, its + 1):
        for b in range(1, B):
            upd(Mu[b], Mu[b-1], Md[b-1], rec[b-1], b)
        for b in range(B-2, -1, -1):
            upd(Md[b], Md[b+1], Mu[b+1], rec[b+1], b)
        hist.append([r.sol.PR for r in rec])
        if it > 1 and np.abs(np.subtract(hist[-1], hist[-2])).max() < tol:
            break
    return Mu, Md, rec, np.array(hist), it


if __name__ == "__main__":
    import three_machine as tm
    from run_des_reference import CASES
    cases = {"3M": (tm.SPEC, tm.des_reference())}
    dj = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    cases.update({k: (CASES[k], dj[k]) for k in CASES})
    verbose = sys.argv[1:] or ["3M", "levantesi2", "levantesi3"]
    print("case | P blocks min..max | spread | e(P) vs DES | max e(nbar)/N | max |cell err| | sweeps")
    for name, (spec, des) in cases.items():
        Mu, Md, rec, h, it = run(spec)
        P = h[-1]; N = np.array([b.N for b in spec.buffers]); nb = np.array([r.sol.nbar for r in rec])
        Tm, Td = cc.model_tables(Mu, Md, rec), cc.des_tables(spec, des.joint)
        err = max(np.abs(a - b).max() for a, b in zip(Tm, Td))
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-des.P)/des.P:+.2f}% | "
              f"{np.abs(100*(nb-des.nbar)/N).max():.2f}% | {err:.4f} | {it}")
        if name in verbose:
            for b, (a, d) in enumerate(zip(Tm, Td)):
                for iu, jd, c in np.argwhere(np.abs(a - d) > 0.005):
                    print(f"     B{b+1} {cc.CLS[c]:>8} M{b+1}={iu} M{b+2}={jd}: DES {d[iu,jd,c]:.4f} model {a[iu,jd,c]:.4f} ({a[iu,jd,c]-d[iu,jd,c]:+.4f})")
