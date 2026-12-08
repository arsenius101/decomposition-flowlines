# Option 1: eq. 12/13 imposed on the solved block.
# CG rows (eqs. 17-22 / 46-51) + boundary-consistency rule; the local->remote rates are
# updated multiplicatively, lam <- lam * (target / current)^alpha, where target = remote
# probability measured in the neighbouring block (eq. 12/13) and current = probability of
# the same remote state in the pseudo-machine's own block. One block solve per update.
import copy, os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial, coherence, refresh_from_neighbour, update_from_block
from three_machine_rule import make_solver


def run(spec, alpha=1.0, inner=1, tol=1e-6, maxit=300, big=1e4, init="entry"):
    solve = make_solver(big)
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve(Mu[b], Md[b], Ns[b]) for b in range(B)]
    n_solves = B
    if init == "entry":                       # starting point: measured entry frequencies
        for _ in range(3):
            for b in range(1, B):
                tmp = copy.deepcopy(Mu[b]); e = update_from_block(tmp, Mu[b-1], Md[b-1], rec[b-1], warn=False)["entry"]
                refresh_from_neighbour(Mu[b], Mu[b-1]); pl, _ = coherence(Mu[b], Mu[b-1], Md[b-1], rec[b-1].sol)
                Mu[b].set_local_to_remote(np.maximum(e, 0) / np.array([pl[r.local] for r in Mu[b].remote]))
                rec[b] = solve(Mu[b], Md[b], Ns[b]); n_solves += 1
            for b in range(B-2, -1, -1):
                tmp = copy.deepcopy(Md[b]); e = update_from_block(tmp, Md[b+1], Mu[b+1], rec[b+1], warn=False)["entry"]
                refresh_from_neighbour(Md[b], Md[b+1]); pl, _ = coherence(Md[b], Md[b+1], Mu[b+1], rec[b+1].sol)
                Md[b].set_local_to_remote(np.maximum(e, 0) / np.array([pl[r.local] for r in Md[b].remote]))
                rec[b] = solve(Mu[b], Md[b], Ns[b]); n_solves += 1

    def step(pm, nb, opp, rec_nb, b, side):
        nonlocal n_solves
        refresh_from_neighbour(pm, nb)
        _, target = coherence(pm, nb, opp, rec_nb.sol)                 # eq. 12 / 13
        res = 0.0
        for _ in range(inner):
            marg = rec[b].sol.pi_u if side == "u" else rec[b].sol.pi_d
            current = marg[pm.n_local:]
            lam = pm.local_to_remote.copy()
            ok = (target > 0) & (current > 0)
            lam[ok] *= (target[ok] / current[ok]) ** alpha
            lam[target <= 0] = 0.0
            res = max(res, float(np.max(np.abs(current[ok] / target[ok] - 1), initial=0)))
            pm.set_local_to_remote(lam)
            rec[b] = solve(Mu[b], Md[b], Ns[b]); n_solves += 1
        return res

    hist, resid = [], []
    for it in range(1, maxit + 1):
        r = 0.0
        for b in range(1, B):
            r = max(r, step(Mu[b], Mu[b-1], Md[b-1], rec[b-1], b, "u"))
        for b in range(B-2, -1, -1):
            r = max(r, step(Md[b], Md[b+1], Mu[b+1], rec[b+1], b, "d"))
        P = np.array([x.sol.PR for x in rec]); hist.append(P); resid.append(r)
        if it > 1 and np.abs(hist[-1] - hist[-2]).max() < tol and r < 1e-4:
            break
    return dict(P=hist[-1], hist=np.array(hist), resid=resid, it=it, n_solves=n_solves,
                nbar=np.array([x.sol.nbar for x in rec]), Mu=Mu, Md=Md, rec=rec)


if __name__ == "__main__":
    import three_machine as tm
    from run_des_reference import CASES
    des3 = tm.des_reference(); t0, t1 = tm.des_blocks(des3.joint)
    t = time.time(); out = run(tm.SPEC)
    m0, m1 = tm.model_blocks(out["rec"])
    print(f"3M: its={out['it']} solves={out['n_solves']} P={np.round(out['P'],5)} DES {des3.P:.5f}+-{des3.P_ci:.5f} "
          f"nbar={np.round(out['nbar'],4)} DES {np.round(des3.nbar,4)}  max|cell err| b0 {np.abs(m0-t0).max():.4f} "
          f"b1 {np.abs(m1-t1).max():.4f}  resid {out['resid'][-1]:.1e} ({time.time()-t:.1f}s)")
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    print("case | P blocks min..max | spread | e(P) vs DES | max e(nbar)/N | sweeps | block solves | resid | time")
    for name, spec in CASES.items():
        t = time.time(); out = run(spec)
        d = des[name]; N = np.array([b.N for b in spec.buffers]); P = out["P"]
        en = 100 * (out["nbar"] - d.nbar) / N
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {np.ptp(P):.1e} | {100*(P.mean()-d.P)/d.P:+.2f}% (CI {100*d.P_ci/d.P:.2f}) | "
              f"{np.abs(en).max():.2f}% {np.round(en,2)} | {out['it']} | {out['n_solves']} | {out['resid'][-1]:.1e} | {time.time()-t:.1f}s")
