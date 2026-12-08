# PROTOTYPE (rejected): flow conservation imposed by root finding drifts to low-flow fixed points.
"""Measured remote rows + state-dependent conservation of flow imposed by root finding."""
import sys, time, numpy as np
from scipy.optimize import brentq, root
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from pseudo import build_serial, solve_pseudo_block, update_from_block, flow_by_state

def state_flow(rec, pm, side):
    F_in, F_out = flow_by_state(rec.sol, rec.mu_u, rec.mu_d)
    F = F_in if side == "u" else F_out
    loc = pm.local_of_state
    return np.array([F[loc == i].sum() for i in range(pm.n_local)])

def update(pm, nb, opp, rec_nb, solve_own, own_side):
    """own_side: 'u' if pm is Mu of the block being re-solved, else 'd'."""
    update_from_block(pm, nb, opp, rec_nb)
    base = pm.local_to_remote.copy()
    # target: flow through the real machine per local state in the neighbouring block
    tgt = state_flow(rec_nb, opp, "d" if own_side == "u" else "u")
    idx = sorted({r.local for r in pm.remote})
    def resid(logs):
        s = np.ones(pm.n_local); s[idx] = np.exp(logs)
        pm.set_local_to_remote(base * np.array([s[r.local] for r in pm.remote]))
        rec = solve_own()
        return state_flow(rec, pm, own_side)[idx] - tgt[idx], rec
    if len(idx) == 1:
        f = lambda x: resid([x])[0][0]
        a, b = -1.0, 1.0
        fa, fb = f(a), f(b)
        k = 0
        while fa * fb > 0 and k < 20:
            a, b = a - 2, b + 2; fa, fb = f(a), f(b); k += 1
        x = brentq(f, a, b, xtol=1e-12, rtol=1e-12)
        _, rec = resid([x]); return rec, np.exp(x)
    sol = root(lambda z: resid(z)[0], np.zeros(len(idx)), tol=1e-12)
    _, rec = resid(sol.x); return rec, np.exp(sol.x)

def run(spec, mode="uniform", tol=1e-8, maxit=100):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False) for b in range(B)]
    scales = []
    for it in range(1, maxit + 1):
        Pold = np.array([r.sol.PR for r in rec])
        for b in range(1, B):
            rec[b], s = update(Mu[b], Mu[b-1], Md[b-1], rec[b-1],
                               lambda b=b: solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False), "u")
            scales.append(s)
        for b in range(B-2, -1, -1):
            rec[b], s = update(Md[b], Md[b+1], Mu[b+1], rec[b+1],
                               lambda b=b: solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False), "d")
            scales.append(s)
        P = np.array([r.sol.PR for r in rec])
        if np.ptp(P) < tol and np.max(np.abs(P - Pold)) < tol: break
    return it, P, [r.sol.nbar for r in rec], scales

if __name__ == "__main__":
    from generators import serial_line_from_pr
    p=[0.0125,0.005,0.02,0.01,0.01]; r=[0.2,0.05,0.2,0.1,0.08]; N=[15,20,10,15]
    MU={1:[1.111,1.667,1,1.428,1.25],2:[1.25,1.111,1.667,1,1.428],3:[1.428,1.25,1.111,1.667,1],
        4:[1,1.428,1.25,1.111,1.667],5:[1.667,1,1.428,1.25,1.111],6:[2,10,3,1,5]}
    PAPER={1:(0.85809,[11.946,18.618,1.1042,2.4878]),2:(0.8603,[13.954,15.1,9.1302,1.3258]),
           3:(0.8606,[14.345,17.721,5.1168,12.173]),4:(0.89852,[2.2772,7.9159,5.3552,1.0629]),
           5:(0.88146,[14.645,3.9722,4.241,7.3645]),6:(0.89796,[14.652,19.868,9.7999,0.21471])}
    cases = [(f"case {c}", serial_line_from_pr(MU[c],p,r,N), *PAPER[c]) for c in MU]
    cases += [("line1", serial_line_from_pr([1.13,1.14,1.15,1.2,1.25],[0.01]*5,[0.5,0.4,0.3,0.2,0.1],[4]*4), 1.014, [2.8688,2.4573,1.3352,0.7765]),
              ("line2", serial_line_from_pr([1.13,1.14,1.15,1.2,1.25],[0.01]*5,[0.1,0.2,0.3,0.4,0.5],[4]*4), 0.985, [1.8937,1.0998,0.4183,0.2051])]
    for name, spec, Pp, nbp in cases:
        t = time.time()
        try:
            it, P, nb, sc = run(spec)
            last = np.concatenate([np.ravel(s) for s in sc[-6:]])
            print(f"{name}: it={it} ptp={np.ptp(P):.1e} P={P.mean():.5f} paper={Pp} err={100*(P.mean()-Pp)/Pp:+.3f}% "
                  f"nbar={np.round(nb,4)} paper={nbp} scale[{last.min():.3f},{last.max():.3f}] t={time.time()-t:.0f}s")
        except Exception as e: print(name, type(e).__name__, str(e)[:200])
