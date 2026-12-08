# CG eqs. 12-14 and 24/52 evaluated with the exact (DES) probabilities and flows.
# For every remote state of every pseudo-machine: is the local->remote rate of eq. 24/52
# non-negative when nothing is approximated except the pseudo-machine structure itself?
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial, refresh_from_neighbour, local_to_remote_rates
from run_des_reference import CASES


def pseudo_states(Mu, Md, key, K):
    """DES configuration -> (state of Mu[b], state of Md[b]) for every block b."""
    s, cls = key[:K], key[K:]
    B = K - 1
    u = [0] * B; d = [0] * B
    u[0] = s[0]
    for b in range(1, B):
        i = s[b]; r = Mu[b].remote_index(u[b-1], i) if cls[b-1] == 0 else None
        u[b] = i if r is None else Mu[b].n_local + r
    d[B-1] = s[B]
    for b in range(B-2, -1, -1):
        i = s[b+1]; r = Md[b].remote_index(d[b+1], i) if cls[b+1] == 2 else None
        d[b] = i if r is None else Md[b].n_local + r
    return u, d


def des_block_tables(spec, Mu, Md, joint):
    K = len(spec.machines); B = K - 1
    T = [np.zeros((Mu[b].size, Md[b].size, 3)) for b in range(B)]
    for key, p in joint.items():
        u, d = pseudo_states(Mu, Md, key, K)
        for b in range(B):
            T[b][u[b], d[b], key[K + b]] += p
    return T


def check(name, spec, des):
    Mu, Md = build_serial(spec)
    T = des_block_tables(spec, Mu, Md, des.joint)
    K = len(spec.machines); B = K - 1
    rows = []
    F = [des.cond_flow[m].sum(axis=1) for m in range(K)]        # DES flow of machine m in each state

    def evaluate(pm, nb, table_bnd, F_m, kind):
        refresh_from_neighbour(pm, nb)
        I = pm.n_local
        # eq. 12 / 13 with exact probabilities: boundary mass of the neighbouring block
        if kind == "u":   # table of block b-1, empty class, rows = neighbour (Mu(b-1)), cols = Md(b-1)
            opp_loc = Md[pm.buffer - 1].local_of_state
            pi_R = np.array([table_bnd[r.cause, opp_loc == r.local, 0].sum() for r in pm.remote])
        else:             # table of block b+1, full class, rows = Mu(b+1), cols = neighbour (Md(b+1))
            opp_loc = Mu[pm.buffer + 1].local_of_state
            pi_R = np.array([table_bnd[opp_loc == r.local, r.cause, 2].sum() for r in pm.remote])
        # eq. 14 (flow form) with exact flows
        pi_L = np.full(I, np.nan)
        for i in range(I):
            if pm.mu_local[i] > 0:
                pi_L[i] = (F_m[i] - sum(pi_R[n] * r.mu for n, r in enumerate(pm.remote) if r.local == i)) / pm.mu_local[i]
        L = pm.rates()
        out_ = pi_R * L[I:, :].sum(axis=1)
        in_ = L[I:, I:].T @ pi_R
        rates = local_to_remote_rates(pm, pi_L, pi_R, warn=False)
        desc = pm.describe()[I:]
        for n, r in enumerate(pm.remote):
            # main remote contributor to the inflow
            contrib = L[I:, I + n] * pi_R
            q = int(np.argmax(contrib)) if contrib.max() > 0 else None
            rows.append(dict(pm=f"{'Mu' if kind=='u' else 'Md'}{pm.buffer}", state=desc[n], pi=pi_R[n],
                             out=out_[n], inflow=in_[n], num=out_[n] - in_[n], rate=rates[n],
                             main_in=(desc[q] if q is not None else "-")))
        pm.set_local_to_remote(rates)        # exact-probability rates, used by the next pseudo-machine

    for b in range(1, B):
        evaluate(Mu[b], Mu[b-1], T[b-1], F[b], "u")
    for b in range(B-2, -1, -1):
        evaluate(Md[b], Md[b+1], T[b+1], F[b+1], "d")
    return rows, T, Mu, Md


if __name__ == "__main__":
    data = pickle.load(open(os.path.join(HERE, "des_joint.pkl"), "rb"))
    for name in (sys.argv[1:] or data.keys()):
        rows, *_ = check(name, CASES[name], data[name])
        neg = [r for r in rows if r["num"] < 0]
        print(f"\n== {name}: {len(rows)} remote states, {len(neg)} with negative eq. 24/52 numerator")
        for r in sorted(rows, key=lambda r: r["num"])[:max(len(neg), 3)]:
            print(f"  {r['pm']:4} {r['state']:<58} pi={r['pi']:.4f} out={r['out']:.5f} in={r['inflow']:.5f} "
                  f"num={r['num']:+.5f} rate={r['rate']:+.4f}  main inflow from: {r['main_in']}")
