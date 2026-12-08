# Variant A: for each internal machine and each of its states, time and flow split into
# free / starved / blocked, as seen by the upstream block (machine = Md) and by the
# downstream block (machine = Mu), compared with the DES.
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from criterion_eval import variant_A, variant_B
from run_des_reference import CASES


def split_as_md(rec, Md_pm, i):
    """Machine = downstream pseudo-machine of block rec, local state i."""
    s = rec.sol; mu_u, mu_d = rec.mu_u, rec.mu_d
    t = np.zeros(3); f = np.zeros(3)                       # free, starved, blocked
    for sd in range(Md_pm.size):
        if Md_pm.local_index(sd) != i:
            continue
        remote = sd >= Md_pm.n_local
        for a in range(len(mu_u)):
            for p, at_empty in ((s.p0[a, sd], True), (s.p_int[a, sd] + s.pN[a, sd], False)):
                if at_empty and mu_u[a] < mu_d[sd]:
                    t[1] += p; f[1] += p * mu_u[a]
                elif remote:
                    t[2] += p; f[2] += p * mu_d[sd]
                else:
                    t[0] += p; f[0] += p * mu_d[sd]
    return t, f


def split_as_mu(rec, Mu_pm, i):
    """Machine = upstream pseudo-machine of block rec, local state i."""
    s = rec.sol; mu_u, mu_d = rec.mu_u, rec.mu_d
    t = np.zeros(3); f = np.zeros(3)
    for su in range(Mu_pm.size):
        if Mu_pm.local_index(su) != i:
            continue
        remote = su >= Mu_pm.n_local
        for b in range(len(mu_d)):
            for p, at_full in ((s.pN[su, b], True), (s.p_int[su, b] + s.p0[su, b], False)):
                if at_full and mu_d[b] < mu_u[su]:
                    t[2] += p; f[2] += p * mu_d[b]
                elif remote:
                    t[1] += p; f[1] += p * mu_u[su]
                else:
                    t[0] += p; f[0] += p * mu_u[su]
    return t, f


if __name__ == "__main__":
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    for name in sys.argv[1:] or ["levantesi2", "levantesi5"]:
        spec = CASES[name]; d = des[name]
        Mu, Md, rec, h, it = (variant_B if os.environ.get("VARIANT") == "B" else variant_A)(spec)
        print(f"\n== {name}: P blocks {np.round(h[-1], 5)}  DES {d.P:.5f}")
        for m in range(1, len(spec.machines) - 1):
            for i, mi in enumerate(spec.machines[m].mu):
                if mi == 0:
                    continue
                tu, fu = split_as_md(rec[m-1], Md[m-1], i)      # upstream block view
                td, fd = split_as_mu(rec[m], Mu[m], i)          # downstream block view
                c = d.cond_prob[m][i]; cf = d.cond_flow[m][i]
                print(f" M{m+1} state {i} (mu={mi}):        free     starved  blocked |  flow free  starved  blocked | total flow")
                print(f"   DES                   {c[0]:.4f}   {c[1]:.4f}   {c[2]:.4f} |   {cf[0]:.4f}   {cf[1]:.4f}   {cf[2]:.4f} | {cf.sum():.4f}")
                print(f"   block {m-1} (as Md)      {tu[0]:.4f}   {tu[1]:.4f}   {tu[2]:.4f} |   {fu[0]:.4f}   {fu[1]:.4f}   {fu[2]:.4f} | {fu.sum():.4f}")
                print(f"   block {m} (as Mu)      {td[0]:.4f}   {td[1]:.4f}   {td[2]:.4f} |   {fd[0]:.4f}   {fd[1]:.4f}   {fd[2]:.4f} | {fd.sum():.4f}")
