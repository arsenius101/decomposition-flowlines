# Per-machine condition probabilities: DES vs decomposition (measured rows, eq. 14 on flow).
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from pseudo import build_serial, solve_pseudo_block, update_from_block
from run_des_reference import CASES

def decompose(spec, its=30):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False) for b in range(B)]
    for _ in range(its):
        for b in range(1, B):
            update_from_block(Mu[b], Mu[b-1], Md[b-1], rec[b-1]); rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False)
        for b in range(B-2, -1, -1):
            update_from_block(Md[b], Md[b+1], Mu[b+1], rec[b+1]); rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False)
    return Mu, Md, rec

if __name__ == "__main__":
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    for name in sys.argv[1:] or ["levantesi1", "levantesi3"]:
        spec = CASES[name]; Mu, Md, rec = decompose(spec); d = des[name]
        print(f"== {name}: P DES {d.P:.4f}  blocks {[round(r.sol.PR,4) for r in rec]}")
        for k in range(1, len(spec.machines) - 1):
            c = d.cond_prob[k][0]                     # state 0 = up
            up_starved_in_upstream_block = rec[k-1].sol.p0[:, Md[k-1].local_of_state == 0].sum()
            up_blocked_in_downstream_block = rec[k].sol.pN[Mu[k].local_of_state == 0, :].sum()
            up_starved_in_downstream_block = rec[k].sol.p_joint[Mu[k].n_local:, :].sum()
            up_blocked_in_upstream_block = rec[k-1].sol.p_joint[:, Md[k-1].n_local:].sum()
            print(f" M{k+1} up: DES free {c[0]:.4f} starved {c[1]:.4f} blocked {c[2]:.4f} both {c[3]:.4f} | "
                  f"starved: l(k-1) p0 {up_starved_in_upstream_block:.4f}, l(k) Mu-remote {up_starved_in_downstream_block:.4f} | "
                  f"blocked: l(k) pN {up_blocked_in_downstream_block:.4f}, l(k-1) Md-remote {up_blocked_in_upstream_block:.4f}")
            print(f"     P(down): DES {d.state_prob[k][1]:.4f}  l(k-1) {rec[k-1].sol.pi_d[Md[k-1].local_of_state==1].sum():.4f}  l(k) {rec[k].sol.pi_u[Mu[k].local_of_state==1].sum():.4f}")
