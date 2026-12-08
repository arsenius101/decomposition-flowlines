# PROTOTYPE (not a project module): measured remote rows, script 'measured'.
import sys, numpy as np, time
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from pseudo import build_serial, solve_pseudo_block, update_from_block
from generators import serial_line_from_pr

def run(spec, mode="uniform", tol=1e-8, maxit=200):
    Mu, Md = build_serial(spec); B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    rec = [solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False) for b in range(B)]
    gap = 0.0; mr = np.inf; hist = []
    for it in range(1, maxit + 1):
        for b in range(1, B):
            d = update_from_block(Mu[b], Mu[b-1], Md[b-1], rec[b-1])
            gap = max(gap, np.abs(d["balance_gap"]).max(initial=0)); mr = min(mr, d["min_rate"])
            rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False)
        for b in range(B-2, -1, -1):
            d = update_from_block(Md[b], Md[b+1], Mu[b+1], rec[b+1])
            gap = max(gap, np.abs(d["balance_gap"]).max(initial=0)); mr = min(mr, d["min_rate"])
            rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], mode, warn=False)
        P = np.array([r.sol.PR for r in rec]); hist.append(P)
        if np.ptp(P) < tol: break
    return it, P, [r.sol.nbar for r in rec], gap, mr, hist

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "uniform"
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
        t=time.time()
        try:
            it,P,nb,gap,mr,_ = run(spec, mode)
            print(f"{name}: it={it} ptp={np.ptp(P):.1e} P={P.mean():.5f} paper={Pp} err={100*(P.mean()-Pp)/Pp:+.3f}%  "
                  f"nbar={np.round(nb,4)} paper={nbp}  gap={gap:.1e} minrate={mr:.2e} t={time.time()-t:.1f}s")
        except Exception as e: print(name, type(e).__name__, str(e)[:200])
