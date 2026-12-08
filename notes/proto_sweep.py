# PROTOTYPE (not a project module): serial sweep used to diagnose the negative rates of eq. 24/52.
import sys, warnings, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from pseudo import build_serial, coherence, local_to_remote_rates, block_psi, refresh_from_neighbour, PseudoMachineWarning
from bbsolver import solve_block
from generators import serial_line_from_pr

def solve(pu, pd, N, mode):
    psu, psd = block_psi(pu, pd, mode)
    return solve_block(pu.mu, pu.rates(), pd.mu, pd.rates(), N, psi_u=psu, psi_d=psd, warn=False)

def run(spec, mode="uniform", tol=1e-6, maxit=200, verbose=False):
    Mu, Md = build_serial(spec)
    B = len(spec.buffers); Ns = [b.N for b in spec.buffers]
    sol = [solve(Mu[b], Md[b], Ns[b], mode) for b in range(B)]
    nneg = 0; minrate = np.inf
    for it in range(1, maxit + 1):
        for b in range(1, B):
            refresh_from_neighbour(Mu[b], Mu[b-1])
            pl, pr = coherence(Mu[b], Mu[b-1], Md[b-1], sol[b-1])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                r = local_to_remote_rates(Mu[b], pl, pr)
            nneg += len(w); minrate = min(minrate, r.min())
            Mu[b].set_local_to_remote(r)
            sol[b] = solve(Mu[b], Md[b], Ns[b], mode)
        for b in range(B-2, -1, -1):
            refresh_from_neighbour(Md[b], Md[b+1])
            pl, pr = coherence(Md[b], Md[b+1], Mu[b+1], sol[b+1])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                r = local_to_remote_rates(Md[b], pl, pr)
            nneg += len(w); minrate = min(minrate, r.min())
            Md[b].set_local_to_remote(r)
            sol[b] = solve(Mu[b], Md[b], Ns[b], mode)
        P = np.array([s.PR for s in sol])
        if verbose: print(it, P)
        if np.ptp(P) < tol: break
    return it, P, [s.nbar for s in sol], nneg, minrate

if __name__ == "__main__":
    p = [0.0125, 0.005, 0.02, 0.01, 0.01]; r = [0.2, 0.05, 0.2, 0.1, 0.08]; N = [15, 20, 10, 15]
    MU = {1: [1.111, 1.667, 1, 1.428, 1.25], 2: [1.25, 1.111, 1.667, 1, 1.428],
          3: [1.428, 1.25, 1.111, 1.667, 1], 4: [1, 1.428, 1.25, 1.111, 1.667],
          5: [1.667, 1, 1.428, 1.25, 1.111], 6: [2, 10, 3, 1, 5]}
    PAPER = {1: (0.85809, [11.946, 18.618, 1.1042, 2.4878]), 2: (0.8603, [13.954, 15.1, 9.1302, 1.3258]),
             3: (0.8606, [14.345, 17.721, 5.1168, 12.173]), 4: (0.89852, [2.2772, 7.9159, 5.3552, 1.0629]),
             5: (0.88146, [14.645, 3.9722, 4.241, 7.3645]), 6: (0.89796, [14.652, 19.868, 9.7999, 0.21471])}
    mode = sys.argv[1] if len(sys.argv) > 1 else "uniform"
    for c in MU:
        spec = serial_line_from_pr(MU[c], p, r, N)
        try:
            it, P, nb, nneg, mr = run(spec, mode)
            print(f"case {c}: it={it:3d} P={P.mean():.5f} paper={PAPER[c][0]} dP={P.mean()-PAPER[c][0]:+.5f} "
                  f"nbar={np.round(nb,3)} paper={PAPER[c][1]} neg={nneg} minrate={mr:.3g}")
        except Exception as e:
            print(f"case {c}: {type(e).__name__}: {e}")
    for name, rr, Pp, nbp in (("sec8 line1", [0.5, 0.4, 0.3, 0.2, 0.1], 1.014, [2.8688, 2.4573, 1.3352, 0.7765]),
                              ("sec8 line2", [0.1, 0.2, 0.3, 0.4, 0.5], 0.985, [1.8937, 1.0998, 0.4183, 0.2051])):
        spec = serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01]*5, rr, [4]*4)
        try:
            it, P, nb, nneg, mr = run(spec, mode)
            print(f"{name}: it={it} P={P.mean():.5f} paper={Pp} nbar={np.round(nb,4)} paper={nbp} neg={nneg} minrate={mr:.3g}")
        except Exception as e:
            print(f"{name}: {type(e).__name__}: {e}")
