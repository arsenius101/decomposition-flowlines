# CG rows + boundary rule + entry-frequency local->remote rates on the serial benchmark cases.
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from three_machine_entry import decompose
from three_machine_rule import make_solver
from run_des_reference import CASES

PAPER = {"levantesi1": (0.85809, [11.946, 18.618, 1.1042, 2.4878]), "levantesi2": (0.8603, [13.954, 15.1, 9.1302, 1.3258]),
         "levantesi3": (0.8606, [14.345, 17.721, 5.1168, 12.173]), "levantesi4": (0.89852, [2.2772, 7.9159, 5.3552, 1.0629]),
         "levantesi5": (0.88146, [14.645, 3.9722, 4.241, 7.3645]), "levantesi6": (0.89796, [14.652, 19.868, 9.7999, 0.21471]),
         "sec8_line1": (1.014, [2.8688, 2.4573, 1.3352, 0.7765]), "sec8_line2": (0.985, [1.8937, 1.0998, 0.4183, 0.2051])}
if __name__ == "__main__":
    des = pickle.load(open(os.path.join(HERE, "des_reference.pkl"), "rb"))
    solve = make_solver(1e4)
    print("case | P blocks (min..max) | e(P) vs DES | e(P) CG vs DES | max e(nbar)/N ours | CG | its to 1e-8")
    for name, spec in CASES.items():
        t = time.time()
        Mu, Md, rec, h = decompose(solve, its=60, spec=spec)
        P = np.array(h[-1]); d = des[name]; N = np.array([b.N for b in spec.buffers])
        nb = np.array([r.sol.nbar for r in rec])
        conv = next((i + 1 for i in range(1, len(h)) if np.abs(h[i] - h[i-1]).max() < 1e-8), None)
        Pc, nbc = PAPER[name]
        print(f"{name} | {P.min():.5f}..{P.max():.5f} | {100*(P.mean()-d.P)/d.P:+.2f}% (CI {100*d.P_ci/d.P:.2f}) | "
              f"{100*(Pc-d.P)/d.P:+.2f}% | {np.abs(100*(nb-d.nbar)/N).max():.2f}% {np.round(100*(nb-d.nbar)/N,2)} | "
              f"{np.abs(100*(np.array(nbc)-d.nbar)/N).max():.2f}% | {conv} ({time.time()-t:.0f}s)")
