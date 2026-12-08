# Runs the DES (5 x 1e6, warm-up 1e5) on the serial benchmark cases of CG and
# stores the results (including per-state diagnostics) in notes/des_reference.pkl.
import os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
from des_adapter import simulate
from spec import SimSettings
from generators import serial_line_from_pr

p = [0.0125, 0.005, 0.02, 0.01, 0.01]; r = [0.2, 0.05, 0.2, 0.1, 0.08]; N = [15, 20, 10, 15]
MU = {1: [1.111, 1.667, 1, 1.428, 1.25], 2: [1.25, 1.111, 1.667, 1, 1.428], 3: [1.428, 1.25, 1.111, 1.667, 1],
      4: [1, 1.428, 1.25, 1.111, 1.667], 5: [1.667, 1, 1.428, 1.25, 1.111], 6: [2, 10, 3, 1, 5]}
CASES = {f"levantesi{c}": serial_line_from_pr(MU[c], p, r, N) for c in MU}
CASES["sec8_line1"] = serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01] * 5, [0.5, 0.4, 0.3, 0.2, 0.1], [4] * 4)
CASES["sec8_line2"] = serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01] * 5, [0.1, 0.2, 0.3, 0.4, 0.5], [4] * 4)

if __name__ == "__main__":
    out = {}
    for name, spec in CASES.items():
        t = time.time()
        res = simulate(spec, SimSettings())
        res.runs = None
        out[name] = res
        print(f"{name}: P={res.P:.5f}±{res.P_ci:.5f} nbar={np.round(res.nbar, 4)} ±{np.round(res.nbar_ci, 4)} ({time.time()-t:.0f}s)", flush=True)
    with open(os.path.join(os.path.dirname(__file__), "des_reference.pkl"), "wb") as f:
        pickle.dump(out, f)
