# DES (5 x 1e6, warm-up 1e5) on the serial benchmark cases with the joint distribution
# (state of every machine, class of every buffer). Output: notes/des_joint.pkl
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from des_adapter import simulate
from spec import SimSettings
from run_des_reference import CASES
if __name__ == "__main__":
    out = {}
    for name, spec in CASES.items():
        t = time.time()
        res = simulate(spec, SimSettings(), record_joint=True); res.runs = None
        out[name] = res
        print(f"{name}: P={res.P:.5f} mass={sum(res.joint.values()):.6f} keys={len(res.joint)} ({time.time()-t:.0f}s)", flush=True)
        pickle.dump(out, open(os.path.join(HERE, "des_joint.pkl"), "wb"))
