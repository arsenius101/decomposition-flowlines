# DES with joint distribution AND transition frequencies between configurations.
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
from des_adapter import simulate
from spec import SimSettings
from run_des_reference import CASES
if __name__ == "__main__":
    path = os.path.join(HERE, "des_trans.pkl")
    out = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    for name in sys.argv[1:]:
        t = time.time(); res = simulate(CASES[name], SimSettings(), record_joint=True); res.runs = None
        out[name] = res; pickle.dump(out, open(path, "wb"))
        print(f"{name}: P={res.P:.5f} keys={len(res.joint)} transitions={len(res.joint_trans)} ({time.time()-t:.0f}s)", flush=True)
