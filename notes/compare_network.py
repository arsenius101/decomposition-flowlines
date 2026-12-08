"""Split/merge suite: decompose_network vs the DES runs of validation/results/des/08_split_merge.json,
and serial regression (decompose_network == decompose_serial). Usage: python notes/compare_network.py"""
import json, os, sys, time, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "validation")]
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import cases
from decomposition import decompose_network, decompose_serial

warnings.simplefilter("ignore", UserWarning)
worst = 0.0
for suite in (cases.suite_serial_cg, cases.suite_three_machine, cases.suite_erlang):
    for name, spec in suite().items():
        a, b = decompose_serial(spec), decompose_network(spec)
        worst = max(worst, abs(a.P - b.P), np.max(np.abs(a.nbar - b.nbar)), abs(a.sweeps - b.sweeps))
print(f"serial regression: max |difference| = {worst:.1e}")
des = json.load(open(os.path.join(ROOT, "validation/results/des/08_split_merge.json")))["cases"]
for name, spec in cases.suite_split_merge().items():
    t = time.time()
    r = decompose_network(spec)
    d = des.get(name)
    N = np.array([B.N for B in spec.buffers])
    line = f"{name:13s} P={r.P:.5f} sweeps={r.sweeps:2d} conv={r.converged} spread/P={r.flow_spread / r.P:.1e} ({time.time() - t:.1f}s)"
    if d:
        th = np.array(d["flowrate"]); thc = np.array(d["flowrate_ci"])
        eth = (r.TH - th) / th * 100
        en = (r.nbar - np.array(d["nbar"])) / N * 100
        line += (f"\n{'':13s} P_DES={d['P']:.5f}+-{d['P_ci']:.5f} e(P)={(r.P - d['P']) / d['P'] * 100:+.3f}%"
                 f"  max|e(TH_m)|={np.max(np.abs(eth)):.3f}%  max|e(nbar)|/N={np.max(np.abs(en)):.2f}%"
                 f"  TH in CI {np.sum(np.abs(r.TH - th) <= thc)}/{th.size}")
        if len(sys.argv) > 1:
            line += f"\n   e(TH) {np.round(eth, 2)}\n   e(nb) {np.round(en, 2)}"
    print(line)
