"""Diagnostic (split/merge): probability of every remote state of every pseudo-machine
in its own block vs the boundary group that represents it in the source block (CG eq. 12/13
generalised to the sources of pseudo.network_sources). Usage: python notes/diag_network.py <case>"""
import os, sys, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "validation")]
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'engines'))   # bbsolver
import numpy as np
import cases
from decomposition import decompose_network
from pseudo import _boundary_groups

warnings.simplefilter("ignore", UserWarning)
name = sys.argv[1] if len(sys.argv) > 1 else "merge4"
spec = cases.suite_split_merge()[name]
r = decompose_network(spec)
for side, PMs in (("u", r.Mu), ("d", r.Md)):
    for b, pm in enumerate(PMs):
        if not pm.n_remote:
            continue
        own = r.blocks[b].sol.pi_u if side == "u" else r.blocks[b].sol.pi_d
        print(f"{side}-pm block B{b+1} (M{pm.machine+1}), scale {pm.scale:.4g}, sources "
              + ", ".join(f"{k}:B{bs+1}(conv {c:.3g})" for k, bs, c in zip(pm.kinds, pm.source_buffers, pm.conv)))
        for s, (kind, bs) in enumerate(zip(pm.kinds, pm.source_buffers)):
            opp = r.Md[bs] if kind == "starve" else r.Mu[bs]
            g = _boundary_groups(pm, opp, r.blocks[bs], s)
            src = np.zeros(pm.n_remote)
            for k in np.flatnonzero(g["group"] >= 0):
                src[g["group"][k]] += g["p"][k]
            for n in pm.remote_of_source(s):
                d = pm.describe()[pm.n_local + n]
                print(f"   {d:60s} own {own[pm.n_local+n]:.5f}  source {src[n]:.5f}  "
                      f"lam_SR {pm.local_to_remote[n]:.4g}")
print("P_blocks", np.round(r.P_blocks, 5), "TH", np.round(r.TH, 4))
