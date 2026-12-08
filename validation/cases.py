"""Single source of every validation case (December 2026).

Each suite maps case name -> LineSpec. The same objects are written to the
input workbooks (make_inputs.py), simulated (run_des.py) and solved
(run_models.py), so the three always describe the same system.

Paper references:
  TG  = Tan & Gershwin, ORC-381-07 (2007), two-machine continuous block.
  CG  = Colledani & Gershwin, Ann. Oper. Res. (2011/2013), decomposition.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "engines")):   # engines: bbsolver
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from generators import ERLANG_CASES, erlang_case, serial_line_from_pr
from spec import generator_from_rates, serial_line


# --- serial lines ---------------------------------------------------------------------------
LEV_P = [0.0125, 0.005, 0.02, 0.01, 0.01]
LEV_R = [0.2, 0.05, 0.2, 0.1, 0.08]
LEV_N = [15, 20, 10, 15]
LEV_MU = {1: [1.111, 1.667, 1, 1.428, 1.25], 2: [1.25, 1.111, 1.667, 1, 1.428],
          3: [1.428, 1.25, 1.111, 1.667, 1], 4: [1, 1.428, 1.25, 1.111, 1.667],
          5: [1.667, 1, 1.428, 1.25, 1.111], 6: [2, 10, 3, 1, 5]}


def suite_serial_cg():
    out = {f"levantesi{c}": serial_line_from_pr(LEV_MU[c], LEV_P, LEV_R, LEV_N, name=f"Levantesi case {c}")
           for c in LEV_MU}
    mus = [1.13, 1.14, 1.15, 1.2, 1.25]
    out["sec8_line1"] = serial_line_from_pr(mus, [0.01] * 5, [0.5, 0.4, 0.3, 0.2, 0.1], [4] * 4, name="CG Sec.8 line 1")
    out["sec8_line2"] = serial_line_from_pr(mus, [0.01] * 5, [0.1, 0.2, 0.3, 0.4, 0.5], [4] * 4, name="CG Sec.8 line 2")
    return out


def suite_three_machine():
    return {"three_machine": serial_line_from_pr([1.0, 1.5, 1.15], [0.01, 0.012, 0.009],
                                                 [0.1, 0.12, 0.08], [5, 6], name="3M diagnostic")}


def suite_erlang():
    return {f"erlang{c}": erlang_case(c) for c in ERLANG_CASES}


def two_state(mu, p, r):
    """Machine with one up state (rate mu) and one down state: failure p, repair r."""
    return np.array([mu, 0.0]), generator_from_rates(np.array([[0, p], [r, 0]], float))


def network(machines, buffers, name):
    """machines: [(kind, (mu, lam))]; buffers: [(N, up, down, perc_up, perc_down)], 0-based."""
    from spec import BufferSpec, LineSpec, MachineSpec
    M = [MachineSpec(f"M{k + 1}", mu, lam, kind) for k, (kind, (mu, lam)) in enumerate(machines)]
    B = [BufferSpec(f"B{j + 1}", N, u, d, pu, pd) for j, (N, u, d, pu, pd) in enumerate(buffers)]
    return LineSpec(M, B, name=name)


def suite_split_merge():
    """Split/merge trees (pyDEScont semantics: fixed fractions perc_up / perc_down).

    split3, merge3      : smallest split and merge (3 machines).
    split4, merge4      : a general machine before the split / after the merge, so that a
                          pseudo-machine has a remote state of both kinds (upstream starvation
                          and blocking by a sibling branch).
    split3_ms           : split3 with a three-state splitter (partial speed state).
    tesi_system2        : Bolognesi-Laudi (2012) Sec. 4.6.2, System 2 (= tests/data/split_merge_tesi.xlsx,
                          aggregate fractions of the multi-material case).
    """
    G, S, Mg = "general", "split", "merge"
    out = {}
    out["split3"] = network([(S, two_state(1.0, 0.01, 0.10)), (G, two_state(0.7, 0.01, 0.08)),
                             (G, two_state(0.5, 0.02, 0.15))],
                            [(5, 0, 1, 0.6, 1), (8, 0, 2, 0.4, 1)], "split3")
    out["merge3"] = network([(G, two_state(0.8, 0.01, 0.10)), (G, two_state(0.4, 0.02, 0.10)),
                             (Mg, two_state(1.0, 0.01, 0.09))],
                            [(6, 0, 2, 1, 0.65), (4, 1, 2, 1, 0.35)], "merge3")
    out["split4"] = network([(G, two_state(1.2, 0.01, 0.10)), (S, two_state(1.0, 0.015, 0.12)),
                             (G, two_state(0.7, 0.01, 0.08)), (G, two_state(0.5, 0.02, 0.15))],
                            [(5, 0, 1, 1, 1), (6, 1, 2, 0.55, 1), (6, 1, 3, 0.45, 1)], "split4")
    out["merge4"] = network([(G, two_state(0.8, 0.01, 0.10)), (G, two_state(0.5, 0.02, 0.12)),
                             (Mg, two_state(1.1, 0.012, 0.09)), (G, two_state(1.0, 0.01, 0.10))],
                            [(5, 0, 2, 1, 0.6), (5, 1, 2, 1, 0.4), (6, 2, 3, 1, 1)], "merge4")
    ms = (np.array([1.0, 0.6, 0.0]),
          generator_from_rates(np.array([[0, .03, .008], [.06, 0, .01], [.09, .02, 0]], float)))
    out["split3_ms"] = network([(S, ms), (G, two_state(0.7, 0.01, 0.08)), (G, two_state(0.5, 0.02, 0.15))],
                               [(5, 0, 1, 0.6, 1), (8, 0, 2, 0.4, 1)], "split3 multistate")
    from io_excel import read_case
    tesi, _ = read_case(os.path.join(ROOT, "tests", "data", "split_merge_tesi.xlsx"))
    out["tesi_system2"] = tesi
    return out


def random_tree(rng, n_machines, name):
    """Random tree with pyDEScont semantics (seeded; ranges are a project choice, not from a paper).

    Machines are attached one at a time to an existing machine, downstream or upstream,
    keeping every machine general (<= 1 in, <= 1 out), split (<= 1 in, >= 2 out) or merge
    (>= 2 in, <= 1 out). Machines: two states (mu 0.6-1.5, failure 0.005-0.03, repair
    0.05-0.2) or, with probability 0.25, three states with a partial-speed state.
    Fractions 0.2-0.8 normalised; capacities 2-10.
    """
    edges = []
    nin, nout = [0], [0]
    while len(nin) < n_machines:
        k = int(rng.integers(len(nin)))
        new = len(nin)
        down = rng.random() < 0.6
        if down and nin[k] <= 1 and not (nin[k] >= 2 and nout[k] >= 1):
            edges.append((k, new)); nout[k] += 1; nin.append(1); nout.append(0)
        elif not down and nout[k] <= 1 and not (nout[k] >= 2 and nin[k] >= 1):
            edges.append((new, k)); nin[k] += 1; nin.append(0); nout.append(1)
    machines = []
    for k in range(n_machines):
        kind = "split" if nout[k] >= 2 else "merge" if nin[k] >= 2 else "general"
        mu = rng.uniform(0.6, 1.5)
        if rng.random() < 0.25:
            R = np.array([[0, rng.uniform(.01, .05), rng.uniform(.005, .02)],
                          [rng.uniform(.03, .1), 0, rng.uniform(.005, .02)],
                          [rng.uniform(.05, .2), rng.uniform(0, .05), 0]])
            machines.append((kind, (np.array([mu, mu * rng.uniform(.3, .8), 0.0]), generator_from_rates(R))))
        else:
            machines.append((kind, two_state(mu, rng.uniform(.005, .03), rng.uniform(.05, .2))))
    pu = {e: 1.0 for e in edges}
    pd = dict(pu)
    for k in range(n_machines):
        for which, key in ((pu, 0), (pd, 1)):
            es = [e for e in edges if e[key] == k]
            if len(es) > 1:
                w = rng.uniform(0.2, 0.8, len(es))
                for e, x in zip(es, w / w.sum()):
                    which[e] = float(x)
    buffers = [(float(rng.integers(2, 11)), u, d, pu[(u, d)], pd[(u, d)]) for u, d in edges]
    return network(machines, buffers, name)


def suite_split_merge_random():
    rng = np.random.default_rng(20261206)
    out = {}
    for c in range(12):
        n = int(rng.integers(5, 10))
        out[f"tree{c:02d}"] = random_tree(rng, n, f"random tree {c} ({n} machines)")
    return out


def suite_multimaterial():
    """Static multi-material lines (BL Secs. 4.2-4.3; spec.MaterialSpec).

    bl_example       : BL Sec. 4.5.2 (Tables 4.2-4.5): one separator, materials A (target)
                       and B; the text gives fractions 43 % / 57 % and the concentrations.
    tesi_system2_mm  : BL System 2 with the feeds I1, I2 and the matrices Q3, Q4 of the
                       'Flow' sheet of tests/data/split_merge_tesi.xlsx; target = the first
                       3 materials (BL Sec. 4.6.2). Its rounded Flow fractions agree within 1e-5.
    merge_eddy       : two feeds with different compositions -> merge (0.6 / 0.4) -> shredder
                       -> eddy-current separator (non-ferrous metals vs residue) -> product,
                       and the residue split 50/50 by a plain splitter (project case).
    """
    from spec import MaterialSpec
    G, S, Mg = "general", "split", "merge"
    out = {}
    bl = network([(G, two_state(1.0, .03, .101)), (S, two_state(1.3, .03, .101)),
                  (G, two_state(0.7, .01, .08)), (G, two_state(0.5, .01, .08))],
                 [(5, 0, 1, 1, 1), (4, 1, 2, 0.5, 1), (4, 1, 3, 0.5, 1)], "BL Sec. 4.5.2 example")
    out["bl_example"] = bl.with_materials(MaterialSpec(
        ("A", "B"), (True, False), {0: [0.2, 0.8]}, {1: [[0.95, 0.05], [0.3, 0.7]]}))
    from io_excel import read_case
    tesi, _ = read_case(os.path.join(ROOT, "tests", "data", "split_merge_tesi.xlsx"))
    I1 = [0.0413, 0.1866, 0.0381, 0.084, 0.65]
    I2 = [0.5, 0.3, 0.2, 0.0, 0.0]
    Q3 = [[.5, .4, .1], [.5, .35, .15], [.8, .12, .08], [.67, .16, .17], [.05, .4, .55]]
    Q4 = [[.9, .1], [.85, .15], [.92, .08], [.67, .33], [.05, .95]]
    mat = MaterialSpec(("E1", "E2", "E3", "E4", "E5"), (True, True, True, False, False),
                       {0: I1, 8: I2}, {2: Q3, 3: Q4})
    out["tesi_system2_mm"] = tesi.with_materials(mat, check_tol=1e-5)
    me = network([(G, two_state(0.9, .01, .10)), (G, two_state(0.7, .015, .12)),
                  (Mg, two_state(1.4, .01, .09)), (G, two_state(1.3, .02, .15)),
                  (S, two_state(1.2, .012, .10)), (G, two_state(0.6, .01, .08)),
                  (S, two_state(1.1, .01, .10)), (G, two_state(0.6, .02, .12)),
                  (G, two_state(0.6, .02, .12))],
                 [(6, 0, 2, 1, 0.6), (5, 1, 2, 1, 0.4), (8, 2, 3, 1, 1), (6, 3, 4, 1, 1),
                  (5, 4, 5, 0.5, 1), (6, 4, 6, 0.5, 1), (4, 6, 7, 0.5, 1), (4, 6, 8, 0.5, 1)],
                 "merge + eddy-current separator + plain splitter")
    out["merge_eddy"] = me.with_materials(MaterialSpec(
        ("Al", "Cu", "plastic", "glass"), (True, True, False, False),
        {0: [0.25, 0.05, 0.50, 0.20], 1: [0.10, 0.15, 0.30, 0.45]},
        {4: [[.92, .08], [.85, .15], [.04, .96], [.02, .98]]}))
    return out


SUITES = {
    "04_serial_cg": suite_serial_cg,
    "05_three_machine": suite_three_machine,
    "06_erlang_cg_table8": suite_erlang,
    "08_split_merge": suite_split_merge,
    "09_split_merge_random": suite_split_merge_random,
    "10_multimaterial": suite_multimaterial,
}
