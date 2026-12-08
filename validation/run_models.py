"""Solve every validation case with the analytical models and compare with the DES and the papers.

Reads the workbooks of validation/inputs (io_excel.read_case), the DES results of
validation/results/des/*.json and the paper values below. Writes one CSV per suite and
validation/results/RESULTS.md (all tables).

Usage: python validation/run_models.py
Error metrics (project definition): eP = (P_X - P_sim) / P_sim * 100,
                                    en = max_k |nbar_X,k - nbar_sim,k| / N_k * 100.
"""
import csv
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "engines")]   # engines: bbsolver (used by pseudo)

import numpy as np

from decomposition import decompose_serial
from generators import ERLANG_PAPER
from io_excel import read_case
import cases

RES = os.path.join(HERE, "results")


def _json(path):
    with open(path) as fh:
        return json.load(fh)


SERIAL_REF = _json(os.path.join(os.path.dirname(HERE), "tests", "data", "des_reference_serial.json"))["cases"]
# Values printed in CG Table 2 / Table 3 (Levantesi cases): LMT method and the paper's own simulation.
LEV_PAPER = {"levantesi1": (0.859, 0.857), "levantesi2": (0.858, 0.8582), "levantesi3": (0.861, 0.8573),
             "levantesi4": (0.899, 0.8938), "levantesi5": (0.888, 0.8748), "levantesi6": (0.898, 0.8978)}


def load(suite):
    return read_case_all(suite), des(suite)


def read_case_all(suite):
    return {n: read_case(os.path.join(HERE, "inputs", suite, f"{n}.xlsx"))[0] for n in cases.SUITES[suite]()}


def des(suite):
    p = os.path.join(RES, "des", f"{suite}.json")
    return _json(p)["cases"] if os.path.exists(p) else {}


def f(x, d=5):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_csv(name, rows):
    with open(os.path.join(RES, f"{name}.csv"), "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader(); w.writerows(rows)


def md_table(rows, cols=None):
    cols = cols or list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def serial(suite, paper):
    specs, D = load(suite)
    rows, ranges = [], []
    for n, spec in specs.items():
        N = np.array([b.N for b in spec.buffers]); d = D.get(n)
        res = decompose_serial(spec)
        r = dict(case=n, input=f"inputs/{suite}/{n}.xlsx", P=f(res.P),
                 nbar=" ".join(f"{x:.3f}" for x in res.nbar), sweeps=res.sweeps,
                 flow_spread=f"{res.flow_spread:.1e}")
        if d:
            r.update(P_DES=f(d["P"]), P_DES_ci=f(d["P_ci"]),
                     nbar_DES=" ".join(f"{x:.3f}" for x in d["nbar"]),
                     eP_pct=f(100 * (res.P - d["P"]) / d["P"], 3),
                     en_max_pct=f(np.abs(100 * (res.nbar - np.array(d["nbar"])) / N).max(), 3))
        p = paper(n)
        if p:
            r.update(P_CG=f(p["P"]), nbar_CG=" ".join(f"{x:.3f}" for x in p["nbar"]))
            if d:
                r.update(eP_CG_pct=f(100 * (p["P"] - d["P"]) / d["P"], 3),
                         en_max_CG_pct=f(np.abs(100 * (np.array(p["nbar"]) - np.array(d["nbar"])) / N).max(), 3))
        if n in LEV_PAPER:
            r.update(P_LMT=f(LEV_PAPER[n][0]), P_sim_paper=f(LEV_PAPER[n][1]))
        rows.append(r)
        if d:
            ranges.append(dict(case=n, P_blocks=" ".join(f"{x:.5f}" for x in res.P_blocks),
                               block_spread_pct=f(100 * (res.P_blocks.max() - res.P_blocks.min()) / d["P"], 3),
                               DES_CI_pct=f(100 * d["P_ci"] / d["P"], 3),
                               eP_min_block_pct=f(100 * (res.P_blocks.min() - d["P"]) / d["P"], 3),
                               eP_max_block_pct=f(100 * (res.P_blocks.max() - d["P"]) / d["P"], 3)))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    return rows, ranges


def split_merge(suite="08_split_merge"):
    """decompose_network (adopted: dominant-cause transitions) and the exclusive-causes variant vs DES."""
    from decomposition import decompose_network
    specs, ref = load(suite)
    rows = []
    for n, spec in specs.items():
        d = ref.get(n)
        Ns = np.array([B.N for B in spec.buffers])
        for variant, cross in (("dominant", True), ("exclusive", False)):
            r = decompose_network(spec, cross_sources=cross, warn=False)
            row = dict(case=n, variant=variant, machines=len(spec.machines), P=f(r.P))
            if d:
                th = np.array(d["flowrate"])
                row.update(P_DES=f(d["P"]), P_DES_ci=f(d["P_ci"]),
                           eP_pct=f((r.P - d["P"]) / d["P"] * 100, 3),
                           eTH_max_pct=f(np.max(np.abs(r.TH - th) / th) * 100, 3),
                           en_max_pct=f(np.max(np.abs(r.nbar - np.array(d["nbar"])) / Ns) * 100, 2))
            row.update(sweeps=r.sweeps, spread_over_P=f"{r.flow_spread / r.P:.1e}")
            rows.append(row)
    return rows


def multimaterial(suite="10_multimaterial"):
    """Material KPIs at the output machines: decompose_network vs DES (spec.material_kpis)."""
    from decomposition import decompose_network
    specs, ref = load(suite)
    rows = []
    for n, spec in specs.items():
        r = decompose_network(spec, warn=False)
        k = r.kpis
        d = ref.get(n, {}).get("materials")
        for s_, out in enumerate(k.outputs):
            row = dict(case=n, output=out, flow=f(k.out_flow[s_]), grade=f(k.out_grade[s_], 4),
                       target_recovery=f(k.out_target_recovery[s_], 4),
                       purity=" / ".join(f"{x:.4f}" for x in k.out_purity[s_]),
                       recovery=" / ".join("-" if not np.isfinite(x) else f"{x:.4f}" for x in k.out_recovery[s_]))
            if d:
                fd = np.array(d["out_flow_mat"][s_])
                pos = fd > 1e-12
                row.update(eflow_mat_max_pct=f(np.max(np.abs(k.out_flow_mat[s_][pos] - fd[pos]) / fd[pos]) * 100, 3),
                           recovery_DES=" / ".join("-" if x is None or not np.isfinite(x) else f"{x:.4f}"
                                                   for x in d["out_recovery"][s_]))
            rows.append(row)
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    md = ["# Validation results (generated by validation/run_models.py)", ""]

    def section(title, name, rows, cols=None):
        if not rows:
            return
        write_csv(name, rows)
        md.extend([f"## {title}", "", f"CSV: `results/{name}.csv`", "", md_table(rows, cols), ""])

    def cg_paper(n):
        x = SERIAL_REF.get(n)
        return dict(P=x["cg_P"], nbar=x["cg_nbar"]) if x else None
    rows, ranges = serial("04_serial_cg", cg_paper)
    cols = ["case", "P", "P_DES", "P_DES_ci", "P_CG", "P_LMT", "P_sim_paper", "eP_pct", "eP_CG_pct",
            "en_max_pct", "en_max_CG_pct", "sweeps", "flow_spread"]
    section("4a. Serial decomposition vs DES and CG (Levantesi 1-6, CG Sec. 8)", "04_serial_cg", rows, cols)
    section("4b. Throughput of every building block vs DES", "04_serial_cg_block_ranges", ranges)
    rows, _ = serial("05_three_machine", lambda n: None)
    section("5. Three-machine diagnostic line", "05_three_machine", rows,
            ["case", "P", "P_DES", "P_DES_ci", "eP_pct", "nbar", "nbar_DES", "en_max_pct", "sweeps", "flow_spread"])

    def erl(n):
        c = int(n.replace("erlang", "")); p = ERLANG_PAPER[c]["cg"]
        return dict(P=p[0], nbar=list(p[1:]))
    rows, _ = serial("06_erlang_cg_table8", erl)
    for r in rows:
        c = int(r["case"].replace("erlang", "")); s = ERLANG_PAPER[c]["sim"]
        r["P_sim_paper"] = f(s[0]); r["nbar_sim_paper"] = " ".join(f"{x:.3f}" for x in s[1:])
    section("6. Erlang lines, CG Table 8", "06_erlang_cg_table8", rows,
            ["case", "P", "P_CG", "P_sim_paper", "P_DES", "P_DES_ci", "eP_pct", "eP_CG_pct",
             "nbar", "nbar_CG", "nbar_sim_paper", "nbar_DES", "en_max_pct", "en_max_CG_pct", "sweeps", "flow_spread"])
    section("8. Split/merge trees vs DES (decompose_network)", "08_split_merge", split_merge())
    section("9. Random split/merge trees vs DES (decompose_network)", "09_split_merge_random",
            split_merge("09_split_merge_random"))
    section("10. Static multi-material: KPIs at the outputs, decompose_network vs DES", "10_multimaterial",
            multimaterial())
    with open(os.path.join(RES, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
