"""Run the DES on the validation workbooks and store the results as JSON.

The DES reads the same workbook that is in validation/inputs (io_excel.read_case -> LineSpec ->
des_adapter.simulate -> des/pyDEScont.py). Protocol: 5 runs x 1e6, warm-up 1e5, seed 1010.

Usage: python validation/run_des.py <suite> [<suite> ...]
       python validation/run_des.py --import-notes   # convert the stored runs of notes/*.pkl
Output: validation/results/des/<suite>.json
"""
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np

import cases
from des_adapter import _half_width, simulate
from io_excel import read_case

SELECTION = {  # suite -> cases simulated (None = all)
    "04_serial_cg": None,
    "05_three_machine": None,
    "06_erlang_cg_table8": None,
    "08_split_merge": None,
    "09_split_merge_random": None,
    "10_multimaterial": None,
}


def summary(res, source):
    return dict(P=float(res.P), P_ci=float(res.P_ci),
                nbar=[float(x) for x in np.atleast_1d(res.nbar)],
                nbar_ci=[float(x) for x in np.atleast_1d(res.nbar_ci)],
                flowrate=[float(x) for x in res.flowrate],
                flowrate_ci=[float(x) for x in _half_width(np.array([r["avg_flowrate"] for r in res.runs]))],
                source=source, **_kpi_summary(res))


def _kpi_summary(res):
    """Material KPIs at the output machines (lines with materials only)."""
    k = res.kpis
    if k is None:
        return {}
    L = lambda a: np.asarray(a, dtype=float).tolist()
    return dict(materials=dict(
        names=list(k.names), target=list(k.target), outputs=list(k.outputs), feed=L(k.feed),
        out_flow_mat=L(k.out_flow_mat), out_flow_mat_ci=L(res.kpis_ci["out_flow_mat"]),
        out_purity=L(k.out_purity), out_recovery=L(k.out_recovery),
        out_recovery_ci=L(res.kpis_ci["out_recovery"]), out_grade=L(k.out_grade),
        out_target_recovery=L(k.out_target_recovery), closure=L(k.closure)))


def out_path(suite):
    return os.path.join(HERE, "results", "des", f"{suite}.json")


def save(suite, data):
    doc = dict(protocol="pyDEScont (ported + bug fixes), 5 runs x 1e6, warm-up 1e5, seed 1010, 95% Student-t half-widths",
               cases=data)
    with open(out_path(suite), "w") as f:
        json.dump(doc, f, indent=1)


def run(suite):
    names = SELECTION[suite] or list(getattr(cases, "SUITES")[suite]())
    data = {}
    for name in names:
        t = time.time()
        spec, sim = read_case(os.path.join(HERE, "inputs", suite, f"{name}.xlsx"))
        data[name] = summary(simulate(spec, sim), f"run_des.py on inputs/{suite}/{name}.xlsx")
        print(f"{suite}/{name}: P={data[name]['P']:.5f} ({time.time() - t:.0f}s)", flush=True)
        save(suite, data)


def import_notes():
    """Runs made during the research phase with the same protocol, seed and LineSpec."""
    notes = os.path.join(os.path.dirname(HERE), "notes")
    ref = pickle.load(open(os.path.join(notes, "des_reference.pkl"), "rb"))
    save("04_serial_cg", {k: summary(v, "notes/run_des_reference.py (same LineSpec, protocol, seed)")
                          for k, v in ref.items()})
    tm = pickle.load(open(os.path.join(notes, "three_machine_des_v2.pkl"), "rb"))
    save("05_three_machine", {"three_machine": summary(tm, "notes/three_machine.py (same LineSpec, protocol, seed)")})


if __name__ == "__main__":
    if sys.argv[1:] == ["--import-notes"]:
        import_notes()
    else:
        for s in sys.argv[1:]:
            run(s)
