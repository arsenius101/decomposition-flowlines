"""Write every validation case as a pyDEScont workbook (io_excel format) and check the round trip.

Usage: python validation/make_inputs.py
Output: validation/inputs/<suite>/<case>.xlsx and validation/inputs/INDEX.csv
"""
import csv
import os

from cases import SUITES
from io_excel import read_case, write_des_input
from spec import SimSettings

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sim = SimSettings()  # 5 runs x 1e6, warm-up 1e5 (written as duration/10)
    rows = []
    for suite, make in SUITES.items():
        folder = os.path.join(HERE, "inputs", suite)
        os.makedirs(folder, exist_ok=True)
        for name, spec in make().items():
            path = write_des_input(spec, os.path.join(folder, f"{name}.xlsx"), sim)
            back, s = read_case(path)
            for a, b in zip(spec.machines, back.machines):
                assert a.mu.shape == b.mu.shape and abs(a.mu - b.mu).max() < 1e-12
                assert abs(a.lam - b.lam).max() < 1e-12
            for a, b in zip(spec.buffers, back.buffers):
                assert a.N == b.N
            rows.append(dict(suite=suite, case=name, file=os.path.relpath(path, HERE), description=spec.name,
                             machines=len(spec.machines),
                             states=" ".join(str(m.n_states) for m in spec.machines),
                             capacities=" ".join(f"{b.N:g}" for b in spec.buffers)))
    with open(os.path.join(HERE, "inputs", "INDEX.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} workbooks written and read back")


if __name__ == "__main__":
    main()
