"""Record every two-machine block that the decomposition solves on the validation lines.

bbsolver.solve_block is wrapped while decompose_serial (suites 04, 05, 06) and
decompose_network (suites 08, 09, 10) run on the workbooks of validation/inputs. Every call is
stored with its arguments, including the explicit boundary rates psi of the decomposition.
Duplicates (same arrays to 12 digits) are kept once.

These blocks are the "decomposition" family of the bbsolver stress benchmark and ablation in the
twomachine-markov-engines repository (validation/bbsolver/stress/results/decomp_blocks.npz, same format).
That set (2 326 blocks) was captured with an earlier version of this code that also ran a serial
variant since removed; this script now gives the 1 324 blocks solved by the current code, a subset of
that set up to rounding (relative differences <= 5e-14).

Usage: python validation/capture_decomp_blocks.py
Writes validation/results/decomp_blocks.npz: array "<i>/<field>" for block i and each field
(source, mu_u, lam_u, mu_d, lam_d, N, psi_u, psi_d, operation_dependent, drift_tol).
"""
import glob
import hashlib
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "engines")]   # engines: bbsolver

import numpy as np

import bbsolver
from decomposition import decompose_network, decompose_serial
from io_excel import read_case

RES = os.path.join(HERE, "results")
SUITES = {"04_serial_cg": "serial", "05_three_machine": "serial", "06_erlang_cg_table8": "serial",
          "08_split_merge": "network", "09_split_merge_random": "network", "10_multimaterial": "network"}


def _key(arrs):
    h = hashlib.sha1()
    for a in arrs:
        h.update(np.round(np.asarray(a, float), 12).tobytes())
    return h.hexdigest()


def main():
    original = bbsolver.solve_block
    store, seen, current = [], set(), {"src": ""}

    def recorder(mu_u, lam_u, mu_d, lam_d, N, *, psi_u=None, psi_d=None, operation_dependent=True,
                 drift_tol=None, **kw):
        arrs = [mu_u, lam_u, mu_d, lam_d, [N]] + ([psi_u, psi_d] if psi_u is not None else [])
        k = _key(arrs)
        if k not in seen:
            seen.add(k)
            store.append(dict(source=current["src"], mu_u=np.array(mu_u, float), lam_u=np.array(lam_u, float),
                              mu_d=np.array(mu_d, float), lam_d=np.array(lam_d, float), N=float(N),
                              psi_u=None if psi_u is None else np.array(psi_u, float),
                              psi_d=None if psi_d is None else np.array(psi_d, float),
                              operation_dependent=operation_dependent, drift_tol=drift_tol))
        return original(mu_u, lam_u, mu_d, lam_d, N, psi_u=psi_u, psi_d=psi_d,
                        operation_dependent=operation_dependent, drift_tol=drift_tol, **kw)

    bbsolver.solve_block = recorder
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for suite, kind in SUITES.items():
                for path in sorted(glob.glob(os.path.join(ROOT, "validation", "inputs", suite, "*.xlsx"))):
                    spec, _ = read_case(path)
                    current["src"] = f"{suite}/{os.path.basename(path)}"
                    if kind == "serial":
                        decompose_serial(spec)
                    else:
                        decompose_network(spec, warn=False)
                    print(current["src"], len(store), flush=True)
    finally:
        bbsolver.solve_block = original
    os.makedirs(RES, exist_ok=True)
    # None means "bbsolver default": store the value actually used; absent psi is omitted
    arrays = {f"{i}/{k}": np.asarray(bbsolver.DRIFT_TOL if (k == "drift_tol" and v is None) else v)
              for i, b in enumerate(store) for k, v in b.items() if not (k.startswith("psi") and v is None)}
    np.savez_compressed(os.path.join(RES, "decomp_blocks.npz"), **arrays)
    print("unique blocks:", len(store))


if __name__ == "__main__":
    main()
