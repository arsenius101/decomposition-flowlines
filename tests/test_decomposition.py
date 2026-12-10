"""Tests of decomposition.py (serial lines) against the DES reference.

Reference: tests/data/des_reference_serial.json (pyDEScont ported + bug fixes,
5 x 1e6, warm-up 1e5). "Done" criterion for the serial decomposition: accuracy
vs the DES (errors on P and nbar/N) and few sweeps. The spread of the block
throughputs (CG eq. 25) is reported, not tested against a threshold.
"""
import json

import numpy as np
import pytest

from tm_markov_engines.bbsolver import solve_block
from conftest import DATA
from decomposition import DecompositionWarning, decompose_serial
from generators import serial_line_from_pr
from spec import serial_line

REF = json.loads((DATA / "des_reference_serial.json").read_text())["cases"]
_p = [0.0125, 0.005, 0.02, 0.01, 0.01]; _r = [0.2, 0.05, 0.2, 0.1, 0.08]; _N = [15, 20, 10, 15]
_MU = {1: [1.111, 1.667, 1, 1.428, 1.25], 2: [1.25, 1.111, 1.667, 1, 1.428], 3: [1.428, 1.25, 1.111, 1.667, 1],
       4: [1, 1.428, 1.25, 1.111, 1.667], 5: [1.667, 1, 1.428, 1.25, 1.111], 6: [2, 10, 3, 1, 5]}
CASES = {f"levantesi{c}": serial_line_from_pr(_MU[c], _p, _r, _N) for c in _MU}
CASES["sec8_line1"] = serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01] * 5, [0.5, 0.4, 0.3, 0.2, 0.1], [4] * 4)
CASES["sec8_line2"] = serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01] * 5, [0.1, 0.2, 0.3, 0.4, 0.5], [4] * 4)


@pytest.fixture(scope="module")
def results():
    return {name: decompose_serial(spec) for name, spec in CASES.items()}


def errors(name, res):
    ref = REF[name]; N = np.array([b.N for b in CASES[name].buffers])
    eP = 100 * (res.P - ref["P"]) / ref["P"]
    en = np.abs(100 * (res.nbar - np.array(ref["nbar"])) / N).max()
    return eP, en


def test_two_machine_line_is_the_block():
    """No remote state: the decomposition is bbsolver itself."""
    mu1, l1 = np.array([1.2, 0.0]), np.array([[0, 0.01], [0.1, 0]])
    mu2, l2 = np.array([1.0, 0.0]), np.array([[0, 0.02], [0.15, 0]])
    res = decompose_serial(serial_line([(mu1, l1), (mu2, l2)], [7.0]))
    sol = solve_block(mu1, l1, mu2, l2, 7.0)
    assert res.P == pytest.approx(sol.PR, rel=1e-12)
    assert res.nbar[0] == pytest.approx(sol.nbar, rel=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_converges_fast_with_nonnegative_rates(results, name):
    res = results[name]
    assert res.converged and res.sweeps <= 10
    for pm in res.Mu + res.Md:
        assert np.all(pm.local_to_remote >= 0)


@pytest.mark.parametrize("name", list(CASES))
def test_accuracy_vs_des(results, name):
    """Measured accuracy of the adopted method (regression guard)."""
    eP, en = errors(name, results[name])
    assert abs(eP) <= 0.3                    # % of P; DES 95% half-width is 0.09-0.29 %
    assert en <= 2.0                         # % of N


def test_no_fixed_point_is_reported():
    with pytest.warns(DecompositionWarning, match="no fixed point"):
        res = decompose_serial(CASES["levantesi5"], max_sweeps=2)
    assert not res.converged


def test_split_merge_not_yet():
    from spec import BufferSpec, LineSpec, MachineSpec
    m = lambda n: MachineSpec(n, np.array([1.0, 0.0]), np.array([[-0.01, 0.01], [0.1, -0.1]]))
    with pytest.raises((NotImplementedError, ValueError)):
        spec = LineSpec([m("M1"), m("M2"), m("M3")],
                        [BufferSpec("B1", 5, 0, 1), BufferSpec("B2", 5, 0, 2)])
        decompose_serial(spec)
