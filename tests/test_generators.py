"""Tests of generators.py: Erlang cases of CG Tables 7-8."""
import sys
import numpy as np
import pytest

from generators import (ERLANG_CASES, erlang_case, erlang_machine,
                        write_erlang_cases)
from io_excel import read_line_spec


def test_erlang_machine_moments():
    mu, R = erlang_machine(3, 0.005, 3, 0.02, 1.12)
    assert list(mu) == [1.12] * 3 + [0.0] * 3
    # last down state returns to state 1 with rate r
    assert R[5, 0] == 0.02 and R[2, 3] == 0.005


@pytest.mark.parametrize("u,p,d,r,mu,e,P", [
    (2, 0.01, 2, 0.4, 1.0, 0.975, 0.975),      # Table 7, M1
    (1, 0.02, 3, 0.35, 1.1, 0.853, 0.939),     # Table 7, M2
    (3, 0.005, 3, 0.02, 1.12, 0.8, 0.896),     # Table 7, 3-A
    (3, 0.01, 3, 0.02, 1.12, 0.667, 0.746),    # 3-B
    (3, 0.005, 3, 0.1, 1.12, 0.952, 1.066),    # 3-C (e = 0.952 as in the paper)
    (3, 0.01, 3, 0.1, 1.12, 0.909, 1.018),     # 3-D
])
def test_table7_isolation_efficiency(u, p, d, r, mu, e, P):
    from spec import MachineSpec
    m = MachineSpec("M1", *erlang_machine(u, p, d, r, mu))
    assert m.efficiency == pytest.approx(e, abs=1e-3)
    assert m.avg_rate == pytest.approx(P, abs=2e-3)


def test_workbooks_roundtrip(tmp_path):
    files = write_erlang_cases(tmp_path)
    for c, f in zip(ERLANG_CASES, files):
        a, b = erlang_case(c), read_line_spec(f)
        assert [x.N for x in a.buffers] == [x.N for x in b.buffers]
        for ma, mb in zip(a.machines, b.machines):
            assert np.allclose(ma.mu, mb.mu)
            off = ~np.eye(len(ma.mu), dtype=bool)
            assert np.allclose(ma.lam[off], mb.lam[off])


def test_workbooks_readable_by_des_reader(tmp_path):
    """The DES reader (des/lib/sysdef) sees the same TM: no -1 entries."""
    from lib.sysdef import System
    for c, f in zip(ERLANG_CASES, write_erlang_cases(tmp_path)):
        des = System(str(f))
        spec = erlang_case(c)
        for srv, m in zip(des.M, spec.machines):
            tm = np.asarray(srv.TM, dtype=float)
            off = ~np.eye(len(m.mu), dtype=bool)
            assert np.all(tm[off] >= 0), f"case {c}: negative entry in DES TM"
            assert np.allclose(tm[off], m.lam[off])
