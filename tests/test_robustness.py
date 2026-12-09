"""Regression tests of the defects found by the robustness study (REPORT of 9 Dec 2026).

D1  large buffers: round-off of a vanishing boundary probability gave a negative rate
D2  trees: speeds equal up to round-off created a fictitious remote state
D3  trees: a state lookup ignored the source, so results depended on the numbering
Exact oracle used for the zero buffer: all machines move together at the speed of the slowest
and only one can be down at a time, so (two-state operation-dependent machines)
    P = v / (1 + sum_m (p_m * v * c_m / mu_m) / r_m),   v = min_m mu_m / c_m
(derived in the study, not from CG; c_m = flow coefficient of machine m).
"""
import numpy as np
import pytest

from decomposition import decompose_network, decompose_serial, flow_coefficients
from io_excel import read_case
from pseudo import SpeedTable, PseudoMachineError, _nonneg
from spec import BufferSpec, LineSpec, MachineSpec, generator_from_rates
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def machine(name, mu, R, kind="general"):
    mu = np.atleast_1d(np.asarray(mu, float))
    return MachineSpec(name, mu, generator_from_rates(np.asarray(R, float).reshape(mu.size, mu.size)), kind)


def two(name, mu, p, r, kind="general"):
    return machine(name, [mu, 0.0], [[0, p], [r, 0]], kind)


def three(name, mu, p, r, kind="general"):
    """up, degraded (half speed), down."""
    return machine(name, [mu, 0.5 * mu, 0.0], [[0, p, 0.5 * p], [r, 0, p], [r, 0, 0]], kind)


def tree(make, N, fracs=(0.3, 0.7)):
    """M0 -> M1 (split) -> M2, M3 ; M4 -> M3 (merge). Speeds proportional to the flow coefficients."""
    edges = [(0, 1, 1.0, 1.0), (1, 2, fracs[0], 1.0), (1, 3, fracs[1], 0.5), (4, 3, 1.0, 0.5)]
    kinds = ["general", "split", "general", "merge", "general"]
    bufs = [BufferSpec(f"B{i+1}", N, u, d, pu, pd) for i, (u, d, pu, pd) in enumerate(edges)]
    proto = LineSpec([two(f"M{k}", 1.0, 0.01, 0.1, kinds[k]) for k in range(5)], bufs)
    c, _ = flow_coefficients(proto)
    ms = [make(f"M{k}", c[k] * (1.0 + 0.0 * k), 0.01 * (k + 1), 0.1 * (1 + k / 4), kinds[k]) for k in range(5)]
    return LineSpec(ms, bufs)


def zero_buffer_P(spec):
    c, _ = flow_coefficients(spec)
    v = min(m.mu[0] / c[k] for k, m in enumerate(spec.machines))
    return v / (1 + sum((m.lam[0, 1] * v * c[k] / m.mu[0]) / m.lam[1, 0] for k, m in enumerate(spec.machines)))


def renumbered(spec, perm_m, perm_b):
    inv = np.argsort(perm_m)
    ms = [spec.machines[i] for i in perm_m]
    bs = [BufferSpec(spec.buffers[j].name, spec.buffers[j].N, int(inv[spec.buffers[j].upstream]),
                     int(inv[spec.buffers[j].downstream]), spec.buffers[j].perc_up, spec.buffers[j].perc_down)
          for j in perm_b]
    return LineSpec(ms, bs)


# --------------------------------------------------------------------------- D1
def test_large_buffers_do_not_raise():
    """Levantesi 6 with N x10 raised 'negative off-diagonal rate' (round-off of -1e-21)."""
    spec, _ = read_case(os.path.join(ROOT, "validation", "inputs", "04_serial_cg", "levantesi6.xlsx"))
    big = LineSpec(spec.machines, [BufferSpec(b.name, 10 * b.N, b.upstream, b.downstream) for b in spec.buffers])
    r = decompose_serial(big)
    bound = min(m.avg_rate for m in spec.machines)
    assert r.converged and r.P == pytest.approx(bound, rel=5e-3)
    assert r.rounded_to_zero >= 0


def test_negative_beyond_tolerance_is_an_error():
    """Only round-off is accepted: a clearly negative value is never clipped."""
    class PM:
        side, buffer = "u", 0
    x, n = _nonneg(np.array([-1e-15, 0.2]), 1.0, "entry frequency", PM)
    assert n == 1 and np.all(x >= 0)
    with pytest.raises(PseudoMachineError):
        _nonneg(np.array([-1e-3, 0.2]), 1.0, "entry frequency", PM)


# --------------------------------------------------------------------------- D2
def test_speed_table_merges_roundoff_only():
    t = SpeedTable()
    a = t([0.1 * 3, 0.3, 1.0, 0.0])
    assert a[0] == a[1] and a[2] == 1.0 and a[3] == 0.0
    assert t([0.3 * (1 + 1e-6)])[0] != a[0]          # a real difference is kept


def split_tree_speeds_equal_up_to_roundoff(N=None):
    """random_system(60051, "tree") of the study: M3 and M4 have the same speed, reached by
    different products (fractions 0.297.. and 0.702..); a rate of 1e-16 apart made a remote state."""
    d = [(0, 1, 0.2974854490377548, 2.8879120058492753), (0, 2, 0.7025145509622451, 3.9273516119582097),
         (2, 3, 1.0, 2.293684484899058)]
    mus = [1.1912517395988456, 0.35438005867156913, 0.8368716809272764, 0.8368716809272764]
    p = [0.04469801443830576, 0.04247972081098376, 0.006430826558337745, 0.020587410660429902]
    r = [0.28651738168174806, 0.1509167084744787, 0.06677692759274456, 0.24976686197856393]
    kinds = ["split", "general", "general", "general"]
    ms = [two(f"M{k}", mus[k], p[k], r[k], kinds[k]) for k in range(4)]
    bs = [BufferSpec(f"B{i+1}", N or n, u, dn, pu, 1.0) for i, (u, dn, pu, n) in enumerate(d)]
    return LineSpec(ms, bs)


def test_tree_zero_buffer_matches_exact_limit():
    spec = split_tree_speeds_equal_up_to_roundoff(N=1e-5)
    r = decompose_network(spec)
    assert r.P == pytest.approx(zero_buffer_P(spec), rel=1e-4)


def test_tree_result_independent_of_speed_roundoff():
    """Before the fix: P = 0.85824 as given, 0.84698 with speeds perturbed by 1e-9 (relative)."""
    spec = split_tree_speeds_equal_up_to_roundoff()
    rng = np.random.default_rng(1)
    pert = LineSpec([MachineSpec(m.name, m.mu * (1 + 1e-9 * rng.uniform(-1, 1)), m.lam, m.kind)
                     for m in spec.machines], spec.buffers)
    a, b = decompose_network(spec), decompose_network(pert)
    assert a.P == pytest.approx(b.P, rel=1e-6)


# --------------------------------------------------------------------------- D3
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_renumbering_invariance_multistate_tree(seed):
    spec = tree(lambda *a: three(*a), 6.0)
    load = [1.0, 1.3, 0.8, 1.1, 0.9]          # unbalanced: remote states from several sources
    spec = LineSpec([MachineSpec(m.name, m.mu * load[k], m.lam, m.kind) for k, m in enumerate(spec.machines)],
                    spec.buffers)
    rng = np.random.default_rng(seed)
    pm, pb = rng.permutation(5), rng.permutation(4)
    a = decompose_network(spec)
    b = decompose_network(renumbered(spec, pm, pb))
    th = np.empty(5); th[pm] = b.TH
    nb = np.empty(4); nb[pb] = b.nbar
    assert np.allclose(th, a.TH, rtol=1e-6)
    assert np.allclose(nb, a.nbar, atol=1e-4)
