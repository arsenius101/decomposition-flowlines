import numpy as np
import pytest

from spec import (BufferSpec, LineSpec, MachineKind, MachineSpec, SimSettings,
                  generator_from_rates, serial_line, stationary_distribution)

TWO_STATE = ([1.0, 0.0], [[0, 0.01], [0.1, 0]])


def m(name, kind="general", mu=(1.0, 0.0), p=0.01, r=0.1):
    return MachineSpec(name, list(mu), [[0, p], [r, 0]], kind)


# --- MachineSpec ---------------------------------------------------------------
def test_generator_diagonal_recomputed():
    lam = generator_from_rates([[5.0, 0.2, 0.0], [0.01, 9.9, 0.1], [0.0, 0.02, -1.0]])
    np.testing.assert_allclose(lam.sum(axis=1), 0, atol=1e-15)
    np.testing.assert_allclose(np.diag(lam), [-0.2, -0.11, -0.02])


def test_negative_offdiagonal_rejected():
    with pytest.raises(ValueError, match="negative"):
        generator_from_rates([[0, -0.1], [0.1, 0]])


def test_two_state_stationary():
    mach = MachineSpec("M1", *TWO_STATE)
    # efficiency r/(p+r) of the two-state model
    assert mach.efficiency == pytest.approx(0.1 / 0.11, rel=1e-12)
    assert mach.avg_rate == pytest.approx(0.1 / 0.11, rel=1e-12)


def test_erlang_like_stationary():
    # cyclic chain 0->1->2->0: pi proportional to 1/exit rate
    rates = [0.5, 2.0, 1.0]
    R = np.zeros((3, 3))
    for i in range(3):
        R[i, (i + 1) % 3] = rates[i]
    pi = stationary_distribution(generator_from_rates(R))
    w = 1 / np.array(rates)
    np.testing.assert_allclose(pi, w / w.sum(), rtol=1e-12)


def test_machine_is_immutable():
    mach = MachineSpec("M1", *TWO_STATE)
    with pytest.raises(ValueError):
        mach.mu[0] = 3.0
    with pytest.raises(AttributeError):
        mach.name = "X"


@pytest.mark.parametrize("mu,lam,msg", [
    ([1.0, -0.1], [[0, 0.1], [0.1, 0]], "processing rates"),
    ([0.0, 0.0], [[0, 0.1], [0.1, 0]], "zero"),
    ([1.0, 0.0], [[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0]], "shape"),
    ([1.0, 0.0, 0.5], [[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0]], "irreducible"),
])
def test_machine_validation(mu, lam, msg):
    with pytest.raises(ValueError, match=msg):
        MachineSpec("M", mu, lam)


def test_single_state_machine_allowed():
    mach = MachineSpec("M", [1.0], [[0.0]])
    assert mach.n_states == 1 and mach.avg_rate == 1.0


def test_kind_parse():
    assert MachineKind.parse(" Split ") is MachineKind.SPLIT
    with pytest.raises(ValueError):
        MachineKind.parse("Assembly")


# --- BufferSpec / SimSettings --------------------------------------------------
@pytest.mark.parametrize("kw", [dict(N=0), dict(N=-1), dict(perc_up=0.0),
                                dict(perc_down=1.5), dict(upstream=1)])
def test_buffer_validation(kw):
    base = dict(name="B1", N=5, upstream=0, downstream=1)
    base.update(kw)
    with pytest.raises(ValueError):
        BufferSpec(**base)


def test_sim_defaults_match_protocol():
    s = SimSettings()
    assert (s.n_runs, s.duration, s.warmup) == (5, 1e6, 1e5)
    with pytest.raises(ValueError):
        SimSettings(warmup=2e6)


# --- LineSpec ------------------------------------------------------------------
def test_serial_line():
    line = serial_line([TWO_STATE] * 3, [5, 10])
    assert line.is_serial
    assert line.sources == [0] and line.sinks == [2]
    assert line.machine_order == [0, 1, 2]
    assert line.buffer_order == [0, 1]
    assert line.buffers_in(1) == [0] and line.buffers_out(1) == [1]


def split_merge(order=None):
    """M1 -> M2(split) -> {M3, M4} -> M5(merge) -> M6, buffers in the given `order`."""
    M = [m("M1"), m("M2", "split"), m("M3"), m("M4"), m("M5", "merge"), m("M6")]
    B = [("B1", 0, 1, 1.0, 1.0), ("B2", 1, 2, 0.4, 1.0), ("B3", 1, 3, 0.6, 1.0),
         ("B4", 2, 4, 1.0, 0.4), ("B5", 3, 4, 1.0, 0.6), ("B6", 4, 5, 1.0, 1.0)]
    if order:
        B = [B[k] for k in order]
    B = [BufferSpec(n, 5, u, d, pu, pd) for n, u, d, pu, pd in B]
    return LineSpec(M, B)


def test_split_merge_topology():
    line = split_merge()
    assert not line.is_serial
    assert line.machine_order == [0, 1, 2, 3, 4, 5]
    assert line.buffers_out(1) == [1, 2]
    assert line.buffers_in(4) == [3, 4]


def test_buffer_order_is_topological_whatever_the_input_order():
    line = split_merge(order=[5, 3, 0, 4, 2, 1])
    names = [line.buffers[j].name for j in line.buffer_order]
    pos = {n: k for k, n in enumerate(names)}
    for j, b in enumerate(line.buffers):
        for i in line.buffers_in(b.upstream):
            assert pos[line.buffers[i].name] < pos[b.name]


def test_fractions_must_sum_to_one():
    M = [m("M1", "split"), m("M2"), m("M3")]
    B = [BufferSpec("B1", 5, 0, 1, 0.5), BufferSpec("B2", 5, 0, 2, 0.4)]
    with pytest.raises(ValueError, match="perc_up"):
        LineSpec(M, B)


def test_general_with_two_outputs_rejected():
    M = [m("M1"), m("M2"), m("M3")]
    B = [BufferSpec("B1", 5, 0, 1, 0.5), BufferSpec("B2", 5, 0, 2, 0.5)]
    with pytest.raises(ValueError, match="Split/Merge"):
        LineSpec(M, B)


def test_merge_with_one_input_rejected():
    M = [m("M1"), m("M2", "merge")]
    with pytest.raises(ValueError, match="merge"):
        LineSpec(M, [BufferSpec("B1", 5, 0, 1)])


def test_cycle_rejected():
    M = [m("M1"), m("M2"), m("M3")]
    B = [BufferSpec("B1", 5, 0, 1), BufferSpec("B2", 5, 1, 2), BufferSpec("B3", 5, 2, 0)]
    with pytest.raises(ValueError, match="cycle"):
        LineSpec(M, B)


def test_disconnected_rejected():
    M = [m("M1"), m("M2"), m("M3"), m("M4")]
    B = [BufferSpec("B1", 5, 0, 1), BufferSpec("B2", 5, 2, 3)]
    with pytest.raises(ValueError, match="connected"):
        LineSpec(M, B)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        LineSpec([m("M1"), m("M1")], [BufferSpec("B1", 5, 0, 1)])
