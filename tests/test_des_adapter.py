"""Tests of des_adapter.py and of the ported DES (des/pyDEScont.py)."""
import numpy as np
import pytest

from tm_markov_engines.bbsolver import solve_block
from des_adapter import simulate
from generators import serial_line_from_pr
from spec import SimSettings, serial_line

SHORT = SimSettings(n_runs=2, duration=1e5, warmup=1e4)


def tg_example(mu_u, mu_d=1.0):
    """Example of TG Sec. 5-6: Mu with states {1, -1, D1, D-1, DQ}, Md with {1', 0'}; TG eqs. (49)-(50).
    Parameters p=0.005, r=0.15, p'=0.015, r'=0.15, g=0.01, h=0.2, rQ=0.15."""
    p, g, h, r, rQ = 0.005, 0.01, 0.20, 0.15, 0.15
    lam_u = [[0, g, p, 0, 0], [0, 0, 0, p, h], [r, 0, 0, 0, 0], [0, r, 0, 0, 0], [rQ, 0, 0, 0, 0]]
    return [mu_u, mu_u, 0, 0, 0], lam_u, [mu_d, 0], [[0, 0.015], [0.15, 0]]


@pytest.fixture(scope="module")
def levantesi1():
    p = [0.0125, 0.005, 0.02, 0.01, 0.01]; r = [0.2, 0.05, 0.2, 0.1, 0.08]
    spec = serial_line_from_pr([1.111, 1.667, 1, 1.428, 1.25], p, r, [15, 20, 10, 15])
    return spec, simulate(spec, SHORT)


def test_probabilities_are_consistent(levantesi1):
    """Bugfix (1)/(1b): state times sum to the simulated time; conditions add up."""
    spec, res = levantesi1
    for k in range(5):
        assert res.state_prob[k].sum() == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(res.cond_prob[k].sum(axis=1), res.state_prob[k], atol=1e-9)
        assert res.cond_flow[k].sum() == pytest.approx(res.flowrate[k], rel=1e-9)
    # the first machine is never starved, the last never blocked
    assert np.all(res.cond_prob[0][:, 1] == 0) and np.all(res.cond_prob[4][:, 2] == 0)


def test_flow_conservation_serial(levantesi1):
    spec, res = levantesi1
    assert np.ptp(res.flowrate) < 2e-3 * res.P          # buffers bounded: same long-run flow


def test_levels_within_capacity(levantesi1):
    spec, res = levantesi1
    N = np.array([b.N for b in spec.buffers])
    assert np.all(res.nbar >= 0) and np.all(res.nbar <= N)
    for j in range(4):
        assert res.empty_prob[j].sum() + res.full_prob[j].sum() <= 1


def test_isolated_first_machine_matches_markov_chain():
    """A machine followed by a huge buffer is never blocked: time in each state =
    stationary distribution of its chain (checks STATE_TIME, bugfix 1/1b)."""
    m1 = (np.array([1.0, 0.0, 0.0]), np.array([[0, 0.01, 0.02], [0.1, 0, 0], [0.05, 0, 0]]))
    m2 = (np.array([2.0, 0.0]), np.array([[0, 0.01], [0.5, 0]]))
    spec = serial_line([m1, m2], [1e6])
    res = simulate(spec, SimSettings(n_runs=4, duration=2e5, warmup=2e4))
    pi = spec.machines[0].pi
    assert np.allclose(res.state_prob[0], pi, atol=0.01)


@pytest.mark.parametrize("mu_u", [0.9, 1.0, 1.2])
def test_bbsolver_within_des_confidence_interval(mu_u):
    """Definition of done for bbsolver: two-machine DES, 5 x 1e6, warm-up 1e5."""
    mu_u_v, Lu, mu_d, Ld = tg_example(mu_u)
    sol = solve_block(mu_u_v, Lu, mu_d, Ld, 17.0)
    spec = serial_line([(mu_u_v, Lu), (mu_d, Ld)], [17.0])
    res = simulate(spec, SimSettings())
    k = 4.0                                   # tolerance in half-widths (|t| for 4 dof)
    assert abs(sol.PR - res.P) <= k * res.P_ci + 1e-4
    assert abs(sol.nbar - res.nbar[0]) <= k * res.nbar_ci[0] + 1e-3
    e = np.array([r["empty"][0].sum() for r in res.runs]); f = np.array([r["full"][0].sum() for r in res.runs])
    hw = lambda x: 2.776 * x.std(ddof=1) / np.sqrt(len(x))
    assert abs(sol.p_empty - e.mean()) <= k * hw(e) + 1e-4
    assert abs(sol.p_full - f.mean()) <= k * hw(f) + 1e-4


def test_flowrate_propagation_reaches_fixed_point_in_trees():
    """Bugfix (3b): the propagation stops only when a starvation pass and a blocking pass
    both change nothing. State of validation case tree01 at t = 5.4577 (seed 123, run 1):
    M6 down; the merge M4 must stop (B5 empty) and starve M5 through B4, whose index
    precedes B5. With the old criterion M5 kept 0.632 > inflow 0 and the DES looped on
    zero-time "Empty" events."""
    import os
    from lib.sysdef import System
    import pyDEScont as des
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "validation", "inputs", "09_split_merge_random", "tree01.xlsx")
    system = System(src)
    sim = des.Simulation(src)
    for m in system.M:
        sim.init_server(m)
    for b in system.B:
        sim.init_buffer(b)
    system.M[5].state = 1                      # M6 down
    system.B[0].level = 1.583155228            # B1 partly full, all other buffers empty
    sim.set_current_flowrate(system)
    assert system.M[3].curr_flowrate == 0.0    # merge M4 starved by B5
    assert system.M[4].curr_flowrate == 0.0    # M5 starved through B4
    for j, b in enumerate(system.B):           # no empty buffer drains, no full buffer overflows
        fu, fd = sim.extrapolate_b(j, system)
        if b.level == 0:
            assert fd <= fu + 1e-12
        if b.level == b.capacity:
            assert fu <= fd + 1e-12
