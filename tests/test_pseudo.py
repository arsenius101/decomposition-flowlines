"""Tests of pseudo.py (CG Secs. 4-6 and Appendix)."""
import warnings

import numpy as np
import pytest

from tm_markov_engines.bbsolver import operation_dependent_psi, solve_block
from generators import erlang_case, serial_line_from_pr
from pseudo import (PseudoMachineError, PseudoMachineWarning, block_psi,
                    build_serial, coherence, flow_by_state,
                    local_to_remote_rates)
from spec import generator_from_rates, stationary_distribution


def section8_line(r):
    """CG Sec. 8: 5 machines, p = 0.01, mu increasing, N = 4."""
    return serial_line_from_pr([1.13, 1.14, 1.15, 1.2, 1.25], [0.01] * 5, r, [4] * 4)


LINE1 = section8_line([0.5, 0.4, 0.3, 0.2, 0.1])


def random_line(rng, K=4, I=3):
    machines = []
    for _ in range(K):
        mu = rng.choice([0.0, 0.5, 0.8, 1.0, 1.2, 1.5], size=I)
        mu[0] = rng.uniform(0.6, 1.6)
        R = rng.uniform(0.01, 0.2, size=(I, I)) * (rng.random((I, I)) < 0.7)
        R[np.arange(I), (np.arange(I) + 1) % I] += 0.05      # keep it irreducible
        machines.append((mu, R))
    from spec import serial_line
    return serial_line(machines, rng.uniform(2, 10, size=K - 1))


# --- state space -------------------------------------------------------------
def test_section8_sizes():
    """Mu(k) has 2, 4, 6, 8 states (CG Sec. 8 / Table 15). Md sizes follow from eq. 10."""
    Mu, Md = build_serial(LINE1)
    assert [p.size for p in Mu] == [2, 4, 6, 8]
    assert [p.n_local for p in Mu] == [2] * 4
    # Md(k): only states of downstream machines slower than M_k block it.
    assert [p.size for p in Md] == [5, 4, 3, 2]


def test_section8_root_causes_match_table15():
    """States of Mu(4) = rows 1-8 of CG Table 15 (root cause and rate)."""
    Mu, _ = build_serial(LINE1)
    pm = Mu[3]
    got = {(r.root_machine, r.mu) for r in pm.remote}
    expected = {(0, 1.13), (0, 0.0), (1, 1.14), (1, 0.0), (2, 1.15), (2, 0.0)}
    assert got == expected
    assert list(pm.mu_local) == [1.2, 0.0]
    assert all(r.local == 0 for r in pm.remote)       # only the up state is starved


def test_downstream_is_mirror_of_upstream():
    """Md of a line has the structure of Mu of the reversed line."""
    rng = np.random.default_rng(3)
    for _ in range(10):
        spec = random_line(rng)
        rev = random_line(rng)  # placeholder to keep rng stream; replaced below
        from spec import serial_line
        rev = serial_line([(m.mu, m.lam) for m in reversed(spec.machines)],
                          [b.N for b in reversed(spec.buffers)])
        Mu_r, _ = build_serial(rev)
        _, Md = build_serial(spec)
        B = len(spec.buffers)
        for b in range(B):
            assert np.array_equal(np.sort(Md[b].mu), np.sort(Mu_r[B - 1 - b].mu))
            assert np.allclose(np.sort(Md[b].rates().sum(axis=1)),
                               np.sort(Mu_r[B - 1 - b].rates().sum(axis=1)))


def test_erlang_state_counts():
    """Erlang case 1: M1 has 4 states, M2 4, M3 6 (CG Fig. 6)."""
    Mu, Md = build_serial(erlang_case(1))
    assert Mu[0].size == 4 and Md[1].size == 6
    # Mu(2): states of Mu(1) with mu < 1.1 (all four) times up states of M2 (one)
    assert Mu[1].n_remote == 4
    # Md(1): states of Md(2) with mu < 1.1 (3 down states of M3) times up state of M2
    assert Md[0].n_remote == 3


# --- known rate blocks ---------------------------------------------------------
def test_remote_row_totals():
    """From (j, i): neighbour moves at lam_Q (eqs. 17+20), machine at psi (18+21)."""
    rng = np.random.default_rng(7)
    spec = random_line(rng)
    Mu, Md = build_serial(spec)
    for pms, nb in ((Mu, lambda b: Mu[b - 1]), (Md, lambda b: Md[b + 1])):
        for b, pm in enumerate(pms):
            if pm.n_remote == 0:
                continue
            Q = nb(b).rates()
            L = pm.rates()
            for n, r in enumerate(pm.remote):
                own = pm.lam_SS[r.local].sum() * r.mu / pm.mu_local[r.local]
                expected = Q[r.cause].sum() + own
                assert L[pm.n_local + n].sum() == pytest.approx(expected, rel=1e-12)


def test_complete_starvation_rows_have_no_own_transitions():
    Mu, _ = build_serial(LINE1)
    for pm in Mu:
        for n, r in enumerate(pm.remote):
            if r.complete:
                assert not pm.lam_RR2[n].any() and not pm.lam_RS2[n].any()


def test_hand_built_mu2_section8():
    """Mu(2) of Sec. 8, line 1, written out from eqs. 16-22 by hand."""
    Mu, _ = build_serial(LINE1, init_rate=0.03)
    pm = Mu[1]
    p, r1, r2 = 0.01, 0.5, 0.4
    a = 0.03                                    # initial local->remote rate
    # states: 0 up(1.14), 1 down(0), 2 (M1 up, M2 up) mu 1.13, 3 (M1 down, M2 up) mu 0
    expected = np.array([
        [0, p, a, a],
        [r2, 0, 0, 0],
        [0, p * 1.13 / 1.14, 0, p],             # M2 fails at reduced speed; M1 fails -> (down, up)
        [0, 0, r1, 0],                          # M1 repaired: 1.13 < 1.14, still starved
    ])
    assert np.allclose(pm.rates(), expected)


# --- coherence and eq. 24 ------------------------------------------------------
def test_eq24_recovers_true_rates():
    """If pi is the stationary distribution of the pseudo-machine, eq. 24 is exact."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        spec = random_line(rng)
        Mu, Md = build_serial(spec)
        for pm in Mu + Md:
            if pm.n_remote == 0:
                continue
            true = rng.uniform(0.001, 0.3, pm.n_remote)
            pm.set_local_to_remote(true)
            pi = stationary_distribution(generator_from_rates(pm.rates()))
            if np.any(pi[:pm.n_local][pm.mu_local > 0] < 1e-9):
                # every neighbour state is slower than every up state: the local
                # up states are transient (permanent starvation), eq. 24 undefined
                continue
            got = local_to_remote_rates(pm, pi[:pm.n_local], pi[pm.n_local:])
            assert np.allclose(got, true, rtol=1e-8, atol=1e-12)


def _solve(pu, pd, N, mode="uniform"):
    psi_u, psi_d = block_psi(pu, pd, mode)
    return solve_block(pu.mu, pu.rates(), pd.mu, pd.rates(), N, psi_u=psi_u, psi_d=psi_d)


def test_flow_by_state_sums_to_throughput():
    Mu, Md = build_serial(LINE1)
    for b in range(4):
        sol = _solve(Mu[b], Md[b], LINE1.buffers[b].N)
        F_in, F_out = flow_by_state(sol, Mu[b].mu, Md[b].mu)
        assert F_in.sum() == pytest.approx(sol.TH_up, rel=1e-10)
        assert F_out.sum() == pytest.approx(sol.TH_down, rel=1e-10)
        assert np.all(F_in >= -1e-14) and np.all(F_out >= -1e-14)


def test_coherence_upstream_eq12_eq14():
    """pi_(j,i)u(k) sums p0 of block k-1 over Md(k-1) states with local i."""
    Mu, Md = build_serial(LINE1)
    sol = _solve(Mu[1], Md[1], 4)
    pm, nb, opp = Mu[2], Mu[1], Md[1]
    pi_L, pi_R = coherence(pm, nb, opp, sol)
    loc = opp.local_of_state
    for n, r in enumerate(pm.remote):
        assert pi_R[n] == pytest.approx(sol.p0[r.cause, loc == r.local].sum())
    # eq. 14 with the flow of block l(k-1): pi_i mu_i + sum pi_(j,i) mu_j = F_i
    _, F_out = flow_by_state(sol, nb.mu, opp.mu)
    lhs = pi_L[0] * pm.mu_local[0] + sum(pi_R[n] * r.mu for n, r in enumerate(pm.remote))
    assert lhs == pytest.approx(F_out[loc == 0].sum(), rel=1e-12)
    assert np.isnan(pi_L[1])                      # down state: not needed
    assert pi_L[0] > 0 and np.all(pi_R >= 0)


def test_coherence_downstream_eq13():
    Mu, Md = build_serial(LINE1)
    # Section 8 Md(1) has remote states (blocking of M2 by slower downstream states)
    sol = _solve(Mu[1], Md[1], 4)
    pm, nb, opp = Md[0], Md[1], Mu[1]
    pi_L, pi_R = coherence(pm, nb, opp, sol)
    loc = opp.local_of_state
    for n, r in enumerate(pm.remote):
        assert pi_R[n] == pytest.approx(sol.pN[loc == r.local, r.cause].sum())
    F_in, _ = flow_by_state(sol, opp.mu, nb.mu)
    lhs = pi_L[0] * pm.mu_local[0] + sum(pi_R[n] * r.mu for n, r in enumerate(pm.remote))
    assert lhs == pytest.approx(F_in[loc == 0].sum(), rel=1e-12)


def test_coherence_rejects_mismatched_blocks():
    Mu, Md = build_serial(LINE1)
    sol = _solve(Mu[1], Md[1], 4)
    with pytest.raises(PseudoMachineError):
        coherence(Mu[3], Mu[2], Md[2], sol)


@pytest.mark.xfail(strict=True, raises=PseudoMachineWarning, reason=(
    "FINDING (kept as evidence): literal CG eq. 24 fed with eq. 12 gives a negative "
    "local->remote rate at the first update on every CG serial case (partial starvation "
    "after a complete one); never clipped. The adopted method replaces eq. 24 with "
    "pseudo.update_hazard (variant C)."))
def test_one_update_step_gives_valid_block():
    """Step 2A on block 2 of Sec. 8: new rates are positive and the block solves."""
    Mu, Md = build_serial(LINE1)
    sol1 = _solve(Mu[0], Md[0], 4)
    pi_L, pi_R = coherence(Mu[1], Mu[0], Md[0], sol1)
    rates = local_to_remote_rates(Mu[1], pi_L, pi_R)
    assert np.all(rates > 0)
    Mu[1].set_local_to_remote(rates)
    sol2 = _solve(Mu[1], Md[1], 4)
    assert abs(sol2.TH_up - sol2.TH_down) < 1e-8


def test_negative_rate_is_reported_not_clipped():
    Mu, _ = build_serial(LINE1)
    pm = Mu[1]
    pi_L = np.array([0.5, np.nan])
    pi_R = np.array([0.0, 0.0])                   # no time in remote states...
    pm.set_local_to_remote([0.1, 0.1])
    pm.lam_RR1[0, 1] = 1.0                        # ...but inflow from another remote
    with pytest.warns(PseudoMachineWarning):
        r = local_to_remote_rates(pm, pi_L, np.array([0.0, 0.2]))
    assert r[0] < 0                               # returned unclipped


def test_nonpositive_local_probability_raises():
    Mu, _ = build_serial(LINE1)
    with pytest.raises(PseudoMachineError):
        local_to_remote_rates(Mu[1], np.array([0.0, np.nan]), np.array([0.1, 0.1]))


# --- psi -----------------------------------------------------------------------
def test_uniform_psi_is_bbsolver_default():
    Mu, Md = build_serial(LINE1)
    pu, pd = Mu[2], Md[2]
    a = block_psi(pu, pd, "uniform")
    b = operation_dependent_psi(pu.mu, pu.rates(), pd.mu, pd.rates())
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    s1 = _solve(pu, pd, 4)
    s2 = solve_block(pu.mu, pu.rates(), pd.mu, pd.rates(), 4)
    assert s1.PR == s2.PR


def test_own_only_psi_keeps_neighbour_transitions():
    Mu, Md = build_serial(LINE1)
    pu, pd = Mu[2], Md[2]
    psi_u, _ = block_psi(pu, pd, "own_only")
    other = pu.rates() - pu.own_rates()
    j0 = int(np.argmin(pd.mu))                    # Md completely down: Mu blocked
    assert pd.mu[j0] == 0
    off = ~np.eye(pu.size, dtype=bool)
    up = pu.mu > 0                                # states with mu = 0 are never slowed
    assert np.allclose(psi_u[j0][up][:, :][off[up]], other[up][off[up]])  # only neighbour moves
    assert np.allclose(psi_u[j0][~up], pu.rates()[~up])
    j1 = int(np.argmax(pd.mu))                    # Md fastest: nothing slowed
    assert np.allclose(psi_u[j1][off], pu.rates()[off])


# --- measured remote rows (extension) ------------------------------------------
from pseudo import solve_pseudo_block, update_from_block, refresh_from_neighbour, _set_constant_rates


def _no_blocking_line():
    """M3 is faster than M2 in every state: Md(0) has no remote states."""
    from spec import serial_line
    m1 = (np.array([0.9, 0.0]), np.array([[0, 0.01], [0.1, 0]]))
    m2 = (np.array([1.0, 0.6, 0.0]), np.array([[0, 0.02, 0.01], [0.05, 0, 0.01], [0.2, 0, 0]]))
    m3 = (np.array([2.0, 1.8]), np.array([[0, 0.1], [0.1, 0]]))
    return serial_line([m1, m2, m3], [5, 5])


def test_measured_rows_reduce_to_cg_without_blocking():
    """With no blocking states on the opposite side, measured rows = CG eqs. 17-21."""
    spec = _no_blocking_line()
    Mu, Md = build_serial(spec)
    assert Md[0].n_remote == 0 and Mu[1].n_remote > 0
    rec = solve_pseudo_block(Mu[0], Md[0], 5)
    pm = Mu[1]
    update_from_block(pm, Mu[0], Md[0], rec)
    ref = build_serial(spec)[0][1]          # analytic rows (eqs. 17-21)
    refresh_from_neighbour(ref, Mu[0]); _set_constant_rates(ref)
    for name in ("lam_RR1", "lam_RR2", "lam_RS1", "lam_RS2"):
        assert np.allclose(getattr(pm, name), getattr(ref, name), atol=1e-10), name


def test_measured_rows_give_nonnegative_eq24():
    """Sec. 8 and Levantesi case 1: eq. 24 with measured rows equals the entry flux."""
    p = [0.0125, 0.005, 0.02, 0.01, 0.01]; r = [0.2, 0.05, 0.2, 0.1, 0.08]
    for spec in (LINE1, serial_line_from_pr([1.111, 1.667, 1, 1.428, 1.25], p, r, [15, 20, 10, 15])):
        Mu, Md = build_serial(spec)
        Ns = [b.N for b in spec.buffers]
        rec = [solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False) for b in range(4)]
        for b in range(1, 4):
            d = update_from_block(Mu[b], Mu[b - 1], Md[b - 1], rec[b - 1])
            assert d["min_rate"] >= 0
            assert np.allclose(d["balance_gap"], 0, atol=1e-12)
            rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False)
        for b in range(2, -1, -1):
            d = update_from_block(Md[b], Md[b + 1], Mu[b + 1], rec[b + 1])
            assert d["min_rate"] >= 0
            assert np.allclose(d["balance_gap"], 0, atol=1e-12)
            rec[b] = solve_pseudo_block(Mu[b], Md[b], Ns[b], warn=False)


# --- adopted update (variant C) -----------------------------------------------
from pseudo import (onset_factor, consistent_block_psi, solve_consistent_block,
                    update_hazard, entry_frequencies, exposure)


def test_onset_factor():
    assert onset_factor(0.8, 1.2, 0.0) == pytest.approx(0.8 / 1.2)     # complete cause: CG eq. 1
    assert onset_factor(1.0, 1.5, 1.15) == 0.0                         # slowed below the cause
    assert onset_factor(1.3, 1.5, 1.0) == pytest.approx(0.6)
    assert onset_factor(2.0, 1.5, 1.0) == 1.0


def test_consistent_psi_leaves_non_binding_remote_states():
    """At the empty buffer, Md in a blocking state faster than Mu leaves it at once."""
    Mu, Md = build_serial(LINE1)
    pu, pd = Mu[0], Md[0]
    psi_u, psi_d = consistent_block_psi(pu, pd)
    down = int(np.argmin(pu.mu))                    # M1 down: rate 0 < any remote rate > 0
    for n, r in enumerate(pd.remote):
        if r.mu > 0:
            assert psi_d[down][pd.n_local + n, r.local] > 1e3 * pd.rates().max()


def test_update_hazard_is_entry_over_exposure():
    Mu, Md = build_serial(LINE1)
    recs = [solve_consistent_block(Mu[b], Md[b], 4, warn=False) for b in range(4)]
    for b in range(1, 4):
        E = entry_frequencies(Mu[b], Md[b - 1], recs[b - 1])
        W = exposure(Mu[b], Md[b - 1], recs[b - 1])
        d = update_hazard(Mu[b], Mu[b - 1], Md[b - 1], recs[b - 1])
        assert np.all(d["rates"] >= 0) and np.all(E >= -1e-15) and np.all(W > 0)
        assert np.allclose(Mu[b].local_to_remote, E / W)
        recs[b] = solve_consistent_block(Mu[b], Md[b], 4, warn=False)
