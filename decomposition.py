# -*- coding: utf-8 -*-
"""
decomposition.py - decomposition of serial lines with general Markovian machines.

Structure: Colledani & Gershwin (CG), Sec. 6.5 (Steps 1-3): one two-machine
block per buffer (bbsolver), pseudo-machines with local and remote states
(pseudo.py), forward sweep on the upstream pseudo-machines and backward sweep
on the downstream ones.

The update of the unknown local->remote rates is NOT CG eq. 24 / 52: with the
exact probabilities that equation is negative on all serial cases of CG (see
pseudo.update_hazard and docs/finding-cg-eq24-negative-rates.md). The adopted update and the block
boundary rules are inferences, validated against the DES (tests/).

Flow conservation between blocks (CG eq. 25) is not an equation of the method: the
spread of the block throughputs is reported (4e-4 .. 5e-3 on the CG serial cases).

Split/merge (tree networks, `decompose_network`): the same update on the pseudo-machines
of pseudo.build_network (Bolognesi-Laudi 2012, Sec. 4.4: remote states from the
upstream / downstream blocks and from the sibling blocks of a split / merge). On a
serial line it performs exactly the operations of `decompose_serial` (tested).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from pseudo import (BIG_RATE, build_network, build_serial, frac, solve_consistent_block,
                    update_hazard)
from spec import LineSpec, material_kpis


class DecompositionWarning(UserWarning):
    """The decomposition did not reach a fixed point (result still returned)."""


@dataclass
class DecompositionResult:
    P: float                    # mean of the block throughputs (CG eq. 26)
    P_blocks: np.ndarray        # throughput of every block
    flow_spread: float          # max - min of P_blocks (CG eq. 25), reported, not a criterion
    nbar: np.ndarray            # average level of every buffer (CG eq. 27)
    sweeps: int
    converged: bool             # fixed point reached (change < tol)
    Mu: list = field(repr=False, default=None)
    Md: list = field(repr=False, default=None)
    blocks: list = field(repr=False, default=None)
    history: np.ndarray = field(repr=False, default=None)
    rounded_to_zero: int = 0    # negative round-off values of E or W set to 0 (pseudo._nonneg)


def decompose_serial(spec: LineSpec, *, tol: float = 1e-6,
                     max_sweeps: int = 100,
                     big: float = BIG_RATE, warn: bool = True) -> DecompositionResult:
    """Evaluate a serial line.

    Step 1 (CG Sec. 6.5): pseudo-machines from eqs. 2-11, rates from eqs. 16-22 /
    45-51, local->remote rates initialised to pseudo.LAMBDA_SR_INIT, every block
    solved.
    Step 2A: for k = 2..K-1 update Mu(k) from block l(k-1) (pseudo.update_hazard)
    and solve l(k). Step 2B: for k = K-2..1 update Md(k) from l(k+1), solve l(k).
    Step 3: stop when no block throughput and no local->remote rate changes by
    more than `tol` (relative for the rates) between two sweeps.

    The spread of the block throughputs (CG eq. 25) is reported in
    `flow_spread`; P is their mean (CG eq. 26) and P_blocks are kept.
    """
    if not spec.is_serial:
        raise NotImplementedError("decomposition of split/merge lines is not implemented yet")
    Mu, Md = build_serial(spec)
    B = len(spec.buffers)
    N = [spec.buffers[b].N for b in range(B)]
    blocks = [solve_consistent_block(Mu[b], Md[b], N[b], big, warn=warn) for b in range(B)]

    def rates():
        return np.concatenate([p.local_to_remote for p in Mu + Md] + [np.zeros(0)])

    hist = []
    n_round = 0
    converged = False
    prev_rates = rates()
    for sweep in range(1, max_sweeps + 1):
        for b in range(1, B):                                     # Step 2A
            n_round += update_hazard(Mu[b], Mu[b - 1], Md[b - 1], blocks[b - 1])['rounded_to_zero']
            blocks[b] = solve_consistent_block(Mu[b], Md[b], N[b], big, warn=warn)
        for b in range(B - 2, -1, -1):                            # Step 2B
            n_round += update_hazard(Md[b], Md[b + 1], Mu[b + 1], blocks[b + 1])['rounded_to_zero']
            blocks[b] = solve_consistent_block(Mu[b], Md[b], N[b], big, warn=warn)
        P = np.array([blk.sol.PR for blk in blocks])
        hist.append(P)
        r = rates()
        d_rate = np.max(np.abs(r - prev_rates) / np.maximum(np.abs(r), 1e-12), initial=0.0)
        prev_rates = r
        if sweep > 1 and np.max(np.abs(hist[-1] - hist[-2])) < tol and d_rate < max(tol, 1e-4):
            converged = True
            break
    P = np.array(hist[-1])
    spread = float(np.ptp(P))
    res = DecompositionResult(
        P=float(P.mean()), P_blocks=P, flow_spread=spread,
        nbar=np.array([blk.sol.nbar for blk in blocks]), sweeps=sweep,
        converged=converged,
        Mu=Mu, Md=Md, blocks=blocks, history=np.array(hist), rounded_to_zero=n_round)
    if warn and not converged:
        warnings.warn(f"{spec.name or 'line'}: no fixed point after {sweep} sweeps",
                      DecompositionWarning, stacklevel=2)
    return res


# =============================================================================
# Tree networks (split / merge)
# =============================================================================
@dataclass
class NetworkResult:
    P: float                    # total output rate (sum over the sinks), mean of the block estimates
    TH: np.ndarray              # throughput of every machine, c_m * P
    P_system_blocks: np.ndarray # estimate of P from every block, P_b / c_b
    P_blocks: np.ndarray        # flow through every buffer (throughput of its block)
    nbar: np.ndarray            # average level of every buffer (CG eq. 27)
    sweeps: int
    converged: bool
    Mu: list = field(repr=False, default=None)
    Md: list = field(repr=False, default=None)
    blocks: list = field(repr=False, default=None)
    history: np.ndarray = field(repr=False, default=None)
    rounded_to_zero: int = 0    # negative round-off values of E or W set to 0 (pseudo._nonneg)
    kpis: object = field(repr=False, default=None)   # spec.MaterialKPIs (lines with materials)

    @property
    def flow_spread(self) -> float:
        """max - min of the block estimates of P (CG eq. 25 generalised; reported,
        not a criterion). Relative to P: flow_spread / P."""
        return float(np.ptp(self.P_system_blocks))


def flow_coefficients(spec: LineSpec):
    """Coefficients c_m (machines) and c_b (buffers) with TH_m = c_m P, flow_b = c_b P.

    With fixed fractions every buffer imposes TH_up perc_up = TH_down perc_down
    (BL eqs. 4.33, 4.35; pyDEScont extrapolate_b); in a tree these relations fix
    all throughputs up to one factor. Normalised so that the sinks sum to 1, i.e.
    P = total output rate. Serial line: all coefficients are 1.
    """
    K = len(spec.machines)
    c = np.full(K, np.nan)
    c[0] = 1.0
    stack = [0]
    while stack:
        m = stack.pop()
        for b in spec.buffers_in(m) + spec.buffers_out(m):
            B = spec.buffers[b]
            other = B.upstream if B.downstream == m else B.downstream
            val = c[m] * frac(spec, m, b) / frac(spec, other, b)
            if np.isnan(c[other]):
                c[other] = val
                stack.append(other)
            elif not np.isclose(c[other], val, rtol=1e-9):
                raise ValueError("inconsistent fractions: the network is not a tree")
    c = c / c[spec.sinks].sum()
    cb = np.array([c[B.upstream] * B.perc_up for B in spec.buffers])
    return c, cb


def decompose_network(spec: LineSpec, *, tol: float = 1e-6, max_sweeps: int = 100,
                      big: float = BIG_RATE, warn: bool = True,
                      cross_sources: bool = True) -> NetworkResult:
    """Evaluate a tree network with split / merge machines.

    Step 1: pseudo-machines of pseudo.build_network, every block solved.
    Step 2A (forward, topological order of the buffers): for every source s of
        Mu[b] update its remote states from the block of s (pseudo.update_hazard),
        then solve block b. Sources upstream of b were updated earlier in the same
        pass; sibling sources (other outputs of a split) carry the values of the
        last backward pass (Gauss-Seidel).
    Step 2B (backward, reverse order): same for Md[b].
    Step 3: stop as decompose_serial (block throughputs and local->remote rates).
    Pseudo-machines without sources (first / last machines) are not updated and
    their block is not re-solved, as in decompose_serial.
    cross_sources: see pseudo.cross_source_rates (False omits those transitions, to
    measure that inference against the DES).
    """
    Mu, Md = build_network(spec, cross_sources=cross_sources)
    order = spec.buffer_order
    B = len(spec.buffers)
    N = [spec.buffers[b].N for b in range(B)]
    blocks = [solve_consistent_block(Mu[b], Md[b], N[b], big, warn=warn) for b in range(B)]

    def opposite(kind, bs):
        # the pseudo-machine of the same real machine in the source block
        return Md[bs] if kind == "starve" else Mu[bs]

    n_round = [0]

    def update(pm, b):
        for s, (kind, bs) in enumerate(zip(pm.kinds, pm.source_buffers)):
            n_round[0] += update_hazard(pm, pm.neighbours[s], opposite(kind, bs), blocks[bs], source=s)['rounded_to_zero']
        blocks[b] = solve_consistent_block(Mu[b], Md[b], N[b], big, warn=warn)

    def rates():
        return np.concatenate([p.local_to_remote for p in Mu + Md] + [np.zeros(0)])

    hist, converged, prev_rates = [], False, rates()
    for sweep in range(1, max_sweeps + 1):
        for b in order:                                           # Step 2A
            if Mu[b].n_sources:
                update(Mu[b], b)
        for b in reversed(order):                                 # Step 2B
            if Md[b].n_sources:
                update(Md[b], b)
        hist.append(np.array([blk.sol.PR for blk in blocks]))
        r = rates()
        d_rate = np.max(np.abs(r - prev_rates) / np.maximum(np.abs(r), 1e-12), initial=0.0)
        prev_rates = r
        if sweep > 1 and np.max(np.abs(hist[-1] - hist[-2])) < tol and d_rate < max(tol, 1e-4):
            converged = True
            break
    P_blocks = np.array(hist[-1])
    c, cb = flow_coefficients(spec)
    est = P_blocks / cb                                           # CG eq. 26 generalised
    P = float(est.mean())
    kpis = material_kpis(spec, c * P) if spec.materials is not None else None
    res = NetworkResult(P=P, TH=c * P, P_system_blocks=est, P_blocks=P_blocks, kpis=kpis, nbar=np.array([blk.sol.nbar for blk in blocks]),
                        sweeps=sweep, converged=converged, Mu=Mu, Md=Md, blocks=blocks,
                        history=np.array(hist), rounded_to_zero=n_round[0])
    if warn and not converged:
        warnings.warn(f"{spec.name or 'network'}: no fixed point after {sweep} sweeps",
                      DecompositionWarning, stacklevel=2)
    return res
