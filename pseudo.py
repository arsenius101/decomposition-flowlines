# -*- coding: utf-8 -*-
"""
pseudo.py - pseudo-machines of the Colledani-Gershwin decomposition.

References
----------
CG   : M. Colledani, S.B. Gershwin, "A decomposition method for approximate
       evaluation of continuous flow multi-stage lines with general Markovian
       machines", Ann. Oper. Res. (2011).
TG   : B. Tan, S.B. Gershwin, ORC-381-07 (two-machine block, see bbsolver.py).

Scope
-----
Serial lines (CG Secs. 4-6 and Appendix) and tree networks with split/merge
machines (Bolognesi-Laudi 2012, "BL", Sec. 4.4, pyDEScont semantics: fixed
fractions perc_up / perc_down). The serial results are unchanged by the extension
(a serial pseudo-machine has one source with unit conversion factor, so every number
is computed exactly as before).

Sources of remote states (split/merge, BL eqs. 4.29-4.32, 4.45-4.46, 4.49-4.50)
-------------------------------------------------------------------------------
Mu[b] (machine m = up(b)) has one source per other buffer attached to m:
  - each input buffer b_in of m:   neighbour Mu[b_in], kind "starve"
    (starvation of m, measured at the empty boundary of block b_in);
  - each other output b' of m (split sibling): neighbour Md[b'], kind "block"
    (blocking of m, measured at the full boundary of block b').
Md[b] (machine m = down(b)) symmetrically:
  - each output buffer b_out of m: neighbour Md[b_out], kind "block";
  - each other input b'' of m (merge sibling): neighbour Mu[b''], kind "starve".
Rates of a pseudo-machine are flows of ITS buffer: mu = frac(m, b) * mu_m, with
frac = perc_up (Mu) or perc_down (Md) (BL eqs. 4.34, 4.36). A neighbour's rates
are flows of the source buffer b_s; they are converted with
conv = frac(m, b) / frac(m, b_s) (the real machine m runs at flow / frac(m, b_s)).
A remote state of one source can pass to a more binding remote state of another
source (`cross_source_rates`): inference.

Index conventions (0-based)
---------------------------
Buffer b connects machine `up(b)` to machine `down(b)`; for a serial line
up(b) = b, down(b) = b + 1. CG's block l(k) (buffer B_k between M_k and
M_{k+1}) is block b = k - 1 here.

  Mu[b] : upstream pseudo-machine of block b. Local states = states of up(b)
          (CG eq. 2-3). Its neighbour is Mu[b-1] (the cause of starvation).
  Md[b] : downstream pseudo-machine of block b. Local states = states of
          down(b) (CG eq. 8-9). Its neighbour is Md[b+1] (cause of blocking).

The two sides are mirror images: every formula below is written once for a
generic pseudo-machine P of real machine M with neighbour Q, and the CG
equation numbers are given for both sides (upstream / downstream).

State order inside a pseudo-machine: local states first (same order as the
real machine), then remote states grouped by cause j (order of Q's states),
then by local state i.
"""
from __future__ import annotations

import bisect
import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from spec import LineSpec, MachineSpec

LAMBDA_SR_INIT = 0.01     # CG Sec. 6.5, Step 1: "arbitrary low starting value"
NEG_RATE_TOL = 1e-12      # below -NEG_RATE_TOL a local->remote rate is reported


class PseudoMachineError(ValueError):
    """Inconsistent input for a pseudo-machine (never corrected silently)."""


class PseudoMachineWarning(UserWarning):
    """Anomalous value produced by a decomposition equation (left unclipped)."""


@dataclass(frozen=True)
class RemoteState:
    """Remote state (j, i) of a pseudo-machine (CG eq. 6-7 and 10-11).

    cause        : index j of the causing state in the neighbour pseudo-machine
    source       : which neighbour (split/merge: several sources, see module doc)
    local        : index i of the local state of the real machine that is
                   starved (upstream side) or blocked (downstream side)
    mu           : processing rate attributed to the state, = mu_Q[j] * conv
                   (flow of the pseudo-machine's own buffer)
    root_machine : machine of the original line that is the root cause
    root_state   : state of root_machine that causes the phenomenon
    """
    cause: int
    local: int
    mu: float
    root_machine: int
    root_state: int
    source: int = 0      # index of the source (neighbour) in PseudoMachine.kinds

    @property
    def complete(self) -> bool:
        """True for complete starvation/blocking (mu = 0)."""
        return self.mu == 0.0


@dataclass
class PseudoMachine:
    """Pseudo-machine with local and remote states (CG Sec. 4, eq. 15 / 44).

    Rate blocks (off-diagonal transition rates, the diagonal is never stored):
      lam_SS  (I x I) : local -> local, copy of the real machine (eq. 16 / 45)
      lam_RR1 (R x R) : remote -> remote, transitions of the neighbour (17 / 46)
      lam_RR2 (R x R) : remote -> remote, transitions of the real machine at
                        reduced speed, psi of CG eq. 1 (18 / 47)
      lam_RS1 (R x I) : remote -> local, neighbour leaves the causing set (20 / 49)
      lam_RS2 (R x I) : remote -> local, real machine moves to a state that is
                        no longer starved/blocked (21 / 50)
      lam_SR  (I x R) : local -> remote, unknown, from eq. 24 / 52
      lam_RR3 (R x R) : remote -> remote of ANOTHER source (split/merge only,
                        `cross_source_rates`; inference, not in CG / BL)
    """
    side: str                      # "u" or "d"
    machine: int                   # index of the real machine in the LineSpec
    buffer: int                    # index of the block
    mu_local: np.ndarray
    lam_SS: np.ndarray
    remote: tuple = ()
    lam_RR1: np.ndarray = field(default=None)
    lam_RR2: np.ndarray = field(default=None)
    lam_RS1: np.ndarray = field(default=None)
    lam_RS2: np.ndarray = field(default=None)
    lam_SR: np.ndarray = field(default=None)
    lam_RR3: np.ndarray = field(default=None)
    scale: float = 1.0             # frac(machine, buffer): perc_up (u) / perc_down (d)
    kinds: tuple = ()              # per source: "starve" or "block"
    source_buffers: tuple = ()     # per source: buffer index b_s of the neighbouring block
    conv: tuple = ()               # per source: frac(m, b) / frac(m, b_s)
    neighbours: list = field(default_factory=list, repr=False, compare=False)
    cross_sources: bool = True     # use `cross_source_rates` (False only to measure its effect)

    @property
    def n_sources(self) -> int:
        return len(self.kinds)

    def remote_of_source(self, s: int) -> np.ndarray:
        """Indices (0..R-1) of the remote states caused by source s."""
        return np.array([n for n, r in enumerate(self.remote) if r.source == s], dtype=int)

    # --- sizes ---------------------------------------------------------------
    @property
    def n_local(self) -> int:
        return len(self.mu_local)

    @property
    def n_remote(self) -> int:
        return len(self.remote)

    @property
    def size(self) -> int:
        return self.n_local + self.n_remote

    @property
    def mu(self) -> np.ndarray:
        """Processing rate of every state: local, then remote (CG eq. 3, 9)."""
        return np.concatenate([self.mu_local, [r.mu for r in self.remote]])

    def local_index(self, s: int) -> int:
        """Local state of the real machine underlying state s."""
        return s if s < self.n_local else self.remote[s - self.n_local].local

    @property
    def local_of_state(self) -> np.ndarray:
        return np.array([self.local_index(s) for s in range(self.size)], dtype=int)

    def remote_index(self, cause: int, local: int, source: int = 0) -> Optional[int]:
        """Position (0..R-1) of remote state (source, cause, local), or None."""
        return self._lookup.get((source, cause, local))

    @property
    def _lookup(self) -> dict:
        return {(r.source, r.cause, r.local): n for n, r in enumerate(self.remote)}

    # --- rates ---------------------------------------------------------------
    def rates(self) -> np.ndarray:
        """Full off-diagonal rate matrix, CG eq. 15 (upstream) / eq. 44 (downstream)."""
        I, R = self.n_local, self.n_remote
        L = np.zeros((I + R, I + R))
        L[:I, :I] = self.lam_SS
        if R:
            L[:I, I:] = self.lam_SR
            L[I:, :I] = self.lam_RS1 + self.lam_RS2
            L[I:, I:] = self.lam_RR1 + self.lam_RR2
            if self.lam_RR3 is not None:
                L[I:, I:] += self.lam_RR3
        np.fill_diagonal(L, 0.0)
        return L

    def own_rates(self) -> np.ndarray:
        """Transitions driven by the real machine itself (eqs. 16, 18, 21, 24).

        The complement, rates() - own_rates(), holds the transitions of the
        neighbour (eqs. 17, 20). Used by `block_psi(mode="own_only")`.
        Inference: local -> remote transitions (starvation/blocking onset) are
        counted as own, because they require the real machine to operate.
        """
        I, R = self.n_local, self.n_remote
        L = np.zeros((I + R, I + R))
        L[:I, :I] = self.lam_SS
        if R:
            L[:I, I:] = self.lam_SR
            L[I:, :I] = self.lam_RS2
            L[I:, I:] = self.lam_RR2
            if self.lam_RR3 is not None:
                L[I:, I:] += self.lam_RR3
        np.fill_diagonal(L, 0.0)
        return L

    def set_local_to_remote(self, rates_R: Sequence[float]) -> None:
        """Store lam_{i,(j,i)} for every remote state (output of eq. 24 / 52)."""
        rates_R = np.asarray(rates_R, dtype=float)
        if rates_R.shape != (self.n_remote,):
            raise PseudoMachineError(f"expected {self.n_remote} rates, got {rates_R.shape}")
        self.lam_SR = np.zeros((self.n_local, self.n_remote))
        for n, r in enumerate(self.remote):
            self.lam_SR[r.local, n] = rates_R[n]
        if self.n_sources > 1 and self.cross_sources:
            self.lam_RR3 = cross_source_rates(self)

    @property
    def local_to_remote(self) -> np.ndarray:
        """lam_{i,(j,i)} for each remote state, in remote order."""
        return np.array([self.lam_SR[r.local, n] for n, r in enumerate(self.remote)])

    def describe(self) -> list:
        """Human-readable state list (as in CG Table 15)."""
        out = [f"local {i} (mu={m:g})" for i, m in enumerate(self.mu_local)]
        for r in self.remote:
            kind = "complete" if r.complete else "partial"
            what = "starvation" if self.kinds[r.source] == "starve" else "blocking"
            out.append(f"{kind} {what} of local {r.local} by M{r.root_machine + 1}"
                       f"[state {r.root_state}] (mu={r.mu:g})")
        return out


# =============================================================================
# State space (CG Sec. 4)
# =============================================================================
SPEED_RTOL = 1e-9      # speeds closer than this (relative) are the same speed


class SpeedTable:
    """Canonical values of the processing rates of one network.

    Inference. The rates of a pseudo-machine are products of a machine rate, a split/merge
    fraction and a flow conversion (BL eqs. 4.34, 4.36), so the same physical speed reached by
    two paths can differ by round-off (1e-16). The state space depends on strict comparisons
    of speeds (CG eq. 7, 11), so an equal pair would become a fictitious remote state. Speeds
    within `SPEED_RTOL` (relative) of one another are made bit-identical. Local to one network
    build: no state is shared between calls.
    """

    def __init__(self, rtol: float = SPEED_RTOL):
        self.rtol = rtol
        self._vals: list = []                      # sorted canonical values

    def __call__(self, x):
        out = np.array(x, dtype=float)
        flat = out.reshape(-1)
        for n, v in enumerate(flat):
            i = bisect.bisect_left(self._vals, v)
            for j in (i - 1, i):
                if 0 <= j < len(self._vals) and abs(self._vals[j] - v) <= self.rtol * max(abs(v), abs(self._vals[j])):
                    flat[n] = self._vals[j]
                    break
            else:
                self._vals.insert(i, float(v))
        return out


def _make(side: str, machine: MachineSpec, machine_idx: int, buffer_idx: int,
          neighbour, init_rate: float, *, scale: float = 1.0,
          sources: Sequence = (), speeds: Optional[SpeedTable] = None) -> PseudoMachine:
    """Build a pseudo-machine for real machine `machine`.

    Serial call: `neighbour` = Q (or None), one source of kind "starve" (u) /
    "block" (d), conv = 1.
    Network call: neighbour = None and `sources` = [(Q, kind, b_s, conv), ...].

    Upstream:   CG eq. 2-3 (local), eq. 6-7 (remote): (j, i) exists iff
                mu_Q[j] < mu_M[i], j in S_u(k-1) U S'_u(k-1), i in S_u(k).
    Downstream: CG eq. 8-9 (local), eq. 10-11 (remote): same condition with
                Q = Md(k).
    Split/merge: the same condition for every source, with mu_Q[j] * conv and
    mu_M[i] = scale * mu of the machine (BL eqs. 4.34, 4.36; module doc).
    """
    if neighbour is not None:
        if sources:
            raise PseudoMachineError("give either neighbour or sources")
        sources = [(neighbour, "starve" if side == "u" else "block", -1, 1.0)]
    mu_loc = np.array(machine.mu, dtype=float)
    if scale != 1.0:
        mu_loc = mu_loc * scale                                       # BL eq. 4.34 / 4.36
    if speeds is not None:
        mu_loc = speeds(mu_loc)
    lam_loc = np.array(machine.lam, dtype=float)
    np.fill_diagonal(lam_loc, 0.0)                                    # eq. 16 / 45
    remote = []
    for s, (Q, kind, _, conv) in enumerate(sources):
        if kind not in ("starve", "block"):
            raise PseudoMachineError(f"unknown source kind {kind!r}")
        muQ = Q.mu if conv == 1.0 else Q.mu * conv
        if speeds is not None:
            muQ = speeds(muQ)
        for j in range(Q.size):
            if j < Q.n_local:
                root = (Q.machine, j)
            else:
                rr = Q.remote[j - Q.n_local]
                root = (rr.root_machine, rr.root_state)
            for i in range(len(mu_loc)):
                if muQ[j] < mu_loc[i]:                                # g = 1, eq. 7 / 11
                    remote.append(RemoteState(j, i, float(muQ[j]), *root, source=s))
    pm = PseudoMachine(side, machine_idx, buffer_idx, mu_loc, lam_loc, tuple(remote),
                       scale=float(scale), kinds=tuple(k for _, k, _, _ in sources),
                       source_buffers=tuple(int(b) for _, _, b, _ in sources),
                       conv=tuple(float(c) for _, _, _, c in sources),
                       neighbours=[Q for Q, _, _, _ in sources])
    _set_constant_rates(pm)
    if sources:
        refresh_from_neighbour(pm)
    pm.set_local_to_remote(np.full(pm.n_remote, init_rate))           # Sec. 6.5 Step 1
    return pm


def _set_constant_rates(pm: PseudoMachine) -> None:
    """Rates driven by the real machine at reduced speed: eqs. 18, 21 (47, 50).

    psi_{i,i'} = lam_{i,i'} * mu_j / mu_i (CG eq. 1, operation dependent), with
    mu_j the rate of the causing state. They do not depend on the iteration.
    From (j, i) the real machine moving to i' leads to (j, i') if that remote
    state exists (eq. 18) and to the local state i' otherwise (eq. 21).
    Inference: CG eq. 21 is written for every i' in S; applying it only when
    (j, i') is not remote is required to avoid counting the same transition
    in both eq. 18 and eq. 21.
    """
    I, R = pm.n_local, pm.n_remote
    pm.lam_RR2 = np.zeros((R, R))
    pm.lam_RS2 = np.zeros((R, I))
    for n, r in enumerate(pm.remote):
        ratio = r.mu / pm.mu_local[r.local]          # mu_local[r.local] > 0 by eq. 7
        for i2 in range(I):
            if i2 == r.local:
                continue
            psi = pm.lam_SS[r.local, i2] * ratio
            if psi == 0.0:
                continue
            n2 = pm.remote_index(r.cause, i2, r.source)     # same source only
            if n2 is not None:
                pm.lam_RR2[n, n2] += psi                                # eq. 18 / 47
            else:
                pm.lam_RS2[n, i2] += psi                                # eq. 21 / 50


def refresh_from_neighbour(pm: PseudoMachine, neighbour: Optional[PseudoMachine] = None) -> None:
    """Rates driven by the neighbour Q: eqs. 17, 20 (upstream) / 46, 49 (downstream).

    lam_{(j,i),(j',i)} = lam_Q[j, j']                  if (j', i) is remote
    lam_{(j,i),i}     += lam_Q[j, j']                  otherwise
    They use the current full rate matrix of Q, including its local->remote
    rates, so they must be refreshed whenever Q is updated (Sec. 6.5 Step 2).
    With several sources (split/merge) every source contributes the moves of its
    own neighbour to its own remote states. The passage between remote states of
    different sources is not part of these moves: see `cross_source_rates`. `neighbour` replaces the stored neighbour of a single-source
    pseudo-machine (serial API).
    """
    nbs = list(pm.neighbours)
    if neighbour is not None:
        if pm.n_sources > 1:
            raise PseudoMachineError("explicit neighbour given for a multi-source pseudo-machine")
        nbs = [neighbour]
    I, R = pm.n_local, pm.n_remote
    pm.lam_RR1 = np.zeros((R, R))
    pm.lam_RS1 = np.zeros((R, I))
    LQs = [Q.rates() for Q in nbs]
    for n, r in enumerate(pm.remote):
        LQ = LQs[r.source]
        for j2 in range(LQ.shape[0]):
            if j2 == r.cause or LQ[r.cause, j2] == 0.0:
                continue
            n2 = pm.remote_index(j2, r.local, r.source)
            if n2 is not None:
                pm.lam_RR1[n, n2] += LQ[r.cause, j2]                    # eq. 17 / 46
            else:
                pm.lam_RS1[n, r.local] += LQ[r.cause, j2]               # eq. 20 / 49


def build_upstream(spec: LineSpec, b: int, previous: Optional[PseudoMachine],
                   init_rate: float = LAMBDA_SR_INIT) -> PseudoMachine:
    """Mu of block b; `previous` is Mu of the block upstream (None for the first)."""
    m = spec.buffers[b].upstream
    return _make("u", spec.machines[m], m, b, previous, init_rate)


def build_downstream(spec: LineSpec, b: int, following: Optional[PseudoMachine],
                     init_rate: float = LAMBDA_SR_INIT) -> PseudoMachine:
    """Md of block b; `following` is Md of the block downstream (None for the last)."""
    m = spec.buffers[b].downstream
    return _make("d", spec.machines[m], m, b, following, init_rate)


def frac(spec: LineSpec, m: int, b: int) -> float:
    """Fraction of machine m's flow that passes through buffer b (BL Table 4.1):
    perc_up(b) if m = up(b), perc_down(b) if m = down(b)."""
    B = spec.buffers[b]
    if B.upstream == m:
        return B.perc_up
    if B.downstream == m:
        return B.perc_down
    raise PseudoMachineError(f"machine {m} is not attached to buffer {b}")


def network_sources(spec: LineSpec, side: str, b: int) -> list:
    """Sources of Mu[b] (side "u") or Md[b] (side "d"): [(kind, b_s, conv), ...].

    Order: inputs of the machine (kind "starve"), then outputs ("block"), each in
    the definition order of the buffers; the buffer b itself is excluded. For a
    serial line this is the single source of CG (Mu: Mu[b-1]; Md: Md[b+1]).
    BL eqs. 4.29-4.32 (which neighbouring blocks give the remote states).
    """
    m = spec.buffers[b].upstream if side == "u" else spec.buffers[b].downstream
    f = frac(spec, m, b)
    out = []
    for bs in spec.buffers_in(m):
        if bs != b:
            out.append(("starve", bs, f / frac(spec, m, bs)))
    for bs in spec.buffers_out(m):
        if bs != b:
            out.append(("block", bs, f / frac(spec, m, bs)))
    return out


def build_network(spec: LineSpec, init_rate: float = LAMBDA_SR_INIT, *, cross_sources: bool = True):
    """All pseudo-machines of a tree network (split/merge), CG Sec. 6.5 Step 1 + BL Sec. 4.4.

    Mu[b] needs, for each source, the neighbour pseudo-machine (Mu[b_in] or
    Md[b']), which represents the part of the tree on the other side of the
    source buffer; in a tree (LineSpec is acyclic and has K-1 buffers in the
    DES) this recursion ends at the sources / sinks. Memoised.
    cross_sources=False omits `cross_source_rates`, to measure the effect of that
    inference.
    """
    if len(spec.buffers) != len(spec.machines) - 1:
        raise NotImplementedError("decomposition requires a tree network (buffers = machines - 1)")
    B = len(spec.buffers)
    Mu: list = [None] * B
    Md: list = [None] * B
    speeds = SpeedTable()

    def get(side, b, stack=()):
        store = Mu if side == "u" else Md
        if store[b] is not None:
            return store[b]
        if (side, b) in stack:
            raise PseudoMachineError(f"cyclic dependency of pseudo-machines at {(side, b)}")
        srcs = []
        for kind, bs, conv in network_sources(spec, side, b):
            Q = get("u" if kind == "starve" else "d", bs, stack + ((side, b),))
            srcs.append((Q, kind, bs, conv))
        m = spec.buffers[b].upstream if side == "u" else spec.buffers[b].downstream
        pm = _make(side, spec.machines[m], m, b, None, init_rate,
                   scale=frac(spec, m, b), sources=srcs, speeds=speeds)
        if not cross_sources:
            pm.cross_sources = False
            pm.lam_RR3 = None
        store[b] = pm
        return pm

    for b in range(B):
        get("u", b)
        get("d", b)
    return Mu, Md


def build_serial(spec: LineSpec, init_rate: float = LAMBDA_SR_INIT):
    """All pseudo-machines of a serial line (CG Sec. 6.5, Step 1).

    Returns (Mu, Md), lists indexed by block. Mu is built forward with
    eq. 2 and 6, Md backward with eq. 8 and 10.
    """
    if not spec.is_serial:
        raise NotImplementedError("pseudo-machines for split/merge are not implemented yet")
    order = spec.buffer_order
    B = len(order)
    Mu: list = [None] * B
    Md: list = [None] * B
    prev = None
    for b in order:
        Mu[b] = prev = build_upstream(spec, b, prev, init_rate)
    nxt = None
    for b in reversed(order):
        Md[b] = nxt = build_downstream(spec, b, nxt, init_rate)
    return Mu, Md


# =============================================================================
# Coherence between neighbouring blocks (CG Sec. 5)
# =============================================================================
def flow_by_state(sol, mu_u: np.ndarray, mu_d: np.ndarray):
    """Material flow through each pseudo-machine state of a solved block.

    F_in[s]  = flow into the buffer while Mu is in state s
             = mu_u[s] * P(s, x < N) + sum_j min(mu_u[s], mu_d[j]) P(s, j, x = N)
    F_out[s] = flow out of the buffer while Md is in state s
             = mu_d[s] * P(s, x > 0) + sum_i min(mu_u[i], mu_d[s]) P(i, s, x = 0)
    (TG Sec. 3: at the boundaries the faster machine is slowed to the rate of
    the slower one.) sum(F_in) = TH_up and sum(F_out) = TH_down (TG eq. 47).
    """
    mu_u = np.asarray(mu_u, float); mu_d = np.asarray(mu_d, float)
    mn = np.minimum(mu_u[:, None], mu_d[None, :])
    F_in = mu_u * (sol.p_int + sol.p0).sum(axis=1) + (mn * sol.pN).sum(axis=1)
    F_out = mu_d * (sol.p_int + sol.pN).sum(axis=0) + (mn * sol.p0).sum(axis=0)
    return F_in, F_out


def coherence(pm: PseudoMachine, neighbour: PseudoMachine,
              opposite: PseudoMachine, sol):
    """Probabilities of the states of `pm` from the neighbouring block.

    Upstream pm = Mu(k): neighbour = Mu(k-1), opposite = Md(k-1) (same real
    machine as pm), sol = solution of block l(k-1).
    Downstream pm = Md(k-1): neighbour = Md(k), opposite = Mu(k), sol = l(k).

    Remote states, CG eq. 12 (upstream) / eq. 13 (downstream):
        pi_(j,i)u(k)   = sum over states s of Md(k-1) with local i of p0[j, s]
        pi_(i,j')d(k-1) = sum over states s of Mu(k)  with local i of pN[s, j']

    Local states with mu_i > 0, CG eq. 14 (generalised state-dependent
    conservation of flow), solved for the unknown local probability:
        pi_(i) * mu_i = F_i - sum_{(j,i) remote} pi_(j,i) * mu_j
    where F_i is the flow through the real machine in state i measured in the
    neighbouring block (`flow_by_state`, summed over the opposite
    pseudo-machine's states with local i).
    Inference: CG writes the right-hand side of eq. 14 with the probabilities
    of the opposite pseudo-machine, pi_(i)d mu_i + sum pi_(i,j')d mu_j'. Here
    it is evaluated as the flow of the solved neighbouring block, the only
    quantity measured there that the opposite pseudo-machine represents. The
    flow form keeps the result non-negative: it equals P(i, not starved) plus
    the blocked time weighted by mu_j'/mu_i. To be confirmed on the serial
    results of CG Table 2.

    Local states with mu_i = 0 have no remote states and are not needed by
    eq. 24 / 52: they are returned as NaN.

    Returns (pi_local, pi_remote).
    """
    if opposite.machine != pm.machine:
        raise PseudoMachineError("opposite pseudo-machine must represent the same machine")
    boundary = sol.p0 if pm.side == "u" else sol.pN.T
    # rows: neighbour (Mu(k-1) / Md(k)), cols: opposite (Md(k-1) / Mu(k))
    if boundary.shape != (neighbour.size, opposite.size):
        raise PseudoMachineError(f"block solution shape {boundary.shape} does not match "
                                 f"pseudo-machines ({neighbour.size}, {opposite.size})")
    if pm.side == "u":
        _, F = flow_by_state(sol, neighbour.mu, opposite.mu)
    else:
        F, _ = flow_by_state(sol, opposite.mu, neighbour.mu)
    loc = opposite.local_of_state
    pi_R = np.array([boundary[r.cause, loc == r.local].sum() for r in pm.remote])
    F_loc = np.array([F[loc == i].sum() for i in range(pm.n_local)])
    pi_L = np.full(pm.n_local, np.nan)
    for i in range(pm.n_local):
        if pm.mu_local[i] > 0:
            starved = sum(pi_R[n] * r.mu for n, r in enumerate(pm.remote) if r.local == i)
            pi_L[i] = (F_loc[i] - starved) / pm.mu_local[i]
    return pi_L, pi_R


# =============================================================================
# Local -> remote rates (CG eq. 24 / 52)
# =============================================================================
def local_to_remote_rates(pm: PseudoMachine, pi_local: np.ndarray,
                          pi_remote: np.ndarray, *, warn: bool = True) -> np.ndarray:
    """Balance of every remote state of the pseudo-machine, CG eq. 23-24 / 52.

    lam_{i,(j,i)} = [ pi_(j,i) * sum_q lam_{(j,i),q}
                      - sum_{q remote} lam_{q,(j,i)} pi_q ] / pi_(i)

    A remote state (j, i) is entered from local state i only (CG Sec. 6.4).
    Results are never clipped: a negative rate raises PseudoMachineWarning and
    is returned as computed; the caller decides (bbsolver rejects it).
    """
    if pm.n_remote == 0:
        return np.zeros(0)
    pi_local = np.asarray(pi_local, float)
    pi_remote = np.asarray(pi_remote, float)
    if pi_remote.shape != (pm.n_remote,) or pi_local.shape != (pm.n_local,):
        raise PseudoMachineError("probability vectors do not match the state space")
    I = pm.n_local
    L = pm.rates()
    LRR = L[I:, I:]
    exit_rate = L[I:, :].sum(axis=1)        # independent of lam_SR
    inflow = LRR.T @ pi_remote              # sum_q lam_{q,(j,i)} pi_q
    out = np.empty(pm.n_remote)
    for n, r in enumerate(pm.remote):
        p_i = pi_local[r.local]
        if not np.isfinite(p_i) or p_i <= 0:
            raise PseudoMachineError(
                f"{pm.side}-pseudo-machine of block {pm.buffer}: local probability "
                f"pi({r.local}) = {p_i} is not positive; eq. 24 is undefined")
        out[n] = (pi_remote[n] * exit_rate[n] - inflow[n]) / p_i
    if warn and np.any(out < -NEG_RATE_TOL):
        bad = [(pm.remote[n].cause, pm.remote[n].local, out[n])
               for n in np.flatnonzero(out < -NEG_RATE_TOL)]
        warnings.warn(f"{pm.side}-pseudo-machine of block {pm.buffer}: negative "
                      f"local->remote rates (cause, local, rate) = {bad}",
                      PseudoMachineWarning, stacklevel=2)
    return out


# =============================================================================
# Rates at the buffer boundaries of a block
# =============================================================================
def block_psi(pu: PseudoMachine, pd: PseudoMachine, mode: str = "uniform"):
    """psi arrays for bbsolver.solve_block (shapes (Id, Iu, Iu), (Iu, Id, Id)).

    mode "uniform": every transition of the slowed pseudo-machine is scaled by
        min(1, mu_other / mu_state) (CG eq. 1 applied to the pseudo-machine as a
        whole, as in the general two-machine model of Gershwin-Tan / TG Sec. 5).
        This is what CG Sec. 6.5 implies by solving each block "using the method
        proposed in Gershwin and Tan (2010)".
    mode "own_only": only the transitions of the real machine are scaled
        (`PseudoMachine.own_rates`); transitions of the neighbour (eqs. 17, 20 /
        46, 49) keep their rate. Inference, not in CG: a machine that starves
        M_k is not slowed down because B_k is full. Kept to measure the effect
        against the DES (every approximation is measured).
    """
    from tm_markov_engines.bbsolver import operation_dependent_psi
    if mode == "uniform":
        return operation_dependent_psi(pu.mu, pu.rates(), pd.mu, pd.rates())
    if mode != "own_only":
        raise ValueError(f"unknown psi mode {mode!r}")
    mu_u, mu_d = pu.mu, pd.mu
    with np.errstate(divide="ignore", invalid="ignore"):
        ru = np.where(mu_u[None, :] > 0, np.minimum(1.0, mu_d[:, None] / mu_u[None, :]), 1.0)
        rd = np.where(mu_d[None, :] > 0, np.minimum(1.0, mu_u[:, None] / mu_d[None, :]), 1.0)
    own_u, oth_u = pu.own_rates(), pu.rates() - pu.own_rates()
    own_d, oth_d = pd.own_rates(), pd.rates() - pd.own_rates()
    psi_u = ru[:, :, None] * own_u[None, :, :] + oth_u[None, :, :]
    psi_d = rd[:, :, None] * own_d[None, :, :] + oth_d[None, :, :]
    return psi_u, psi_d


# =============================================================================
# Boundary groups of the neighbouring block
# =============================================================================
def _source_kind(pm: PseudoMachine, source: int) -> str:
    if pm.n_sources:
        return pm.kinds[source]
    return "starve" if pm.side == "u" else "block"


def _boundary_groups(pm: PseudoMachine, opposite: PseudoMachine, rec, source: int = 0) -> dict:
    """Map the boundary states of the neighbouring block onto the remote states of pm.

    Upstream pm = Mu(k): rec = block l(k-1), boundary = empty buffer, the
    neighbour is Mu(k-1) (rows of the block), the opposite Md(k-1) (columns).
    Downstream pm = Md(k-1): rec = block l(k), boundary = full buffer, the
    neighbour is Md(k) (columns), the opposite Mu(k) (rows).
    Remote state r = (j, i) of pm corresponds to the group of boundary states
    (neighbour in j, opposite in a state with local index i) that can hold
    boundary mass (CG eq. 12 / 13 sum over exactly these states).
    Split/merge: the boundary is fixed by the kind of the source (empty for
    "starve", full for "block"), not by the side of pm; only the remote states
    of `source` get a group.
    """
    if opposite.machine != pm.machine:
        raise PseudoMachineError("opposite pseudo-machine must represent the same machine")
    up = _source_kind(pm, source) == "starve"
    p, hit, G_u, G_d, keep = rec.boundary("0" if up else "N")
    Iu, Id = rec.mu_u.size, rec.mu_d.size
    a_idx = np.repeat(np.arange(Iu), Id)          # joint index k = a * Id + c
    c_idx = np.tile(np.arange(Id), Iu)
    nb_idx, op_idx = (a_idx, c_idx) if up else (c_idx, a_idx)
    G_nb, G_op = (G_u, G_d) if up else (G_d, G_u)
    loc = opposite.local_of_state[op_idx]         # real-machine state of each k
    group = np.full(Iu * Id, -1)
    for k in range(Iu * Id):
        if keep[k]:
            r = pm.remote_index(int(nb_idx[k]), int(loc[k]), source)
            if r is not None:
                group[k] = r
    return dict(p=p, hit=hit, keep=keep, group=group, loc=loc, op_idx=op_idx,
                nb_idx=nb_idx, G_nb=G_nb, G_op=G_op)


def _entry_from_groups(pm: PseudoMachine, g: dict) -> np.ndarray:
    """Frequency of entering each remote state from outside the remote groups.

    = level-crossing frequency into the group (bbsolver hit0 / hitN, TG eqs.
    21-25 / 34-38) + boundary transitions from boundary states that are not
    remote. This is the left-hand side of CG eq. 23 (entry frequency from the
    local state), measured on the neighbouring block.
    """
    p, hit, keep, group = g["p"], g["hit"], g["keep"], g["group"]
    entry = np.zeros(pm.n_remote)
    for k in np.flatnonzero(group >= 0):
        entry[group[k]] += hit[k]
    targets = np.flatnonzero(group >= 0)
    for k in np.flatnonzero(keep & (group < 0)):
        if p[k] > 0:
            for G in (g["G_nb"], g["G_op"]):
                for k2 in targets:
                    entry[group[k2]] += p[k] * G[k, k2]
    return entry


def entry_frequencies(pm: PseudoMachine, opposite: PseudoMachine, rec, source: int = 0) -> np.ndarray:
    """Entry frequency of every remote state of pm caused by `source`, measured on the
    neighbouring block of that source (0 for the remote states of other sources)."""
    return _entry_from_groups(pm, _boundary_groups(pm, opposite, rec, source))


# =============================================================================
# Remote rows measured on the neighbouring block (REJECTED variant, kept for
# the diagnostics in notes/: it counts twice the exits that the own block
# already represents through the buffer level)
# =============================================================================
@dataclass
class BlockRecord:
    """A solved block together with the data it was solved with (snapshot).

    The measured remote rows need the boundary generators of the block exactly
    as they were when it was solved, so the rates are copied here.
    """
    sol: object
    mu_u: np.ndarray
    lam_u: np.ndarray
    mu_d: np.ndarray
    lam_d: np.ndarray
    psi_u: np.ndarray
    psi_d: np.ndarray
    N: float

    def boundary(self, which: str):
        """Probabilities, crossing frequencies and generators at one boundary.

        which = "0" (empty buffer) or "N" (full buffer). Returns
        (p, hit, G_u, G_d, keep) with p, hit of shape (Iu*Id,), G_u the moves of
        Mu and G_d the moves of Md at that boundary (off-diagonal only, TG eqs.
        17 and 30), keep[k] True if joint state k can hold boundary mass.
        """
        from tm_markov_engines.bbsolver import DRIFT_TOL, _joint_generator
        Iu, Id = self.mu_u.size, self.mu_d.size
        zu, zd = np.zeros_like(self.lam_u), np.zeros_like(self.lam_d)
        zpu, zpd = np.zeros_like(self.psi_u), np.zeros_like(self.psi_d)
        G_u = _joint_generator(self.lam_u, zd, self.psi_u, zpd, "0" if which == "0" else "N")
        G_d = _joint_generator(zu, self.lam_d, zpu, self.psi_d, "0" if which == "0" else "N")
        for G in (G_u, G_d):
            np.fill_diagonal(G, 0.0)
        # use the classification bbsolver actually applied (diag S0 / SN), which may differ from the
        # plain threshold when nearly balanced states were requalified; fall back to the threshold.
        g = self.sol.diag
        keep = np.zeros(Iu * Id, dtype=bool)
        if "S0" in g:
            keep[g["S0"] if which == "0" else g["SN"]] = True
        else:
            drift = np.repeat(self.mu_u, Id) - np.tile(self.mu_d, Iu)
            tol = DRIFT_TOL * max(1.0, self.mu_u.max(), self.mu_d.max())
            keep = drift <= tol if which == "0" else drift >= -tol
        if which == "0":
            return self.sol.p0.ravel(), self.sol.hit0.ravel(), G_u, G_d, keep
        return self.sol.pN.ravel(), self.sol.hitN.ravel(), G_u, G_d, keep


def solve_pseudo_block(pu: PseudoMachine, pd: PseudoMachine, N: float,
                       psi_mode: str = "uniform", **kw) -> BlockRecord:
    """Solve block (pu, pd, N) with `bbsolver.solve_block` and keep a snapshot."""
    from tm_markov_engines.bbsolver import solve_block
    psi_u, psi_d = block_psi(pu, pd, psi_mode)
    lam_u, lam_d = pu.rates(), pd.rates()
    sol = solve_block(pu.mu, lam_u, pd.mu, lam_d, N, psi_u=psi_u, psi_d=psi_d, **kw)
    return BlockRecord(sol, pu.mu.copy(), lam_u, pd.mu.copy(), lam_d, psi_u, psi_d, float(N))


def update_from_block(pm: PseudoMachine, neighbour: PseudoMachine,
                      opposite: PseudoMachine, rec: BlockRecord, *,
                      warn: bool = True) -> dict:
    """Update the unknown rates of `pm` from the neighbouring block `rec`.

    Upstream pm = Mu(k): neighbour Mu(k-1), opposite Md(k-1), rec = l(k-1).
    Downstream pm = Md(k-1): neighbour Md(k), opposite Mu(k), rec = l(k).

    1. Probabilities of the remote states: CG eq. 12 / 13 (`coherence`).
    2. Local probabilities: CG eq. 14 (`coherence`).
    3. Remote rows (EXTENSION, inference; replaces CG eqs. 17-22 / 46-51).
       Remote state r = (j, i) corresponds in the neighbouring block to the
       group G_r of boundary states (j, s) with local(s) = i that can hold
       boundary mass. Its outgoing rates are the probability fluxes leaving
       G_r, divided by pi_r:
         - to a boundary state of another group G_r'      -> rate to r'
         - to any other state (interior, or boundary but not remote), whose
           real-machine state is local(s')               -> rate to local(s')
       Moves of the neighbour go to lam_RR1 / lam_RS1, moves of the opposite
       pseudo-machine (the real machine itself) to lam_RR2 / lam_RS2.
       When the opposite pseudo-machine has no remote states these are exactly
       CG eqs. 17, 18, 20, 21 (tested). Otherwise they also contain two
       transitions that CG's pseudo-machine lacks: starvation (blocking) that
       ends because the machine becomes blocked (starved) at a lower rate, and
       a cause that is repaired while the machine stays blocked (starved).
       Motivation: with CG's rows, eq. 24 is negative on all serial cases of
       CG Table 2 and Sec. 8 (see notes/). A group with pi_r = 0 keeps CG's
       analytic row.
    4. Local -> remote rates: CG eq. 24 / 52 with the rows of step 3. Its
       numerator then equals the frequency with which the buffer reaches the
       boundary into G_r (level crossing) plus boundary moves from states that
       are not remote, hence it is non-negative; the gap between the two
       expressions is returned as a diagnostic.

    Returns a dict of diagnostics.
    """
    pi_L, pi_R = coherence(pm, neighbour, opposite, rec.sol)
    g = _boundary_groups(pm, opposite, rec)
    p, group, loc, G_nb, G_op = g["p"], g["group"], g["loc"], g["G_nb"], g["G_op"]
    I, R = pm.n_local, pm.n_remote
    RR1 = np.zeros((R, R)); RR2 = np.zeros((R, R))
    RS1 = np.zeros((R, I)); RS2 = np.zeros((R, I))
    entry = _entry_from_groups(pm, g)
    for k in np.flatnonzero(group >= 0):
        r = group[k]
        if p[k] == 0:
            continue
        for G, RR, RS in ((G_nb, RR1, RS1), (G_op, RR2, RS2)):
            for k2 in np.flatnonzero(G[k]):
                f = p[k] * G[k, k2]
                r2 = group[k2]
                if r2 == r:
                    continue
                if r2 >= 0:
                    RR[r, r2] += f
                else:
                    RS[r, loc[k2]] += f
    measured = pi_R > 0
    for r in np.flatnonzero(measured):
        for M in (RR1, RR2, RS1, RS2):
            M[r] /= pi_R[r]
    keep_cg = ~measured
    pm.lam_RR1 = np.where(keep_cg[:, None], pm.lam_RR1, RR1)
    pm.lam_RR2 = np.where(keep_cg[:, None], pm.lam_RR2, RR2)
    pm.lam_RS1 = np.where(keep_cg[:, None], pm.lam_RS1, RS1)
    pm.lam_RS2 = np.where(keep_cg[:, None], pm.lam_RS2, RS2)

    rates = local_to_remote_rates(pm, pi_L, pi_R, warn=warn)          # eq. 24 / 52
    gap = np.zeros(R)
    for n, rs in enumerate(pm.remote):
        gap[n] = rates[n] * pi_L[rs.local] - entry[n]
    pm.set_local_to_remote(rates)
    return dict(pi_local=pi_L, pi_remote=pi_R, entry=entry, balance_gap=gap,
                min_rate=float(rates.min()) if R else np.nan,
                n_cg_rows=int(keep_cg.sum()))


# =============================================================================
# Adopted update (variant C): boundary-consistent block + hazard measured on the
# neighbouring block. Every element below is an INFERENCE (not in CG); the
# reasons and the measurements against the DES are in
# docs/finding-cg-eq24-negative-rates.md and notes/.
# =============================================================================
BIG_RATE = 1e4      # multiple of the largest exit rate used for "leave at once"


def onset_factor(mu_eff: float, mu_i: float, mu_cause: float) -> float:
    """Slow-down of the onset of a remote phenomenon at a buffer boundary.

    Inference. A remote state (cause rate mu_cause) of a machine in local state i
    (rate mu_i) begins when an adjacent buffer of the other side empties/fills,
    i.e. at a speed proportional to (machine rate - cause rate). When the
    machine is slowed to mu_eff by the buffer of this block, that speed is
    (mu_eff - mu_cause), hence the factor
        clip((mu_eff - mu_cause) / (mu_i - mu_cause), 0, 1).
    For a complete cause (mu_cause = 0) it equals CG eq. 1 (mu_eff / mu_i);
    for mu_eff <= mu_cause the onset is impossible (the adjacent buffer cannot
    empty/fill): no passage between blocking and starvation in that case.
    """
    if mu_i <= mu_cause:
        return 0.0
    return float(np.clip((mu_eff - mu_cause) / (mu_i - mu_cause), 0.0, 1.0))


def cross_source_rates(pm: PseudoMachine, mu_eff=None) -> np.ndarray:
    """Onset of a remote phenomenon of one source while in a remote state of another.

    Split/merge only (a serial pseudo-machine has one source). INFERENCE
    ("dominant cause"), not in CG / BL. Motivation (notes/diag_network.py, merge4):
    without these transitions a merge machine that is partially blocked downstream
    most of the time cannot be starved by its sibling input in that time, while the
    exposure of the sibling block (`exposure`) does count it; the starvation state
    then has half the probability it has in the sibling block.

    From (s, j, i) with rate mu_r (machine slowed by cause s) to (s2, j2, i):
        lam_SR[i, (s2, j2, i)] * onset_factor(mu_r, mu_i, mu_(s2, j2))
    i.e. the onset rate from the local state, slowed as in `onset_factor` (the
    buffer that causes s2 empties / fills at a speed proportional to
    mu_r - mu_(s2, j2)); zero unless the new cause is more binding
    (mu_(s2, j2) < mu_r): the slower cause dominates. Leaving (s2, j2, i) when
    the cause s2 ends goes to the local state (CG eq. 20 / 49): while the
    machine was held by s2 the buffer that caused s has moved away from its
    boundary. mu_eff (optional, per remote state) replaces mu_r when the
    machine is slowed further by the buffer of its own block
    (`consistent_block_psi`).
    """
    R = pm.n_remote
    out = np.zeros((R, R))
    for n, r in enumerate(pm.remote):
        m_r = r.mu if mu_eff is None else mu_eff[n]
        m_i = pm.mu_local[r.local]
        for n2, r2 in enumerate(pm.remote):
            if r2.source == r.source or r2.local != r.local:
                continue
            lam = pm.lam_SR[r.local, n2]
            if lam > 0:
                out[n, n2] = lam * onset_factor(m_r, m_i, r2.mu)
    return out


def consistent_block_psi(pu: PseudoMachine, pd: PseudoMachine, big: float = BIG_RATE):
    """psi arrays for bbsolver.solve_block with two boundary rules (inference).

    Start: CG eq. 1 applied to the whole slowed pseudo-machine (`block_psi`,
    mode "uniform").
    (a) No "starved and blocked" state: at the empty buffer, a remote blocking
        state of Md whose rate exceeds the rate imposed by Mu does not bind (the
        machine runs at the lower, starved rate and the buffer downstream of it
        drains), so it is left at once towards its local state; symmetrically at
        the full buffer for the remote starvation states of Mu. "At once" =
        a rate `big` times the largest exit rate; its bias is O(1/big).
    (b) The local -> remote transitions of the slowed pseudo-machine are scaled
        with `onset_factor` instead of CG eq. 1; split/merge: the same for the
        remote -> remote transitions between sources (`cross_source_rates`)
        from a remote state whose rate exceeds the imposed one.
    """
    psi_u, psi_d = block_psi(pu, pd, "uniform")
    psi_u, psi_d = psi_u.copy(), psi_d.copy()
    scale = big * max(pu.rates().sum(1).max(), pd.rates().sum(1).max(), 1.0)
    for i_u, m_u in enumerate(pu.mu):                     # empty buffer, Mu in state i_u
        for n, r in enumerate(pd.remote):
            i, m_i = r.local, pd.mu_local[r.local]
            if r.mu > m_u:                                # rule (a)
                psi_d[i_u][pd.n_local + n, i] += scale
            if m_u < m_i:                                 # rule (b)
                psi_d[i_u][i, pd.n_local + n] = pd.lam_SR[i, n] * onset_factor(m_u, m_i, r.mu)
        if pd.lam_RR3 is not None:                        # rule (b), split/merge
            _cross_psi(pd, psi_d[i_u], m_u)
    for j_d, m_d in enumerate(pd.mu):                     # full buffer, Md in state j_d
        for n, r in enumerate(pu.remote):
            i, m_i = r.local, pu.mu_local[r.local]
            if r.mu > m_d:
                psi_u[j_d][pu.n_local + n, i] += scale
            if m_d < m_i:
                psi_u[j_d][i, pu.n_local + n] = pu.lam_SR[i, n] * onset_factor(m_d, m_i, r.mu)
        if pu.lam_RR3 is not None:
            _cross_psi(pu, psi_u[j_d], m_d)
    return psi_u, psi_d


def _cross_psi(pm: PseudoMachine, psi: np.ndarray, m_other: float) -> None:
    """Rule (b) for `cross_source_rates` at a boundary where the other machine of
    the block runs at m_other: remote states faster than m_other are slowed to it."""
    I = pm.n_local
    mu_r = np.array([r.mu for r in pm.remote])
    slowed = mu_r > m_other
    if not np.any(slowed):
        return
    X = cross_source_rates(pm, np.minimum(mu_r, m_other))
    psi[I:, I:][slowed] = X[slowed]


def solve_consistent_block(pu: PseudoMachine, pd: PseudoMachine, N: float,
                           big: float = BIG_RATE, **kw) -> BlockRecord:
    """Solve a block with `consistent_block_psi` and keep a snapshot."""
    from tm_markov_engines.bbsolver import solve_block
    psi_u, psi_d = consistent_block_psi(pu, pd, big)
    lam_u, lam_d = pu.rates(), pd.rates()
    sol = solve_block(pu.mu, lam_u, pd.mu, lam_d, N, psi_u=psi_u, psi_d=psi_d, **kw)
    return BlockRecord(sol, pu.mu.copy(), lam_u, pd.mu.copy(), lam_d, psi_u, psi_d, float(N))


def exposure(pm: PseudoMachine, opposite: PseudoMachine, rec, source: int = 0) -> np.ndarray:
    """Exposure to each remote state of pm, measured on the neighbouring block.

    Inference. Time in which the real machine is in the local state i of the
    remote state and can start it: states of the opposite pseudo-machine with
    local i, weighted with `onset_factor` when the opposite pseudo-machine is in
    a remote state of its own (machine slowed by the other side); boundary
    states are counted only where the boundary does not bind.
    Split/merge: only the remote states of `source`; the boundary follows the
    kind of the source; the rates of the opposite pseudo-machine (flows of the
    source buffer) are converted to flows of pm's buffer with conv[source]
    before `onset_factor` (all its arguments must be in the same unit).
    """
    s = rec.sol
    conv = pm.conv[source] if pm.n_sources else 1.0
    if _source_kind(pm, source) == "starve":   # rows Mu (neighbour), columns opposite; empty side
        body, edge, mu_other = s.p_int + s.pN, s.p0, rec.mu_u
    else:                    # block l(k): rows opposite Mu(k), columns Md(k); full side
        body, edge, mu_other = (s.p_int + s.p0).T, s.pN.T, rec.mu_d
    W = np.zeros(pm.n_remote)
    for n, r in enumerate(pm.remote):
        if r.source != source:
            continue
        i, m_i = r.local, pm.mu_local[r.local]
        for so in range(opposite.size):
            if opposite.local_index(so) != i:
                continue
            m_s = opposite.mu[so]
            f = 1.0 if so < opposite.n_local else onset_factor(
                m_s if conv == 1.0 else m_s * conv, m_i, r.mu)
            W[n] += body[:, so].sum() * f
            W[n] += sum(edge[a, so] for a, m_a in enumerate(mu_other) if m_a >= m_s) * f
    return W


NEG_TOL = 1e-9     # relative size below which a negative frequency or exposure is round-off


def _nonneg(x: np.ndarray, scale: float, what: str, pm: "PseudoMachine") -> tuple:
    """Entry frequencies and exposures are sums of non-negative terms; a negative value can
    only come from round-off of the block solution (a vanishing boundary probability, found
    with buffers N >> 1). Values in (-NEG_TOL * scale, 0) are taken as zero and counted;
    anything more negative is an error, never clipped. Returns (values, number rounded)."""
    neg = x < 0
    if np.any(x < -NEG_TOL * scale):
        raise PseudoMachineError(f"{pm.side}-pseudo-machine of block {pm.buffer}: negative {what} "
                                 f"{x.min():.3e} (tolerance {NEG_TOL * scale:.1e})")
    return np.where(neg, 0.0, x), int(neg.sum())


def update_hazard(pm: PseudoMachine, neighbour: PseudoMachine,
                  opposite: PseudoMachine, rec, source: int = 0) -> dict:
    """Update the unknown rates of pm from the neighbouring block (adopted method).

    Upstream pm = Mu(k): neighbour Mu(k-1), opposite Md(k-1), rec = l(k-1).
    Downstream pm = Md(k-1): neighbour Md(k), opposite Mu(k), rec = l(k).

    1. Remote rows: CG eqs. 17-22 (upstream) / 46-51 (downstream), unchanged
       (`refresh_from_neighbour`; the rows driven by the machine itself are
       constant).
    2. Local -> remote rates (replaces CG eq. 24 / 52; inference):
           lam_{i,(j,i)} = entry frequency into (j, i) / exposure,
       both measured on the neighbouring block, where the phenomenon is
       represented by the buffer level (`entry_frequencies`, `exposure`).
       Non-negative by construction. Motivation: with the exact (DES)
       probabilities CG eq. 24 / 52 is negative on all serial cases of CG
       (docs/finding-cg-eq24-negative-rates.md); a frequency divided by the exposure of
       the own block instead couples the errors of neighbouring blocks.
    Split/merge: one call per source; only the remote states of `source` are
    updated, from the block of that source (`neighbour` must be the stored
    neighbour of that source); rows of all sources are refreshed.
    Returns diagnostics: entry frequencies, exposures, rates, and `rounded_to_zero` (number of
    negative round-off values set to 0, see `_nonneg`).
    """
    E = entry_frequencies(pm, opposite, rec, source)
    W = exposure(pm, opposite, rec, source)
    # tolerance: E is a frequency (unit of a rate), W a probability (at most 1)
    rate_scale = max(float(np.max(rec.lam_u)), float(np.max(rec.lam_d)), float(np.max(rec.mu_u)),
                     float(np.max(rec.mu_d)), 1e-300)
    E, nE = _nonneg(E, rate_scale, "entry frequency", pm)
    W, nW = _nonneg(W, 1.0, "exposure", pm)
    if pm.n_sources > 1:
        if neighbour is not pm.neighbours[source]:
            raise PseudoMachineError("neighbour is not the stored neighbour of this source")
        refresh_from_neighbour(pm)
    else:
        refresh_from_neighbour(pm, neighbour)
    if pm.n_remote and np.any((E > 0) & (W <= 0)):
        bad = [pm.describe()[pm.n_local + n] for n in np.flatnonzero((E > 0) & (W <= 0))]
        raise PseudoMachineError(f"{pm.side}-pseudo-machine of block {pm.buffer}: entries without "
                                 f"exposure for {bad}")
    rates = np.where(W > 0, E / np.where(W > 0, W, 1.0), 0.0)
    if pm.n_sources > 1:
        mine = np.zeros(pm.n_remote, dtype=bool)
        mine[pm.remote_of_source(source)] = True
        rates = np.where(mine, rates, pm.local_to_remote)
    pm.set_local_to_remote(rates)
    return dict(entry=E, exposure=W, rates=rates, rounded_to_zero=nE + nW)
