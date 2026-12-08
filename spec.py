# -*- coding: utf-8 -*-
"""
spec.py - the single domain object of the project.

A line is a network of Markovian continuous-flow machines connected by finite
buffers. Every engine (DES, BBsolver, decomposition) receives a `LineSpec` and
never reads the input file directly.

Notation (Tan & Gershwin, ORC-381-07, Sec. 3; Colledani & Gershwin 2011):
- mu[i]          maximum processing rate of the machine in state i (mu_i >= 0)
- lam[i, i']     transition rate from state i to state i' (lambda_ii');
                 the diagonal is minus the sum of the off-diagonal row (generator)
- N              buffer capacity

Conventions:
- Indices are 0-based everywhere. Names ("M1", "B1") keep the 1-based numbering
  of the DES Excel input.
- Flow fractions live ONLY on buffers:
    perc_up   = fraction of the upstream machine's output sent to this buffer
    perc_down = fraction of the downstream machine's input taken from this buffer
  Same semantics as `perc_up` / `perc_down` in the DES lib/sysdef.py.
  Machines only carry their kind (general / split / merge).

Materials (optional, "static multi-material", Bolognesi-Laudi 2012 = BL, Sec. 4.2-4.3):
- `MaterialSpec`: material names, target set T, feed composition of every source
  machine, separation matrix Q of every separator (a split machine with Q).
- The composition of every buffer is constant in time (constant feeds, constant Q,
  fixed merge weights perc_down, no loops), so `material_balance` computes it once
  and fixes the fractions of the separators (BL eqs. 4.10-4.12); `material_kpis`
  turns machine throughputs (DES or decomposition) into per-material flows, purity,
  grade and recovery (BL Sec. 4.3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components

FRACTION_TOL = 1e-6      # tolerance on "sum of fractions = 1"
MATERIAL_PERC_TOL = 1e-9 # perc_up of a separator vs the value fixed by the materials
STATIONARY_TOL = 1e-10   # max accepted residual of  pi * lam = 0


class MachineKind(str, Enum):
    GENERAL = "general"   # 1 input / 1 output (or source / sink)
    SPLIT = "split"       # 1 input / >= 2 outputs
    MERGE = "merge"       # >= 2 inputs / 1 output

    @classmethod
    def parse(cls, value: str) -> "MachineKind":
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            raise ValueError(f"invalid machine kind: {value!r} "
                             f"(allowed: General, Split, Merge)") from None


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=float, copy=True)
    a.setflags(write=False)
    return a


def generator_from_rates(rates: np.ndarray) -> np.ndarray:
    """Build the generator from a matrix of off-diagonal transition rates.

    The input diagonal is ignored and recomputed as
    lam[i, i] = -sum_{i' != i} lam[i, i'] (Tan & Gershwin, eqs. 49-50).
    Negative off-diagonal rates are an error and are never corrected.
    """
    R = np.array(rates, dtype=float, copy=True)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"rate matrix is not square: shape {R.shape}")
    off = ~np.eye(R.shape[0], dtype=bool)
    if not np.all(np.isfinite(R[off])):
        raise ValueError("non-finite off-diagonal transition rates")
    if np.any(R[off] < 0):
        i, j = np.argwhere((R < 0) & off)[0]
        raise ValueError(f"negative off-diagonal rate: lam[{i},{j}] = {R[i, j]}")
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(R, -R.sum(axis=1))
    return R


def stationary_distribution(lam: np.ndarray) -> np.ndarray:
    """Stationary distribution pi of an irreducible chain: pi lam = 0, sum pi = 1.

    Solved in the least-squares sense on the augmented system [lam^T; 1^T]. The
    residual is checked: a large residual is an error (non-ergodic or
    ill-conditioned chain), it is never silently accepted.
    """
    n = lam.shape[0]
    A = np.vstack([lam.T, np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = np.linalg.norm(A @ pi - b)
    scale = max(1.0, np.abs(lam).max())
    if res > STATIONARY_TOL * scale or np.any(pi < -STATIONARY_TOL):
        raise ValueError(f"unreliable stationary distribution "
                         f"(residual {res:.2e}, min pi {pi.min():.2e})")
    return pi


# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class MachineSpec:
    """Markovian continuous-flow machine (Tan & Gershwin, Sec. 3).

    mu  : maximum rates per state, shape (S,)
    lam : generator, shape (S, S); rebuilt with `generator_from_rates`, so the
          diagonal passed in is ignored
    kind: general / split / merge
    """
    name: str
    mu: np.ndarray
    lam: np.ndarray
    kind: MachineKind = MachineKind.GENERAL

    def __post_init__(self):
        mu = np.asarray(self.mu, dtype=float).ravel()
        if mu.size == 0:
            raise ValueError(f"{self.name}: no states")
        if not np.all(np.isfinite(mu)) or np.any(mu < 0):
            raise ValueError(f"{self.name}: invalid processing rates {mu}")
        lam = generator_from_rates(self.lam)
        if lam.shape != (mu.size, mu.size):
            raise ValueError(f"{self.name}: lam has shape {lam.shape}, "
                             f"expected ({mu.size}, {mu.size})")
        if mu.size > 1:
            adj = (lam > 0) & ~np.eye(mu.size, dtype=bool)
            ncomp, _ = connected_components(adj, directed=True, connection="strong")
            if ncomp != 1:
                raise ValueError(f"{self.name}: Markov chain is not irreducible "
                                 f"({ncomp} communicating classes)")
        if not np.any(mu > 0):
            raise ValueError(f"{self.name}: all processing rates are zero")
        object.__setattr__(self, "mu", _readonly(mu))
        object.__setattr__(self, "lam", _readonly(lam))
        object.__setattr__(self, "kind", MachineKind.parse(self.kind)
                           if not isinstance(self.kind, MachineKind) else self.kind)

    @property
    def n_states(self) -> int:
        return self.mu.size

    @property
    def pi(self) -> np.ndarray:
        """Stationary distribution of the isolated machine."""
        return stationary_distribution(self.lam)

    @property
    def avg_rate(self) -> float:
        """Average processing rate of the isolated machine, sum_i pi_i mu_i."""
        return float(self.pi @ self.mu)

    @property
    def efficiency(self) -> float:
        """Stationary probability of the states with mu > 0."""
        return float(self.pi[self.mu > 0].sum())


@dataclass(frozen=True)
class BufferSpec:
    """Finite buffer between two machines.

    upstream / downstream: 0-based machine indices.
    perc_up   : fraction of the output of `upstream` sent here (1 if not split)
    perc_down : fraction of the input of `downstream` taken from here (1 if not merge)
    """
    name: str
    N: float
    upstream: int
    downstream: int
    perc_up: float = 1.0
    perc_down: float = 1.0

    def __post_init__(self):
        if not np.isfinite(self.N) or self.N <= 0:
            raise ValueError(f"{self.name}: invalid capacity N = {self.N}")
        if self.upstream == self.downstream:
            raise ValueError(f"{self.name}: upstream and downstream coincide")
        for k in ("perc_up", "perc_down"):
            v = getattr(self, k)
            if not np.isfinite(v) or not (0 < v <= 1 + FRACTION_TOL):
                raise ValueError(f"{self.name}: {k} = {v} outside (0, 1]")
        object.__setattr__(self, "N", float(self.N))
        object.__setattr__(self, "upstream", int(self.upstream))
        object.__setattr__(self, "downstream", int(self.downstream))
        object.__setattr__(self, "perc_up", float(self.perc_up))
        object.__setattr__(self, "perc_down", float(self.perc_down))


@dataclass(frozen=True)
class SimSettings:
    """DES parameters. Defaults follow the project protocol
    (5 replications, 10^6 time units, warm-up 10^5)."""
    n_runs: int = 5
    duration: float = 1e6
    warmup: float = 1e5

    def __post_init__(self):
        if self.n_runs < 1 or self.duration <= 0 or not (0 <= self.warmup < self.duration):
            raise ValueError(f"invalid simulation settings: {self}")


# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class MaterialSpec:
    """Materials of a static multi-material line (BL Sec. 4.2.2-4.2.3).

    names      : material (element) names, n of them
    target     : per material, True if it belongs to the target set T
    feed       : {source machine index: composition (n,)}, mass fractions of the
                 material entering the system at that machine (BL vectors I)
    separation : {separator machine index: Q (n, S)}, Q[n, s] = mass fraction of
                 material n entering the machine that is sent to its s-th output
                 buffer (outputs in LineSpec.buffers_out order; BL matrix Q_i with
                 the routing vector replaced by the buffer order). Rows sum to 1.
    A split machine without Q is a plain splitter (BL Sec. 4.2.3.3: composition
    unchanged, fractions perc_up given). Checks that involve the network are done
    by LineSpec.
    """
    names: tuple
    target: tuple
    feed: dict
    separation: dict = field(default_factory=dict)

    def __post_init__(self):
        names = tuple(str(x) for x in self.names)
        if not names or len(set(names)) != len(names):
            raise ValueError(f"materials: empty or duplicate names {names}")
        target = tuple(bool(t) for t in self.target)
        if len(target) != len(names):
            raise ValueError("materials: one target flag per material is required")
        n = len(names)
        feed = {}
        for m, c in dict(self.feed).items():
            c = np.asarray(c, dtype=float).ravel()
            if c.size != n or not np.all(np.isfinite(c)) or np.any(c < 0):
                raise ValueError(f"materials: invalid feed composition of machine {m}: {c}")
            if abs(c.sum() - 1) > FRACTION_TOL:
                raise ValueError(f"materials: feed composition of machine {m} sums to {c.sum():.9g}")
            feed[int(m)] = _readonly(c)
        if not feed:
            raise ValueError("materials: no feed composition")
        sep = {}
        for m, Q in dict(self.separation).items():
            Q = np.asarray(Q, dtype=float)
            if Q.ndim != 2 or Q.shape[0] != n or Q.shape[1] < 2:
                raise ValueError(f"materials: Q of machine {m} has shape {Q.shape}, "
                                 f"expected ({n}, >= 2)")
            if not np.all(np.isfinite(Q)) or np.any(Q < 0) or np.any(Q > 1 + FRACTION_TOL):
                raise ValueError(f"materials: Q of machine {m} has entries outside [0, 1]")
            bad = np.abs(Q.sum(axis=1) - 1) > FRACTION_TOL
            if np.any(bad):
                raise ValueError(f"materials: Q of machine {m}, rows {list(np.flatnonzero(bad))} "
                                 f"(materials {[names[i] for i in np.flatnonzero(bad)]}) do not sum to 1")
            sep[int(m)] = _readonly(Q)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "feed", feed)
        object.__setattr__(self, "separation", sep)

    @property
    def n(self) -> int:
        return len(self.names)

    @property
    def target_mask(self) -> np.ndarray:
        return np.array(self.target, dtype=bool)


@dataclass(frozen=True, eq=False)
class LineSpec:
    """Network of machines and buffers, validated at construction.

    Checked constraints:
    - upstream/downstream indices exist; the network is weakly connected and
      acyclic (project choice: closed lines are out of scope)
    - general: <= 1 input buffer and <= 1 output buffer
    - split  : >= 2 output buffers, <= 1 input buffer, sum perc_up = 1
    - merge  : >= 2 input buffers, <= 1 output buffer, sum perc_down = 1
    - materials (optional): a feed for every source and only for sources, Q only
      on split machines with one column per output, every separator output with
      positive flow, and perc_up of every separator output equal to the value
      fixed by the materials (BL eq. 4.10; see `with_materials`)
    """
    machines: tuple
    buffers: tuple
    name: str = ""
    materials: "MaterialSpec | None" = None
    _topo: tuple = field(default=(), init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "machines", tuple(self.machines))
        object.__setattr__(self, "buffers", tuple(self.buffers))
        M, B = self.machines, self.buffers
        if len(M) < 2 or len(B) < 1:
            raise ValueError("at least 2 machines and 1 buffer are required")
        names = [m.name for m in M] + [b.name for b in B]
        if len(set(names)) != len(names):
            raise ValueError("duplicate machine/buffer names")
        for b in B:
            for k in (b.upstream, b.downstream):
                if not 0 <= k < len(M):
                    raise ValueError(f"{b.name}: machine {k} does not exist")
        pairs = [(b.upstream, b.downstream) for b in B]
        if len(set(pairs)) != len(pairs):
            raise ValueError("two buffers connect the same pair of machines")
        self._check_kinds()
        self._check_connected()
        object.__setattr__(self, "_topo", tuple(self._topological_order()))
        if self.materials is not None:
            self._check_materials()

    # --- adjacency ------------------------------------------------------------
    def buffers_in(self, m: int) -> list:
        """Indices of the buffers upstream of machine m, in definition order."""
        return [j for j, b in enumerate(self.buffers) if b.downstream == m]

    def buffers_out(self, m: int) -> list:
        """Indices of the buffers downstream of machine m, in definition order."""
        return [j for j, b in enumerate(self.buffers) if b.upstream == m]

    @property
    def sources(self) -> list:
        return [m for m in range(len(self.machines)) if not self.buffers_in(m)]

    @property
    def sinks(self) -> list:
        return [m for m in range(len(self.machines)) if not self.buffers_out(m)]

    @property
    def machine_order(self) -> list:
        """Machines in topological order (Kahn; ties broken by increasing index)."""
        return list(self._topo)

    @property
    def buffer_order(self) -> list:
        """Buffers in topological order: each buffer comes after all the buffers
        feeding its upstream machine. This is the order of the forward sweep."""
        pos = {m: k for k, m in enumerate(self._topo)}
        return sorted(range(len(self.buffers)),
                      key=lambda j: (pos[self.buffers[j].upstream],
                                     pos[self.buffers[j].downstream], j))

    @property
    def is_serial(self) -> bool:
        return all(m.kind is MachineKind.GENERAL for m in self.machines) \
            and len(self.sources) == 1 and len(self.sinks) == 1

    # --- validation -----------------------------------------------------------
    def _check_kinds(self):
        for k, m in enumerate(self.machines):
            bi, bo = self.buffers_in(k), self.buffers_out(k)
            up = sum(self.buffers[j].perc_up for j in bo)
            down = sum(self.buffers[j].perc_down for j in bi)
            if m.kind is MachineKind.GENERAL:
                if len(bi) > 1 or len(bo) > 1:
                    raise ValueError(f"{m.name}: general machine with {len(bi)} inputs "
                                     f"and {len(bo)} outputs (use Split/Merge)")
            elif m.kind is MachineKind.SPLIT:
                if len(bo) < 2 or len(bi) > 1:
                    raise ValueError(f"{m.name}: split requires >= 2 outputs and <= 1 "
                                     f"input (found {len(bo)}, {len(bi)})")
            elif m.kind is MachineKind.MERGE:
                if len(bi) < 2 or len(bo) > 1:
                    raise ValueError(f"{m.name}: merge requires >= 2 inputs and <= 1 "
                                     f"output (found {len(bi)}, {len(bo)})")
            if bo and abs(up - 1) > FRACTION_TOL:
                raise ValueError(f"{m.name}: sum of perc_up over outputs = {up:.9g} != 1")
            if bi and abs(down - 1) > FRACTION_TOL:
                raise ValueError(f"{m.name}: sum of perc_down over inputs = {down:.9g} != 1")

    def _check_materials(self):
        mat = self.materials
        self._check_material_structure(mat)
        bal = material_balance(self)
        for j, f in bal.separator_fractions.items():
            if abs(self.buffers[j].perc_up - f) > MATERIAL_PERC_TOL:
                raise ValueError(f"{self.buffers[j].name}: perc_up = {self.buffers[j].perc_up:.9g}, "
                                 f"the materials fix it to {f:.9g} (BL eq. 4.10); "
                                 f"build the line with with_materials()")

    def _check_material_structure(self, mat):
        if not isinstance(mat, MaterialSpec):
            raise TypeError("materials must be a MaterialSpec")
        src = set(self.sources)
        if set(mat.feed) != src:
            names = lambda ks: sorted(self.machines[k].name if 0 <= k < len(self.machines)
                                      else str(k) for k in ks)
            raise ValueError(f"materials: feed compositions given for {names(mat.feed)}, "
                             f"sources are {names(src)}")
        for m, Q in mat.separation.items():
            if not 0 <= m < len(self.machines) or self.machines[m].kind is not MachineKind.SPLIT:
                raise ValueError(f"materials: separation matrix on machine {m}, which is not a split")
            if Q.shape[1] != len(self.buffers_out(m)):
                raise ValueError(f"materials: Q of {self.machines[m].name} has {Q.shape[1]} columns, "
                                 f"the machine has {len(self.buffers_out(m))} outputs")

    def with_materials(self, materials: "MaterialSpec", check_tol: "float | None" = None) -> "LineSpec":
        """Same line with `materials`, perc_up of every separator output replaced by the
        value fixed by the materials (BL eq. 4.10). With check_tol, the current
        perc_up must already agree within check_tol (e.g. a workbook with rounded
        fractions); otherwise they are placeholders."""
        tmp = LineSpec(self.machines, self.buffers, self.name)
        tmp._check_material_structure(materials)
        fr = _separator_fractions(tmp, materials)
        buffers = list(self.buffers)
        for j, f in fr.items():
            b = buffers[j]
            if check_tol is not None and abs(b.perc_up - f) > check_tol:
                raise ValueError(f"{b.name}: perc_up = {b.perc_up:.9g} differs from {f:.9g}, "
                                 f"fixed by the materials (BL eq. 4.10), by more than {check_tol:g}")
            buffers[j] = BufferSpec(b.name, b.N, b.upstream, b.downstream, f, b.perc_down)
        return LineSpec(self.machines, buffers, self.name, materials)

    def _check_connected(self):
        n = len(self.machines)
        adj = np.zeros((n, n), dtype=bool)
        for b in self.buffers:
            adj[b.upstream, b.downstream] = True
        ncomp, _ = connected_components(adj, directed=True, connection="weak")
        if ncomp != 1:
            raise ValueError(f"network is not connected ({ncomp} components)")

    def _topological_order(self) -> list:
        n = len(self.machines)
        indeg = [len(self.buffers_in(m)) for m in range(n)]
        ready = sorted(m for m in range(n) if indeg[m] == 0)
        order = []
        while ready:
            m = ready.pop(0)
            order.append(m)
            for j in self.buffers_out(m):
                d = self.buffers[j].downstream
                indeg[d] -= 1
                if indeg[d] == 0:
                    ready.append(d)
                    ready.sort()
        if len(order) != n:
            cyc = [self.machines[m].name for m in range(n) if m not in order]
            raise ValueError(f"the network contains a cycle (machines {cyc}): "
                             f"closed lines are not supported")
        return order

    # --- utilities ------------------------------------------------------------
    def machine_index(self, name: str) -> int:
        for k, m in enumerate(self.machines):
            if m.name == name:
                return k
        raise KeyError(name)

    def summary(self) -> str:
        rows = [f"LineSpec {self.name!r}: {len(self.machines)} machines, "
                f"{len(self.buffers)} buffers, serial={self.is_serial}"]
        for m in self.machines:
            rows.append(f"  {m.name:>4} {m.kind.value:<7} S={m.n_states} "
                        f"mu={np.array2string(m.mu, precision=4)} "
                        f"avg rate={m.avg_rate:.5f}")
        for b in self.buffers:
            rows.append(f"  {b.name:>4} N={b.N:g} "
                        f"{self.machines[b.upstream].name}->{self.machines[b.downstream].name} "
                        f"perc_up={b.perc_up:.6g} perc_down={b.perc_down:.6g}")
        if self.materials is not None:
            mat = self.materials
            rows.append(f"  materials: {', '.join(n + ('*' if t else '') for n, t in zip(mat.names, mat.target))}"
                        f" (* = target); separators: "
                        f"{', '.join(self.machines[m].name for m in sorted(mat.separation)) or 'none'}")
        return "\n".join(rows)


def serial_line(machines: Sequence[tuple], capacities: Sequence[float],
                name: str = "") -> LineSpec:
    """Build a serial line from [(mu, lam), ...] and [N1, N2, ...]."""
    if len(capacities) != len(machines) - 1:
        raise ValueError("len(machines) - 1 capacities are required")
    M = [MachineSpec(f"M{k + 1}", mu, lam) for k, (mu, lam) in enumerate(machines)]
    B = [BufferSpec(f"B{k + 1}", N, k, k + 1) for k, N in enumerate(capacities)]
    return LineSpec(M, B, name=name)


# ----------------------------------------------------------------------------
# Static multi-material balance and KPIs (BL Secs. 4.2.3, 4.3)
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class MaterialBalance:
    """Compositions of a static multi-material line (constant in time).

    conc_in            : (K, n) composition of the material entering each machine
                         (source: feed; merge: BL eq. 4.12; otherwise its input buffer)
    conc_buffer        : (B, n) composition of the flow into each buffer (BL c_j)
    separator_fractions: {buffer index: perc_up fixed by the materials} for the
                         outputs of the separators (BL eq. 4.10)
    """
    conc_in: np.ndarray
    conc_buffer: np.ndarray
    separator_fractions: dict


def _balance(spec: LineSpec, mat: MaterialSpec) -> MaterialBalance:
    """BL eqs. 4.10-4.12 in topological order of the machines.

    Separator m with input composition c and matrix Q, output s:
        f_s = sum_n c_n Q[n, s]                      (BL eq. 4.10)
        c_s = diag(Q[:, s]) c / f_s                  (BL eq. 4.11)
    Merge m with inputs b and weights U_b = perc_down(b):
        c = sum_b U_b c_b                            (BL eq. 4.12)
    General machines and plain splitters do not change the composition.
    """
    K, B = len(spec.machines), len(spec.buffers)
    conc_in = np.full((K, mat.n), np.nan)
    conc_b = np.full((B, mat.n), np.nan)
    fr = {}
    for m in spec.machine_order:
        ins = spec.buffers_in(m)
        if not ins:
            if m not in mat.feed:
                raise ValueError(f"materials: no feed composition for source {spec.machines[m].name}")
            c = np.array(mat.feed[m])
        else:
            c = sum(spec.buffers[j].perc_down * conc_b[j] for j in ins)      # eq. 4.12
        conc_in[m] = c
        outs = spec.buffers_out(m)
        Q = mat.separation.get(m)
        for s, j in enumerate(outs):
            if Q is None:
                conc_b[j] = c
                continue
            f = float(c @ Q[:, s])                                          # eq. 4.10
            if f <= 0:
                raise ValueError(f"materials: no material of {spec.machines[m].name} reaches "
                                 f"{spec.buffers[j].name} (fraction 0; remove the buffer)")
            conc_b[j] = Q[:, s] * c / f                                     # eq. 4.11
            fr[j] = f
    conc_in.setflags(write=False)
    conc_b.setflags(write=False)
    return MaterialBalance(conc_in, conc_b, fr)


def _separator_fractions(spec: LineSpec, mat: MaterialSpec) -> dict:
    return _balance(spec, mat).separator_fractions


def material_balance(spec: LineSpec) -> MaterialBalance:
    """Compositions of every machine input and buffer of `spec` (BL eqs. 4.10-4.12)."""
    if spec.materials is None:
        raise ValueError(f"{spec.name or 'line'}: no materials defined")
    return _balance(spec, spec.materials)


@dataclass(frozen=True, eq=False)
class MaterialKPIs:
    """Per-material performance of a static multi-material line (BL Sec. 4.3).

    Streams: every buffer (flow into it) and every output machine (its product,
    i.e. the material it processes). For a stream with total flow F and composition c:
      flow_mat  = F c                      per-material throughput
      purity    = c                        mass fraction of each material
      grade     = sum_{n in T} c_n         purity of the target set (BL "grade")
      eff_flow  = F grade                  effective throughput (BL)
      recovery  = F c_n / feed_n           fraction of material n fed to the system
                                           that reaches the stream
      target_recovery = sum_T F c_n / sum_T feed_n   (BL "recovery")
    feed_n = sum over sources of TH_source * feed composition.
    closure  : per material, (sum over outputs of flow_mat) / feed - 1 (mass balance;
               0 up to round-off with decomposition throughputs, ~1e-5 with DES time
               averages).
    Recovery of a material that is not fed is NaN; target quantities are NaN when
    the target set is empty.
    """
    names: tuple
    target: tuple
    outputs: tuple            # names of the output machines
    feed: np.ndarray          # (n,)
    out_flow: np.ndarray      # (S,)
    out_flow_mat: np.ndarray  # (S, n)
    out_purity: np.ndarray    # (S, n)
    out_recovery: np.ndarray  # (S, n)
    out_grade: np.ndarray     # (S,)
    out_target_recovery: np.ndarray  # (S,)
    out_eff_flow: np.ndarray  # (S,)
    buffers: tuple
    buf_flow: np.ndarray      # (B,)
    buf_flow_mat: np.ndarray  # (B, n)
    buf_purity: np.ndarray    # (B, n)
    buf_recovery: np.ndarray  # (B, n)
    buf_grade: np.ndarray     # (B,)
    buf_target_recovery: np.ndarray  # (B,)
    closure: np.ndarray       # (n,)

    def table(self, which: str = "outputs"):
        """pandas DataFrame, one row per output machine ("outputs") or buffer ("buffers")."""
        import pandas as pd
        if which == "outputs":
            idx, F, Fm, c, r, g, tr = (self.outputs, self.out_flow, self.out_flow_mat, self.out_purity,
                                       self.out_recovery, self.out_grade, self.out_target_recovery)
        elif which == "buffers":
            idx, F, Fm, c, r, g, tr = (self.buffers, self.buf_flow, self.buf_flow_mat, self.buf_purity,
                                       self.buf_recovery, self.buf_grade, self.buf_target_recovery)
        else:
            raise ValueError("which must be 'outputs' or 'buffers'")
        cols = {"flow": F, "grade": g, "target_recovery": tr, "effective_flow": F * g}
        for k, n in enumerate(self.names):
            cols[f"flow[{n}]"] = Fm[:, k]
        for k, n in enumerate(self.names):
            cols[f"purity[{n}]"] = c[:, k]
        for k, n in enumerate(self.names):
            cols[f"recovery[{n}]"] = r[:, k]
        return pd.DataFrame(cols, index=pd.Index(list(idx), name="stream"))


def material_kpis(spec: LineSpec, TH) -> MaterialKPIs:
    """KPIs of the materials from the machine throughputs TH (K,), BL Sec. 4.3.

    TH comes from either engine: DES average flowrates or NetworkResult.TH. The flow
    into buffer b is TH[up(b)] * perc_up(b); the product of an output machine m is
    TH[m] with composition conc_in[m] (BL eq. 4.13). With fixed fractions all flows
    are proportional, so purity, grade and recovery do not depend on the dynamics
    (BL Sec. 4.6.1); per-material throughputs do.
    """
    TH = np.asarray(TH, dtype=float).ravel()
    if TH.size != len(spec.machines):
        raise ValueError(f"TH has {TH.size} entries, the line has {len(spec.machines)} machines")
    bal = material_balance(spec)
    mat = spec.materials
    T = mat.target_mask
    feed = sum(TH[m] * mat.feed[m] for m in spec.sources)

    def recov(flow_mat):
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(feed > 0, flow_mat / np.where(feed > 0, feed, 1.0), np.nan)
            tr = (flow_mat[:, T].sum(axis=1) / feed[T].sum()) if T.any() and feed[T].sum() > 0 \
                else np.full(flow_mat.shape[0], np.nan)
        return r, tr

    outs = spec.sinks
    out_flow = TH[outs]
    c_out = bal.conc_in[outs]
    out_mat = out_flow[:, None] * c_out
    out_r, out_tr = recov(out_mat)
    out_g = c_out[:, T].sum(axis=1) if T.any() else np.full(len(outs), np.nan)
    buf_flow = np.array([TH[b.upstream] * b.perc_up for b in spec.buffers])
    buf_mat = buf_flow[:, None] * bal.conc_buffer
    buf_r, buf_tr = recov(buf_mat)
    buf_g = bal.conc_buffer[:, T].sum(axis=1) if T.any() else np.full(len(spec.buffers), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        closure = np.where(feed > 0, out_mat.sum(axis=0) / np.where(feed > 0, feed, 1.0) - 1, np.nan)
    return MaterialKPIs(mat.names, mat.target, tuple(spec.machines[m].name for m in outs), feed,
                        out_flow, out_mat, c_out, out_r, out_g, out_tr, out_flow * out_g,
                        tuple(b.name for b in spec.buffers), buf_flow, buf_mat, bal.conc_buffer,
                        buf_r, buf_g, buf_tr, closure)
