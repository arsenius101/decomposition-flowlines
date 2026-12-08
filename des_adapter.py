# -*- coding: utf-8 -*-
"""
des_adapter.py - run the pyDEScont DES on a LineSpec.

The DES (des/pyDEScont.py) is used unchanged apart from the PORT/BUGFIX edits
marked in that file. Its input is the Excel format it already reads: the spec
is written with `io_excel.write_des_input` (numeric values only) into a
temporary folder and loaded with the DES's own `System` reader.

Protocol (as in CG Sec. 7.2): R replicates, duration T, warm-up
T/10 (fixed by the DES), independent seeds.

Extra measurements (diagnostic, no change of behaviour): an instrumented
subclass of `Simulation` records, after the warm-up,
  - for each machine and state, the time spent free / starved / blocked /
    both (rate reduced by an empty upstream and a full downstream buffer),
    and the material processed in each of these conditions;
  - for each buffer, the time spent empty and full for each pair
    (state of the upstream machine, state of the downstream machine).
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats

from spec import LineSpec, SimSettings, material_kpis

_DES_DIR = Path(__file__).resolve().parent / "des"
if str(_DES_DIR) not in sys.path:
    sys.path.insert(0, str(_DES_DIR))

FREE, STARVED, BLOCKED, BOTH = range(4)
CONDITIONS = ("free", "starved", "blocked", "both")
DEFAULT_SEED = 1010          # same master seed as pyDEScont.main()


def _instrumented_class():
    import pyDEScont as des

    class InstrumentedSimulation(des.Simulation):
        """pyDEScont.Simulation with extra statistics (behaviour unchanged)."""

        def go(self, system):
            self._cond = np.zeros(system.NUM_SERVERS, dtype=int)
            self.cond_time = [np.zeros((m.num_states, 4)) for m in system.M]
            self.cond_flow = [np.zeros((m.num_states, 4)) for m in system.M]
            self.empty_time = []
            self.full_time = []
            for b in system.B:
                nu = system.M[b.upstream - 1].num_states
                nd = system.M[b.downstream - 1].num_states
                self.empty_time.append(np.zeros((nu, nd)))
                self.full_time.append(np.zeros((nu, nd)))
            self._sys = system
            self.joint_time = {}          # key -> time (record_joint only)
            self.joint_trans = {}         # (key_from, key_to) -> number of transitions
            self._joint_key = None
            super().go(system)

        def set_current_flowrate(self, system):
            super().set_current_flowrate(system)
            # A buffer starves its downstream machine only while it stays empty
            # (inflow <= outflow) and blocks its upstream machine only while it
            # stays full (inflow >= outflow). A level that is exactly 0 or N at
            # the start of the interval but is leaving the boundary is not a
            # binding constraint (same 1e-6 threshold as update_events).
            stays_empty, stays_full = [], []
            for j, b in enumerate(system.B):
                fu, fd = self.extrapolate_b(j, system)
                stays_empty.append(b.level == 0 and fu - fd <= 1e-6)
                stays_full.append(b.level == b.capacity and fu - fd >= -1e-6)
            if self.record_joint:
                # time of the interval that has just ended goes to the key of
                # its start; same warm-up rule as evaluate_statistics
                if self._joint_key is not None and self.clock >= self.TRANSITORY:
                    k = self._joint_key
                    self.joint_time[k] = self.joint_time.get(k, 0.0) + (self.clock - self.prev_clock)
                cls = tuple(0 if stays_empty[j] else (2 if stays_full[j] else 1)
                            for j in range(len(system.B)))
                new_key = tuple(int(m.state) for m in system.M) + cls
                if (self._joint_key is not None and new_key != self._joint_key
                        and self.clock >= self.TRANSITORY):
                    tk = (self._joint_key, new_key)
                    self.joint_trans[tk] = self.joint_trans.get(tk, 0) + 1
                self._joint_key = new_key
            for i, m in enumerate(system.M):
                nominal = float(m.flowrate[m.state])
                reduced = m.curr_flowrate < nominal * (1 - 1e-12)
                starved = any(stays_empty[j] for j, b in enumerate(system.B) if b.downstream == i + 1)
                blocked = any(stays_full[j] for j, b in enumerate(system.B) if b.upstream == i + 1)
                if not reduced:
                    c = FREE
                elif starved and blocked:
                    c = BOTH
                elif starved:
                    c = STARVED
                elif blocked:
                    c = BLOCKED
                else:
                    # reduced while no adjacent buffer binds: only possible through
                    # a split/merge partner; recorded as "both" (diagnostic only)
                    c = BOTH
                self._cond[i] = c

        def evaluate_statistics(self, obj, obj_type):
            if self.clock >= self.TRANSITORY:
                lti = self.clock - self.prev_clock
                if obj_type == "M":
                    i = obj.index - 1
                    self.cond_time[i][obj.state, self._cond[i]] += lti
                    self.cond_flow[i][obj.state, self._cond[i]] += obj.curr_flowrate * lti
                else:
                    j = obj.index - 1
                    su = self._sys.M[obj.upstream - 1].state
                    sd = self._sys.M[obj.downstream - 1].state
                    if obj.prec_level == 0 and obj.level == 0:
                        self.empty_time[j][su, sd] += lti
                    elif obj.prec_level == obj.capacity and obj.level == obj.capacity:
                        self.full_time[j][su, sd] += lti
            super().evaluate_statistics(obj, obj_type)

    return InstrumentedSimulation


def _one_run(args):
    source, system, seed, run_id, record_joint = args
    cls = _instrumented_class()
    np.random.seed(seed)                       # pyDEScont draws from the global RNG
    sim = cls(source)
    sim.ID = run_id
    sim.record_joint = record_joint
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):   # progress lines of the DES
        sim.go(system)
    T = sim.clock - sim.TRANSITORY
    return dict(
        avg_flowrate=np.array(sim.avg_flowrate),
        avg_level=np.array(sim.avg_level),
        state_freq=[np.asarray(m.STATE_TIME, float).ravel() / T for m in system.M],
        cond_time=[c / T for c in sim.cond_time],
        cond_flow=[c / T for c in sim.cond_flow],
        empty=[e / T for e in sim.empty_time],
        full=[f / T for f in sim.full_time],
        sim_time=T, n_events=sim.num_iter,
        joint={k: v / T for k, v in sim.joint_time.items()},
        joint_trans={k: v / T for k, v in sim.joint_trans.items()},
    )


@dataclass
class DESResult:
    """Replicate-level results and their means / 95% half-widths."""
    runs: list
    P: float                 # mean total output rate of the sink machines
    P_ci: float
    nbar: np.ndarray         # mean level of each buffer
    nbar_ci: np.ndarray
    flowrate: np.ndarray     # mean flowrate of each machine
    state_prob: list         # per machine: P(state), shape (I_k,)
    cond_prob: list          # per machine: P(state, condition), shape (I_k, 4)
    cond_flow: list          # per machine: flow in (state, condition), shape (I_k, 4)
    empty_prob: list         # per buffer: P(empty, s_u, s_d)
    full_prob: list          # per buffer: P(full, s_u, s_d)
    joint: dict = field(default_factory=dict)   # record_joint: key -> probability
    joint_trans: dict = field(default_factory=dict)  # record_joint: (key, key) -> transitions per unit time
    meta: dict = field(default_factory=dict)
    flowrate_ci: np.ndarray = None   # 95% half-width of the machine flowrates
    kpis: object = None              # spec.MaterialKPIs from the mean flowrates (lines with materials)
    kpis_ci: dict = field(default_factory=dict)  # 95% half-widths over replicates: out_flow_mat,
                                                 # out_recovery, out_target_recovery


def _half_width(x: np.ndarray) -> np.ndarray:
    """95% half-width of the mean over replicates (Student t), axis 0."""
    n = x.shape[0]
    if n < 2:
        return np.full(x.shape[1:], np.nan)
    return stats.t.ppf(0.975, n - 1) * x.std(axis=0, ddof=1) / np.sqrt(n)


def simulate(spec: LineSpec, sim: Optional[SimSettings] = None, *,
             seed: int = DEFAULT_SEED, n_jobs: Optional[int] = None,
             workdir: Optional[os.PathLike] = None,
             record_joint: bool = False) -> DESResult:
    """Run the DES on `spec` (R replicates, see SimSettings).

    Seeds: as pyDEScont.main(), a master seed draws one seed per replicate.
    n_jobs: number of worker processes (None = min(R, CPU count); 1 = serial).
        record_joint: also record the joint probability of (state of every
        machine, class of every buffer), class 0 = empty and binding,
        2 = full and binding, 1 = otherwise, and the frequency of the
        transitions between these configurations (diagnostic, small lines).
        Workers are started with "spawn": with n_jobs > 1 the calling program
        must be an importable script guarded by `if __name__ == "__main__":`
        (not code piped to the interpreter); otherwise use n_jobs=1.
    """
    from io_excel import write_des_input
    sim = sim or SimSettings()
    tmp = tempfile.TemporaryDirectory() if workdir is None else None
    folder = Path(workdir) if workdir is not None else Path(tmp.name)
    try:
        source = str(write_des_input(spec, folder / "des_input.xlsx", sim))
        from lib.sysdef import System
        system = System(source)
        rng = np.random.RandomState(seed)
        seeds = rng.randint(1, 100000, sim.n_runs)
        args = [(source, copy.deepcopy(system), int(seeds[r]), r + 1, record_joint)
                for r in range(sim.n_runs)]
        n_jobs = n_jobs or min(sim.n_runs, os.cpu_count() or 1)
        if n_jobs == 1:
            runs = [_one_run(a) for a in args]
        else:
            import multiprocessing as mp
            # spawn: fork() from a multi-threaded process is deprecated (Python >= 3.12)
            with ProcessPoolExecutor(max_workers=n_jobs, mp_context=mp.get_context("spawn")) as ex:
                runs = list(ex.map(_one_run, args))
    finally:
        if tmp is not None:
            tmp.cleanup()

    sinks = spec.sinks
    P_r = np.array([r["avg_flowrate"][sinks].sum() for r in runs])
    lv = np.array([r["avg_level"] for r in runs])
    fl = np.array([r["avg_flowrate"] for r in runs])
    mean = lambda key, k: np.mean([r[key][k] for r in runs], axis=0)
    K, B = len(spec.machines), len(spec.buffers)
    kpis, kpis_ci = None, {}
    if spec.materials is not None:
        # the DES does not track materials: with fixed fractions and constant feeds the
        # composition of every stream is constant, so per-material flows follow from
        # the machine flowrates (spec.material_kpis, BL Sec. 4.3)
        kpis = material_kpis(spec, fl.mean(axis=0))
        per = [material_kpis(spec, f) for f in fl]
        for key in ("out_flow_mat", "out_recovery", "out_target_recovery"):
            kpis_ci[key] = _half_width(np.array([getattr(k, key) for k in per]))
    return DESResult(
        runs=runs, P=float(P_r.mean()), P_ci=float(_half_width(P_r[:, None])[0]),
        nbar=lv.mean(axis=0), nbar_ci=_half_width(lv), flowrate=fl.mean(axis=0),
        state_prob=[mean("state_freq", k) for k in range(K)],
        cond_prob=[mean("cond_time", k) for k in range(K)],
        cond_flow=[mean("cond_flow", k) for k in range(K)],
        empty_prob=[mean("empty", j) for j in range(B)],
        full_prob=[mean("full", j) for j in range(B)],
        joint={k: np.mean([r["joint"].get(k, 0.0) for r in runs])
               for k in set().union(*(r["joint"] for r in runs))},
        joint_trans={k: np.mean([r["joint_trans"].get(k, 0.0) for r in runs])
                     for k in set().union(*(r["joint_trans"] for r in runs))},
        meta=dict(seeds=seeds.tolist(), duration=sim.duration, n_runs=sim.n_runs,
                  events=[r["n_events"] for r in runs]),
        flowrate_ci=_half_width(fl), kpis=kpis, kpis_ci=kpis_ci,
    )
