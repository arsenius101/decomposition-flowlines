# decomposition-flowlines

This is a personal project to improve my skills with Python and LLMs (mostly Claude), taking on an academic subject matter I know fairly well.

The purpose is to model analytical performance evaluation of continuous-flow production lines with unreliable
Markovian machines and finite buffers, validated against a discrete-event simulator (DES).
Serial lines and split/merge trees are supported; lines with loops are not (yet).

One input file (the pyDEScont Excel format) feeds two engines:

1. **DES**: `pyDEScont` (continuous-flow discrete-event simulation), the validation reference.
2. **Analytical model**: decomposition of the line into two-machine building blocks
   (Colledani & Gershwin, "CG"), each solved by **bbsolver** (Tan & Gershwin, ORC-381-07, "TG").

The DES was born to handle split-merge general lines and multiple materials, assuming usage to model de-manufacturing lines with materials with different physical and economic properties (e.g. copper, aluminum, plastics,...).

bbsolver is not part of this repository: it comes from
[twomachine-markov-engines](https://github.com/arsenius101/twomachine-markov-engines), included as the git
submodule `engines/` (pinned commit), where it is documented and validated on its own.

## References

- TG: Tan, B., Gershwin, S. B. (2007), MIT Operations Research Center working paper
  OR 381-07 (two-machine Markovian continuous-flow block).
- CG: Colledani, M., Gershwin, S. B., decomposition of continuous-flow multi-stage lines
  with general Markovian machines, Annals of Operations Research (preprint 2011, used for
  the equation and table numbers).
- BL: Bolognesi, Laudi (2012), MSc thesis, chapter 4 (split/merge lines, multi-material systems).

## Status

| module | status | evidence |
|---|---|---|
| `spec.py`, `io_excel.py` | done | `tests/test_spec.py`, `tests/test_io_excel.py` |
| `des/` (pyDEScont port + 3 bug fixes) | done; dynamics identical to the original | `validation/README.md` (Protocol), `tests/test_des_adapter.py` |
| `pseudo.py`, `decomposition.py` (serial) | done | `validation/` suites 4-6 |
| static split-merge decomposition (trees) | done, `decompose_network` (with the dominant-cause rule) | `tests/test_network.py`, `validation/` suites 8-9 |
| static multi-material (purity, grade, recovery) | done, `spec.MaterialSpec`, `material_kpis` | `tests/test_materials.py`, `validation/` suite 10 |

Main finding: CG eq. 24/52 produces negative transition rates even with the exact
probabilities measured by the DES. The adopted update (called variant C in the documents, after the
prototypes A, B, C compared there) replaces it with a measured hazard (entry frequency / exposure in the
neighbouring block). Details:
[`docs/finding-cg-eq24-negative-rates.md`](docs/finding-cg-eq24-negative-rates.md).
The whole algorithm, step by step against CG:
[`docs/decomposition-algorithm-variant-c.md`](docs/decomposition-algorithm-variant-c.md).

Split/merge: `decompose_network` extends the same update to tree networks with split and merge machines
(remote states from upstream, downstream and sibling blocks, Bolognesi-Laudi 2012). One inference
added: a remote state of one source can pass to a more binding remote state of another source
("dominant cause"). Error on P for System 2 of the Bolognesi-Laudi thesis: +0.19 %.
On serial lines `decompose_network` is bit-identical to `decompose_serial`. Details:
[`docs/split-merge-decomposition.md`](docs/split-merge-decomposition.md).

Accuracy vs the DES (8 serial CG cases, 8 Erlang lines of CG Table 8, 1 three-machine
case): |e(P)| <= 0.21 %, max |e(nbar)|/N <= 1.85 %, 3-7 sweeps. Full tables:
[`validation/README.md`](validation/README.md).

## Model: static split-merge (assumptions)

"Static split-merge" is the system represented by both engines: the DES (`des/pyDEScont.py`) and
the decomposition (`decompose_serial`, `decompose_network`). Every assumption below holds in both,
unless it is listed under "analytical model only".

**Network**
- Tree: K machines, K - 1 buffers, connected, no loops, no rework, no closed lines
  (`NUM_BUFFERS = NUM_SERVERS - 1` in the DES; checked by `LineSpec` and `build_network`).
- Machine kinds: general (<= 1 input, <= 1 output), split (<= 1 input, >= 2 outputs), merge
  (>= 2 inputs, <= 1 output). No machine is both split and merge.
- Machines without an input buffer are never starved; machines without an output buffer are
  never blocked (unlimited supply and demand).

**Machines**
- Continuous flow. Each machine is a continuous-time Markov chain with a processing rate per
  state (mu >= 0; several up states with different rates are allowed) and exponential transitions.
- Operation-dependent transitions: in a state with mu > 0, all transitions out of the state
  progress in proportion to the actual rate v / mu (CG eq. 1; DES "operations"). A machine that
  is completely starved or blocked does not change state; states with mu = 0 (down) evolve at
  their nominal rates.
- Buffers: finite capacity N, continuous level, no transport delay.

**Static split-merge rules**
- Fixed fractions: a split sends `perc_up(b) * v` to each output b; a merge takes
  `perc_down(b) * v` from each input b. Fractions do not depend on the state of the system.
- Split: one full output slows the whole splitter (material cannot be rerouted to another
  output). Correct for separators, whose routing is decided by the material; pessimistic for a
  plain flow divider.
- Merge: one empty input slows the whole merge (fixed recipe / assembly semantics). A merge that
  processes whatever arrives is NOT represented. The fractions also impose the ratio of the input
  flows: an upstream branch faster than its share is blocked (BL System 2: M9 works at 0.080 of a
  standalone 0.387).
- Dominant cause: a machine runs at the minimum of its nominal rate, `inflow / perc_down` of
  every empty input and `outflow / perc_up` of every full output. A non-binding cause ends by
  itself (its buffer leaves the boundary).
- Consequence: all throughputs are proportional, TH_m = c_m P (`flow_coefficients`).

**Multi-material (static)**
- Every source machine has a constant feed composition; every separator (a split machine with a
  separation matrix Q) sends the constant fraction Q[n, s] of material n to output s, whatever
  its speed; a split without Q is a plain splitter (composition unchanged); a merge mixes its
  inputs with the fixed weights perc_down; general machines do not change the composition
  (BL eqs. 4.10-4.12).
- Hence the composition of every stream is constant in time and the fractions of the separators
  are fixed by the materials: f_s = sum_n c_n Q[n, s] (BL eq. 4.10). They are computed once
  (`spec.material_balance`) and written in the DES input like any other fraction.
- The DES does not track materials: per-material flows are the machine flowrates times the
  constant compositions, for the DES and the decomposition alike (`spec.material_kpis`). Purity,
  grade and recovery therefore do not depend on the dynamics (BL Sec. 4.6.1); per-material
  throughputs do, with the accuracy of P.
- Not represented: composition varying in time, separation efficiency depending on the flow rate
  (e.g. eddy-current separators: BL Sec. 4.2.3.2 notes it and keeps Q constant), separation
  inside a merge machine (BL "integrated merge-separation stations"), flexible routing.

**DES only**
- Warm-up = duration / 10. Buffer events are scheduled only when |inflow - outflow| > 1e-6.
- Bug fixes to the original pyDEScont (marked BUGFIX in the code): (1) state time credited to the
  state the machine leaves, (2) level area of the triggering buffer, (3, 3b) the flowrate
  propagation stops only when a starvation pass and a blocking pass both change nothing.

**Analytical model only (approximations, all inferences measured against the DES)**
- One two-machine block per buffer, solved exactly by bbsolver (TG); pseudo-machines with local
  and remote states (CG). A pseudo-machine does not remember previous causes.
- Local -> remote rates: entry frequency / exposure measured on the neighbouring block,
  replacing CG eq. 24 / 52, which is negative even with exact probabilities
  ([finding](docs/finding-cg-eq24-negative-rates.md)).
- Boundary rules of each block: (a) a remote state that does not bind at a boundary is left at
  once; (b) onsets at a boundary are slowed by the filling / draining speed (`onset_factor`).
- Split/merge: remote states from every other buffer of the machine, rates in flow units of the
  own buffer; between sources of one pseudo-machine only towards a more binding cause
  (`cross_source_rates`, the dominant cause of the DES)
  ([details](docs/split-merge-decomposition.md)).
- P = mean over blocks of their estimate of P (CG eq. 26 generalised); conservation of flow
  between blocks is reported, not imposed.

## Material KPIs

`spec.material_kpis(spec, TH)` from the machine throughputs; attached as `.kpis` to
`decompose_network(...)` and `des_adapter.simulate(...)` results (the DES also gives 95 %
half-widths over replicates in `.kpis_ci`). For every output machine (its product) and every
buffer (flow into it), with total flow F and composition c, T = target materials:

| KPI | definition | source |
|---|---|---|
| `flow_mat[n]` | F c_n, per-material throughput | per-material term of BL eq. 4.14 |
| `purity[n]` | c_n, mass fraction of material n in the stream | BL "average concentration" |
| `grade` | sum over T of c_n, purity of the target set | BL "grade" |
| `eff_flow` | F x grade, target throughput | BL "effective throughput", eq. 4.14 |
| `recovery[n]` | F c_n / feed_n, share of the fed material n that reaches the stream | BL "recovery", per material |
| `target_recovery` | sum over T of F c_n / sum over T of feed_n | BL "recovery" |
| `closure[n]` | sum over outputs of flow_mat[n] / feed_n - 1, mass balance check | BL eq. 4.15 |

feed_n = sum over the source machines of TH x feed composition. `kpis.table()` / `kpis.table("buffers")`
give a pandas DataFrame.

### Excel input (ignored by the DES, which reads fixed cells only)

`MATERIALS` sheet: row 1 `Material | Target | M1 | M9 ...` (one column per source machine), one
row per material: name, target flag (1/0, yes/no), feed mass fraction at each source.

Separation matrix: in the sheet of each separator (a `Split` machine), below the TM, a block
labelled `Separation` in column A: header row with the names of the output buffers in the order
of the `Flow` row (NETWORK order), then one row per material: name and the fraction of that
material sent to each output (each row sums to 1). Example (M3 of BL System 2):

```
Separation | B3   | B4   | B5
E1         | 0.5  | 0.4  | 0.1
E2         | 0.5  | 0.35 | 0.15
...
```

A `Split` sheet without the block is a plain splitter. The `Flow` row of a separator may be left
empty; if filled it must agree with the materials within 1e-5. Example: `validation/inputs/10_multimaterial/`.

## Repository layout

```
spec.py            LineSpec: the single domain object (machines, buffers, topology)
io_excel.py        pyDEScont workbook  <->  LineSpec (read_case, write_des_input)
generators.py      benchmark lines (Erlang machines, CG Table 7-8; serial lines from p, r)
engines/           git submodule twomachine-markov-engines: bbsolver (TG two-machine block, solve_block)
pseudo.py          pseudo-machines of the decomposition (CG eqs. 2-24, 45-52) + adopted rate update
decomposition.py   serial sweep (decompose_serial); trees (decompose_network)
des_adapter.py     LineSpec -> pyDEScont runs (5 replicates in parallel) -> DESResult
des/               pyDEScont, ported to NumPy >= 2 / pandas >= 3 (PORT / BUGFIX markers)
tests/             pytest suite (warnings are errors), tests/data = input workbooks
validation/        every validation case: input workbooks, DES results, model results, report
docs/              findings and decisions
notes/             research scripts and stored DES runs (not project modules)
```

## Quick start

```bash
git clone --recurse-submodules https://github.com/arsenius101/decomposition-flowlines.git
cd decomposition-flowlines
python -m pip install -r requirements.txt        # Python >= 3.12; installs bbsolver from engines/
python -m pytest                                 # full suite, ~1-2 min (includes short DES runs)
```

```python
from io_excel import read_case
from decomposition import decompose_serial
from bbsolver import solve_block
from des_adapter import simulate

spec, sim = read_case("validation/inputs/04_serial_cg/levantesi1.xlsx")
res = decompose_serial(spec)
print(res.P, res.nbar, res.sweeps, res.flow_spread)

from decomposition import decompose_network     # split / merge (tree networks)
tree, _ = read_case("validation/inputs/08_split_merge/tesi_system2.xlsx")
net = decompose_network(tree)
print(net.P, net.TH, net.nbar, net.sweeps)

mm, _ = read_case("validation/inputs/10_multimaterial/merge_eddy.xlsx")
print(decompose_network(mm).kpis.table())       # purity, grade, recovery per output

m1, m2 = spec.machines[:2]                       # one block
print(solve_block(m1.mu, m1.lam, m2.mu, m2.lam, spec.buffers[0].N).PR)

des = simulate(spec, sim)                        # run as a script (process pool, spawn)
print(des.P, des.P_ci)
```

Reproduce the validation: see [`validation/README.md`](validation/README.md).

## Two-machine solver

bbsolver (`engines/bbsolver.py`) solves every building block. Its numerics (dichotomic form with ordered
Schur + Sylvester, Van Loan integrals, exact deflation of the zero eigenvalue of flow conservation, drift
threshold, failure policy) and their validation (DES and TG figures, a deterministic oracle, a 12 326-block
stress benchmark that includes the blocks solved by this decomposition, an ablation) are documented in
[twomachine-markov-engines](https://github.com/arsenius101/twomachine-markov-engines). The blocks solved here
can be recorded with `validation/capture_decomp_blocks.py`.

## Conventions

- Every formula cites its equation in the paper (e.g. "CG eq. 24", "TG eq. 47");
  steps that are not in the papers are marked as *inference*.
- Errors: e(P) = (P_X - P_sim) / P_sim * 100; e(nbar_k) = (nbar_X,k - nbar_sim,k) / N_k * 100.
  DES protocol: 5 replicates of 1e6 time units, warm-up 1e5; one seed per replicate, drawn from the
  master seed 1010.

## License

BSD 3-Clause for the whole repository, see [`LICENSE`](LICENSE). The pyDEScont port in `des/`
keeps its original notice (Copyright (c) 2020, Matteo Bolognesi, BSD 3-Clause) in
`des/LICENSE-pyDEScont.txt`.
