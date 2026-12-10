# Validation report (2026-12-05, updated 2026-12-08)

Every test that compares a model with the DES or with a paper is listed here, with the
input workbook that describes the system. Each workbook is in the pyDEScont format read by
`io_excel.read_case` (sheets `SIMULATION`, `NETWORK`, `M1..Mn`), so anyone can run it in
pyDEScont, in another simulator or in another analytical tool and compare the numbers
independently. Index of the 38 workbooks: [`inputs/INDEX.csv`](inputs/INDEX.csv).
Full generated tables: [`results/RESULTS.md`](results/RESULTS.md) (one CSV per suite in `results/`).

## Protocol

- DES: pyDEScont (`des/pyDEScont.py`), ported to NumPy >= 2 / pandas >= 3 with three
  bug fixes, marked BUGFIX in the code (STATE_TIME of the triggering machine, AVG_LEVEL of the triggering
  buffer, stop criterion of the propagation sweep, completed on 2026-12-06 as 3b, see section 8-9).
  Dynamics checked identical to the original (Levantesi 1: same 118633 events, same P = 0.858961).
- 5 replicates x 1e6 time units, warm-up 1e5 (written as duration/10); one seed per replicate,
  drawn from the master seed 1010; CI = 95 %
  Student-t half-width over the replicates.
- Reference columns: CG = Colledani & Gershwin (analytical values printed in the paper); LMT = the
  Levantesi-Matta-Tolio method as reported in CG Tables 2-3; "sim (paper)" = the simulation reported in CG.
- e(P) = (P_X - P_DES) / P_DES * 100; e(nbar) = max_k |nbar_X,k - nbar_DES,k| / N_k * 100.
- Analytical model: `decomposition.decompose_serial` and `decompose_network`, with the blocks
  solved by `bbsolver.solve_block` (package `tm_markov_engines`, twomachine-markov-engines). The input of every model run is read back from
  the workbook, not from code.

## Reproduce

```bash
python validation/make_inputs.py                 # writes inputs/<suite>/*.xlsx, round-trip check
python validation/run_des.py 06_erlang_cg_table8                    # ~2 min on 2 cores
python validation/run_des.py 08_split_merge 09_split_merge_random   # ~13 min on 2 cores
python validation/run_des.py 10_multimaterial                       # ~3 min on 2 cores
python validation/run_des.py --import-notes      # suites 04, 05 from the stored runs in notes/
python validation/run_models.py                  # results/*.csv and results/RESULTS.md (seconds)
python -m pytest                                 # unit tests
python -m pytest -v --junitxml=validation/results/pytest_junit.xml > validation/results/pytest_report.txt   # stored logs
```

Suites 04 and 05 were simulated during the research phase (`notes/run_des_reference.py`,
`notes/three_machine.py`) with the same LineSpec, protocol and master seed; `run_des.py 04_serial_cg`
re-runs them from the workbooks (about 15 more minutes).

## Suites

| # | suite | inputs | what is compared | result |
|---|---|---|---|---|
| 4 | Levantesi 1-6 (CG Tables 2-3), CG Sec. 8 lines 1-2 | `inputs/04_serial_cg/` (8) | decomposition vs DES, CG, LMT, paper simulation | see 4 |
| 5 | three-machine diagnostic line | `inputs/05_three_machine/` (1) | decomposition vs DES | see 5 |
| 6 | Erlang lines, CG Table 8 | `inputs/06_erlang_cg_table8/` (8) | decomposition vs DES, CG, paper simulation | see 6 |
| 8 | split/merge trees: split3, merge3, split4, merge4, split3_ms, BL System 2 | `inputs/08_split_merge/` (6) | `decompose_network` vs DES | see 8 |
| 9 | 12 random split/merge trees (5-9 machines, seeded) | `inputs/09_split_merge_random/` (12) | `decompose_network` vs DES | see 9 |
| 10 | static multi-material: BL Sec. 4.5.2 example, BL System 2 with materials, merge + eddy-current separator | `inputs/10_multimaterial/` (3) | material KPIs, model vs DES | see 10 |

The suites keep their original numbers. Suites 1-3 and 7 (bbsolver against the DES and the TG figures)
and the numerical verification of bbsolver are in the
[twomachine-markov-engines](https://github.com/arsenius101/twomachine-markov-engines) repository
(`validation/bbsolver`), together with bbsolver itself.

## 4. Serial decomposition: Levantesi 1-6 and CG Sec. 8

| case | P | P DES ± CI | P CG | P LMT | P sim (paper) | e(P) % | e(P) CG % | e(nbar) % | e(nbar) CG % | sweeps | flow spread |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Levantesi 1 | 0.85591 | 0.85765 ± 0.00245 | 0.85809 | 0.859 | 0.857 | -0.202 | 0.052 | 0.58 | 1.80 | 5 | 1.7e-3 |
| Levantesi 2 | 0.85839 | 0.85960 ± 0.00116 | 0.8603 | 0.858 | 0.8582 | -0.140 | 0.082 | 0.10 | 2.89 | 5 | 1.4e-3 |
| Levantesi 3 | 0.85606 | 0.85780 ± 0.00186 | 0.8606 | 0.861 | 0.8573 | -0.202 | 0.327 | 1.03 | 2.55 | 5 | 1.7e-3 |
| Levantesi 4 | 0.89329 | 0.89391 ± 0.00191 | 0.89852 | 0.899 | 0.8938 | -0.069 | 0.516 | 0.99 | 3.70 | 7 | 1.3e-3 |
| Levantesi 5 | 0.87538 | 0.87664 ± 0.00175 | 0.88146 | 0.888 | 0.8748 | -0.143 | 0.550 | 0.93 | 4.60 | 7 | 5.3e-3 |
| Levantesi 6 | 0.89786 | 0.89892 ± 0.00201 | 0.89796 | 0.898 | 0.8978 | -0.119 | -0.107 | 0.07 | 0.11 | 6 | 4.2e-4 |
| Sec. 8 line 1 | 1.01286 | 1.01292 ± 0.00089 | 1.014 | | | -0.006 | 0.107 | 1.85 | 2.50 | 4 | 1.1e-3 |
| Sec. 8 line 2 | 0.98386 | 0.98457 ± 0.00164 | 0.985 | | | -0.073 | 0.043 | 0.95 | 0.85 | 4 | 1.5e-3 |

- |e(P)| <= 0.21 %, e(nbar) <= 1.85 %, 4-7 sweeps. P is inside the DES CI in 7/8 cases
  (Levantesi 2 just outside: 0.00121 vs CI 0.00116); P of CG in 4/8 (outside: Levantesi 3, 4, 5, Sec. 8 line 1).
- Acceptance: accuracy vs the DES and few sweeps. The CG columns are a
  reference, not a criterion; the flow spread between blocks (CG eq. 25) is reported only.
- Throughput of the single blocks (`results/04_serial_cg_block_ranges.csv`): spread
  between blocks 0.05-0.20 % of P (Levantesi 5: 0.60 %), comparable to the DES CI (0.09-0.29 %);
  block throughputs are slightly below the DES (-0.36 % .. +0.24 %).

## 5. Three-machine diagnostic line (mu 1.0 / 1.5 / 1.15, N 5 / 6)

| P | P DES ± CI | e(P) % | nbar | nbar DES | e(nbar) % | sweeps | flow spread |
|---|---|---|---|---|---|---|---|
| 0.84372 | 0.84466 ± 0.00164 | -0.111 | 0.813, 1.516 | 0.788, 1.438 | 1.31 | 4 | 2.4e-4 |

## 6. Erlang lines, CG Table 8 (multistate machines)

| case | P | P CG | P sim (paper) | P DES ± CI | e(P) % | e(P) CG % | e(nbar) % | e(nbar) CG % | sweeps | flow spread |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.73102 | 0.73101 | 0.7214 | 0.73012 ± 0.00254 | 0.123 | 0.122 | 0.14 | 0.82 | 3 | 2.3e-5 |
| 2 | 0.76816 | 0.7681 | 0.764 | 0.76945 ± 0.00467 | -0.167 | -0.175 | 0.13 | 0.57 | 3 | 5.3e-5 |
| 3 | 0.63064 | 0.6306 | 0.6238 | 0.63123 ± 0.00367 | -0.094 | -0.100 | 0.08 | 1.20 | 3 | 6.6e-5 |
| 4 | 0.66393 | 0.6639 | 0.6647 | 0.66516 ± 0.00153 | -0.184 | -0.189 | 0.44 | 0.81 | 3 | 1.3e-4 |
| 5 | 0.84074 | 0.8407 | 0.832 | 0.84037 ± 0.00138 | 0.043 | 0.039 | 0.14 | 0.82 | 3 | 3.5e-5 |
| 6 | 0.88918 | 0.8891 | 0.8836 | 0.89009 ± 0.00158 | -0.103 | -0.111 | 0.22 | 0.71 | 4 | 7.8e-5 |
| 7 | 0.81391 | 0.8138 | 0.806 | 0.81394 ± 0.00186 | -0.005 | -0.017 | 0.10 | 1.53 | 3 | 1.2e-4 |
| 8 | 0.86841 | 0.8683 | 0.8639 | 0.86788 ± 0.00051 | 0.061 | 0.048 | 0.67 | 1.21 | 4 | 2.1e-4 |

- The decomposition reproduces the CG P within 1.1e-4 and nbar of the first buffer to 3 decimals; the
  second buffer level is closer to the DES than CG's (e(nbar) 0.08-0.67 % vs 0.57-1.53 %).
  Flow spread <= 2.1e-4, 3-4 sweeps. P inside the DES CI in 7/8 (case 8 just
  outside: 0.00053 vs CI 0.00051).
- The P of CG falls inside the DES CI in 8/8 cases; the paper's simulation is lower than this
  DES by 0.5-1.2 % in 7/8 cases. *Inference*: the paper's simulation is not the same
  experiment (settings or model not given in the paper); not investigated further.

## Unit tests (pytest)

`results/pytest_report.txt` (verbose log) and `results/pytest_junit.xml`:
**206 passed, 1 xfailed** in about 1 min, warnings promoted to errors (2026-12-08).

| file | passed | xfail | content |
|---|---|---|---|
| `test_spec.py` | 26 | | LineSpec validation, generators, topology |
| `test_io_excel.py` | 44 | | read/write of the workbooks in `tests/data/` (DES format, formulas, round trip) |
| `test_generators.py` | 9 | | Erlang machines: moments, CG Table 7 efficiencies, workbooks readable by the DES reader |
| `test_des_adapter.py` | 8 | | DES consistency, flow conservation, isolated machine = Markov chain, bbsolver inside DES CI, propagation fixed point in trees (bugfix 3b) |
| `test_pseudo.py` | 21 | 1 | pseudo-machine sizes (CG Sec. 8), Table 15 root causes, eqs. 12-14, 24, elements of the adopted rate update |
| `test_decomposition.py` | 19 | | 8 serial cases: convergence, non-negative rates, accuracy vs DES |
| `test_network.py` | 32 | | split/merge: serial regression (bit-identical), sources and units, flow coefficients, accuracy vs DES (suites 8-9), dominant-cause inference measured |
| `test_materials.py` | 47 | | static multi-material: BL Sec. 4.5.2 and Table 4.17, mass balance per material and machine, rules of merge / splitter / separator, KPIs independent of the dynamics, input errors, Excel round trip and Separation block layout, KPIs vs DES (suite 10) |

bbsolver has its own tests in the twomachine-markov-engines repository (`tests/`).

The xfail is **strict** (an unexpected pass fails the suite): it keeps as evidence that the
literal CG eq. 24 gives a negative rate at the first update, and that the code never clips it.

## 8-9. Split/merge trees (`decompose_network`, 2026-12-06)

Method and inference: [`../docs/split-merge-decomposition.md`](../docs/split-merge-decomposition.md).
Full tables: `results/RESULTS.md`, sections 8-9.

| suite | cases | max abs e(P) % | max e(TH_m) % | max e(nbar)/N % | sweeps | max spread/P |
|---|---|---|---|---|---|---|
| 8 | 6 | 0.19 | 0.19 | 0.71 | 3-8 | 9.0e-3 |
| 9 | 12 | 0.31 | 0.31 | 0.46 | 4-8 | 3.7e-3 |

- Serial regression: on suites 4-6 `decompose_network` is bit-identical to `decompose_serial`.
- BL System 2: 11 machines with one up and one down state and different processing rates; M3 and M4
  are separators, M10 is a merge. The thesis solved it with its own extension of the Levantesi-Matta-Tolio
  (LMT) multiple-failure-mode decomposition to split/merge and multi-material systems. As reported in the
  thesis (Tables 4.15-4.16): throughput errors about 0.2 %; buffer-level errors larger on some buffers,
  the largest in absolute terms on B23 (2.56 vs 3.92 simulated, capacity 6); total WIP error below 10 %
  (20.64 vs 22.71, -9.1 %).
  This work, same system: e(P) +0.19 %, max level error 0.7 % of capacity, WIP 22.87 vs 22.77 (+0.5 %).
  Each method is compared with its own simulator; the two simulators agree (WIP 22.71 and 22.77).
- DES bugfix (3b), found on tree01: the flowrate propagation stopped when the latest pass changed
  nothing, even if the previous pass had; in a tree with buffer indices not in topological order
  this left a machine faster than the inflow of its empty buffer and the DES looped on zero-time
  events. Now it stops when the latest starvation and blocking passes both change nothing.
  Re-simulation of suite 8 gives bit-identical results (the old loop had reached the fixed point
  there); serial lines are unaffected (indices in topological order).

## 10. Static multi-material (2026-12-06)

KPIs at the output machines (`spec.material_kpis`, definitions in the main README). Full table:
`results/RESULTS.md`, section 10.
- BL Sec. 4.5.2: fractions 0.43 / 0.57 and concentrations 44.19 % / 1.75 % of the text reproduced.
- BL System 2: grades of M6, M7, M8, M11 equal BL Table 4.17 (0.0864, 0.7620, 0.2722, 0.4681;
  ours 0.2723 for M8, 4th digit); target recoveries 0.0837, 0.2997, 0.0440, 0.5726 vs 0.0840,
  0.2991, 0.0443, 0.5726 (difference up to 6e-4, not explained: the separation matrices used here
  are those printed in the thesis, p. 135).
- Model vs DES: per-material output flows differ as P (0.15-0.38 %); purity identical; recovery
  equal to 4 digits; DES mass-balance closure <= 1.7e-5 (time averages).

## Open points

1. Levantesi 5, residual 10-20 % error on some onset rates (machine starved by a slow
   upstream and blocked by a slow downstream): structural to the CG pseudo-machine. It gives
   the largest spread between block throughputs (5.3e-3), reported, not a criterion.
