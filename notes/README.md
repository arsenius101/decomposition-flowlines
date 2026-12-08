# notes/ — research scripts (December 2026)

Exploratory scripts used to diagnose the CG decomposition and to choose the adopted variant.
They are **not** project modules: they import the modules of the root folder, some depend on
the DES runs stored in the `.pkl` files, and several implement variants that were rejected.
The conclusions are in `docs/finding-cg-eq24-negative-rates.md`; the reproducible evidence
is in `validation/`.

Run from the repository root, e.g. `python notes/cg_balance_check.py`. Scripts that run the
DES use a process pool (spawn), so they must be run as files, not from stdin.

Four scripts do not run as stored, because they import modules that are not in the repository:
`rows_vs_des.py` and `flow_split.py` (`criterion_eval`), `proto_diag_flow.py` and
`proto_eq14.py` (`measured`, the earlier name of `proto_measured.py`; `proto_eq14.py` also reads
a file under `/tmp`). They are kept as a record of the research.

## DES runs (data)
| script | output | content |
|---|---|---|
| `run_des_reference.py` | `des_reference.pkl` | 8 serial cases (Levantesi 1-6, CG Sec. 8 lines 1-2), per-state diagnostics |
| `run_des_joint.py` | `des_joint.pkl` | same cases, joint distribution (machine states x buffer class) |
| `run_des_trans.py` | `des_trans.pkl` | Levantesi 2 and 5, joint distribution + transition frequencies |
| `three_machine.py` | `three_machine_des_v2.pkl` | 3-machine diagnostic line (`three_machine_des.pkl` = first, degenerate attempt) |

## Diagnosis of CG eq. 24/52 (negative rates)
| script | question | outcome |
|---|---|---|
| `cg_balance_check.py` | Is eq. 24/52 negative with the exact DES probabilities? | yes, 1-3 states in all 8 cases |
| `cg_literal_zeroed.py` | CG literal, negative rates set to 0 (diagnostic only) | does not reproduce the CG digits |
| `cg_no_block_starve.py` | absolute "no blocking <-> starvation" | no negatives, P +0.2..12 % vs DES |
| `cg_onset_factor.py` | same, only when physically possible | negatives come back |
| `cg_frozen_onset.py`, `cg_frozen_localonly.py` | other hypotheses on the original solver | rejected |
| `proto_*.py` | first prototypes (sweep, measured rows, eq. 14, enforce, boundary rule) | superseded |

## Building the adopted variant (C)
| script | content |
|---|---|
| `entry_serial_cases.py`, `three_machine_entry.py`, `three_machine_rule.py` | variant A: CG rows + boundary rule + entry frequency |
| `fill_variant.py` | onset factor (filling/draining speed) |
| `hazard_variant.py` | variant C: hazard measured in the neighbouring block (adopted, now in `pseudo.py`) |
| `option1.py` | eq. 12/13 imposed on the block (rejected: 260-300 sweeps, infeasible targets) |
| `rows_vs_des.py`, `state_errors.py`, `diag_states_vs_des.py`, `clean_compare*.py`, `flow_split.py` | model vs DES state by state |

`throughput_ranges.json`: block throughputs of variant C vs DES, LMT, CG and the paper's simulation.

## Split/merge (2026-12-06)
| script | content |
|---|---|
| `diag_network.py <case>` | probability of every remote state in its own block vs the source block (found the exclusive-causes defect, merge4) |
| `compare_network.py [-v]` | serial regression of `decompose_network` and suite 08 vs the DES |
