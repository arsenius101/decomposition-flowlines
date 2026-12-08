# Split/merge decomposition (tree networks)

Date: 2026-12-06. Code: `pseudo.build_network`, `pseudo.cross_source_rates`,
`decomposition.decompose_network`. Tests: `tests/test_network.py`. Evidence:
`validation/` suites 08 and 09, scripts `notes/diag_network.py`, `notes/compare_network.py`.

## Scope (pyDEScont semantics)
- Tree networks only: the DES has K machines and K-1 buffers (`NUM_BUFFERS = NUM_SERVERS - 1`).
- Fixed fractions: a split sends `perc_up(b) * rate` to each output, a merge takes
  `perc_down(b) * rate` from each input. A full output slows the whole splitter, an empty input
  the whole merge (`check_slowdown`). With fixed fractions on a tree all machine throughputs are
  proportional (`decomposition.flow_coefficients`): TH_m = c_m P.

## Method
The serial decomposition with the adopted rate update ("variant C" in
docs/finding-cg-eq24-negative-rates.md), extended as in
Bolognesi-Laudi 2012 (BL), Sec. 4.4:
- **Sources of remote states** (BL eqs. 4.29-4.32, 4.45-4.46, 4.49-4.50): Mu[b] of machine m = up(b)
  gets remote states from every input of m (starvation, neighbour Mu[b_in], empty boundary of
  block b_in) and from every other output of m (blocking, neighbour Md[b'], full boundary of block
  b'). Md[b] symmetrically. On a serial line this is CG's single neighbour.
- **Units** (BL eqs. 4.34, 4.36): the rates of a pseudo-machine are flows of its own buffer,
  `mu = frac(m, b) * mu_m`. A neighbour's rates (flows of the source buffer b_s) are converted with
  `conv = frac(m, b) / frac(m, b_s)`. All boundary rules and `onset_factor` work in one unit.
- **Update**: per source, `update_hazard` (entry frequency / exposure measured on the block of
  that source). Gauss-Seidel sweep: forward in topological order on Mu, backward on Md; sibling
  sources carry the values of the last opposite pass.
- **Output**: P = mean over blocks of P_b / c_b (CG eq. 26 generalised); TH_m = c_m P; the spread
  of P_b / c_b is reported (CG eq. 25 generalised), not a criterion.
- **Regression**: on the 17 serial cases (suites 04-06) `decompose_network` gives bit-identical
  P, levels, block throughputs and sweeps as `decompose_serial` (tested).

## Inference: dominant cause between sources (`cross_source_rates`)
A machine with two or more sources runs at the rate of the most binding cause, and a more binding
cause can start while the machine is already slowed by another one. This is not in CG or BL.

Adopted: transition (s, j, i) -> (s2, j2, i) with rate
`lam_SR[i, (s2, j2, i)] * onset_factor(mu_(s,j), mu_i, mu_(s2,j2))`, positive only when the new
cause is more binding; when s2 ends the machine returns to its local state (while held by s2 the
buffer that caused s has moved away from its boundary). At a boundary of its own block the rule
is applied with the rate imposed there (rule (b) of `consistent_block_psi`).
On merge4 the probability of every remote state in its own block agrees with the one at the boundary of
its source block within 3 % (tested; `notes/diag_network.py`).

## Results vs DES (5 x 1e6, warm-up 1e5, master seed 1010)
Suite 08 (hand-made + BL System 2): |e(P)| <= 0.19 %, max e(nbar)/N <= 0.71 %, 3-8 sweeps.

BL System 2: 11 machines with one up and one down state and different processing rates; M3 and M4
are separators, M10 is a merge. The thesis solved it with its own extension of the Levantesi-Matta-Tolio
(LMT) multiple-failure-mode decomposition to split/merge and multi-material systems. As reported in the
thesis (Tables 4.15-4.16): throughput errors about 0.2 %; buffer-level errors larger on some buffers,
the largest in absolute terms on B23 (2.56 vs 3.92 simulated, capacity 6); total WIP error below 10 %
(20.64 vs 22.71, -9.1 %).
This work, same system: e(P) +0.19 %, max level error 0.7 % of capacity, WIP 22.87 vs 22.77 (+0.5 %).
Each method is compared with its own simulator; the two simulators agree (WIP 22.71 and 22.77).

Suite 09 (12 random trees, 5-9 machines, seeded, 2- and 3-state machines): |e(P)| <= 0.31 %,
max e(nbar)/N <= 0.46 %, 4-8 sweeps, spread/P <= 3.7e-3.

## DES bugfix (3b)
Found on tree01: `set_current_flowrate` stopped when the latest pass lowered nothing, even if the
previous one had. In a tree whose buffer indices are not in topological order a starvation pass
lowered the merge M4 (input B5 empty) after M5 had been set from M4's old rate through B4; the
following blocking pass (no full buffer) reported no change. M5 stayed faster than the inflow of
its empty buffer and the DES looped on zero-time "Empty" events. Fixed: stop when the latest
starvation pass and the latest blocking pass both change nothing (marked BUGFIX (3b)). Suite 08
re-simulated: bit-identical; test `test_flowrate_propagation_reaches_fixed_point_in_trees`
fails on the old code.

## Multi-material (static, implemented 2026-12-06)
Constant feeds, constant separation matrices Q and fixed merge weights (BL eqs. 4.10-4.12) make
the composition of every buffer constant in time: `spec.material_balance` computes it and fixes
the fractions of the separators; `spec.material_kpis` gives per-material flows, purity, grade and
recovery from the machine throughputs of either engine. Input: `MATERIALS` sheet (materials,
target flags, feeds) and a `Separation` block in the sheet of each separator. Checks: BL Sec. 4.5.2 fractions and
concentrations; BL System 2 grades equal Table 4.17 (4 digits), recoveries within 6e-4 (cause not
identified: the matrices used here are those printed in the thesis, p. 135). Suite 10: per-material output flows of model and DES differ as P does (<= 0.38 %),
purity identical, recovery equal to 4 digits, DES mass-balance closure <= 1.7e-5.
A dynamic multi-material model (composition varying in time, separation depending on the flow
rate) would need a DES with material tracking: not in pyDEScont.
