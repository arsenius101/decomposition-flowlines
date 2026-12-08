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
BL's remote failure modes are exclusive and entered from the up state only. A pseudo-machine with
two sources then cannot start the phenomenon of one source while it is in a remote state of the
other. Diagnosis (merge4, `notes/diag_network.py`): the merge M3 is partially blocked downstream
44 % of the time; the probability of "starved by the sibling input" in its own block was 0.0156
against 0.0339 at the empty boundary of the sibling block, because the exposure measured there
counts the partially blocked time (weighted by `onset_factor`).

Adopted: transition (s, j, i) -> (s2, j2, i) with rate
`lam_SR[i, (s2, j2, i)] * onset_factor(mu_(s,j), mu_i, mu_(s2,j2))`, positive only when the new
cause is more binding; when s2 ends the machine returns to its local state (while held by s2 the
buffer that caused s has moved away from its boundary). At a boundary of its own block the rule
is applied with the rate imposed there (rule (b) of `consistent_block_psi`).
After the change, own and source probabilities agree within 3 % on every remote state (tested).

Measured against the DES (`cross_sources=False` keeps BL as written):

| case | e(P) exclusive | e(P) dominant | spread/P exclusive | spread/P dominant |
|---|---|---|---|---|
| merge4 | +0.70 % | +0.05 % | 1.0e-2 | 1.2e-3 |
| tesi_system2 (BL System 2) | +7.12 % | +0.19 % | 1.5e-1 | 9.0e-3 |
| other cases of suite 08 | identical (no concurrent partial causes) | | | |

## Results vs DES (5 x 1e6, warm-up 1e5, seed 1010)
Suite 08 (hand-made + BL System 2): |e(P)| <= 0.19 %, max e(nbar)/N <= 0.71 %, 3-8 sweeps.
BL's own analytical method on System 2 had relative level errors up to 94 % (buffer B10,11), and up
to 23 % of the capacity (buffer B23), which is the metric used here (BL Tables 4.14 and 4.16; not the
same DES).
Suite 09 (12 random trees, 5-9 machines, seeded, 2- and 3-state machines): |e(P)| <= 0.31 %,
max e(nbar)/N <= 0.46 %, 4-8 sweeps, spread/P <= 3.7e-3. Exclusive causes: up to +2.36 % (tree01).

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
