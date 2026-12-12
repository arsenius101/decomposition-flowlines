# Finding: CG eq. 24/52 gives negative rates with exact probabilities

Date: 2026-12-05. Scripts in `notes/`.
Acceptance criterion of the serial decomposition: agreement with the DES (errors on P and
nbar/N, few sweeps). The digits published by CG are a reference, not a criterion; the spread
of the block throughputs (CG eq. 25) is reported, not used as a threshold.

## 0. Adopted methods (pseudo.py / decomposition.py)
Variant C (`decompose_serial(spec)`; the letters A, B, C name the prototypes compared in Sec. 6):
- Remote rows: CG eqs. 17-22 / 46-51 unchanged.
- Block (bbsolver) with two boundary rules (inference): (a) no "starved and blocked"
  state: a remote state that does not bind at a boundary is left at once; (b) the onset
  of a remote state at a boundary is slowed by the filling/draining speed of the buffer
  that causes it, clip((mu_eff - mu_cause)/(mu_i - mu_cause), 0, 1) (= CG eq. 1 for
  complete causes; no passage blocking <-> starvation when mu_eff <= mu_cause).
- Local->remote rate (replaces CG eq. 24/52, inference): entry frequency / exposure,
  both measured on the neighbouring block (level crossing from bbsolver hit0/hitN).
  Non-negative by construction.
Status vs DES (8 serial CG cases): |e(P)| <= 0.21 %, max e(nbar)/N <= 1.85 %, 4-7 sweeps;
flow spread 4e-4 .. 5.3e-3 (reported).

Flow conservation is therefore not exact at convergence. Literature: methods where conservation
is a decomposition equation reach 1e-4 relative (Helber 1997, 0.01 % for ten iterations);
Tolio-type (multiple/remote failure modes) methods show production rates "not exactly
equal" at convergence (Maggio et al. 2006, quoted in Gershwin & Werner 2005); CG 2011
used 1e-3 on the throughput.

## 1. Check with exact probabilities (`cg_balance_check.py`, `run_des_joint.py`)
CG eqs. 12-14 and 24/52 evaluated with the exact probabilities and flows of the DES
(pyDEScont, ported to current Python with bug fixes, see `des/`; dynamics verified identical to the
original: same events, same P to 6 digits), 5 x 1e6, warm-up 1e5, on Levantesi 1-6
(CG Table 2) and Section 8 lines 1-2.

Result: in all 8 cases 1-3 remote states have a negative numerator in eq. 24/52.
Always partial starvation (blocking) caused by the "up" state of the adjacent machine:
the inflow from the complete state, when the cause is repaired, exceeds every exit of
CG eqs. 17-22 / 46-51. Example, Levantesi 1, Mu1 "M2 slowed by M1 up": pi = 0.0486,
CG exits 0.00077/time, inflow 0.00159/time. Likely cause (consistent with the diagnostics of Sections 3-5,
not proved): partial starvation also ends when the machine gets blocked downstream (and vice versa).
How the original implementation of CG treated this case is not known to us.
Instrumentation cross-checked against two independent recordings of the DES (2e-5).

## 2. CG literal with negative rates set to zero (`cg_literal_zeroed.py`, diagnostic only)
Does NOT reproduce the published digits (P spread between blocks up to 4e-2).

## 3. "No passage between blocking and starvation" (assumption reported in other papers)
As an absolute rule (`cg_no_block_starve.py`): CG equations applied literally give NO
negative rates, but on the 8 serial cases and the three-machine line P is 0.2-12 % above the DES
(2 % or more in 8 of 9) and the largest nbar/N error of a case is 6-42 %.
Allowed only when physically possible (`cg_onset_factor.py`): negatives come back.
=> In our tests the CG balance (eq. 24/52) is consistent only with the absolute prohibition, which we
consider physically too strong for partial starvation/blocking (a judgement based on the DES comparison
above, not a proof).

## 4. Other hypotheses on the original solver
- local->remote frozen only (`cg_frozen_onset.py`): negatives in 6/8 cases.
- frozen + eq. 12/13 with the opposite pseudo-machine in its local state only
  (`cg_frozen_localonly.py`): no negatives, P spread up to 0.5. Rejected.

## 5. Diagnostics with DES transition counts (`rows_vs_des.py`)
The numbers of this section are recorded results: `rows_vs_des.py` does not run from this
repository, because the module `criterion_eval` that it imports is not included.
The DES records transitions between joint configurations, giving the true rows of every
pseudo-machine state. With variant B (entry frequency / exposure in the OWN block) all
exit rates match the DES within a few %, but entry rates were biased by a feedback loop
between neighbouring blocks (up to +45 %); variant C (exposure in the neighbouring block)
removes most of it. Residual (Levantesi 5): onset rates of a machine starved by a slow
upstream and blocked by a slow downstream, 10-20 % error, attributed to the CG structure
(local states do not remember the state of the cause).

## 6. Variants tried (prototypes, compared with the DES)
| variant | negatives | max P spread | max state-cell error | sweeps |
|---|---|---|---|---|
| measured remote rows | no | 1e-2 | - | ~5 |
| A: CG rows + boundary rule + entry freq / pi_local | no | 1e-2 | 0.07 | 5-12 |
| same, no boundary rule | no | 1.7e-2 | 0.20 | 5-11 |
| eq. 12/13 imposed on block (option 1) | no | 1e-2 (3/8 to 1e-5) | - | 260-300; infeasible targets |
| B: A + onset factor, exposure in own block | no | 1.3e-2 | 0.04 | 29-300 |
| C: A + onset factor, hazard in neighbour block | no | 5.3e-3 (others <= 1.7e-3) | 0.037 | 4-7 |

## 7. Erlang lines (CG Table 8), 2026-12-05
Variant C reproduces the CG P within 1.1e-4, with flow spread <= 2.1e-4 and 3-4 sweeps; the
second buffer level is closer to the DES than CG's. The paper's own simulation is 0.5-1.2 %
below the DES in 7/8 cases (CG analytical P inside the DES CI in 8/8).

## 8. bbsolver is not the source of the residual errors (2026-12-05)
bbsolver vs the DES on 11 blocks (TG example, Fig. 12 corner cases, random multistate
blocks with Z states, unit-test blocks): 21 of 22 comparisons (P and E[X]) inside the 95 %
DES CI, the remaining one 0.3 % of N outside. TG Figs. 6, 12, 13, 15 reproduced; Fig. 12 E[X] trend
in scv_u and Fig. 16 argmax differ from the paper's text but agree with the DES / the
failure balance (these comparisons are now in the twomachine-markov-engines repository,
`validation/bbsolver/des_and_paper`). The negative rates of CG eq. 24
appear with the exact DES probabilities, i.e. without bbsolver.
