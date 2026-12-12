# The decomposition algorithm of this repository (variant C)

This note explains the algorithm of `decomposition.py` and `pseudo.py` following the structure of
Colledani and Gershwin (CG), *A decomposition method for approximate evaluation of continuous flow
multi-stage lines with general Markovian machines*. Equation and section numbers are those of CG.

Each step carries one of these labels:

| label | meaning |
|---|---|
| **CG** | taken from the paper |
| **reading** | the paper leaves a detail open; this is how it is implemented |
| **inference** | not in the paper; added here and validated against the discrete-event simulator (DES) |

## 0. The main difference in one paragraph

CG and variant C use the same decomposition into two-machine blocks, the same pseudo-machine states
and the same remote-state transitions. The main difference is **how the unknown rate
"local state -> remote state" is computed**.

- **CG (eqs. 23-24)** imposes that the pseudo-machine, with the state probabilities taken from the
  neighbouring block (eqs. 12-14), is in balance, and solves that balance for the unknown rate.
- **Variant C** measures the rate directly on the neighbouring block, as number of onsets per unit of
  time in which an onset was possible.

The reason is that eq. 24 can return a **negative** rate (Sec. 6.4 below). A second, smaller difference
is in the rates used at the empty and full buffer of each block (Sec. 6.5).

## 1. Notation (CG Sec. 2)

A line has K machines M_1..M_K and K-1 buffers B_k of capacity N_k. Machine M_k is a Markov chain
with transition rates lambda_k and one processing rate mu per state. Failures are operation
dependent: a machine slowed by a cause of rate mu_c has its rates multiplied by mu_c / mu_i (eq. 1).

## 2. Outline (CG Sec. 3)

Each buffer B_k becomes a two-machine block l(k) = (Mu(k), N_k, Md(k)):

```
   M1 --[B1]-- M2 --[B2]-- M3 --[B3]-- M4

   l(1):  Mu(1) --[B1]-- Md(1)
   l(2):              Mu(2) --[B2]-- Md(2)
   l(3):                          Mu(3) --[B3]-- Md(3)
```

Mu(k) reproduces everything that changes the flow **into** B_k, Md(k) everything that changes the
flow **out of** it. Each block is solved exactly with `bbsolver` (**CG**: Gershwin-Tan block).

## 3. State space of the pseudo-machines (CG Sec. 4, eqs. 2-11) - **CG**

Mu(k) has two groups of states:

- **local states** i: the states of M_k, with their processing rates (eqs. 2-3);
- **remote states** (j, i): M_k is in local state i but is slowed because B_{k-1} is empty and
  Mu(k-1) is in state j. The state exists only if mu_j(Mu(k-1)) < mu_i(M_k), and it has rate mu_j
  (eqs. 6-7). If mu_j = 0 the starvation is complete, otherwise partial.

Md(k) is the mirror image, with blocking caused by Md(k+1) (eqs. 8-11). Processing rates never change
during the iterations; only transition rates do.

Example used below: Levantesi case 1, pseudo-machine Mu(2). M1 and M2 have one up and one down state,
mu_1 = 1.111, mu_2 = 1.667.

| state of Mu(2) | meaning | rate |
|---|---|---|
| local up | M2 up, not starved | 1.667 |
| local down | M2 down | 0 |
| partial (P) | M2 up, B1 empty, M1 up | 1.111 |
| complete (C) | M2 up, B1 empty, M1 down | 0 |

## 4. Coherence among blocks (CG Sec. 5, eqs. 12-14)

CG states that the probabilities of the pseudo-machine states must agree with the neighbouring block:

- eq. 12: the probability of remote state (j, i) of Mu(k) equals the probability that B_{k-1} is
  empty with Mu(k-1) in j and M_k in i;
- eq. 13: the same for Md, with the full buffer;
- eq. 14: for each state i of M_k, the flow measured in the two adjacent blocks is the same. It gives
  the probability of the local state.

**Variant C does not impose these equations.** It uses the neighbouring block only to measure rates
(Sec. 6.4). The agreement of eqs. 12-13 is therefore an outcome, not a condition. On the 8 serial
cases of CG, at convergence, the difference between the probability of a remote state in its own block
and at the boundary of the source block is at most 0.029 (Levantesi 5); the median relative
difference is between 0.1 % and 2.1 % per case (states with probability above 0.005).

The functions `coherence` and `local_to_remote_rates` in `pseudo.py` implement eqs. 12-14 and 24.
They are kept for diagnostics and are not called by the adopted method.

## 5. Structure of the rate matrix (CG eq. 15)

```
                 to local        to remote
from local     [  lambda_SS       lambda_SR  ]   <- lambda_SR is the unknown
from remote    [  lambda_S'S      lambda_S'S']
```

## 6. Decomposition equations (CG Sec. 6; Appendix for Md)

### 6.1 Local -> local (eqs. 16, 45) - **CG**
Copy of the rates of the real machine.

### 6.2 Remote -> remote (eqs. 17-19, 46-48) - **CG**
Two contributions:
- the cause changes state and still slows the machine (eq. 17): rate lambda_{j,j'} of Mu(k-1);
- the machine itself changes state while slowed and stays slowed (eq. 18): rate
  psi = lambda_{i,i'} * mu_j / mu_i.

### 6.3 Remote -> local (eqs. 20-22, 49-51) - **CG**
- the cause changes to a state that no longer slows the machine (eq. 20);
- the machine changes to a state that is not slowed by the same cause (eq. 21).

**Reading:** eq. 21 is applied only when (j, i') is not a remote state, so that one transition is not
counted both in eq. 18 and in eq. 21.

In the example: P -> C when M1 fails (0.0125); C -> P when M1 is repaired (0.2); P -> local down when
M2 fails while slowed (0.005 * 1.111 / 1.667 = 0.00333). In C the machine cannot fail.

### 6.4 Local -> remote - **this is where variant C differs**

#### What CG does (eqs. 23-24, 52)
For each remote state, entry frequency = exit frequency:

```
                       pi_(j,i) * (total exit rate of (j,i))  -  inflow from other remote states
lambda_{i,(j,i)}  =   ---------------------------------------------------------------------------
                                                    pi_(i)
```

with the probabilities of eqs. 12-14.

In the example (probabilities from eqs. 12-14 evaluated on the converged blocks of variant C):
pi_P = 0.06635, pi_C = 0.00850, pi_local = 0.46854.

```
exit of P     = 0.06635 * (0.0125 + 0.00333) = 0.00105
inflow from C = 0.00850 * 0.2                = 0.00170
lambda        = (0.00105 - 0.00170) / 0.46854 = -0.00139      negative
```

The same happens when eqs. 12-14 and 24 are evaluated with the **exact** probabilities of the DES: in
all 8 serial cases of CG, 1 to 3 remote states get a negative numerator
([`finding-cg-eq24-negative-rates.md`](finding-cg-eq24-negative-rates.md)). It does not look numerical,
since the negative numerators appear with the exact DES probabilities. A plausible explanation, consistent
with our diagnostics but not proved: a partial starvation also ends when M2 becomes blocked downstream, and
this exit is not among those of eqs. 17-22. We do not know how the original implementation of CG treated
this case.

#### What variant C does - **inference**

```
                       E_(j,i)      number of onsets of (j,i) per unit time
lambda_{i,(j,i)}  =   --------  =   ---------------------------------------------------
                       W_(j,i)      fraction of time in which that onset was possible
```

Both are measured on the neighbouring block l(k-1), where starvation of M_k is represented by the
buffer level. For Md(k) the mirror image is measured on l(k+1), at the full buffer.

**Entry frequency E** (`entry_frequencies`). The remote state (j, i) corresponds to the boundary
states of l(k-1) with the buffer empty, Mu(k-1) in j and M_k in i. E is the frequency of entering this
set from outside the remote states:

- the buffer level reaching zero in one of these states (level-crossing frequency of the block
  solution, `hit0` / `hitN`);
- plus transitions made at the empty buffer from states that are not remote.

**Exposure W** (`exposure`). Time, in l(k-1), in which M_k is in local state i and the starvation by j
can start:

- all the time with the buffer not empty, plus the time at the empty buffer when the boundary does not
  slow M_k;
- when M_k is also in a remote state of Md(k-1) (slowed by blocking, rate mu_s), that time is
  weighted by the onset factor

```
phi(mu_s, mu_i, mu_j) = (mu_s - mu_j) / (mu_i - mu_j),   limited to [0, 1]
```

The factor says how fast the upstream buffer can still empty: it drains in proportion to
(speed of M_k - speed of the cause). If M_k is blocked down to a speed not above that of the cause,
the buffer cannot empty and the weight is 0.

Both quantities are non-negative, so the rate cannot be negative.

In the example:

| remote state | E | W | lambda = E / W | CG eq. 24 |
|---|---|---|---|---|
| partial (P) | 0.000468 | 0.0304 | 0.01537 | -0.00139 |
| complete (C) | 0.000871 | 0.4685 | 0.00186 | 0.00186 |

The two exposures come from the same two times in block l(1): M2 up and not slowed (0.0304), and M2
partially blocked by M3, which runs at 1.0 (0.7303).

```
W_P = 0.0304 + 0.7303 * 0              = 0.0304     (1.0 < 1.111: B1 cannot empty)
W_C = 0.0304 + 0.7303 * (1.0 / 1.667)  = 0.4685     (M1 stopped: B1 can still empty)
```

In this example eq. 24 and E / W agree on the complete state and differ on the partial one.

### 6.5 Solution of each block: two boundary rules - **inference**

The starting point (**reading**) is eq. 1 applied to the whole slowed pseudo-machine: at a boundary
all its transition rates are multiplied by min(1, mu_other / mu_state). Two rules change it
(`consistent_block_psi`):

- **(a) No "starved and blocked at the same time".** At the empty buffer, a blocking state of Md(k)
  whose rate is higher than the rate imposed by Mu(k) does not limit the machine any more: it is left
  at once for the local state. The mirror rule holds at the full buffer. "At once" is a rate 10^4
  times the largest exit rate.
- **(b) Onsets slowed by phi.** At a boundary, the local -> remote rates of the slowed
  pseudo-machine are multiplied by phi(mu_other, mu_i, mu_cause) instead of mu_other / mu_i. For a
  complete cause (mu_cause = 0) the two coincide.

### 6.6 Solution algorithm (CG Sec. 6.5)

```
Step 1   initialisation                                                    CG
         build the states (Sec. 3); fill local->local and remote rows (6.1-6.3);
         set every local->remote rate to 0.01; solve every block.

Step 2A  forward, k = 2 .. K-1                                             CG order
           refresh the remote rows of Mu(k) from Mu(k-1)                   eqs. 17, 20
           lambda_SR of Mu(k) = E / W measured on l(k-1)                   variant C
           solve l(k) with the boundary rules                              variant C

Step 2B  backward, k = K-2 .. 1
           the same for Md(k), from Md(k+1) and l(k+1)

Step 3   stop when, between two sweeps,                                    differs
           every block throughput changes by less than 1e-6, and
           every local->remote rate changes by less than 1e-4 (relative);
         at most 100 sweeps.
```

CG stops when the throughputs of adjacent blocks agree (eq. 25). Variant C stops when the iteration no
longer changes, and **reports** the difference between block throughputs (`flow_spread`) without
forcing it to zero. P is the mean of the block throughputs (CG eq. 26 takes any one of them); the
average levels are those of the blocks (eq. 27).

In the example the line converges in 5 sweeps: P = 0.85591, block throughputs from 0.85477 to 0.85648.

## 7. Split/merge trees (`decompose_network`) - **inference**

The same update is applied once for each **source** of a pseudo-machine: the input buffers, and the
sibling buffers of a split or a merge (sources as in Bolognesi-Laudi 2012, Sec. 4.4). One rule is
added, the passage from a remote state of one source to a more binding remote state of another
("dominant cause"). See [`split-merge-decomposition.md`](split-merge-decomposition.md). On a serial
line `decompose_network` performs exactly the operations of `decompose_serial`.

## 8. Variants A, B and C

All three keep the remote rows of CG (6.2-6.3) and take the entry frequency E from the neighbouring
block. They differ in the **denominator** and in the boundary rules.

| variant | boundary rules | lambda_{i,(j,i)} | idea |
|---|---|---|---|
| A | (a) | E / pi_(i), pi_(i) from eq. 14 | replace only the numerator of eq. 24 |
| B | (a), (b) | E / W measured in the **own** block l(k) | the block l(k) reproduces exactly the measured number of onsets |
| **C** (adopted) | (a), (b) | E / W measured in the **neighbouring** block l(k-1) | numerator and denominator from the same block: a hazard rate |

Comparison of the prototypes with the DES (8 serial cases of CG; for A and B also the three-machine
line). The state-cell error is the largest difference in the probability of (state of the upstream
machine, state of the downstream machine, buffer empty / intermediate / full).

| variant | max difference between block throughputs | max state-cell error | sweeps |
|---|---|---|---|
| A | 1.0e-2 | 0.07 | 5-12 |
| B | 1.3e-2 | 0.04 | 29-300 |
| C | 5.3e-3 (other cases <= 1.7e-3) | 0.037 | 4-7 |

- **A** is stable but leaves the largest state errors.
- **B** improves the states but converges slowly. The recorded diagnosis is a feedback between
  neighbouring blocks that biased the onset rates by up to +45 %; the script of that diagnosis
  (`notes/rows_vs_des.py`) does not run from the repository.
- **C** removes most of that feedback and converges in a few sweeps.

Prototypes: `notes/clean_compare_rule.py` (A), `notes/fill_variant.py` (B),
`notes/hazard_variant.py` (C).

## 9. Summary: CG and variant C side by side

| element | CG | variant C |
|---|---|---|
| decomposition, state space | eqs. 2-11 | same |
| local and remote rows | eqs. 16-22, 45-51 | same |
| coherence eqs. 12-14 | used to compute the unknown rates | not imposed |
| local -> remote rates | eq. 24 / 52, can be negative | E / W on the neighbouring block, non-negative |
| block boundaries | eq. 1 | eq. 1 plus rules (a) and (b) |
| sweep order | forward, backward | same |
| stop criterion | flow conservation, eq. 25 | fixed point; eq. 25 only reported |

## 10. Accuracy and limits

On the 8 serial cases of CG, against the DES of this repository: |e(P)| <= 0.21 %, max
e(nbar)/N <= 1.85 %, 4-7 sweeps. Details and other suites in
[`../validation/README.md`](../validation/README.md).

- Variant C is an inference: it is supported by comparison with the DES, not by a proof.
- Flow conservation between blocks is not exact at convergence (spread 4e-4 to 5.3e-3 on those cases).
- As in CG, a pseudo-machine does not remember the previous state of the cause, and the times to enter
  a remote state are treated as exponential.
