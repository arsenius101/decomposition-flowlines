# Accuracy and computational cost of the decomposition on random lines and networks

## Purpose

This study characterises the decomposition (variant C, one two-machine block per buffer, solved with `bbsolver`) on two questions:

1. **Accuracy against the DES** on random serial lines and split/merge networks whose machines have either equal isolated production rates or rates that differ pairwise by at least 5 %.
2. **Computational cost** as a function of the number of building blocks (buffers) and of the number of states per machine (2, 3, 4), for serial lines and for split/merge networks of up to 10 machines, together with the spread of the block throughputs over the line.

## Systems considered

**Common to all systems.** Machines are multi-state: state 1 is the nominal state, the last state is the down state, intermediate states are degraded (speed 30-85 % of nominal). Failure and degradation transitions have rates drawn log-uniformly in [0.005, 0.05], repair transitions in [0.05, 0.3]. Buffer sizes are drawn log-uniformly in [1, 40]. Machine nominal speeds are `mu_m = c_m * u_m`, where `c_m` is the flow coefficient of the machine (fraction of the system flow that crosses it) and the load `u_m` is uniform in [0.7, 1.5], so that a tree is not unbalanced by construction. Split and merge fractions are drawn uniformly in [0.2, 0.8] and normalised. Random trees contain at least one split or merge. Block throughputs of a network are reported as `P_blocks / cb`, with `cb` the flow coefficient of the buffer, so that all blocks refer to the same system throughput.

**Accuracy study (section 1).** Machine types are mixed (two-state 55 %, three-state degraded 20 %, two failure modes 15 %, Erlang repair 10 %), 3 to 8 machines per system (4 to 8 for networks). The isolated rate of machine m is `avg_rate_m / c_m`. Two sets:

- *Gap >= 5 %*: random systems retained only if every pair of isolated rates differs by at least 5 % (30 serial lines, 30 networks).
- *Equal rates*: two-state machines with the same failure rate and speeds proportional to the flow coefficients, so all isolated rates are equal (10 serial lines, 9 networks).

Reference: DES with 5 replicates of 10^6 time units, warm-up 10^5, master seed 1010. Metrics: `e(P) = (P_dec - P_sim)/P_sim * 100`; `e(nbar_k) = (nbar_dec - nbar_sim)/N_k * 100`; "level error" is the maximum over buffers of `|e(nbar_k)|`.

**Timing study (section 2).** Machines have n = 2, 3 or 4 states (nominal, n-2 degraded, down; failure to any lower state, repair to the nominal state). Serial lines have 2 to 10 machines (1 to 9 buffers); networks have 4 to 10 machines. Three random seeds per cell. Each case runs in its own process on one core (single-threaded BLAS), with a limit of 300 s; cases exceeding the limit are marked T/O. Stop criteria of the decomposition: absolute throughput change < 1e-6 and relative rate change < 1e-4, at most 100 sweeps.

## 1. Accuracy against the DES

| set | topology | cases | converged | median abs e(P) % | max abs e(P) % | median level error % | p90 level error % | max level error % |
|---|---|---|---|---|---|---|---|---|
| gap >= 5 % | serial | 30 | 30 | 0.10 | 0.90 | 0.24 | 0.88 | 2.45 |
| gap >= 5 % | tree | 30 | 30 | 0.13 | 0.57 | 0.47 | 2.12 | 4.07 |
| equal rates | serial | 10 | 10 | 0.52 | 1.03 | 1.89 | 2.63 | 2.99 |
| equal rates | tree | 10 | 10 | 0.24 | 1.82 | 1.55 | 2.25 | 3.47 |

Per-case results are listed in Appendix A.

## 2. Computational cost

Columns: buffers = machines - 1; times, sweeps and largest pseudo-machine are listed per seed; range = (max - min)/mean of `P_blocks/cb` over the buffers, in %, at the end of the iteration, with the value after the first sweep in brackets.

| topology | states | machines | buffers | time [s] | sweeps | largest pseudo-machine (states) | range % final (first sweep) |
|---|---|---|---|---|---|---|---|
| serial | 2 | 2 | 1 | 0.0, 0.0, 0.0 | 2, 2, 2 | 2, 2, 2 | 0.00 (0.0), 0.00 (0.0), 0.00 (0.0) |
| serial | 2 | 3 | 2 | 0.0, 0.0, 0.0 | 3, 4, 4 | 3, 4, 3 | 0.00 (0.0), 0.15 (0.9), 0.00 (0.3) |
| serial | 2 | 4 | 3 | 0.0, 0.1, 0.1 | 3, 4, 4 | 5, 5, 5 | 0.01 (0.0), 0.48 (0.9), 0.00 (0.8) |
| serial | 2 | 5 | 4 | 0.1, 0.1, 0.1 | 4, 6, 4 | 7, 6, 7 | 0.02 (0.1), 0.87 (4.3), 0.37 (0.7) |
| serial | 2 | 6 | 5 | 0.2, 0.2, 0.2 | 5, 5, 4 | 9, 8, 9 | 0.13 (0.7), 0.06 (3.3), 0.56 (0.5) |
| serial | 2 | 7 | 6 | 0.4, 0.4, 0.3 | 6, 7, 5 | 9, 10, 9 | 0.44 (2.4), 1.08 (11.9), 0.33 (2.0) |
| serial | 2 | 8 | 7 | 0.4, 0.5, 0.4 | 5, 6, 5 | 9, 10, 11 | 0.32 (1.2), 1.14 (6.8), 0.42 (6.2) |
| serial | 2 | 9 | 8 | 0.5, 0.6, 0.5 | 5, 6, 5 | 11, 11, 13 | 0.46 (5.3), 0.53 (11.3), 0.45 (8.0) |
| serial | 2 | 10 | 9 | 0.8, 1.5, 2.1 | 6, 9, 12 | 13, 13, 15 | 0.74 (3.8), 2.82 (17.0), 2.71 (10.0) |
| serial | 3 | 2 | 1 | 0.0, 0.0, 0.0 | 2, 2, 2 | 3, 3, 3 | 0.00 (0.0), 0.00 (0.0), 0.00 (0.0) |
| serial | 3 | 3 | 2 | 0.1, 0.1, 0.1 | 4, 4, 4 | 7, 6, 7 | 0.03 (0.4), 0.00 (3.5), 0.11 (0.2) |
| serial | 3 | 4 | 3 | 0.2, 0.2, 0.4 | 4, 4, 5 | 12, 15, 15 | 0.01 (0.9), 0.11 (0.4), 0.20 (2.0) |
| serial | 3 | 5 | 4 | 1.2, 4.0, 2.1 | 5, 7, 6 | 26, 32, 25 | 0.05 (0.5), 0.86 (2.1), 0.42 (0.9) |
| serial | 3 | 6 | 5 | 23.2, 16.7, 10.1 | 7, 6, 7 | 52, 49, 44 | 0.81 (3.0), 0.31 (2.5), 0.36 (2.3) |
| serial | 3 | 7 | 6 | 32.3, 45.7, 24.6 | 6, 8, 6 | 93, 85, 85 | 0.51 (2.1), 0.28 (10.2), 0.46 (4.6) |
| serial | 3 | 8 | 7 | 101.4, 271.6 + 1 T/O | 5, 6 | 188, 165 | 0.04 (2.8), 0.30 (4.6) |
| serial | 3 | 9 | 8 |  + 3 T/O | - | - | - |
| serial | 4 | 2 | 1 | 0.0, 0.0, 0.0 | 2, 2, 2 | 4, 4, 4 | 0.00 (0.0), 0.00 (0.0), 0.00 (0.0) |
| serial | 4 | 3 | 2 | 0.1, 0.1, 0.2 | 4, 4, 6 | 12, 13, 15 | 0.29 (0.1), 0.01 (2.0), 0.10 (2.4) |
| serial | 4 | 4 | 3 | 2.5, 2.5, 3.3 | 6, 4, 5 | 37, 40, 36 | 0.42 (0.9), 0.30 (2.0), 0.16 (1.6) |
| serial | 4 | 5 | 4 | 17.3, 144.8, 162.5 | 5, 5, 8 | 68, 123, 106 | 0.48 (3.4), 0.39 (1.5), 0.07 (3.0) |
| serial | 4 | 6 | 5 |  + 3 T/O | - | - | - |
| tree | 2 | 4 | 3 | 0.1, 0.1, 0.1 | 5, 4, 4 | 6, 4, 4 | 0.55 (1.7), 0.00 (0.3), 0.00 (0.0) |
| tree | 2 | 5 | 4 | 0.1, 0.1, 0.2 | 5, 4, 6 | 6, 6, 8 | 0.04 (10.2), 0.03 (0.8), 0.07 (0.8) |
| tree | 2 | 6 | 5 | 0.2, 0.3, 0.1 | 6, 8, 4 | 8, 9, 6 | 0.27 (5.5), 0.23 (8.6), 0.00 (0.4) |
| tree | 2 | 7 | 6 | 0.4, 1.1, 0.3 | 7, 19, 6 | 9, 10, 10 | 0.05 (10.5), 1.26 (3.3), 0.10 (16.6) |
| tree | 2 | 8 | 7 | 0.4, 0.4, 0.4 | 8, 6, 6 | 10, 10, 12 | 0.05 (22.5), 0.13 (21.1), 0.31 (4.6) |
| tree | 2 | 9 | 8 | 1.9, 1.3, 0.5 | 13, 9, 6 | 14, 12, 13 | 0.28 (11.9), 0.33 (30.0), 0.08 (6.2) |
| tree | 2 | 10 | 9 | 1.4, 1.3, 2.3 | 11, 10, 15 | 12, 14, 14 | 1.80 (35.0), 0.49 (39.2), 0.80 (6.4) |
| tree | 3 | 4 | 3 | 0.2, 0.1, 0.2 | 4, 4, 5 | 13, 10, 11 | 0.00 (0.1), 0.00 (1.3), 0.12 (2.9) |
| tree | 3 | 5 | 4 | 2.8, 0.4, 0.3 | 10, 5, 4 | 28, 16, 15 | 0.36 (26.4), 0.17 (11.3), 0.03 (3.2) |
| tree | 3 | 6 | 5 | 48.8, 4.8, 0.8 | 100, 8, 6 | 34, 32, 20 | 0.05 (14.8), 0.42 (1.1), 0.14 (9.9) |
| tree | 3 | 7 | 6 | 5.3, 10.7, 3.1 | 8, 9, 11 | 45, 61, 36 | 0.03 (42.2), 0.24 (14.0), 0.96 (21.1) |
| tree | 3 | 8 | 7 | 24.0, 2.9 + 1 T/O | 13, 7 | 61, 43 | 1.12 (36.2), 0.72 (10.7) |
| tree | 3 | 9 | 8 | 192.2, 205.0, 10.2 | 16, 9, 6 | 109, 124, 52 | 0.81 (65.0), 0.89 (65.0), 0.02 (9.6) |
| tree | 3 | 10 | 9 | 48.6 + 2 T/O | 10 | 74 | 0.16 (31.8) |
| tree | 4 | 4 | 3 | 1.5, 0.2, 0.3 | 5, 4, 4 | 31, 14, 18 | 0.00 (13.0), 0.01 (0.0), 0.08 (0.1) |
| tree | 4 | 5 | 4 | 105.7, 14.7, 2.3 | 7, 6, 7 | 106, 56, 30 | 0.02 (28.7), 0.02 (3.3), 0.01 (4.4) |
| tree | 4 | 6 | 5 | 274.6, 3.4 + 1 T/O | 56, 6 | 79, 35 | 0.27 (35.6), 0.04 (6.3) |
| tree | 4 | 7 | 6 | 22.6 + 2 T/O | 7 | 69 | 0.37 (3.2) |
| tree | 4 | 8 | 7 |  + 3 T/O | - | - | - |

![Time, sweeps and range versus number of buffers](figures/timing_trends.png)

Medians over seeds; T/O cases are not included in the medians.

![Time per sweep versus joint block dimension](figures/timing_joint.png)

Time per sweep follows the largest joint block dimension d (product of the sizes of the two pseudo-machines of a block) as d^1.75 over the measured range.

## 3. Evaluation

**Accuracy.**
- Gap >= 5 %: median |e(P)| is about 0.1 % for both topologies, with maxima of 0.9 % (serial) and 0.6 % (networks). The level error has a median of 0.2 % (serial) and 0.5 % (networks) of N, with maxima of 2.5 % and 4.1 %.
- Equal rates: |e(P)| has a median of 0.5 % (serial) and 0.2 % (networks), with maxima of 1.0 % and 1.8 %; the level error has a median of 1.9 % and 1.6 % of N and maxima of 3.0 % and 3.5 %.
- All cases of both sets converged.

**Computational cost.**
- The cost is governed by the size of the largest pseudo-machine of the line rather than by the number of buffers; time per sweep scales with the joint block dimension as shown in the second figure.
- Two-state machines: serial lines up to 10 machines take at most 2.1 s and networks at most 2.3 s.
- Three-state machines: serial lines up to 7 machines take at most 46 s (25-46 s at 7 machines); at 8 machines one case out of three completed within the limit (101 s and 272 s for the two that did); at 9 machines none did. For networks of 4 to 10 machines, 18 of 21 cases completed, in 0.1-205 s; the other 3 are T/O.
- Four-state machines: serial lines up to 5 machines take 17-163 s and none completed at 6 machines; networks up to 6 machines complete (1 case of 3 at 6 machines is T/O), one case of three at 7 machines, none at 8.
- For the same number of buffers, networks have smaller pseudo-machines and shorter times than serial lines; the spread between seeds is larger for networks, since the size of the pseudo-machines depends on the shape of the tree.
- Sweeps: 2-12 for serial lines (increasing with length), 4-19 for networks in most cases, with one network case at 56 sweeps and one at the 100-sweep limit.

**Range of the block throughputs (max - min over buffers, with `P_blocks/cb`).**
- Final range: at most 2.8 % over all completed cases; median below 0.8 % in every combination of topology, number of states and size class.
- Serial lines with two states: median final range 0.00 %, 0.37 % and 0.53 % for 1-3, 4-6 and 7-9 buffers (maxima 0.5 %, 1.1 %, 2.8 %). Serial lines with three and four states: median 0.01-0.42 % over the size classes covered, without a monotonic trend. Networks: medians between 0.00 % and 0.76 %, maxima 1.8 %.
- Range after the first sweep: it grows with the number of buffers and is larger for networks (median 21 % and maximum 39 % at 7-9 buffers with two states; 34 % and 65 % with three states) than for serial lines (7 % and 17 %).


## Appendix A. Accuracy per case

| set | topology | seed | machines | min pairwise gap % | e(P) % | level error % |
|---|---|---|---|---|---|---|
| gap >= 5 % | serial | 300003 | 6 | 5.8 | +0.14 | 0.28 |
| gap >= 5 % | serial | 300010 | 3 | 7.5 | -0.09 | 0.11 |
| gap >= 5 % | serial | 300013 | 3 | 18.9 | -0.01 | 0.11 |
| gap >= 5 % | serial | 300015 | 5 | 10.7 | +0.90 | 0.88 |
| gap >= 5 % | serial | 300026 | 5 | 6.1 | +0.10 | 0.85 |
| gap >= 5 % | serial | 300028 | 3 | 22.4 | +0.26 | 0.06 |
| gap >= 5 % | serial | 300037 | 3 | 41.6 | +0.08 | 0.62 |
| gap >= 5 % | serial | 300045 | 3 | 12.5 | -0.01 | 0.54 |
| gap >= 5 % | serial | 300047 | 4 | 6.5 | -0.31 | 0.21 |
| gap >= 5 % | serial | 300048 | 4 | 8.1 | -0.01 | 0.80 |
| gap >= 5 % | serial | 300050 | 6 | 5.6 | -0.23 | 0.47 |
| gap >= 5 % | serial | 300051 | 3 | 13.1 | +0.06 | 0.24 |
| gap >= 5 % | serial | 300054 | 3 | 13.8 | -0.03 | 0.26 |
| gap >= 5 % | serial | 300055 | 4 | 18.7 | -0.09 | 0.11 |
| gap >= 5 % | serial | 300065 | 3 | 24.2 | -0.13 | 0.43 |
| gap >= 5 % | serial | 300068 | 5 | 8.0 | +0.86 | 2.45 |
| gap >= 5 % | serial | 300070 | 3 | 5.5 | +0.03 | 0.09 |
| gap >= 5 % | serial | 300072 | 3 | 16.3 | +0.03 | 0.04 |
| gap >= 5 % | serial | 300074 | 3 | 23.5 | -0.11 | 0.09 |
| gap >= 5 % | serial | 300077 | 3 | 20.9 | -0.47 | 0.31 |
| gap >= 5 % | serial | 300081 | 4 | 5.1 | +0.03 | 0.10 |
| gap >= 5 % | serial | 300083 | 4 | 9.6 | +0.02 | 0.90 |
| gap >= 5 % | serial | 300084 | 3 | 14.0 | -0.12 | 0.09 |
| gap >= 5 % | serial | 300086 | 3 | 16.4 | -0.28 | 0.14 |
| gap >= 5 % | serial | 300087 | 5 | 7.9 | -0.06 | 0.10 |
| gap >= 5 % | serial | 300090 | 4 | 9.7 | +0.11 | 0.04 |
| gap >= 5 % | serial | 300091 | 4 | 14.8 | +0.14 | 0.39 |
| gap >= 5 % | serial | 300092 | 3 | 14.7 | -0.16 | 0.14 |
| gap >= 5 % | serial | 300094 | 5 | 9.0 | -0.04 | 0.24 |
| gap >= 5 % | serial | 300099 | 5 | 9.8 | +0.24 | 1.62 |
| gap >= 5 % | tree | 300000 | 4 | 12.5 | -0.02 | 0.52 |
| gap >= 5 % | tree | 300001 | 4 | 10.9 | -0.12 | 0.15 |
| gap >= 5 % | tree | 300009 | 4 | 9.6 | -0.22 | 1.86 |
| gap >= 5 % | tree | 300010 | 4 | 20.8 | -0.19 | 0.03 |
| gap >= 5 % | tree | 300018 | 4 | 18.8 | -0.10 | 2.11 |
| gap >= 5 % | tree | 300021 | 4 | 9.7 | -0.15 | 0.33 |
| gap >= 5 % | tree | 300024 | 5 | 9.2 | +0.50 | 1.56 |
| gap >= 5 % | tree | 300035 | 4 | 5.4 | -0.02 | 0.83 |
| gap >= 5 % | tree | 300038 | 8 | 6.6 | +0.05 | 0.44 |
| gap >= 5 % | tree | 300039 | 8 | 5.9 | -0.18 | 1.07 |
| gap >= 5 % | tree | 300040 | 4 | 11.3 | -0.05 | 0.18 |
| gap >= 5 % | tree | 300047 | 4 | 5.9 | +0.57 | 4.07 |
| gap >= 5 % | tree | 300048 | 4 | 7.3 | +0.02 | 0.53 |
| gap >= 5 % | tree | 300049 | 4 | 15.8 | -0.03 | 0.20 |
| gap >= 5 % | tree | 300051 | 4 | 19.8 | -0.04 | 1.26 |
| gap >= 5 % | tree | 300064 | 6 | 7.9 | -0.25 | 3.39 |
| gap >= 5 % | tree | 300065 | 4 | 5.9 | +0.16 | 0.33 |
| gap >= 5 % | tree | 300067 | 4 | 12.3 | -0.17 | 0.05 |
| gap >= 5 % | tree | 300068 | 5 | 7.0 | -0.14 | 1.02 |
| gap >= 5 % | tree | 300070 | 4 | 9.6 | +0.05 | 0.28 |
| gap >= 5 % | tree | 300071 | 4 | 13.0 | +0.16 | 0.49 |
| gap >= 5 % | tree | 300072 | 4 | 8.1 | -0.06 | 0.37 |
| gap >= 5 % | tree | 300075 | 5 | 9.0 | +0.27 | 0.22 |
| gap >= 5 % | tree | 300081 | 4 | 5.7 | -0.10 | 0.43 |
| gap >= 5 % | tree | 300082 | 6 | 10.1 | -0.07 | 0.36 |
| gap >= 5 % | tree | 300083 | 4 | 5.8 | -0.20 | 2.28 |
| gap >= 5 % | tree | 300084 | 4 | 17.5 | +0.17 | 0.17 |
| gap >= 5 % | tree | 300087 | 5 | 6.7 | +0.06 | 0.99 |
| gap >= 5 % | tree | 300088 | 4 | 9.0 | -0.40 | 0.63 |
| gap >= 5 % | tree | 300090 | 4 | 24.6 | -0.06 | 0.05 |
| equal rates | serial | 300000 | 3 | 0.0 | -0.12 | 0.92 |
| equal rates | serial | 300001 | 4 | 0.0 | +0.20 | 2.25 |
| equal rates | serial | 300002 | 6 | 0.0 | +0.46 | 2.35 |
| equal rates | serial | 300003 | 6 | 0.0 | +0.24 | 1.95 |
| equal rates | serial | 300004 | 8 | 0.0 | +0.64 | 1.83 |
| equal rates | serial | 300005 | 6 | 0.0 | +0.59 | 0.89 |
| equal rates | serial | 300006 | 7 | 0.0 | +1.03 | 2.59 |
| equal rates | serial | 300007 | 8 | 0.0 | +0.71 | 2.99 |
| equal rates | serial | 300008 | 8 | 0.0 | +0.75 | 1.45 |
| equal rates | serial | 300009 | 4 | 0.0 | +0.31 | 1.33 |
| equal rates | tree | 300000 | 4 | 0.0 | +0.06 | 1.49 |
| equal rates | tree | 300001 | 4 | 0.0 | +0.23 | 0.16 |
| equal rates | tree | 300002 | 6 | 0.0 | +0.03 | 0.63 |
| equal rates | tree | 300003 | 6 | 0.0 | +0.13 | 1.11 |
| equal rates | tree | 300004 | 8 | 0.0 | +1.82 | 2.12 |
| equal rates | tree | 300005 | 6 | 0.0 | +0.27 | 1.99 |
| equal rates | tree | 300006 | 7 | 0.0 | +0.08 | 1.87 |
| equal rates | tree | 300007 | 8 | 0.0 | +0.25 | 3.47 |
| equal rates | tree | 300008 | 8 | 0.0 | +0.77 | 1.30 |
| equal rates | tree | 300009 | 4 | 0.0 | +0.39 | 1.60 |
