# -*- coding: utf-8 -*-
"""
generators.py - builders of benchmark lines from the literature.

Every builder returns a `LineSpec`; files for the DES are produced with
`io_excel.write_des_input`, so numeric values (never formulas) end up in the
workbook and nothing depends on a cached formula value.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from spec import LineSpec, MachineSpec, SimSettings, serial_line


def erlang_machine(u: int, p: float, d: int, r: float, mu: float):
    """Machine with Erlang-distributed up and down times.

    CG Sec. 7.2.2, Fig. 5. States 1..u are operational (rate mu), states
    u+1..u+d are down (rate 0). Transitions: j -> j+1 with rate p for
    j = 1..u; j -> j+1 with rate r for j = u+1..u+d; state u+d -> 1 with rate r.
    Hence mtu = u/p, scvu = 1/u, mtd = d/r, scvd = 1/d.

    Returns (mu_vector, off-diagonal rate matrix).
    """
    if u < 1 or d < 1:
        raise ValueError("u and d must be >= 1")
    S = u + d
    rates = np.zeros((S, S))
    for j in range(S):
        rates[j, (j + 1) % S] = p if j < u else r
    return np.array([mu] * u + [0.0] * d), rates


# CG Table 7 (machines of Fig. 6): (u, p, d, r, mu). Derived from the table:
#   M1: mtu=200, u=2 -> p=0.01 ; mtd=5, d=2 -> r=0.4 ; e=0.975, P=0.975 -> mu=1
#   M2: mtu=50,  u=1 -> p=0.02 ; mtd=8.57, d=3 -> r=0.35 ; e=0.853, P=0.939 -> mu=1.1
#   M3: u=d=3 ; mu = P/e = 0.896/0.8 = 1.12 (same in 3-A..3-D)
# The pairs (p3, r3) are those of Table 8 (inference: p = u/mtu, r = d/mtd).
ERLANG_M1 = (2, 0.01, 2, 0.4, 1.0)
ERLANG_M2 = (1, 0.02, 3, 0.35, 1.1)
ERLANG_MU3 = 1.12

# CG Table 8: case -> (buffer size, p3, r3)
ERLANG_CASES = {
    1: (2, 0.005, 0.02), 2: (10, 0.005, 0.02),
    3: (2, 0.01, 0.02), 4: (10, 0.01, 0.02),
    5: (2, 0.005, 0.1), 6: (10, 0.005, 0.1),
    7: (2, 0.01, 0.1), 8: (10, 0.01, 0.1),
}

# CG Table 8, simulation and CG results (P, n1, n2), kept for validation.
ERLANG_PAPER = {
    1: dict(sim=(0.7214, 0.85, 0.297), cg=(0.73101, 0.7671, 0.3473)),
    2: dict(sim=(0.764, 5.577, 2.46), cg=(0.7681, 5.8442, 2.1554)),
    3: dict(sim=(0.6238, 1.05, 0.523), cg=(0.6306, 0.9517, 0.6006)),
    4: dict(sim=(0.6647, 6.32, 3.97), cg=(0.6639, 6.6129, 3.7369)),
    5: dict(sim=(0.832, 0.552, 0.167), cg=(0.8407, 0.5819, 0.0991)),
    6: dict(sim=(0.8836, 5.02, 1.16), cg=(0.8891, 5.1312, 0.8751)),
    7: dict(sim=(0.806, 0.592, 0.27), cg=(0.8138, 0.6467, 0.1936)),
    8: dict(sim=(0.8639, 5.21, 1.93), cg=(0.8683, 5.4698, 1.7217)),
}


def erlang_case(case: int) -> LineSpec:
    """Three-machine Erlang line of CG Table 8 (cases 1..8)."""
    if case not in ERLANG_CASES:
        raise ValueError(f"case must be in 1..8, got {case}")
    N, p3, r3 = ERLANG_CASES[case]
    machines = [erlang_machine(*ERLANG_M1),
                erlang_machine(*ERLANG_M2),
                erlang_machine(3, p3, 3, r3, ERLANG_MU3)]
    return serial_line(machines, [N, N], name=f"Erlang Case {case}")


def serial_line_from_pr(mu: Sequence[float], p: Sequence[float],
                        r: Sequence[float], N: Sequence[float],
                        name: str = "") -> LineSpec:
    """Serial line of single up / single down machines (CG Eq. 34).

    State order [up, down]; rates [[-p, p], [r, -r]].
    """
    machines = [(np.array([m, 0.0]), np.array([[0.0, pk], [rk, 0.0]]))
                for m, pk, rk in zip(mu, p, r)]
    return serial_line(machines, N, name=name)


def write_erlang_cases(folder, sim: SimSettings | None = None) -> list[Path]:
    """Write the eight Erlang workbooks (numeric values only) into `folder`."""
    from io_excel import write_des_input
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for c in ERLANG_CASES:
        out.append(write_des_input(erlang_case(c),
                                   folder / f"Erlang Case{c}.xlsx", sim))
    return out
