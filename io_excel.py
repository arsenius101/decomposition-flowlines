# -*- coding: utf-8 -*-
"""
io_excel.py - the only point of contact with the Excel input file.

Reads the pyDEScont input format (lib/sysdef.py, lib/excelIO.py of the DES) and
converts it into a `LineSpec`; writes a `LineSpec` back in the same format, so
that generated cases (generators.py) can be simulated by the DES unchanged.

Expected layout (1-based rows, data from column B):

  SIMULATION  B2 = nr. of runs, B3 = duration of one run
  NETWORK     B2 = nr. of machines, B3 = nr. of buffers (optional), D1 = case name
              row 5 header, from row 6: ID | capacity | upstream | downstream
  M<k>        A2 'Type'  B2 = General | Split | Merge
              A4 'Flow'  B4.. fractions (Split: outputs; Merge: inputs only)
              A6 'Speed' B6.. processing rate per state (nr. of cells = S)
              A8 'TM'    header; rows 9..9+S-1, columns B.. = rates
              optional, separators only (below the TM; the DES does not read it):
              A<r> 'Separation'  B<r>.. names of the output buffers, in the order
                                 of the Flow row (NETWORK table order)
              rows r+1..: material name | fraction of that material sent to each output

Conventions inherited from the DES (sysdef.py):
- the i-th fraction of a Split/Merge goes to the i-th buffer attached to that
  machine, in the order of the NETWORK table;
- warm-up = duration / 10 (Simulation.__init__ in pyDEScont.py).

Choices made by this module:
- empty off-diagonal TM cells = 0 (as in the DES: NaN -> no transition);
- the TM diagonal is ignored and recomputed, as the DES does (it only uses the
  positive off-diagonal rates, see `feasible_transition` in pyDEScont.py). If the
  diagonal written in the file differs from -sum(off-diagonal), a warning with
  the cell is emitted: it hints at a typo in the file;
- formulas without a cached value (the DES saves files with openpyxl, which
  drops the caches) are evaluated by `_FormulaSheet`: only + - * / arithmetic
  and references to cells of the same sheet. Any other formula is an error;
- rows below the TM (e.g. notes in row 13 of the thesis file) are ignored;
- the free-form 'Flow' sheet of the thesis workbook is NOT read (array formulas
  without cached values); materials use the two sheets below.

Static multi-material (optional, ignored by the DES, which reads fixed cells only;
read into LineSpec.materials, see spec.MaterialSpec):
  MATERIALS   row 1 header: 'Material' | 'Target' | <source machine> ...
              from row 2, one row per material: name | target (1/0, yes/no,
              true/false) | mass fraction in the feed of each source machine
  'Separation' block of a split machine sheet (see M<k>): the machine is a
              separator with Q[n, s] = the fraction of material n sent to output s
              (BL matrix Q_i); one row per material of MATERIALS, any order; for
              each material the row sums to 1.
  The 'Flow' row of a separator may be left empty (the fractions follow from the
  materials, BL eq. 4.10); if filled, it must agree within READ_PERC_TOL (rounded
  values) and is replaced by the exact value. A split machine without the block is
  a plain splitter.
"""
from __future__ import annotations

import ast
import operator
import re
import warnings
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.utils import column_index_from_string

from spec import (BufferSpec, LineSpec, MachineKind, MachineSpec, MaterialSpec,
                  SimSettings, _separator_fractions, generator_from_rates)

PathLike = Union[str, Path]

ROW_TYPE, ROW_FLOW, ROW_SPEED, ROW_TM = 2, 4, 6, 8
NET_ROW_FIRST_BUFFER = 6
DIAG_RTOL = 1e-9
SHEET_MATERIALS = "MATERIALS"
SEPARATION_LABEL = "Separation"
READ_PERC_TOL = 1e-5     # Flow row of a separator vs the fraction fixed by the materials


class ExcelFormatError(ValueError):
    """Format error in the input file, reported with sheet and cell."""


class ExcelDiagonalWarning(UserWarning):
    """TM diagonal written in the file is inconsistent with the off-diagonal rates."""


# ----------------------------------------------------------------------------
_REF = re.compile(r"\$?([A-Z]{1,3})\$?([0-9]+)")
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class _FormulaSheet:
    """Sheet giving access to the cached value and, when missing, to the formula.

    Deliberately minimal evaluator: numbers, + - * /, unary signs, parentheses,
    references to cells of the same sheet (also with $). Defined names, functions
    and references to other sheets raise ExcelFormatError.
    """

    def __init__(self, ws_values, ws_formulas):
        self.v, self.f = ws_values, ws_formulas
        self.title = ws_values.title

    def coord(self, row: int, col: int) -> str:
        return self.v.cell(row=row, column=col).coordinate

    def get(self, row: int, col: int, _stack: tuple = ()):
        cached = self.v.cell(row=row, column=col).value
        if cached is not None:
            return cached
        raw = self.f.cell(row=row, column=col).value
        if isinstance(raw, str) and raw.startswith("="):
            return self._eval(raw, self.coord(row, col), _stack)
        return raw

    def _eval(self, formula: str, where: str, stack: tuple) -> float:
        if where in stack:
            raise ExcelFormatError(f"{self.title}!{where}: circular reference")
        if "!" in formula:
            raise ExcelFormatError(f"{self.title}!{where}: formula referencing another "
                                   f"sheet is not supported ({formula})")
        refs = {}

        def sub(m):
            key = f"R_{m.group(1)}{m.group(2)}"
            refs[key] = (int(m.group(2)), m.group(1))
            return key

        expr = _REF.sub(sub, formula[1:])
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError:
            raise ExcelFormatError(f"{self.title}!{where}: unsupported formula "
                                   f"({formula})") from None

        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
                return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
                return _UNOPS[type(node.op)](ev(node.operand))
            if isinstance(node, ast.Name) and node.id in refs:
                r, c = refs[node.id]
                v = self.get(r, column_index_from_string(c), stack + (where,))
                if v is None:
                    return 0.0                       # as in Excel: empty cell = 0
                try:
                    return float(v)
                except (TypeError, ValueError):
                    raise ExcelFormatError(f"{self.title}!{where}: formula {formula} "
                                           f"points to a non-numeric value") from None
            raise ExcelFormatError(f"{self.title}!{where}: unsupported formula "
                                   f"({formula})")

        return ev(tree)


def _open(path: Path) -> dict:
    wv = load_workbook(path, data_only=True)
    wf = load_workbook(path, data_only=False)
    return {n: _FormulaSheet(wv[n], wf[n]) for n in wv.sheetnames}


def _num(ws: _FormulaSheet, row: int, col: int, what: str) -> Optional[float]:
    v = ws.get(row, col)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ExcelFormatError(f"{ws.title}!{ws.coord(row, col)}: "
                               f"{what} is not numeric ({v!r})") from None


def _row_values(ws: _FormulaSheet, row: int, what: str) -> list:
    """Numeric values from column B rightwards, up to the first empty cell."""
    out, col = [], 2
    while True:
        v = _num(ws, row, col, what)
        if v is None:
            return out
        out.append(v)
        col += 1


def _check_label(ws: _FormulaSheet, row: int, label: str):
    v = ws.get(row, 1)
    if not isinstance(v, str) or v.strip().lower() != label.lower():
        raise ExcelFormatError(f"{ws.title}!A{row}: expected {label!r}, found {v!r}")


def _read_machine(ws: _FormulaSheet) -> Tuple[MachineSpec, list]:
    """Return the machine and the raw list of fractions (Flow row)."""
    for r, lab in ((ROW_TYPE, "Type"), (ROW_FLOW, "Flow"),
                   (ROW_SPEED, "Speed"), (ROW_TM, "TM")):
        _check_label(ws, r, lab)
    kind = MachineKind.parse(ws.get(ROW_TYPE, 2))
    flow = _row_values(ws, ROW_FLOW, "flow fraction")
    mu = np.array(_row_values(ws, ROW_SPEED, "processing rate"))
    S = mu.size
    if S == 0:
        raise ExcelFormatError(f"{ws.title}!B{ROW_SPEED}: no processing rates")

    raw = np.zeros((S, S))
    diag_given = np.full(S, np.nan)
    for i in range(S):
        for j in range(S):
            v = _num(ws, ROW_TM + 1 + i, 2 + j, "transition rate")
            if i == j:
                if v is not None:
                    diag_given[i] = v
            elif v is not None:
                raw[i, j] = v
    lam = generator_from_rates(raw)
    for i in np.where(np.isfinite(diag_given))[0]:
        if abs(diag_given[i] - lam[i, i]) > DIAG_RTOL * max(1.0, abs(lam[i, i])):
            cell = ws.coord(ROW_TM + 1 + i, 2 + i)
            warnings.warn(
                f"{ws.title}!{cell}: diagonal {diag_given[i]} differs from "
                f"-sum(off-diagonal) = {lam[i, i]:.6g}; using the latter "
                f"(as the DES does)", ExcelDiagonalWarning, stacklevel=2)
    return MachineSpec(ws.title, mu, lam, kind), flow


def read_line_spec(path: PathLike) -> LineSpec:
    """Read a pyDEScont input file and return the validated LineSpec."""
    path = Path(path)
    wb = _open(path)
    if "NETWORK" not in wb:
        raise ExcelFormatError(f"{path.name}: sheet NETWORK is missing")
    net = wb["NETWORK"]
    n_m = _num(net, 2, 2, "nr. of machines")
    if n_m is None or n_m != int(n_m) or n_m < 2:
        raise ExcelFormatError(f"NETWORK!B2: invalid nr. of machines ({n_m})")
    n_m = int(n_m)

    machines, flows = [], []
    for k in range(1, n_m + 1):
        sh = f"M{k}"
        if sh not in wb:
            raise ExcelFormatError(f"{path.name}: sheet {sh} is missing")
        m, f = _read_machine(wb[sh])
        machines.append(m)
        flows.append(f)

    rows = []
    r = NET_ROW_FIRST_BUFFER
    while _num(net, r, 1, "buffer ID") is not None:
        bid = _num(net, r, 1, "buffer ID")
        cap = _num(net, r, 2, "capacity")
        up = _num(net, r, 3, "upstream machine")
        dn = _num(net, r, 4, "downstream machine")
        if None in (cap, up, dn):
            raise ExcelFormatError(f"NETWORK row {r}: incomplete buffer data")
        for v, lab in ((up, "upstream"), (dn, "downstream")):
            if v != int(v) or not 1 <= v <= n_m:
                raise ExcelFormatError(f"NETWORK row {r}: invalid {lab} machine {v}")
        rows.append((int(bid), cap, int(up) - 1, int(dn) - 1))
        r += 1
    ids = [x[0] for x in rows]
    if ids != list(range(1, len(rows) + 1)):
        raise ExcelFormatError(f"NETWORK: buffer IDs not consecutive from 1: {ids}")
    try:
        n_b = _num(net, 3, 2, "nr. of buffers")
    except ExcelFormatError:
        n_b = None   # e.g. '=+NR_MACH-1' (defined name): informative field, the DES does not read it
    if n_b is not None and int(n_b) != len(rows):
        raise ExcelFormatError(f"NETWORK!B3 = {int(n_b)} but the table has {len(rows)} buffers")

    names_m = [m.name for m in machines]
    names_b = [f"B{x[0]}" for x in rows]
    blocks = {}
    for k, m in enumerate(machines):
        expected = [names_b[j] for j, x in enumerate(rows) if x[2] == k]
        blk = _read_separation_block(wb[m.name], m.n_states, expected)
        if blk is None:
            continue
        if m.kind is not MachineKind.SPLIT:
            raise ExcelFormatError(f"{m.name}!A{blk[0]}: '{SEPARATION_LABEL}' block on a "
                                   f"{m.kind.value} machine (only Split machines separate)")
        blocks[k] = blk
    if blocks and SHEET_MATERIALS not in wb:
        k = min(blocks)
        raise ExcelFormatError(f"{machines[k].name}!A{blocks[k][0]}: '{SEPARATION_LABEL}' block "
                               f"without the {SHEET_MATERIALS} sheet")
    raw_mat = _read_materials(wb, names_m, names_b, rows, blocks) if SHEET_MATERIALS in wb else None
    separators = set(raw_mat[3]) if raw_mat else set()

    # fractions -> buffers, in table order (sysdef.py convention)
    perc_up = [1.0] * len(rows)
    perc_down = [1.0] * len(rows)
    given = {}                              # separator outputs with a Flow value in the file
    for k, m in enumerate(machines):
        outs = [j for j, x in enumerate(rows) if x[2] == k]
        ins = [j for j, x in enumerate(rows) if x[3] == k]
        if k in separators and m.kind is MachineKind.SPLIT and not flows[k]:
            for j in outs:                  # placeholders, replaced by BL eq. 4.10
                perc_up[j] = 1.0 / len(outs)
            continue
        if m.kind is MachineKind.SPLIT:
            targets, dest = outs, perc_up
        elif m.kind is MachineKind.MERGE:
            targets, dest = ins, perc_down
        else:
            if flows[k]:
                warnings.warn(f"{m.name}: Flow row ignored for a General machine",
                              stacklevel=2)
            continue
        if len(flows[k]) != len(targets):
            raise ExcelFormatError(
                f"{m.name}!B{ROW_FLOW}: {len(flows[k])} fractions but "
                f"{len(targets)} attached buffers ({m.kind.value})")
        for j, f in zip(targets, flows[k]):
            dest[j] = f
            if k in separators and m.kind is MachineKind.SPLIT:
                given[j] = f

    buffers = [BufferSpec(f"B{bid}", cap, up, dn, perc_up[j], perc_down[j])
               for j, (bid, cap, up, dn) in enumerate(rows)]
    title = net.get(1, 4)
    name = title.strip() if isinstance(title, str) and title.strip() else path.stem
    spec = LineSpec(machines, buffers, name=name)
    if raw_mat is None:
        return spec
    mat = _material_spec(spec, raw_mat)
    try:
        fr = _separator_fractions(spec, mat)
    except ValueError as e:
        raise ExcelFormatError(f"{path.name}: {e}") from None
    for j, f in given.items():
        if abs(f - fr[j]) > READ_PERC_TOL:
            m = machines[rows[j][2]].name
            raise ExcelFormatError(
                f"{m}!B{ROW_FLOW}: fraction to {names_b[j]} = {f:.9g}, the materials "
                f"({SHEET_MATERIALS} and the {SEPARATION_LABEL} block) fix it to {fr[j]:.9g} "
                f"(BL eq. 4.10)")
    try:
        return spec.with_materials(mat)
    except ValueError as e:
        raise ExcelFormatError(f"{path.name}: {e}") from None


def _parse_target(ws: _FormulaSheet, row: int):
    v = ws.get(row, 2)
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("1", "0", "yes", "no", "true", "false", "y", "n", "x", ""):
        return v.strip().lower() in ("1", "yes", "true", "y", "x")
    if v is None:
        return False
    raise ExcelFormatError(f"{ws.title}!{ws.coord(row, 2)}: target flag must be 1/0, yes/no, "
                           f"true/false (found {v!r})")


def _header(ws: _FormulaSheet, first: tuple) -> list:
    for c, lab in enumerate(first, start=1):
        v = ws.get(1, c)
        if not isinstance(v, str) or v.strip().lower() != lab.lower():
            raise ExcelFormatError(f"{ws.title}!{ws.coord(1, c)}: expected {lab!r}, found {v!r}")
    out, col = [], len(first) + 1
    while True:
        v = ws.get(1, col)
        if v is None or (isinstance(v, str) and not v.strip()):
            return out
        out.append(str(v).strip())
        col += 1


def _read_separation_block(ws: _FormulaSheet, n_states: int, expected: list):
    """'Separation' block below the TM of a machine sheet, or None.
    `expected`: names of the output buffers of the machine in NETWORK order.

    Returns (row of the label, output buffer names, {material: [fractions]}).
    """
    first = ROW_TM + n_states + 1
    for r in range(first, ws.v.max_row + 1):
        v = ws.get(r, 1)
        if isinstance(v, str) and v.strip().lower() == SEPARATION_LABEL.lower():
            break
    else:
        return None
    outs, c = [], 2
    while True:
        v = ws.get(r, c)
        if v is None or (isinstance(v, str) and not v.strip()):
            break
        outs.append(str(v).strip())
        c += 1
    if len(outs) < 2:
        raise ExcelFormatError(f"{ws.title}!B{r}: the {SEPARATION_LABEL} header needs the names "
                               f"of the output buffers (found {outs})")
    if expected and outs != expected:
        raise ExcelFormatError(f"{ws.title}!B{r}: {SEPARATION_LABEL} columns {outs}, the outputs of "
                               f"{ws.title} in NETWORK order are {expected}")
    vals = {}
    rr = r + 1
    while True:
        name = ws.get(rr, 1)
        if name is None or (isinstance(name, str) and not name.strip()):
            break
        name = str(name).strip()
        if name in vals:
            raise ExcelFormatError(f"{ws.title}!A{rr}: material {name!r} given twice")
        vals[name] = [_num(ws, rr, 2 + i, f"separation fraction of {name} to {outs[i]}")
                      for i in range(len(outs))]
        if any(x is None for x in vals[name]):
            raise ExcelFormatError(f"{ws.title}!A{rr}: empty separation fraction for {name!r}")
        rr += 1
    return r, outs, vals


def _read_materials(wb: dict, names_m: list, names_b: list, rows: list, blocks: dict):
    """MATERIALS sheet and the Separation blocks -> (names, target, feed, separation)
    with feed / separation keyed by 0-based machine index (raw, checked by
    MaterialSpec and LineSpec)."""
    ws = wb[SHEET_MATERIALS]
    srcs = _header(ws, ("Material", "Target"))
    if not srcs:
        raise ExcelFormatError(f"{SHEET_MATERIALS}!C1: no source machine columns")
    for c, m in enumerate(srcs, start=3):
        if m not in names_m:
            raise ExcelFormatError(f"{SHEET_MATERIALS}!{ws.coord(1, c)}: unknown machine {m!r}")
    names, target, comp = [], [], []
    r = 2
    while True:
        v = ws.get(r, 1)
        if v is None or (isinstance(v, str) and not v.strip()):
            break
        names.append(str(v).strip())
        target.append(_parse_target(ws, r))
        comp.append([_num(ws, r, c, f"fraction of {names[-1]} in the feed of {m}") or 0.0
                     for c, m in enumerate(srcs, start=3)])
        r += 1
    if not names:
        raise ExcelFormatError(f"{SHEET_MATERIALS}!A2: no materials")
    comp = np.array(comp)
    feed = {names_m.index(m): comp[:, c] for c, m in enumerate(srcs)}
    sep = {}
    for k, (row, outs, vals) in sorted(blocks.items()):
        sheet = names_m[k]
        if set(vals) != set(names):
            raise ExcelFormatError(f"{sheet}!A{row + 1}: {SEPARATION_LABEL} materials {sorted(vals)} "
                                   f"differ from {SHEET_MATERIALS} {names}")
        sep[k] = np.array([vals[n] for n in names])
    return names, target, feed, sep


def _material_spec(spec: LineSpec, raw) -> MaterialSpec:
    names, target, feed, sep = raw
    try:
        return MaterialSpec(tuple(names), tuple(target), feed, sep)
    except ValueError as e:
        raise ExcelFormatError(f"{SHEET_MATERIALS} / {SEPARATION_LABEL} blocks: {e}") from None


def read_sim_settings(path: PathLike) -> SimSettings:
    """Read the SIMULATION sheet. Warm-up = duration / 10, as in the DES."""
    wb = _open(Path(path))
    if "SIMULATION" not in wb:
        raise ExcelFormatError("sheet SIMULATION is missing")
    ws = wb["SIMULATION"]
    runs = _num(ws, 2, 2, "nr. of runs")
    dur = _num(ws, 3, 2, "duration")
    if runs is None or dur is None:
        raise ExcelFormatError("SIMULATION!B2:B3 are empty")
    return SimSettings(n_runs=int(runs), duration=dur, warmup=dur / 10)


def read_case(path: PathLike) -> Tuple[LineSpec, SimSettings]:
    return read_line_spec(path), read_sim_settings(path)


# ----------------------------------------------------------------------------
def write_des_input(spec: LineSpec, path: PathLike,
                    sim: Optional[SimSettings] = None) -> Path:
    """Write `spec` in the pyDEScont input format.

    The warm-up cannot be written: the DES fixes it to duration / 10. If
    `sim.warmup` differs, a warning is emitted.
    Constraint: machine names must be M1..Mn in the order of `spec` and buffer
    names B1..Bm, because the DES identifies sheets by position.
    """
    sim = sim or SimSettings()
    if abs(sim.warmup - sim.duration / 10) > 1e-9 * sim.duration:
        warnings.warn(f"warm-up {sim.warmup} cannot be represented: "
                      f"the DES uses duration/10", stacklevel=2)
    for k, m in enumerate(spec.machines):
        if m.name != f"M{k + 1}":
            raise ValueError(f"machine {k}: name {m.name!r}, expected 'M{k + 1}'")
    for j, b in enumerate(spec.buffers):
        if b.name != f"B{j + 1}":
            raise ValueError(f"buffer {j}: name {b.name!r}, expected 'B{j + 1}'")

    wb = Workbook()
    ws = wb.active
    ws.title = "SIMULATION"
    ws["A2"], ws["B2"] = "Nr. runs", int(sim.n_runs)
    ws["A3"], ws["B3"] = "Run duration", int(round(sim.duration))

    net = wb.create_sheet("NETWORK")
    if spec.name:
        net["D1"] = spec.name
    net["A2"], net["B2"] = "Nr. machines", len(spec.machines)
    net["A3"], net["B3"] = "Nr. buffers", len(spec.buffers)
    for c, h in enumerate(("Buffer ID", "Capacity", "Upstream Machine",
                           "Downstream Machine"), start=1):
        net.cell(row=5, column=c, value=h)
    for j, b in enumerate(spec.buffers):
        r = NET_ROW_FIRST_BUFFER + j
        for c, v in enumerate((j + 1, b.N, b.upstream + 1, b.downstream + 1), start=1):
            net.cell(row=r, column=c, value=v)

    for k, m in enumerate(spec.machines):
        ws = wb.create_sheet(m.name)
        ws.cell(row=ROW_TYPE, column=1, value="Type")
        ws.cell(row=ROW_TYPE, column=2, value=m.kind.value.capitalize())
        ws.cell(row=ROW_FLOW, column=1, value="Flow")
        if m.kind is MachineKind.SPLIT:
            fr = [spec.buffers[j].perc_up for j in spec.buffers_out(k)]
        elif m.kind is MachineKind.MERGE:
            fr = [spec.buffers[j].perc_down for j in spec.buffers_in(k)]
        else:
            fr = []
        for c, v in enumerate(fr, start=2):
            ws.cell(row=ROW_FLOW, column=c, value=float(v))
        ws.cell(row=ROW_SPEED, column=1, value="Speed")
        ws.cell(row=ROW_TM, column=1, value="TM")
        for i in range(m.n_states):
            ws.cell(row=ROW_SPEED, column=2 + i, value=float(m.mu[i]))
            ws.cell(row=ROW_TM, column=2 + i, value=i)
            ws.cell(row=ROW_TM + 1 + i, column=1, value=i)
            for j in range(m.n_states):
                ws.cell(row=ROW_TM + 1 + i, column=2 + j, value=float(m.lam[i, j]))

    if spec.materials is not None:
        _write_materials(wb, spec)

    path = Path(path)
    wb.save(path)
    return path


def _write_materials(wb: Workbook, spec: LineSpec) -> None:
    mat = spec.materials
    ws = wb.create_sheet(SHEET_MATERIALS)
    srcs = sorted(mat.feed)
    for c, h in enumerate(["Material", "Target"] + [spec.machines[m].name for m in srcs], start=1):
        ws.cell(row=1, column=c, value=h)
    for i, n in enumerate(mat.names):
        ws.cell(row=2 + i, column=1, value=n)
        ws.cell(row=2 + i, column=2, value=int(mat.target[i]))
        for c, m in enumerate(srcs, start=3):
            ws.cell(row=2 + i, column=c, value=float(mat.feed[m][i]))
    for m, Q in sorted(mat.separation.items()):
        ws = wb[spec.machines[m].name]
        r = ROW_TM + spec.machines[m].n_states + 2           # one empty row below the TM
        ws.cell(row=r, column=1, value=SEPARATION_LABEL)
        for c, j in enumerate(spec.buffers_out(m), start=2):
            ws.cell(row=r, column=c, value=spec.buffers[j].name)
        for i, n in enumerate(mat.names):
            ws.cell(row=r + 1 + i, column=1, value=n)
            for s_ in range(Q.shape[1]):
                ws.cell(row=r + 1 + i, column=2 + s_, value=float(Q[i, s_]))
