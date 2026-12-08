import warnings

import numpy as np
import openpyxl
import pandas as pd
import pytest

from conftest import DATA
from io_excel import (ExcelDiagonalWarning, ExcelFormatError, _open,
                      read_case, read_line_spec, write_des_input)
from spec import LineSpec, MachineKind, SimSettings

CASES = sorted(DATA.glob("*.xlsx"))


def assert_same_spec(a: LineSpec, b: LineSpec):
    assert len(a.machines) == len(b.machines)
    assert len(a.buffers) == len(b.buffers)
    for x, y in zip(a.machines, b.machines):
        assert (x.name, x.kind) == (y.name, y.kind)
        np.testing.assert_array_equal(x.mu, y.mu)
        np.testing.assert_allclose(x.lam, y.lam, rtol=0, atol=1e-15)
    for x, y in zip(a.buffers, b.buffers):
        assert x == y


# --- reading the DES case files ----------------------------------------------------
@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_reads_all_case_files(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExcelDiagonalWarning)
        spec, sim = read_case(path)
    assert sim.n_runs >= 1 and sim.warmup == sim.duration / 10
    for mach in spec.machines:
        np.testing.assert_allclose(mach.lam.sum(axis=1), 0, atol=1e-14)


def test_split_merge_thesis_values():
    s = read_line_spec(DATA / "split_merge_tesi.xlsx")
    assert [m.kind for m in s.machines].count(MachineKind.SPLIT) == 2
    assert s.machines[9].kind is MachineKind.MERGE
    b = {x.name: x for x in s.buffers}
    # M3 split: fractions in the order of buffers B3, B4, B5 (sysdef convention)
    assert (b["B3"].perc_up, b["B4"].perc_up, b["B5"].perc_up) == (0.23321, 0.359842, 0.406948)
    # M10 merge: B8 from M5, B9 from M9
    assert (b["B8"].perc_down, b["B9"].perc_down) == (0.7, 0.3)
    assert s.sources == [0, 8] and s.sinks == [5, 6, 7, 10]
    np.testing.assert_allclose(s.machines[0].lam, [[-0.03, 0.03], [0.101, -0.101]])
    assert b["B2"].N == 6


def test_levantesi_e1_three_state_machine():
    s = read_line_spec(DATA / "levantesi_E1.xlsx")
    m4 = s.machines[3]
    np.testing.assert_array_equal(m4.mu, [1.4, 0, 0])
    np.testing.assert_allclose(m4.lam, [[-0.15, 0.05, 0.1], [0.08, -0.08, 0], [0.2, 0, -0.2]])
    assert s.is_serial and s.name == "Case 6"


def test_parallel_case_diagonal_warning():
    with pytest.warns(ExcelDiagonalWarning) as rec:
        s = read_line_spec(DATA / "parallel_case1.xlsx")
    cells = sorted(str(w.message).split(":")[0] for w in rec)
    assert cells == ["M2!B9", "M2!D11"]
    # two identical machines with p=0.01, r=0.1: the off-diagonal rates are what counts
    np.testing.assert_allclose(s.machines[1].lam,
                               [[-0.2, 0.2, 0], [0.01, -0.11, 0.1], [0, 0.02, -0.02]])


# --- formula evaluator -----------------------------------------------------------------
def test_formula_evaluator_matches_excel_cache():
    """On files whose cache is present, the evaluator must give Excel's numbers."""
    checked = 0
    for path in CASES:
        wf = openpyxl.load_workbook(path)
        wv = openpyxl.load_workbook(path, data_only=True)
        sheets = _open(path)
        for name in wf.sheetnames:
            if not (name.startswith("M") and name[1:].isdigit()):
                continue
            for row in wf[name].iter_rows():
                for c in row:
                    cached = wv[name][c.coordinate].value
                    if isinstance(c.value, str) and c.value.startswith("=") and cached is not None:
                        got = sheets[name]._eval(c.value, c.coordinate, ())
                        assert got == pytest.approx(float(cached), rel=1e-12, abs=1e-15)
                        checked += 1
    assert checked > 0


def _sheet_with_formula(tmp_path, formula, extra=None):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "M1"
    ws["G3"] = 0.25
    ws["B2"] = formula
    for k, v in (extra or {}).items():
        ws[k] = v
    p = tmp_path / "f.xlsx"
    wb.save(p)
    return _open(p)["M1"]


@pytest.mark.parametrize("formula,expected", [
    ("=+$G$3", 0.25), ("=-G3", -0.25), ("=+-G3-G3", -0.5),
    ("=+G3*4", 1.0), ("=+0.1/G3", 0.4), ("=(G3+H9)*2", 0.5)])
def test_formula_evaluator_supported(tmp_path, formula, expected):
    assert _sheet_with_formula(tmp_path, formula).get(2, 2) == pytest.approx(expected)


@pytest.mark.parametrize("formula", ["=SUM(G3:G4)", "=NR_MACH-1", "=Sheet2!A1", "=G3^2"])
def test_formula_evaluator_rejects_unsupported(tmp_path, formula):
    with pytest.raises(ExcelFormatError):
        _sheet_with_formula(tmp_path, formula).get(2, 2)


def test_formula_cycle_detected(tmp_path):
    sh = _sheet_with_formula(tmp_path, "=C2", {"C2": "=B2"})
    with pytest.raises(ExcelFormatError, match="circular"):
        sh.get(2, 2)


# --- format errors -----------------------------------------------------------------------
def _edit(tmp_path, src, sheet, cell, value):
    wb = openpyxl.load_workbook(src)
    wb[sheet][cell] = value
    p = tmp_path / "edited.xlsx"
    wb.save(p)
    return p


@pytest.mark.parametrize("sheet,cell,value,msg", [
    ("M3", "B4", 0.5, "fractions|perc_up"),         # 3 fractions: sum != 1
    ("M3", "E4", 0.1, "4 fractions"),               # one fraction too many
    ("M1", "A6", "Rate", "Speed"),              # wrong label
    ("M1", "C9", -0.03, "negative"),                # negative rate
    ("M1", "C9", "abc", "not numeric"),
    ("NETWORK", "C6", 12, "upstream"),              # non-existent machine
    ("NETWORK", "B3", 9, "B3"),                     # inconsistent nr. of buffers
    ("M1", "B2", "Assembly", "kind"),
])
def test_format_errors(tmp_path, sheet, cell, value, msg):
    p = _edit(tmp_path, DATA / "sample_input.xlsx", sheet, cell, value)
    with pytest.raises(ValueError, match=msg):
        read_line_spec(p)


# --- writing and round trip ----------------------------------------------------------
@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_roundtrip(tmp_path, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExcelDiagonalWarning)
        spec, sim = read_case(path)
    out = write_des_input(spec, tmp_path / "out.xlsx", sim)
    spec2, sim2 = read_case(out)       # the written file must raise no warning (pytest.ini: error)
    assert_same_spec(spec, spec2)
    assert sim2 == sim and spec2.name == spec.name


def test_writer_warns_on_nonstandard_warmup(tmp_path):
    spec = read_line_spec(DATA / "levantesi_case1.xlsx")
    with pytest.warns(UserWarning, match="warm-up"):
        write_des_input(spec, tmp_path / "o.xlsx", SimSettings(5, 1e6, 5e4))


# --- compatibility with the (ported) DES reader ---------------------------------------
# des/lib holds pyDEScont's excelIO.py and sysdef.py ported to pandas >= 3 and
# NumPy >= 2. These tests check that the file we write is read by the DES code
# exactly as we intended.
@pytest.mark.parametrize("name", ["sample_input", "levantesi_E1", "erlang_case1",
                                  "split_merge_tesi", "parallel_case1"])
def test_written_file_is_read_identically_by_des(tmp_path, name):
    from lib.sysdef import System
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExcelDiagonalWarning)
        spec = read_line_spec(DATA / f"{name}.xlsx")
    out = write_des_input(spec, tmp_path / "des.xlsx")
    sysd = System(str(out))
    assert sysd.NUM_SERVERS == len(spec.machines)
    for m, M in zip(spec.machines, sysd.M):
        np.testing.assert_allclose(np.ravel(M.flowrate), m.mu)
        off = ~np.eye(m.n_states, dtype=bool)
        np.testing.assert_allclose(np.asarray(M.TM)[off], m.lam[off])
        assert M.type.lower() == m.kind.value
    for b, B in zip(spec.buffers, sysd.B):
        assert (B.capacity, B.upstream - 1, B.downstream - 1) == (b.N, b.upstream, b.downstream)
        assert B.perc_up == pytest.approx(b.perc_up)
        assert B.perc_down == pytest.approx(b.perc_down)


def test_des_reader_agrees_with_ours_on_original_files():
    """Same numbers from the DES reader and from ours on the files as distributed."""
    from lib.sysdef import System
    for name in ["sample_input", "levantesi_E1", "erlang_case1", "split_merge_tesi"]:
        spec = read_line_spec(DATA / f"{name}.xlsx")
        sysd = System(str(DATA / f"{name}.xlsx"))
        for m, M in zip(spec.machines, sysd.M):
            off = ~np.eye(m.n_states, dtype=bool)
            np.testing.assert_allclose(np.asarray(M.TM)[off], m.lam[off])
            np.testing.assert_allclose(np.ravel(M.flowrate), m.mu)


def test_des_read_source_semantics():
    from lib.excelIO import read_source
    f = str(DATA / "sample_input.xlsx")
    assert read_source(f, "M3", 1, 1, rows_to_skip=1).item() == "Split"      # text kept
    np.testing.assert_allclose(read_source(f, "M3", 1, 100, rows_to_skip=3)[0, :3],
                               [0.23321, 0.359842, 0.406948])               # numeric cell in a text column
    assert read_source(f, "NETWORK", 1, 1, rows_to_skip=1).item() == 11
    assert read_source(f, "M1", 2, 2, rows_to_skip=8).shape == (2, 2)


def test_des_write_output_creates_and_appends(tmp_path):
    from lib.excelIO import write_output
    out = tmp_path / "res.xlsx"
    write_output(out, "A", np.array([[1.0, 2.0], [3.0, 4.0]]), ["r1", "r2"], ["x", "y"])
    write_output(out, "B", np.array([[5.0]]), ["r"], ["z"], rows_to_skip=2)
    a = pd.read_excel(out, sheet_name="A", index_col=0)
    b = pd.read_excel(out, sheet_name="B", header=None)
    np.testing.assert_allclose(a.to_numpy(), [[1, 2], [3, 4]])
    with pd.ExcelFile(out) as xf:
        assert xf.sheet_names == ["A", "B"]
    assert b.iloc[3, 1] == 5.0
