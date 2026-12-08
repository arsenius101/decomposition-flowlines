"""Static multi-material: spec.MaterialSpec, material_balance (BL eqs. 4.10-4.12),
material_kpis (BL Sec. 4.3), io_excel MATERIALS sheet and 'Separation' block of the
separator sheets, KPIs attached to the decomposition and DES results.

BL = Bolognesi-Laudi 2012, Chapter 4. Paper checks: Sec. 4.5.2 example (fractions
and concentrations in the text) and Table 4.17 (System 2, grade and recovery at the
output stations).
"""
import json
import os
import sys
import warnings

import numpy as np
import pytest

from decomposition import decompose_network
from io_excel import ExcelFormatError, read_case, read_line_spec, write_des_input
from spec import (BufferSpec, LineSpec, MachineSpec, MaterialSpec, material_balance,
                  material_kpis)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "validation")
sys.path.insert(0, VAL)
import cases  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")      # ExcelDiagonalWarning of the thesis workbook
    CASES = cases.suite_multimaterial()
DES_FILE = os.path.join(VAL, "results", "des", "10_multimaterial.json")


def two(mu, p=0.01, r=0.1):
    return np.array([mu, 0.0]), np.array([[0, p], [r, 0]])


def small_line(materials=None, perc=(0.5, 0.5)):
    """M1 -> M2 (split) -> M3, M4."""
    M = [MachineSpec("M1", *two(1.0)), MachineSpec("M2", *two(1.3), "split"),
         MachineSpec("M3", *two(0.7)), MachineSpec("M4", *two(0.5))]
    B = [BufferSpec("B1", 5, 0, 1), BufferSpec("B2", 4, 1, 2, perc[0]), BufferSpec("B3", 4, 1, 3, perc[1])]
    spec = LineSpec(M, B, "small")
    return spec.with_materials(materials) if materials else spec


AB = MaterialSpec(("A", "B"), (True, False), {0: [0.2, 0.8]}, {1: [[0.95, 0.05], [0.3, 0.7]]})


# --- paper checks -------------------------------------------------------------------------
def test_bl_example_fractions_and_concentrations():
    """BL Sec. 4.5.2: fractions 43 % / 57 %, concentrations of A 44.19 % and 1.75 %."""
    spec = CASES["bl_example"]
    bal = material_balance(spec)
    assert [spec.buffers[j].perc_up for j in (1, 2)] == pytest.approx([0.43, 0.57], abs=1e-12)
    assert bal.conc_buffer[1] == pytest.approx([0.4419, 0.5581], abs=5e-5)
    assert bal.conc_buffer[2] == pytest.approx([0.0175, 0.9825], abs=5e-5)
    assert bal.conc_buffer[0] == pytest.approx([0.2, 0.8])


def test_tesi_fractions_agree_with_the_thesis_workbook():
    """The fractions written by hand in the thesis workbook (6 digits) are BL eq. 4.10."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        legacy, _ = read_case(os.path.join(ROOT, "tests", "data", "split_merge_tesi.xlsx"))
    mm = CASES["tesi_system2_mm"]
    for b_old, b_new in zip(legacy.buffers, mm.buffers):
        assert b_new.perc_up == pytest.approx(b_old.perc_up, abs=1e-5)
        assert b_new.perc_down == b_old.perc_down


def test_tesi_grade_and_recovery_vs_table_4_17():
    """Grade at the output stations M6, M7, M8, M11 equals BL Table 4.17 (4 digits).
    Recovery differs by up to 6e-4: the matrices of System 2 are not legible in the
    extracted text of the thesis, ours come from the 'Flow' sheet of its workbook; the
    grades, which use the same matrices, agree. Recorded, not explained."""
    spec = CASES["tesi_system2_mm"]
    k = decompose_network(spec).kpis
    assert k.outputs == ("M6", "M7", "M8", "M11")
    assert k.out_grade == pytest.approx([0.0864, 0.7620, 0.2722, 0.4681], abs=1.5e-4)
    assert k.out_target_recovery == pytest.approx([0.0840, 0.2991, 0.0443, 0.5726], abs=7e-4)


# --- balance ------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CASES))
def test_mass_balance_per_material(name):
    """BL eq. 4.15: every material is conserved at every machine and over the system."""
    spec = CASES[name]
    k = decompose_network(spec).kpis
    assert np.allclose(k.buf_purity.sum(axis=1), 1.0)
    assert np.allclose(k.out_purity.sum(axis=1), 1.0)
    assert np.all(np.abs(k.closure) < 1e-12)
    assert np.nansum(k.out_recovery, axis=0) == pytest.approx(np.where(k.feed > 0, 1.0, 0.0))
    TH = decompose_network(spec).TH
    for m in range(len(spec.machines)):
        ins, outs = spec.buffers_in(m), spec.buffers_out(m)
        f_in = (sum(k.buf_flow_mat[j] for j in ins) if ins
                else TH[m] * spec.materials.feed[m])
        f_out = (sum(k.buf_flow_mat[j] for j in outs) if outs
                 else k.out_flow_mat[k.outputs.index(spec.machines[m].name)])
        assert f_out == pytest.approx(f_in, rel=1e-12, abs=1e-15)


def test_plain_splitter_general_and_merge_rules():
    spec = CASES["merge_eddy"]
    bal = material_balance(spec)
    mat = spec.materials
    mix = 0.6 * np.array(mat.feed[0]) + 0.4 * np.array(mat.feed[1])       # BL eq. 4.12
    assert bal.conc_in[2] == pytest.approx(mix)
    assert bal.conc_buffer[2] == pytest.approx(mix)                        # merge output
    assert bal.conc_buffer[3] == pytest.approx(mix)                        # general machine
    assert bal.conc_buffer[6] == pytest.approx(bal.conc_buffer[5])         # plain splitter
    assert bal.conc_buffer[7] == pytest.approx(bal.conc_buffer[5])
    assert spec.buffers[6].perc_up == 0.5


def test_kpis_do_not_depend_on_the_dynamics():
    """With fixed fractions all flows are proportional: purity and recovery are
    independent of P (BL Sec. 4.6.1), per-material flows scale with it."""
    spec = CASES["tesi_system2_mm"]
    from decomposition import flow_coefficients
    c, _ = flow_coefficients(spec)
    k1, k2 = material_kpis(spec, 0.3 * c), material_kpis(spec, 0.9 * c)
    assert np.array_equal(k1.out_purity, k2.out_purity)
    assert k1.out_recovery == pytest.approx(k2.out_recovery, rel=1e-12)
    assert k2.out_flow_mat == pytest.approx(3 * k1.out_flow_mat)


def test_materials_do_not_change_the_dynamics():
    """Extension = regression: the same line with and without materials has the same P."""
    spec = CASES["tesi_system2_mm"]
    plain = LineSpec(spec.machines, spec.buffers, spec.name)
    a, b = decompose_network(plain), decompose_network(spec)
    assert a.P == b.P and np.array_equal(a.nbar, b.nbar) and a.kpis is None


def test_kpi_table():
    df = decompose_network(CASES["bl_example"]).kpis.table()
    assert list(df.index) == ["M3", "M4"]
    assert {"flow", "grade", "target_recovery", "purity[A]", "recovery[B]", "flow[A]"} <= set(df.columns)
    assert list(decompose_network(CASES["bl_example"]).kpis.table("buffers").index) == ["B1", "B2", "B3"]


# --- validation errors ----------------------------------------------------------------------
@pytest.mark.parametrize("kwargs, msg", [
    (dict(names=("A", "A"), target=(1, 0), feed={0: [.5, .5]}), "duplicate"),
    (dict(names=("A", "B"), target=(1,), feed={0: [.5, .5]}), "target flag"),
    (dict(names=("A", "B"), target=(1, 0), feed={0: [.5, .6]}), "sums to"),
    (dict(names=("A", "B"), target=(1, 0), feed={0: [1.2, -.2]}), "invalid feed"),
    (dict(names=("A", "B"), target=(1, 0), feed={0: [.2, .8]}, separation={1: [[.9, .2], [.3, .7]]}),
     "do not sum to 1"),
    (dict(names=("A", "B"), target=(1, 0), feed={0: [.2, .8]}, separation={1: [[1.0], [1.0]]}),
     "expected"),
])
def test_material_spec_errors(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        MaterialSpec(**kwargs)


@pytest.mark.parametrize("mat, msg", [
    (MaterialSpec(("A", "B"), (1, 0), {1: [.2, .8]}), "sources are"),
    (MaterialSpec(("A", "B"), (1, 0), {0: [.2, .8]}, {0: [[.5, .5], [.5, .5]]}), "not a split"),
    (MaterialSpec(("A", "B"), (1, 0), {0: [.2, .8]}, {1: [[.5, .3, .2], [.5, .3, .2]]}), "3 columns"),
    (MaterialSpec(("A", "B"), (1, 0), {0: [1.0, 0.0]}, {1: [[1.0, 0.0], [0.5, 0.5]]}), "fraction 0"),
])
def test_line_with_materials_errors(mat, msg):
    with pytest.raises(ValueError, match=msg):
        small_line(mat)


def test_inconsistent_separator_fractions_are_rejected():
    spec = small_line()
    with pytest.raises(ValueError, match="fix it"):
        LineSpec(spec.machines, spec.buffers, spec.name, AB)          # perc 0.5 / 0.5 vs 0.43 / 0.57
    with pytest.raises(ValueError, match="more than"):
        spec.with_materials(AB, check_tol=1e-5)
    assert small_line(AB).buffers[1].perc_up == pytest.approx(0.43)


# --- Excel ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(CASES))
def test_excel_round_trip(name, tmp_path):
    spec = CASES[name]
    back = read_line_spec(write_des_input(spec, tmp_path / "x.xlsx"))
    assert back.materials.names == spec.materials.names
    assert back.materials.target == spec.materials.target
    for m in spec.materials.feed:
        assert np.array_equal(back.materials.feed[m], spec.materials.feed[m])
    for m in spec.materials.separation:
        assert np.array_equal(back.materials.separation[m], spec.materials.separation[m])
    assert [b.perc_up for b in back.buffers] == [b.perc_up for b in spec.buffers]


def _edit(path, edits):
    from openpyxl import load_workbook
    wb = load_workbook(path)
    for sheet, cell, value in edits:
        if sheet not in wb.sheetnames:
            wb.create_sheet(sheet)
        wb[sheet][cell] = value
    wb.save(path)
    return path


def test_excel_separator_flow_row_may_be_empty(tmp_path):
    p = write_des_input(CASES["bl_example"], tmp_path / "x.xlsx")
    _edit(p, [("M2", "B4", None), ("M2", "C4", None)])
    assert [b.perc_up for b in read_line_spec(p).buffers] == pytest.approx([1, 0.43, 0.57])


def test_excel_separation_block_layout(tmp_path):
    """Q lives in the sheet of the separator, below the TM (M2 of bl_example: S = 2,
    TM rows 9-10, block from row 12); the DES reads the same workbook (test below)."""
    from openpyxl import load_workbook
    ws = load_workbook(write_des_input(CASES["bl_example"], tmp_path / "x.xlsx"))["M2"]
    assert [ws[c].value for c in ("A12", "B12", "C12")] == ["Separation", "B2", "B3"]
    assert [ws[c].value for c in ("A13", "B13", "C13")] == ["A", 0.95, 0.05]
    assert [ws[c].value for c in ("A14", "B14", "C14")] == ["B", 0.3, 0.7]
    assert "SEPARATION" not in load_workbook(tmp_path / "x.xlsx").sheetnames


@pytest.mark.parametrize("edits, msg", [
    ([("M2", "B4", 0.5), ("M2", "C4", 0.5)], "fix it to"),
    ([("MATERIALS", "C1", "M7")], "unknown machine"),
    ([("MATERIALS", "B2", "maybe")], "target flag"),
    ([("MATERIALS", "C2", 0.3)], "sums to"),
    ([("M2", "B12", "B1")], "outputs of M2"),
    ([("M2", "B12", "B3"), ("M2", "C12", "B2")], "outputs of M2"),
    ([("M2", "D12", "B9")], "outputs of M2"),
    ([("M2", "A14", None), ("M2", "B14", None), ("M2", "C14", None)], "differ from"),
    ([("M2", "A13", "C")], "differ from"),
    ([("M2", "A14", "A")], "given twice"),
    ([("M2", "C13", None)], "empty separation fraction"),
    ([("M2", "B13", 0.5)], "do not sum to 1"),
    ([("M2", "C12", None)], "needs the names"),
    ([("M3", "A12", "Separation"), ("M3", "B12", "B9"), ("M3", "C12", "B8")], "only Split"),
])
def test_excel_material_errors(edits, msg, tmp_path):
    p = _edit(write_des_input(CASES["bl_example"], tmp_path / "x.xlsx"), edits)
    with pytest.raises(ExcelFormatError, match=msg):
        read_line_spec(p)


def test_excel_target_flags_and_material_order(tmp_path):
    p = write_des_input(CASES["bl_example"], tmp_path / "x.xlsx")
    # materials of the Separation block in a different order; textual target flags
    _edit(p, [("M2", "A13", "B"), ("M2", "B13", 0.3), ("M2", "C13", 0.7),
              ("M2", "A14", "A"), ("M2", "B14", 0.95), ("M2", "C14", 0.05),
              ("MATERIALS", "B2", "yes"), ("MATERIALS", "B3", "no")])
    spec = read_line_spec(p)
    assert spec.materials.target == (True, False)
    assert np.array_equal(spec.materials.separation[1], CASES["bl_example"].materials.separation[1])


def test_separation_block_without_materials_is_an_error(tmp_path):
    from openpyxl import load_workbook
    p = write_des_input(CASES["bl_example"], tmp_path / "x.xlsx")
    wb = load_workbook(p)
    del wb["MATERIALS"]
    wb.save(p)
    with pytest.raises(ExcelFormatError, match="without the MATERIALS"):
        read_line_spec(p)


def test_notes_below_the_tm_are_still_ignored():
    """The thesis workbook keeps unlabelled notes below the TM of M3 / M4: no block."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec, _ = read_case(os.path.join(ROOT, "tests", "data", "split_merge_tesi.xlsx"))
    assert spec.materials is None


# --- DES ------------------------------------------------------------------------------------------
def test_des_result_carries_kpis():
    from des_adapter import simulate
    from spec import SimSettings
    spec = CASES["bl_example"]
    res = simulate(spec, SimSettings(n_runs=2, duration=2e4, warmup=2e3), n_jobs=1)
    model = decompose_network(spec).kpis
    assert np.array_equal(res.kpis.out_purity, model.out_purity)
    assert res.kpis.out_flow_mat.shape == (2, 2)
    assert set(res.kpis_ci) == {"out_flow_mat", "out_recovery", "out_target_recovery"}


@pytest.mark.skipif(not os.path.exists(DES_FILE), reason="run validation/run_des.py 10_multimaterial")
@pytest.mark.parametrize("name", list(CASES))
def test_kpis_vs_des(name):
    """Per-material throughputs at the outputs vs the DES (5 x 1e6): within 0.5 %;
    purity identical; recovery within 1e-3 (DES flowrates are time averages)."""
    with open(DES_FILE) as fh:
        d = json.load(fh)["cases"][name]["materials"]
    k = decompose_network(CASES[name]).kpis
    des_flow = np.array(d["out_flow_mat"])
    pos = des_flow > 1e-9
    assert np.max(np.abs(k.out_flow_mat[pos] - des_flow[pos]) / des_flow[pos]) < 5e-3
    assert np.array(d["out_purity"]) == pytest.approx(k.out_purity, abs=1e-12)
    assert np.nan_to_num(np.array(d["out_recovery"], dtype=float)) == pytest.approx(
        np.nan_to_num(k.out_recovery), abs=1e-3)
    assert np.max(np.abs(np.nan_to_num(np.array(d["closure"], dtype=float)))) < 1e-3
