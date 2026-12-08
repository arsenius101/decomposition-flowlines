"""Tests of the split/merge (tree network) decomposition: pseudo.build_network,
pseudo.cross_source_rates, decomposition.decompose_network.

DES references: validation/results/des/08_split_merge.json and 09_split_merge_random.json
(pyDEScont, 5 x 1e6, warm-up 1e5, seed 1010), inputs in validation/inputs/<suite>/.
"""
import json
import os

import numpy as np
import pytest

from decomposition import decompose_network, decompose_serial, flow_coefficients
from io_excel import read_case
from pseudo import _boundary_groups, build_network, network_sources

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "validation")
def _des(suite):
    with open(os.path.join(VAL, "results", "des", f"{suite}.json")) as fh:
        return json.load(fh)["cases"]


DES = _des("08_split_merge")
DES_RANDOM = _des("09_split_merge_random")
CASES = list(DES)
SERIAL = ["levantesi1", "levantesi2", "levantesi3", "levantesi4", "levantesi5", "levantesi6",
          "sec8_line1", "sec8_line2"]


def case(name, suite="08_split_merge"):
    spec, _ = read_case(os.path.join(VAL, "inputs", suite, f"{name}.xlsx"))
    return spec


@pytest.fixture(scope="module")
def results():
    return {n: decompose_network(case(n)) for n in CASES}


# --- regression: serial lines -----------------------------------------------------------
@pytest.mark.parametrize("name", SERIAL)
def test_serial_identical_to_decompose_serial(name):
    """Extension = regression: on a serial line the network code does the same operations."""
    spec = case(name, "04_serial_cg")
    a, b = decompose_serial(spec), decompose_network(spec)
    assert b.P == a.P
    assert np.array_equal(b.nbar, a.nbar)
    assert np.array_equal(b.P_blocks, a.P_blocks)
    assert b.sweeps == a.sweeps
    assert np.all(b.TH == a.P)


# --- structure ---------------------------------------------------------------------------
def test_sources_of_thesis_split_and_merge():
    """BL eqs. 4.29-4.32: Mu of an output of a split sees the input (starve) and the sibling
    outputs (block); Md of an input of a merge sees the output (block) and the sibling (starve)."""
    spec = case("tesi_system2")
    # B4 = M3 -> M5, M3 split with outputs B3, B4, B5 (0-based 2, 3, 4), input B2 (1)
    src = network_sources(spec, "u", 3)
    assert [(k, b) for k, b, _ in src] == [("starve", 1), ("block", 2), ("block", 4)]
    p3, p4, p5 = (spec.buffers[b].perc_up for b in (2, 3, 4))
    assert [c for _, _, c in src] == pytest.approx([p4 / 1.0, p4 / p3, p4 / p5])
    # B8 = M5 -> M10, M10 merge with inputs B8, B9 (7, 8), output B10 (9)
    src = network_sources(spec, "d", 7)
    assert [(k, b) for k, b, _ in src] == [("starve", 8), ("block", 9)]
    assert src[0][2] == pytest.approx(0.7 / 0.3)
    Mu, Md = build_network(spec)
    assert Mu[3].scale == pytest.approx(p4)
    assert Mu[3].mu_local == pytest.approx(p4 * spec.machines[2].mu)
    for pm in Mu + Md:                      # every remote state is slower than its local state
        for r in pm.remote:
            assert r.mu < pm.mu_local[r.local]


def test_flow_coefficients_match_des_ratios():
    """Fixed fractions on a tree: TH_m = c_m P (the DES flowrates are proportional)."""
    spec = case("tesi_system2")
    c, cb = flow_coefficients(spec)
    assert c[spec.sinks].sum() == pytest.approx(1.0)
    th = np.array(DES["tesi_system2"]["flowrate"])
    assert th / th[spec.sinks].sum() == pytest.approx(c, rel=1e-4)   # DES time averages
    for b, B in enumerate(spec.buffers):
        assert cb[b] == pytest.approx(c[B.downstream] * B.perc_down)


# --- accuracy vs DES (project criteria: |e(P)| <= 3 %, e(nbar)/N <= ~5 %) -----------------
@pytest.mark.parametrize("suite, name", [("08_split_merge", n) for n in CASES]
                         + [("09_split_merge_random", n) for n in DES_RANDOM])
def test_accuracy_vs_des(suite, name, results):
    spec = case(name, suite)
    r = results[name] if suite == "08_split_merge" else decompose_network(spec)
    d = (DES if suite == "08_split_merge" else DES_RANDOM)[name]
    N = np.array([B.N for B in spec.buffers])
    assert r.converged and r.sweeps <= 10
    eP = (r.P - d["P"]) / d["P"] * 100
    en = np.abs(r.nbar - np.array(d["nbar"])) / N * 100
    eTH = np.abs(r.TH - np.array(d["flowrate"])) / np.array(d["flowrate"]) * 100
    # regression bounds of the adopted method (2026-12-06), well inside the project criteria
    assert abs(eP) < 0.4
    assert en.max() < 1.0
    assert eTH.max() < 0.4
    assert r.flow_spread / r.P < 1e-2


# --- the dominant-cause inference (pseudo.cross_source_rates) is measured ---------------
def test_cross_sources_coherence_merge4(results):
    """With cross_source_rates the probability of every remote state in its own block equals
    the boundary probability of the source block (CG eq. 12/13 generalised) within 3 %;
    with exclusive causes the starvation of the merge by its sibling input is about halved."""
    def ratios(r):
        out = []
        for side, PMs in (("u", r.Mu), ("d", r.Md)):
            for b, pm in enumerate(PMs):
                own = r.blocks[b].sol.pi_u if side == "u" else r.blocks[b].sol.pi_d
                for s, (kind, bs) in enumerate(zip(pm.kinds, pm.source_buffers)):
                    opp = r.Md[bs] if kind == "starve" else r.Mu[bs]
                    g = _boundary_groups(pm, opp, r.blocks[bs], s)
                    src = np.zeros(pm.n_remote)
                    np.add.at(src, g["group"][g["group"] >= 0], g["p"][g["group"] >= 0])
                    n = pm.remote_of_source(s)
                    out += list(own[pm.n_local + n] / src[n])
        return np.array(out)
    adopted = ratios(results["merge4"])
    exclusive = ratios(decompose_network(case("merge4"), cross_sources=False))
    assert np.all(np.abs(adopted - 1) < 0.03)
    assert exclusive.min() < 0.5


@pytest.mark.parametrize("name, min_err", [("merge4", 0.5), ("tesi_system2", 5.0)])
def test_exclusive_causes_error_vs_des(name, min_err, results):
    """Error of BL's exclusive remote modes vs the adopted dominant-cause transitions (DES):
    merge4 e(P) +0.70 % -> +0.05 %, tesi_system2 +7.1 % -> +0.19 % (2026-12-06)."""
    d = DES[name]
    excl = decompose_network(case(name), cross_sources=False)
    e_excl = (excl.P - d["P"]) / d["P"] * 100
    e_adopt = (results[name].P - d["P"]) / d["P"] * 100
    assert e_excl > min_err
    assert abs(e_adopt) < 0.3


def test_cross_rates_only_towards_more_binding_cause(results):
    for pm in results["tesi_system2"].Mu + results["tesi_system2"].Md:
        if pm.lam_RR3 is None:
            continue
        for n, n2 in zip(*np.nonzero(pm.lam_RR3)):
            r, r2 = pm.remote[n], pm.remote[n2]
            assert r.source != r2.source and r.local == r2.local
            assert r2.mu < r.mu
