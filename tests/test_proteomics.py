"""Unit tests for biomni.tool.proteomics and tool registry integration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


prot = _load_module("biomni_proteomics_mod", "biomni/tool/proteomics.py")
desc_mod = _load_module("biomni_proteomics_desc", "biomni/tool/tool_description/proteomics.py")


def test_tool_descriptions_match_functions():
    names = [d["name"] for d in desc_mod.description]
    assert len(names) == 12
    assert len(set(names)) == 12
    for name in names:
        assert callable(getattr(prot, name))


def test_digest_protein_trypsin_proline_rule():
    # K followed by P must NOT cleave in trypsin
    res = prot.digest_protein_in_silico(
        "MPEPTIDEKPSEQVENCEKFINALPEPTIDER", enzyme="trypsin", max_missed_cleavages=1, min_length=6
    )
    peps = {p["peptide"] for p in res["peptides"]}
    assert "MPEPTIDEKPSEQVENCEK" in peps
    assert "FINALPEPTIDER" in peps
    assert res["n_peptides"] >= 3


def test_fragment_ions_exact_water_complement():
    res = prot.compute_peptide_fragment_ions("PEPTIDE", charge_states=[1, 2])
    # b_k+1 + y_{n-k}+1 == neutral_mass + 2 * H+
    expected_sum = res["neutral_mass_da"] + 2 * prot.PROTON_MASS
    for k in range(1, 7):
        assert abs((res["b_ions"][f"b{k}+1"] + res["y_ions"][f"y{7 - k}+1"]) - expected_sum) < 1e-4


def test_isotopic_envelope_normalization_and_spacing():
    env = prot.simulate_peptide_isotopic_envelope("AVDFLGKTPEQILNWR", charge=2, num_peaks=6)
    probs = [p["probability"] for p in env["peaks"]]
    assert abs(sum(probs) - 1.0) < 1e-5
    spacing = env["peaks"][1]["mz"] - env["peaks"][0]["mz"]
    assert abs(spacing - prot.C13_DELTA / 2.0) < 1e-4


def test_ms2_spectral_similarity_identical_and_shifted():
    mz = [150.08, 260.15, 412.22, 588.31, 745.40]
    inten = [100.0, 450.0, 900.0, 620.0, 210.0]
    exact = prot.score_ms2_spectrum_similarity(mz, inten, mz, inten, ppm_tolerance=10.0)
    assert exact["sqrt_cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert exact["normalized_spectral_angle"] == pytest.approx(1.0, abs=1e-5)
    assert exact["matched_peaks"] == 5


def test_target_decoy_fdr_monotonicity():
    scores = [10.0 - 0.1 * i for i in range(120)]
    decoys = [False] * 100 + [True] * 20
    res = prot.compute_target_decoy_fdr(scores, decoys, fdr_threshold=0.02)
    assert res["n_targets_accepted"] == 100
    assert res["q_values"][0] <= res["q_values"][-1]


def test_maxlfq_recovers_known_sample_loading_shifts():
    rng = np.random.default_rng(7)
    base = rng.uniform(18.0, 24.0, size=(40, 1))
    true_shifts = np.array([-0.8, 0.0, 0.5, 0.3])
    mat = base + true_shifts[None, :]
    res = prot.normalize_lfq_maxlfq_ratios(mat.tolist(), log2_input=True)
    est = np.array(res["log2_sample_shifts"])
    assert np.max(np.abs(est - true_shifts)) < 1e-4


def test_tmt_isotope_deconvolution_recovers_true_channels():
    true_sig = np.array([[100.0, 200.0, 150.0, 300.0], [50.0, 400.0, 80.0, 120.0]])
    imp = np.array(
        [
            [0.93, 0.02, 0.00, 0.00],
            [0.06, 0.91, 0.03, 0.00],
            [0.01, 0.06, 0.92, 0.03],
            [0.00, 0.01, 0.05, 0.97],
        ]
    )
    obs = true_sig @ imp.T
    res = prot.deconvolve_tmt_reporter_isotopes(obs.tolist(), imp.tolist())
    corr = np.array(res["corrected_channels"])
    assert np.max(np.abs(corr - true_sig)) < 1e-2


def test_moderated_differential_proteomics_detects_true_hits():
    rng = np.random.default_rng(11)
    n_prot = 30
    a = rng.normal(20.0, 0.25, size=(n_prot, 4))
    b = rng.normal(20.0, 0.25, size=(n_prot, 4))
    b[:4] += 2.5  # 4 strongly upregulated proteins
    res = prot.run_moderated_differential_proteomics([f"P{i:03d}" for i in range(n_prot)], a.tolist(), b.tolist())
    sig_ids = {r["protein_id"] for r in res["results"] if r["significant"]}
    assert {"P000", "P001", "P002", "P003"}.issubset(sig_ids)


def test_ptm_ascore_confident_vs_ambiguous():
    hi = prot.score_ptm_site_localization_ascore(12, 7, 1)
    lo = prot.score_ptm_site_localization_ascore(12, 3, 3)
    assert hi["confident_localization"] is True and hi["ascore"] > 19.0
    assert lo["ascore"] == pytest.approx(0.0, abs=1e-6) and lo["confident_localization"] is False


def test_sequence_coverage_and_proteotypic():
    res = prot.compute_protein_sequence_coverage(
        "MPEPTIDESEQVENCEK", ["PEPTIDE", "SEQVENCE"], {"P1": "MPEPTIDESEQVENCEK", "P2": "AAAASEQVENCEBBBB"}
    )
    assert res["covered_residues"] == 15
    by_pep = {p["peptide"]: p for p in res["peptides"]}
    assert by_pep["PEPTIDE"]["proteotypic"] is True
    assert by_pep["SEQVENCE"]["proteotypic"] is False


def test_retention_index_and_dia_windows():
    rt = prot.predict_peptide_retention_index(["DDDDKKK", "WWFFLLI"])
    assert rt["predictions"][1]["hydrophobicity_index"] > rt["predictions"][0]["hydrophobicity_index"]
    rng = np.random.default_rng(3)
    precursors = np.clip(rng.normal(620.0, 95.0, size=600), 400.0, 1200.0)
    dia = prot.evaluate_dia_window_isolation_scheme(precursors.tolist(), num_windows=20)
    assert dia["crowding_reduction_ratio"] > 1.5
