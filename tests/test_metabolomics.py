"""Unit tests for the 14-tool computational metabolomics suite in biomni.tool.metabolomics."""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path

import numpy as np

try:
    from biomni.tool import metabolomics
    from biomni.tool.tool_description import metabolomics as metabolomics_desc
    from biomni.tool.tool_registry import ToolRegistry
except ImportError:
    _ROOT = Path(__file__).resolve().parents[1]

    def _load(mod_name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(mod_name, _ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    metabolomics = _load("biomni_metabolomics", "biomni/tool/metabolomics.py")
    metabolomics_desc = _load("biomni_metabolomics_desc", "biomni/tool/tool_description/metabolomics.py")
    ToolRegistry = _load("biomni_tool_registry", "biomni/tool/tool_registry.py").ToolRegistry


def test_tool_descriptions_match_implementations_and_registry():
    """Verify all 14 tool schemas validate in ToolRegistry and align with function signatures."""
    assert len(metabolomics_desc.description) == 14
    registry = ToolRegistry({"biomni.tool.metabolomics": metabolomics_desc.description})
    assert len(registry.list_tools()) == 14

    for entry in metabolomics_desc.description:
        fn = getattr(metabolomics, entry["name"])
        sig = inspect.signature(fn)
        req_params = [p["name"] for p in entry["required_parameters"]]
        opt_params = [p["name"] for p in entry.get("optional_parameters", [])]
        assert set(req_params + opt_params) == set(sig.parameters.keys())
        for pname in req_params:
            assert sig.parameters[pname].default is inspect.Parameter.empty
        for pname in opt_params:
            assert sig.parameters[pname].default is not inspect.Parameter.empty


def test_monoisotopic_mass_and_isotopes_glucose_and_caffeine():
    out = metabolomics.calculate_monoisotopic_mass_and_isotopes("C6H12O6", ion_mode="[M+H]+", max_isotope_shift=4)
    assert "180.063388 Da" in out
    assert "181.070665" in out
    assert "DBE): 1.0" in out
    # M+1/M+0 for C6H12O6 is ~6.8%
    m1_match = re.search(r"M\+1\s+\|\s+[\d.]+\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)%", out)
    assert m1_match is not None
    assert 6.5 <= float(m1_match.group(2)) <= 7.1

    out_caf = metabolomics.calculate_monoisotopic_mass_and_isotopes("C8H10N4O2", ion_mode="[M+H]+")
    assert "194.080376 Da" in out_caf
    assert "DBE): 6.0" in out_caf


def test_annotate_ms1_adducts_with_isotope_disambiguation():
    lib = [
        {"id": "HMDB0000122", "name": "D-Glucose", "formula": "C6H12O6"},
        {"id": "HMDB0001847", "name": "Caffeine", "formula": "C8H10N4O2"},
        {"id": "HMDB0000190", "name": "Lactate", "formula": "C3H6O3"},
    ]
    # Glucose [M+Na]+ = 180.063388 + 22.989221 = 203.052609
    out = metabolomics.annotate_ms1_adducts_and_formulas(
        observed_mz=203.0528,
        candidate_library=lib,
        polarity="positive",
        ppm_tolerance=5.0,
        observed_m1_ratio=0.068,
    )
    assert "D-Glucose" in out
    assert "[M+Na]+" in out
    assert "Caffeine" not in out


def test_msms_cosine_and_modified_cosine_shift():
    # Identical fragmentation shifted by +14.0157 Da (methylation) on two fragments
    lib = [(100.0500, 100.0), (150.0800, 80.0), (200.1000, 60.0)]
    query = [(100.0500, 100.0), (164.0957, 80.0), (214.1157, 60.0)]
    out = metabolomics.compute_msms_spectral_similarity(
        query_peaks=query,
        library_peaks=lib,
        query_precursor_mz=314.1657,
        library_precursor_mz=300.1500,
        mz_tolerance=0.01,
    )
    std_m = re.search(r"Standard Cosine Similarity:\s+([\d.]+)", out)
    mod_m = re.search(r"Modified Cosine Similarity.*?:\s+([\d.]+)", out)
    assert std_m is not None and mod_m is not None
    assert float(std_m.group(1)) < 0.55
    assert float(mod_m.group(1)) > 0.99


def test_kovats_retention_index_both_modes():
    alkanes = [(10, 4.0), (12, 8.0), (14, 12.0)]
    out_tp = metabolomics.calibrate_kovats_retention_index(alkanes, [6.0, 10.0], mode="temperature_programmed")
    assert "1100.00" in out_tp
    assert "1300.00" in out_tp

    out_iso = metabolomics.calibrate_kovats_retention_index(alkanes, [np.sqrt(4.0 * 8.0)], mode="isothermal")
    assert "1100.00" in out_iso


def test_chromatographic_peak_integration_gaussian_area():
    rt = np.linspace(0.0, 20.0, 401)
    # Analytical Gaussian peak area = height * sigma * sqrt(2*pi) = 1000 * 0.5 * 2.5066 = 1253.31
    y = 10.0 + 1000.0 * np.exp(-0.5 * ((rt - 10.0) / 0.5) ** 2)
    out = metabolomics.integrate_chromatographic_peaks(rt.tolist(), y.tolist(), min_snr=5.0)
    assert "10.000" in out
    area_m = re.search(r"\|\s+1000\.00\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)", out)
    assert area_m is not None
    assert 1220.0 <= float(area_m.group(1)) <= 1280.0
    # Theoretical FWHM = 2.3548 * 0.5 = 1.177
    assert 1.10 <= float(area_m.group(2)) <= 1.25


def test_pqn_normalization_recovers_dilution_factors(tmp_path):
    # 4 samples with true dilution factors [1.0, 2.0, 0.5, 4.0] across 6 features
    base = np.array([100.0, 250.0, 400.0, 150.0, 800.0, 50.0])
    dilutions = [1.0, 2.0, 0.5, 4.0]
    mat = {f"M{j}": [float(base[j] * d) for d in dilutions] for j in range(len(base))}
    csv_path = tmp_path / "norm.csv"
    out = metabolomics.normalize_metabolomics_abundances(mat, method="pqn", log_transform=False, output_csv=str(csv_path))
    assert "Median feature CV after PQN normalization: 0.0000" in out
    assert csv_path.exists()


def test_qc_loess_drift_correction_reduces_qc_rsd():
    order = list(range(1, 22))
    is_qc = [i % 4 == 1 for i in order]
    # Strong smooth 40% exponential sensitivity decay along run order
    drift = [1000.0 * np.exp(-0.04 * i) for i in order]
    out = metabolomics.correct_qc_loess_signal_drift(
        injection_order=order,
        is_qc=is_qc,
        feature_intensities={"Lactate": drift},
        bandwidth=0.8,
        max_qc_rsd_pct=10.0,
    )
    assert "PASS" in out
    m = re.search(r"Lactate\s+\|\s+([\d.]+)%\s+\|\s+([\d.]+)%", out)
    assert m is not None
    assert float(m.group(1)) > 20.0
    assert float(m.group(2)) < 5.0


def test_missing_value_imputation_methods():
    mat = {
        "F1": [100.0, 120.0, None, 110.0, 95.0, 105.0],
        "F2": [500.0, 520.0, 490.0, None, 510.0, 505.0],
    }
    for m in ("qrilc", "knn", "half_min"):
        out = metabolomics.impute_metabolomics_missing_values(mat, method=m, k_neighbors=3)
        assert "Imputed entries: 2" in out


def test_univariate_volcano_and_plsda_vip():
    rng = np.random.default_rng(7)
    labels = ["case"] * 8 + ["ctrl"] * 8
    y_bin = [1] * 8 + [0] * 8
    mat = {
        "UpBiomarker": np.concatenate([rng.normal(800, 40, 8), rng.normal(100, 10, 8)]).tolist(),
        "DownBiomarker": np.concatenate([rng.normal(80, 8, 8), rng.normal(640, 30, 8)]).tolist(),
        "Noise1": rng.normal(300, 25, 16).tolist(),
        "Noise2": rng.normal(250, 20, 16).tolist(),
        "Noise3": rng.normal(400, 30, 16).tolist(),
    }
    volc = metabolomics.run_univariate_metabolite_volcano(mat, labels, "case", "ctrl")
    assert "1 UP, 1 DOWN" in volc
    assert "UpBiomarker" in volc and "DownBiomarker" in volc

    vip = metabolomics.compute_plsda_vip_biomarkers(mat, y_bin, n_components=2)
    q2_m = re.search(r"LOOCV Q2Y = ([\d.-]+)", vip)
    assert q2_m is not None and float(q2_m.group(1)) > 0.85
    # Top two ranked features must be the two true biomarkers
    top_lines = vip.split("Rank | Feature | VIP Score | Std Coef\n")[1].splitlines()[:2]
    top_names = {line.split("|")[1].strip() for line in top_lines}
    assert top_names == {"UpBiomarker", "DownBiomarker"}


def test_pathway_enrichment_hypergeometric():
    bg = [f"M{i}" for i in range(1, 51)]
    sig = ["M1", "M2", "M3", "M4", "M5"]
    pathways = {
        "TCA_cycle": ["M1", "M2", "M3", "M4", "M6", "M7"],
        "Background_pathway": ["M10", "M11", "M12", "M13", "M14", "M15"],
    }
    weights = {"TCA_cycle": {"M1": 0.4, "M2": 0.3, "M3": 0.1, "M4": 0.1, "M6": 0.05, "M7": 0.05}}
    out = metabolomics.run_metabolic_pathway_enrichment(sig, bg, pathways, weights)
    assert "TCA_cycle | 4/6" in out
    assert "0.900" in out


def test_13c_isotopologue_natural_abundance_deconvolution():
    # Lactate C3H6O3: pure unlabeled sample should deconvolve back to M+0 ~= 1.000, FE ~= 0%
    counts = metabolomics._parse_formula("C3H6O3")
    raw_unlabeled = metabolomics._convolve_isotopes(counts, max_shift=3).tolist()
    out = metabolomics.correct_13c_isotopologue_natural_abundance("C3H6O3", raw_unlabeled)
    assert "Fractional 13C Enrichment (FE): 0.00%" in out
    assert "M+0" in out and "1.00000" in out


def test_kendrick_mass_defect_homologous_invariance():
    # Saturated fatty acids C14:0 (myristic), C16:0 (palmitic), C18:0 (stearic) differ by 2x CH2
    m14 = metabolomics._exact_neutral_mass(metabolomics._parse_formula("C14H28O2"))
    m16 = metabolomics._exact_neutral_mass(metabolomics._parse_formula("C16H32O2"))
    m18 = metabolomics._exact_neutral_mass(metabolomics._parse_formula("C18H36O2"))
    out = metabolomics.classify_lipids_kendrick_mass_defect([m14, m16, m18])
    kmds = [float(x) for x in re.findall(r"\|\s+([+-]\d+\.\d{5})\s+\|", out)]
    assert len(kmds) == 3
    assert np.allclose(kmds, kmds[0], atol=1e-5)
    assert out.count("FattyAcid_sat") == 3


def test_diagnose_batch_effects_detects_strong_batch_shift():
    rng = np.random.default_rng(11)
    batches = ["B1"] * 6 + ["B2"] * 6
    bio = (["A", "B"] * 6)
    mat = {
        f"Met{k}": np.concatenate([rng.normal(100, 5, 6), rng.normal(800, 20, 6)]).tolist()
        for k in range(8)
    }
    out = metabolomics.diagnose_metabolomics_batch_effects(mat, batches, bio)
    assert "SEVERE" in out
    assert "Biology Eta2" in out
