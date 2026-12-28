"""Offline unit tests for biomni.tool.spatial_biology and its ToolRegistry integration."""

from __future__ import annotations

import csv
import inspect
import re

import numpy as np
import pytest
from biomni.tool import spatial_biology
from biomni.tool.tool_description import spatial_biology as spatial_biology_desc
from biomni.tool.tool_registry import ToolRegistry
from biomni.utils import read_module2api


def _grid_coords(nx: int = 8, ny: int = 8) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    return np.column_stack([xs.ravel(), ys.ravel()])


def test_morans_i_distinguishes_gradient_from_checkerboard_and_constant(tmp_path):
    coords = _grid_coords(8, 8)
    gradient = coords[:, 0] + coords[:, 1]
    checkerboard = ((coords[:, 0].astype(int) + coords[:, 1].astype(int)) % 2).astype(np.float64)
    constant = np.ones(coords.shape[0], dtype=np.float64)
    expr = np.column_stack([gradient, checkerboard, constant])
    out_csv = tmp_path / "moran.csv"

    log = spatial_biology.compute_spatial_autocorrelation_morans_i(
        coordinates=coords,
        expression_matrix=expr,
        gene_names=["GRAD", "CHECKER", "CONST"],
        weight_method="radius",
        radius=1.1,
        n_permutations=99,
        seed=7,
        output_file=str(out_csv),
    )

    assert "Spatial Autocorrelation Analysis Log" in log
    assert out_csv.exists()
    with open(out_csv, encoding="utf-8") as f:
        rows = {r["gene"]: r for r in csv.DictReader(f)}

    assert float(rows["GRAD"]["morans_i"]) > 0.7
    assert float(rows["GRAD"]["gearys_c"]) < 0.3
    assert float(rows["GRAD"]["q_value_fdr"]) < 0.05
    assert float(rows["CHECKER"]["morans_i"]) < -0.7
    assert float(rows["CONST"]["morans_i"]) == pytest.approx(0.0)


def test_getis_ord_detects_injected_hotspot_and_coldspot(tmp_path):
    coords = _grid_coords(10, 10)
    expr = np.full(coords.shape[0], 5.0, dtype=np.float64)
    hot_mask = (coords[:, 0] <= 2) & (coords[:, 1] <= 2)
    cold_mask = (coords[:, 0] >= 7) & (coords[:, 1] >= 7)
    expr[hot_mask] = 25.0
    expr[cold_mask] = 0.0
    out_csv = tmp_path / "gi_star.csv"

    log = spatial_biology.detect_spatial_hotspots_getis_ord(
        coordinates=coords,
        expression_values=expr,
        weight_method="knn",
        k=6,
        alpha=0.05,
        output_file=str(out_csv),
    )

    assert "Getis-Ord Gi*" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    hot_spots = [int(r["spot_index"]) for r in rows if r["classification"] == "hotspot"]
    cold_spots = [int(r["spot_index"]) for r in rows if r["classification"] == "coldspot"]
    assert 0 in hot_spots  # corner (0, 0) inside hot block
    assert 99 in cold_spots  # corner (9, 9) inside cold block


def test_neighborhood_enrichment_detects_homotypic_segregation(tmp_path):
    coords = _grid_coords(8, 8)
    # Left half Tumor, right half Stroma => strong homotypic enrichment, heterotypic depletion
    cell_types = ["Tumor" if x < 4 else "Stroma" for x in coords[:, 0]]
    out_csv = tmp_path / "enrich.csv"

    log = spatial_biology.analyze_spatial_neighborhood_enrichment(
        coordinates=coords,
        cell_types=cell_types,
        graph_method="delaunay",
        n_permutations=100,
        seed=11,
        output_file=str(out_csv),
    )

    assert "Spatial Neighborhood Enrichment Analysis Log" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = {(r["cell_type_a"], r["cell_type_b"]): r for r in csv.DictReader(f)}

    assert float(rows[("Tumor", "Tumor")]["enrichment_z"]) > 3.0
    assert float(rows[("Stroma", "Stroma")]["enrichment_z"]) > 3.0
    assert float(rows[("Stroma", "Tumor")]["enrichment_z"]) < -3.0


def test_ripleys_k_and_l_distinguishes_clustered_vs_regular(tmp_path):
    rng = np.random.default_rng(123)
    # Strongly clustered points in 4 tight clusters inside [0, 100]^2
    centers = np.array([[20.0, 20.0], [20.0, 80.0], [80.0, 20.0], [80.0, 80.0]])
    clustered = np.vstack([c + rng.normal(0.0, 2.0, size=(20, 2)) for c in centers])
    out_clustered = tmp_path / "ripley_clustered.csv"
    log_clustered = spatial_biology.compute_ripleys_k_and_l_functions(
        coordinates=clustered,
        n_radii=10,
        n_simulations=29,
        seed=5,
        output_file=str(out_clustered),
    )
    assert "classification: clustered" in log_clustered

    # Regular lattice inside [0, 90]^2
    regular = _grid_coords(9, 9) * 10.0
    log_regular = spatial_biology.compute_ripleys_k_and_l_functions(
        coordinates=regular,
        radii=[4.0, 6.0, 8.0, 9.0],
        n_simulations=29,
        seed=5,
    )
    assert "classification: regular/dispersed" in log_regular


def test_niche_diversity_higher_at_mixed_tissue_than_segregated(tmp_path):
    coords = _grid_coords(6, 6)
    segregated = ["A" if x < 3 else "B" for x in coords[:, 0]]
    mixed = ["A" if (int(x) + int(y)) % 2 == 0 else "B" for x, y in coords]
    out_csv = tmp_path / "niche.csv"

    log_seg = spatial_biology.quantify_tissue_niche_diversity(coords, segregated, neighborhood_method="knn", k=6)
    log_mix = spatial_biology.quantify_tissue_niche_diversity(
        coords, mixed, neighborhood_method="knn", k=6, output_file=str(out_csv)
    )

    m_seg = re.search(r"Local niche mean Shannon entropy: ([0-9.]+)", log_seg)
    m_mix = re.search(r"Local niche mean Shannon entropy: ([0-9.]+)", log_mix)
    assert m_seg is not None and m_mix is not None
    assert float(m_mix.group(1)) > float(m_seg.group(1))
    assert out_csv.exists()


def test_ligand_receptor_signaling_detects_juxtacrine_pair(tmp_path):
    coords = _grid_coords(10, 10)
    # Co-localized signaling niche: ligand at (x < 4, y < 4), receptor in overlapping/adjacent zone (x <= 4, y <= 4)
    # Negative control: distal gene expressed only in opposite corner (x >= 7, y >= 7)
    lig = np.where((coords[:, 0] < 4) & (coords[:, 1] < 4), 10.0, 0.0)
    rec = np.where((coords[:, 0] <= 4) & (coords[:, 1] <= 4), 10.0, 0.0)
    distal = np.where((coords[:, 0] >= 7) & (coords[:, 1] >= 7), 10.0, 0.0)
    expr = np.column_stack([lig, rec, distal])
    out_csv = tmp_path / "lr.csv"

    log = spatial_biology.compute_spatial_ligand_receptor_signaling(
        coordinates=coords,
        expression_matrix=expr,
        gene_names=["CXCL12", "CXCR4", "DISTAL"],
        lr_pairs=[("CXCL12", "CXCR4"), ("CXCL12", "DISTAL")],
        weight_method="radius",
        radius=1.1,
        n_permutations=199,
        seed=42,
        output_file=str(out_csv),
    )

    assert "CXCL12 -> CXCR4" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = {(r["ligand"], r["receptor"]): r for r in csv.DictReader(f)}
    assert float(rows[("CXCL12", "CXCR4")]["z_score"]) > 4.0
    assert float(rows[("CXCL12", "CXCR4")]["q_value_fdr"]) < 0.05
    assert float(rows[("CXCL12", "DISTAL")]["z_score"]) < 0.0
    assert float(rows[("CXCL12", "DISTAL")]["q_value_fdr"]) > 0.5


def test_boundary_gradient_recovers_positive_and_negative_distance_trends(tmp_path):
    coords = _grid_coords(10, 6)
    region_labels = ["Tumor" if x < 2 else "Stroma" for x in coords[:, 0]]
    # Distance from Tumor boundary grows monotonically with x for x >= 2
    gene_up = coords[:, 0] * 2.0
    gene_down = 20.0 - coords[:, 0] * 1.5
    expr = np.column_stack([gene_up, gene_down])
    out_csv = tmp_path / "grad.csv"

    log = spatial_biology.analyze_spatial_tissue_boundary_gradient(
        coordinates=coords,
        expression_matrix=expr,
        region_labels=region_labels,
        target_region="Tumor",
        gene_names=["DISTAL_MARKER", "MARGIN_MARKER"],
        n_bins=4,
        output_file=str(out_csv),
    )

    assert "Spatial Tissue Boundary Gradient Analysis Log" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = {r["gene"]: r for r in csv.DictReader(f)}
    assert float(rows["DISTAL_MARKER"]["spearman_rho"]) > 0.99
    assert float(rows["DISTAL_MARKER"]["linear_slope"]) == pytest.approx(2.0, abs=1e-6)
    assert float(rows["MARGIN_MARKER"]["spearman_rho"]) < -0.99
    assert float(rows["MARGIN_MARKER"]["linear_slope"]) == pytest.approx(-1.5, abs=1e-6)


def test_segment_spatial_tissue_domains_recovers_quadrants(tmp_path):
    coords = _grid_coords(8, 8)
    rng = np.random.default_rng(19)
    # 4 spatially contiguous quadrants with distinct 4-gene signatures
    q = (coords[:, 0] >= 4).astype(int) * 2 + (coords[:, 1] >= 4).astype(int)
    expr = np.eye(4, dtype=np.float64)[q] * 10.0 + rng.normal(0.0, 0.2, size=(coords.shape[0], 4))
    out_csv = tmp_path / "domains.csv"

    log = spatial_biology.segment_spatial_tissue_domains(
        coordinates=coords,
        expression_matrix=expr,
        n_domains=4,
        spatial_weight=0.5,
        k=4,
        n_pcs=4,
        seed=42,
        output_file=str(out_csv),
    )

    m_coh = re.search(r"Spatial coherence \(same-domain k-NN fraction\): ([0-9.]+)", log)
    assert m_coh is not None
    assert float(m_coh.group(1)) > 0.75
    assert out_csv.exists()


def test_spatial_colocalization_lees_l_positive_and_negative(tmp_path):
    coords = _grid_coords(8, 8)
    g1 = coords[:, 0] + coords[:, 1]
    g2 = 2.0 * g1 + 1.0  # strongly colocalized
    g3 = -g1 + 20.0  # strongly spatially segregated
    expr = np.column_stack([g1, g2, g3])
    out_csv = tmp_path / "coloc.csv"

    log = spatial_biology.quantify_spatial_colocalization_crosscorr(
        coordinates=coords,
        expression_matrix=expr,
        gene_names=["G1", "G2", "G3"],
        gene_pairs=[("G1", "G2"), ("G1", "G3")],
        weight_method="knn",
        k=4,
        n_permutations=99,
        seed=42,
        output_file=str(out_csv),
    )

    assert "Lee's L" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = {(r["gene_1"], r["gene_2"]): r for r in csv.DictReader(f)}
    assert float(rows[("G1", "G2")]["lees_l"]) > 0.7
    assert float(rows[("G1", "G3")]["lees_l"]) < -0.7
    assert float(rows[("G1", "G2")]["q_value_fdr"]) < 0.05


def test_deconvolution_nnls_recovers_exact_synthetic_mixtures(tmp_path):
    # 6 marker genes x 3 distinct cell-type signatures
    signatures = np.array(
        [
            [10.0, 0.5, 0.2],
            [8.0, 1.0, 0.1],
            [0.3, 12.0, 0.4],
            [0.2, 9.0, 0.5],
            [0.1, 0.4, 11.0],
            [0.5, 0.2, 7.5],
        ],
        dtype=np.float64,
    )
    true_props = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.2, 0.3, 0.5],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    spot_expr = true_props @ signatures.T
    out_csv = tmp_path / "deconv.csv"

    log = spatial_biology.evaluate_spatial_expression_deconvolution_nnls(
        spot_expression=spot_expr,
        reference_signatures=signatures,
        cell_type_names=["Epithelial", "T_cell", "Fibroblast"],
        gene_names=[f"M{i}" for i in range(6)],
        normalize_proportions=True,
        output_file=str(out_csv),
    )

    assert "mean R²=1.0000" in log
    with open(out_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, row in enumerate(rows):
        est = np.array([float(row["Epithelial"]), float(row["T_cell"]), float(row["Fibroblast"])])
        np.testing.assert_allclose(est, true_props[i], atol=1e-6)


def test_input_validation_errors():
    with pytest.raises(ValueError, match="coordinates"):
        spatial_biology.compute_spatial_autocorrelation_morans_i([[0.0], [1.0], [2.0]], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="target_region"):
        spatial_biology.analyze_spatial_tissue_boundary_gradient(
            _grid_coords(3, 3), np.ones((9, 1)), ["A"] * 9, target_region="Missing"
        )
    with pytest.raises(ValueError, match="spatial_weight"):
        spatial_biology.segment_spatial_tissue_domains(_grid_coords(3, 3), np.ones((9, 2)), spatial_weight=1.5)


def test_tool_registry_and_schema_parity():
    module2api = read_module2api()
    assert "biomni.tool.spatial_biology" in module2api
    descs = module2api["biomni.tool.spatial_biology"]
    assert len(descs) == 10
    assert descs == spatial_biology_desc.description

    registry = ToolRegistry({"biomni.tool.spatial_biology": descs})
    assert len(registry.tools) == 10

    for spec in descs:
        fn_name = spec["name"]
        assert hasattr(spatial_biology, fn_name), f"Missing function {fn_name}"
        fn = getattr(spatial_biology, fn_name)
        sig = inspect.signature(fn)

        req_names = [p["name"] for p in spec["required_parameters"]]
        opt_names = [p["name"] for p in spec.get("optional_parameters", [])]
        assert req_names + opt_names == list(sig.parameters.keys())

        for p in spec["required_parameters"]:
            assert sig.parameters[p["name"]].default is inspect.Parameter.empty
        for p in spec.get("optional_parameters", []):
            assert sig.parameters[p["name"]].default == p["default"]
