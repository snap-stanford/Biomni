"""Spatial transcriptomics, spatial proteomics, and tissue architecture analysis tools.

All tools in this module are pure NumPy/SciPy/stdlib implementations designed for
reproducible, offline spatial biology workflows (e.g., Visium, MERFISH, Xenium,
CODEX/MIBI, and spatial histology datasets).
"""

from __future__ import annotations

import csv
import math
import os
from typing import Any

import numpy as np
from scipy import optimize, sparse, spatial, stats


def _validate_coordinates(coordinates: Any) -> np.ndarray:
    """Validate and convert spatial coordinates to a 2D float64 array of shape (N, D)."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] not in (2, 3):
        raise ValueError(f"coordinates must have shape (n_spots, 2) or (n_spots, 3), got {coords.shape}")
    if coords.shape[0] < 3:
        raise ValueError(f"At least 3 spatial observations are required, got {coords.shape[0]}")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coordinates must contain only finite numeric values")
    return coords


def _validate_expression(
    expression_matrix: Any,
    n_spots: int,
    gene_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Validate expression array as (n_spots, n_genes) float64 and align gene names."""
    expr = np.asarray(expression_matrix, dtype=np.float64)
    if expr.ndim == 1:
        expr = expr[:, None]
    elif expr.ndim != 2:
        raise ValueError(f"expression_matrix must be 1D or 2D, got shape {expr.shape}")
    if expr.shape[0] != n_spots:
        raise ValueError(
            f"Number of rows in expression_matrix ({expr.shape[0]}) must match number of coordinates ({n_spots})"
        )
    if expr.shape[1] == 0:
        raise ValueError("expression_matrix must contain at least one gene/feature column")
    if not np.all(np.isfinite(expr)):
        raise ValueError("expression_matrix must contain only finite numeric values")

    n_genes = expr.shape[1]
    if gene_names is None:
        names = [f"gene_{i}" for i in range(n_genes)]
    else:
        if len(gene_names) != n_genes:
            raise ValueError(f"len(gene_names) ({len(gene_names)}) must match n_genes ({n_genes})")
        names = [str(g) for g in gene_names]
    return expr, names


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranked_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ranked = ranked_p * (m / ranks)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_ranked
    return q


def _build_spatial_weights(
    coords: np.ndarray,
    method: str = "knn",
    k: int = 6,
    radius: float | None = None,
    sigma: float | None = None,
    row_standardize: bool = True,
    include_self: bool = False,
) -> sparse.csr_matrix:
    """Construct a sparse spatial weight matrix W of shape (N, N)."""
    n = coords.shape[0]
    method_norm = method.lower()

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    if method_norm == "knn":
        if k < 1 or k >= n:
            raise ValueError(f"k must satisfy 1 <= k < n_spots ({n}), got k={k}")
        tree = spatial.cKDTree(coords)
        dists, nbrs = tree.query(coords, k=k + 1)
        for i in range(n):
            for dist, j in zip(dists[i], nbrs[i], strict=True):
                j_int = int(j)
                if j_int == i and not include_self:
                    continue
                rows.append(i)
                cols.append(j_int)
                if sigma is not None:
                    if sigma <= 0:
                        raise ValueError("sigma must be positive")
                    data.append(math.exp(-(float(dist) ** 2) / (2.0 * sigma * sigma)))
                else:
                    data.append(1.0)
    elif method_norm == "radius":
        if radius is None or radius <= 0:
            raise ValueError("radius must be a positive float when weight_method='radius'")
        tree = spatial.cKDTree(coords)
        pairs = tree.query_pairs(r=float(radius), output_type="ndarray")
        for i_idx, j_idx in pairs:
            i_int, j_int = int(i_idx), int(j_idx)
            dist = float(np.linalg.norm(coords[i_int] - coords[j_int]))
            w = math.exp(-(dist * dist) / (2.0 * sigma * sigma)) if (sigma is not None and sigma > 0) else 1.0
            rows.extend([i_int, j_int])
            cols.extend([j_int, i_int])
            data.extend([w, w])
        if include_self:
            for i in range(n):
                rows.append(i)
                cols.append(i)
                data.append(1.0)
    elif method_norm == "gaussian":
        tree = spatial.cKDTree(coords)
        k_eff = min(max(int(k), 1), n - 1)
        dists, nbrs = tree.query(coords, k=k_eff + 1)
        if sigma is None:
            nonzero_dists = dists[:, 1:]
            med = float(np.median(nonzero_dists[nonzero_dists > 0])) if np.any(nonzero_dists > 0) else 1.0
            sigma_val = med
        else:
            if sigma <= 0:
                raise ValueError("sigma must be positive")
            sigma_val = float(sigma)
        for i in range(n):
            for dist, j in zip(dists[i], nbrs[i], strict=True):
                j_int = int(j)
                if j_int == i and not include_self:
                    continue
                rows.append(i)
                cols.append(j_int)
                data.append(math.exp(-(float(dist) ** 2) / (2.0 * sigma_val * sigma_val)))
    elif method_norm == "delaunay":
        if coords.shape[1] != 2:
            raise ValueError("Delaunay spatial graph requires 2D coordinates")
        tri = spatial.Delaunay(coords)
        edge_set: set[tuple[int, int]] = set()
        for simplex in tri.simplices:
            a, b, c = int(simplex[0]), int(simplex[1]), int(simplex[2])
            for u, v in ((a, b), (b, c), (a, c)):
                edge_set.add((u, v))
                edge_set.add((v, u))
        for u, v in sorted(edge_set):
            rows.append(u)
            cols.append(v)
            data.append(1.0)
        if include_self:
            for i in range(n):
                rows.append(i)
                cols.append(i)
                data.append(1.0)
    else:
        raise ValueError(f"Unsupported spatial weight method '{method}'. Choose from: knn, radius, gaussian, delaunay")

    W = sparse.csr_matrix((np.asarray(data, dtype=np.float64), (rows, cols)), shape=(n, n))
    # Symmetrize knn/gaussian only if not already symmetric? Standard Moran's I allows directed k-NN
    # or row-standardized weights directly.
    if row_standardize:
        row_sums = np.asarray(W.sum(axis=1)).ravel()
        inv_sums = np.where(row_sums > 0, 1.0 / row_sums, 0.0)
        W = sparse.diags(inv_sums) @ W
        W = W.tocsr()
    return W


def _write_csv(output_file: str, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Save tabular analysis results to CSV, creating parent directories if needed."""
    parent = os.path.dirname(os.path.abspath(output_file))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def compute_spatial_autocorrelation_morans_i(
    coordinates,
    expression_matrix,
    gene_names=None,
    weight_method="knn",
    k=6,
    radius=None,
    sigma=None,
    n_permutations=199,
    seed=42,
    output_file=None,
):
    """Compute Global Moran's I and Geary's C spatial autocorrelation statistics for spatially variable genes.

    Evaluates spatial autocorrelation of gene or protein expression across 2D/3D tissue coordinates
    using sparse spatial weight graphs, returning analytical z-scores, two-sided permutation
    p-values, and Benjamini-Hochberg FDR q-values.

    Parameters
    ----------
    coordinates : array-like of shape (n_spots, 2) or (n_spots, 3)
        Spatial coordinates of spots or cells.
    expression_matrix : array-like of shape (n_spots,) or (n_spots, n_genes)
        Expression measurements for one or more genes/markers.
    gene_names : list of str, optional
        Names of the genes corresponding to columns of expression_matrix.
    weight_method : str, optional
        Spatial graph construction method ('knn', 'radius', 'gaussian', or 'delaunay'; default: 'knn').
    k : int, optional
        Number of nearest neighbors for 'knn' or 'gaussian' weights (default: 6).
    radius : float, optional
        Distance threshold for 'radius' weights (default: None).
    sigma : float, optional
        Gaussian kernel bandwidth for distance weighting (default: None).
    n_permutations : int, optional
        Number of spatial permutations for empirical p-value estimation (default: 199).
    seed : int, optional
        Random seed for deterministic permutation testing (default: 42).
    output_file : str, optional
        Optional path to save per-gene results as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing Moran's I, Geary's C, z-scores, permutation p-values, and FDR q-values.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    expr, names = _validate_expression(expression_matrix, n, gene_names)
    if n_permutations < 0:
        raise ValueError("n_permutations must be non-negative")

    W = _build_spatial_weights(coords, method=weight_method, k=k, radius=radius, sigma=sigma, row_standardize=True)
    s0 = float(W.sum())
    if s0 <= 0:
        raise ValueError("Spatial weight matrix has zero total weight; increase k or radius")

    # Precompute S1 and S2 for exact analytical randomization variance of Moran's I
    W_sym = W + W.T
    s1 = 0.5 * float(W_sym.multiply(W_sym).sum())
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    col_sums = np.asarray(W.sum(axis=0)).ravel()
    s2 = float(np.sum((row_sums + col_sums) ** 2))
    expected_i = -1.0 / (n - 1)

    # Precompute sparse COO entries for Geary's C
    W_coo = W.tocoo()
    rng = np.random.default_rng(seed)
    perm_indices = [rng.permutation(n) for _ in range(n_permutations)]

    results: list[dict[str, Any]] = []
    p_vals: list[float] = []

    for g_idx, g_name in enumerate(names):
        x = expr[:, g_idx]
        z = x - np.mean(x)
        denom = float(np.dot(z, z))
        if denom <= 1e-15:
            results.append(
                {
                    "gene": g_name,
                    "morans_i": 0.0,
                    "gearys_c": 1.0,
                    "expected_i": expected_i,
                    "z_score": 0.0,
                    "p_value_perm": 1.0,
                    "q_value_fdr": 1.0,
                }
            )
            p_vals.append(1.0)
            continue

        wz = W.dot(z)
        morans_i = (n / s0) * float(np.dot(z, wz)) / denom

        # Geary's C
        diff_sq = (x[W_coo.row] - x[W_coo.col]) ** 2
        gearys_c = ((n - 1) / (2.0 * s0)) * float(np.dot(W_coo.data, diff_sq)) / denom

        # Analytical variance under randomization assumption (Cliff & Ord)
        m4 = float(np.mean(z**4))
        m2 = float(np.mean(z**2))
        b2 = m4 / (m2 * m2) if m2 > 0 else 3.0
        n_f = float(n)
        term1 = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0 * s0)
        term2 = b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0 * s0)
        denom_var = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0 * s0
        if denom_var > 0:
            var_i = (term1 - term2) / denom_var - expected_i * expected_i
            var_i = max(var_i, 1e-15)
            z_score = (morans_i - expected_i) / math.sqrt(var_i)
        else:
            z_score = 0.0

        # Permutation two-sided p-value around E[I]
        if n_permutations > 0:
            obs_dev = abs(morans_i - expected_i)
            extreme = 0
            for perm in perm_indices:
                zp = z[perm]
                ip = (n / s0) * float(np.dot(zp, W.dot(zp))) / denom
                if abs(ip - expected_i) >= obs_dev - 1e-12:
                    extreme += 1
            p_perm = (extreme + 1.0) / (n_permutations + 1.0)
        else:
            p_perm = float(2.0 * stats.norm.sf(abs(z_score)))

        results.append(
            {
                "gene": g_name,
                "morans_i": morans_i,
                "gearys_c": gearys_c,
                "expected_i": expected_i,
                "z_score": z_score,
                "p_value_perm": p_perm,
                "q_value_fdr": 1.0,
            }
        )
        p_vals.append(p_perm)

    q_vals = _benjamini_hochberg(np.asarray(p_vals, dtype=np.float64))
    for row, q in zip(results, q_vals, strict=True):
        row["q_value_fdr"] = float(q)

    results.sort(key=lambda r: r["morans_i"], reverse=True)

    if output_file is not None:
        _write_csv(
            output_file,
            ["gene", "morans_i", "gearys_c", "expected_i", "z_score", "p_value_perm", "q_value_fdr"],
            results,
        )

    n_sig = sum(1 for r in results if r["q_value_fdr"] < 0.05)
    lines = [
        "# Spatial Autocorrelation Analysis Log (Moran's I & Geary's C)",
        f"- Spots/cells: {n} ({coords.shape[1]}D), Genes tested: {len(names)}",
        f"- Spatial graph: method={weight_method}, edges={W.nnz}, S0={s0:.4f}, E[I]={expected_i:.4f}",
        f"- Permutations: {n_permutations} (seed={seed}), Significant genes (FDR < 0.05): {n_sig}/{len(names)}",
        "",
        "## Per-Gene Spatial Autocorrelation Results (ranked by Moran's I)",
    ]
    for r in results:
        lines.append(
            f"- {r['gene']}: Moran's I={r['morans_i']:.4f}, Geary's C={r['gearys_c']:.4f}, "
            f"z={r['z_score']:.3f}, p={r['p_value_perm']:.4g}, FDR q={r['q_value_fdr']:.4g}"
        )
    if output_file is not None:
        lines.append(f"\nResults saved to: {output_file}")
    return "\n".join(lines)


def detect_spatial_hotspots_getis_ord(
    coordinates,
    expression_values,
    weight_method="knn",
    k=6,
    radius=None,
    alpha=0.05,
    output_file=None,
):
    """Detect local spatial expression hotspots and coldspots using Getis-Ord Gi* statistics.

    Parameters
    ----------
    coordinates : array-like of shape (n_spots, 2) or (n_spots, 3)
        Spatial coordinates of spots or cells.
    expression_values : array-like of shape (n_spots,)
        1D vector of expression values for a single gene or marker.
    weight_method : str, optional
        Spatial neighborhood method ('knn', 'radius', 'gaussian', or 'delaunay'; default: 'knn').
    k : int, optional
        Number of nearest neighbors when using 'knn' or 'gaussian' (default: 6).
    radius : float, optional
        Distance radius when using 'radius' (default: None).
    alpha : float, optional
        FDR significance threshold for classifying hotspots/coldspots (default: 0.05).
    output_file : str, optional
        Optional path to save per-spot Gi* statistics as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing hotspot/coldspot counts, top hotspots, and Gi* statistics.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    x = np.asarray(expression_values, dtype=np.float64).ravel()
    if x.shape[0] != n:
        raise ValueError(f"expression_values length ({x.shape[0]}) must match number of coordinates ({n})")
    if not np.all(np.isfinite(x)):
        raise ValueError("expression_values must contain only finite values")

    # Getis-Ord Gi* uses binary/unstandardized spatial weights including self-weight w_ii = 1
    W = _build_spatial_weights(
        coords,
        method=weight_method,
        k=k,
        radius=radius,
        row_standardize=False,
        include_self=True,
    )

    x_mean = float(np.mean(x))
    s_val = float(np.sqrt(np.mean(x * x) - x_mean * x_mean))

    w_sum = np.asarray(W.sum(axis=1)).ravel()
    w_sq_sum = np.asarray(W.multiply(W).sum(axis=1)).ravel()
    wx = W.dot(x)

    if s_val <= 1e-15:
        gi_z = np.zeros(n, dtype=np.float64)
    else:
        denom_inner = np.maximum((n * w_sq_sum - w_sum * w_sum) / (n - 1.0), 0.0)
        denom = s_val * np.sqrt(denom_inner)
        gi_z = np.where(denom > 1e-15, (wx - x_mean * w_sum) / denom, 0.0)

    p_vals = 2.0 * stats.norm.sf(np.abs(gi_z))
    q_vals = _benjamini_hochberg(p_vals)

    labels = []
    rows = []
    for i in range(n):
        if q_vals[i] < alpha and gi_z[i] > 0:
            label = "hotspot"
        elif q_vals[i] < alpha and gi_z[i] < 0:
            label = "coldspot"
        else:
            label = "not_significant"
        labels.append(label)
        rows.append(
            {
                "spot_index": i,
                "expression": float(x[i]),
                "gi_star_z": float(gi_z[i]),
                "p_value": float(p_vals[i]),
                "q_value_fdr": float(q_vals[i]),
                "classification": label,
            }
        )

    if output_file is not None:
        _write_csv(
            output_file,
            ["spot_index", "expression", "gi_star_z", "p_value", "q_value_fdr", "classification"],
            rows,
        )

    n_hot = sum(1 for lbl in labels if lbl == "hotspot")
    n_cold = sum(1 for lbl in labels if lbl == "coldspot")
    n_ns = n - n_hot - n_cold
    top_hot = sorted(rows, key=lambda r: r["gi_star_z"], reverse=True)[:5]
    top_cold = sorted(rows, key=lambda r: r["gi_star_z"])[:5]

    lines = [
        "# Local Spatial Hotspot Detection Log (Getis-Ord Gi*)",
        f"- Spots analyzed: {n}, Weight method: {weight_method}, FDR alpha={alpha}",
        f"- Global expression mean={x_mean:.4f}, std={s_val:.4f}",
        f"- Classification counts: hotspots={n_hot} ({100.0 * n_hot / n:.1f}%), "
        f"coldspots={n_cold} ({100.0 * n_cold / n:.1f}%), not_significant={n_ns}",
        f"- Gi* z-score range: [{float(np.min(gi_z)):.3f}, {float(np.max(gi_z)):.3f}]",
        "",
        "## Top Hotspot Spots",
    ]
    for r in top_hot:
        lines.append(
            f"- Spot {r['spot_index']}: expr={r['expression']:.4f}, Gi* z={r['gi_star_z']:.3f}, "
            f"q={r['q_value_fdr']:.4g} ({r['classification']})"
        )
    lines.append("\n## Top Coldspot Spots")
    for r in top_cold:
        lines.append(
            f"- Spot {r['spot_index']}: expr={r['expression']:.4f}, Gi* z={r['gi_star_z']:.3f}, "
            f"q={r['q_value_fdr']:.4g} ({r['classification']})"
        )
    if output_file is not None:
        lines.append(f"\nPer-spot results saved to: {output_file}")
    return "\n".join(lines)


def analyze_spatial_neighborhood_enrichment(
    coordinates,
    cell_types,
    graph_method="delaunay",
    k=6,
    radius=None,
    n_permutations=200,
    seed=42,
    output_file=None,
):
    """Quantify pairwise cell-type spatial neighborhood enrichment or depletion via permutation testing.

    Parameters
    ----------
    coordinates : array-like of shape (n_cells, 2) or (n_cells, 3)
        Spatial coordinates of individual cells or spots.
    cell_types : sequence of str or int
        Cell-type label for each cell/spot (length n_cells).
    graph_method : str, optional
        Spatial adjacency graph method ('delaunay', 'knn', or 'radius'; default: 'delaunay').
    k : int, optional
        Number of nearest neighbors when graph_method='knn' (default: 6).
    radius : float, optional
        Distance threshold when graph_method='radius' (default: None).
    n_permutations : int, optional
        Number of label permutations for null expectation and z-scores (default: 200).
    seed : int, optional
        Random seed for deterministic permutation testing (default: 42).
    output_file : str, optional
        Optional path to save pairwise enrichment statistics as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing observed vs. expected neighbor counts, enrichment z-scores, and FDR q-values.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    labels = [str(ct) for ct in cell_types]
    if len(labels) != n:
        raise ValueError(f"len(cell_types) ({len(labels)}) must match number of coordinates ({n})")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    W = _build_spatial_weights(coords, method=graph_method, k=k, radius=radius, row_standardize=False)
    # Symmetrize adjacency so undirected neighbor edges are counted consistently
    A = ((W + W.T) > 0).astype(np.float64).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    coo = A.tocoo()
    mask = coo.row < coo.col
    u_idx = coo.row[mask]
    v_idx = coo.col[mask]
    n_edges = int(u_idx.size)
    if n_edges == 0:
        raise ValueError("Spatial adjacency graph contains zero edges; adjust graph_method, k, or radius")

    unique_types = sorted(set(labels))
    type_to_int = {t: i for i, t in enumerate(unique_types)}
    n_types = len(unique_types)
    encoded = np.asarray([type_to_int[t] for t in labels], dtype=np.int64)

    def _pair_counts(enc: np.ndarray) -> np.ndarray:
        a = enc[u_idx]
        b = enc[v_idx]
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        mat = np.zeros((n_types, n_types), dtype=np.float64)
        np.add.at(mat, (lo, hi), 1.0)
        return mat

    obs_counts = _pair_counts(encoded)

    rng = np.random.default_rng(seed)
    perm_counts = np.zeros((n_permutations, n_types, n_types), dtype=np.float64)
    for p_idx in range(n_permutations):
        perm_enc = encoded[rng.permutation(n)]
        perm_counts[p_idx] = _pair_counts(perm_enc)

    mean_perm = np.mean(perm_counts, axis=0)
    std_perm = np.std(perm_counts, axis=0, ddof=1)

    rows: list[dict[str, Any]] = []
    p_list: list[float] = []
    for i in range(n_types):
        for j in range(i, n_types):
            obs = float(obs_counts[i, j])
            mu = float(mean_perm[i, j])
            sd = float(std_perm[i, j])
            z_val = (obs - mu) / sd if sd > 1e-12 else 0.0
            dev = abs(obs - mu)
            extreme = int(np.sum(np.abs(perm_counts[:, i, j] - mu) >= dev - 1e-12))
            p_val = (extreme + 1.0) / (n_permutations + 1.0)
            p_list.append(p_val)
            rows.append(
                {
                    "cell_type_a": unique_types[i],
                    "cell_type_b": unique_types[j],
                    "observed_edges": int(obs),
                    "expected_edges": mu,
                    "enrichment_z": z_val,
                    "p_value": p_val,
                    "q_value_fdr": 1.0,
                }
            )

    q_vals = _benjamini_hochberg(np.asarray(p_list, dtype=np.float64))
    for row, q in zip(rows, q_vals, strict=True):
        row["q_value_fdr"] = float(q)

    rows.sort(key=lambda r: r["enrichment_z"], reverse=True)
    if output_file is not None:
        _write_csv(
            output_file,
            [
                "cell_type_a",
                "cell_type_b",
                "observed_edges",
                "expected_edges",
                "enrichment_z",
                "p_value",
                "q_value_fdr",
            ],
            rows,
        )

    lines = [
        "# Spatial Neighborhood Enrichment Analysis Log",
        f"- Cells: {n}, Cell types: {n_types} ({', '.join(unique_types)})",
        f"- Spatial graph: method={graph_method}, undirected edges={n_edges}, permutations={n_permutations} (seed={seed})",
        "",
        "## Pairwise Enrichment Results (ranked by enrichment z-score)",
    ]
    for r in rows:
        direction = "enriched" if r["enrichment_z"] > 0 else "depleted"
        lines.append(
            f"- ({r['cell_type_a']}, {r['cell_type_b']}): obs={r['observed_edges']}, "
            f"exp={r['expected_edges']:.2f}, z={r['enrichment_z']:.3f} ({direction}), "
            f"p={r['p_value']:.4g}, FDR q={r['q_value_fdr']:.4g}"
        )
    if output_file is not None:
        lines.append(f"\nPairwise enrichment table saved to: {output_file}")
    return "\n".join(lines)


def compute_ripleys_k_and_l_functions(
    coordinates,
    radii=None,
    n_radii=15,
    n_simulations=49,
    seed=42,
    output_file=None,
):
    """Compute Ripley's K(r), Besag's L(r) - r, and pair-correlation g(r) with CSR Monte Carlo envelopes.

    Evaluates multi-scale spatial point-pattern clustering versus dispersion on a 2D tissue section
    with translation edge correction.

    Parameters
    ----------
    coordinates : array-like of shape (n_points, 2)
        2D spatial coordinates of points (e.g., cell centroids or transcript locations).
    radii : sequence of float, optional
        Explicit radii at which to evaluate K(r) and L(r). If None, linearly spaced up to 25% of
        the shorter bounding-box side.
    n_radii : int, optional
        Number of radii to generate when radii is None (default: 15).
    n_simulations : int, optional
        Number of Complete Spatial Randomness (CSR) Monte Carlo simulations for 95% envelope (default: 49).
    seed : int, optional
        Random seed for CSR envelope simulations (default: 42).
    output_file : str, optional
        Optional path to save multi-scale Ripley curve results as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing Ripley's K(r), L(r)-r, g(r), CSR envelopes, and pattern classification.

    """
    coords = _validate_coordinates(coordinates)
    if coords.shape[1] != 2:
        raise ValueError("Ripley's K and L point-pattern analysis requires 2D coordinates")
    n = coords.shape[0]

    min_xy = np.min(coords, axis=0)
    max_xy = np.max(coords, axis=0)
    width, height = float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])
    if width <= 0 or height <= 0:
        raise ValueError("Coordinates must span a non-degenerate 2D bounding box with positive area")
    area = width * height

    if radii is None:
        if n_radii < 2:
            raise ValueError("n_radii must be at least 2")
        r_max = 0.25 * min(width, height)
        r_grid = np.linspace(r_max / n_radii, r_max, n_radii)
    else:
        r_grid = np.asarray(radii, dtype=np.float64).ravel()
        if r_grid.size < 1 or np.any(r_grid <= 0):
            raise ValueError("radii must contain strictly positive numeric values")
        r_grid = np.sort(r_grid)

    def _ripley_k_translation(pts: np.ndarray) -> np.ndarray:
        n_pts = pts.shape[0]
        dx = np.abs(pts[:, 0:1] - pts[None, :, 0])
        dy = np.abs(pts[:, 1:2] - pts[None, :, 1])
        dists = np.hypot(dx, dy)
        # Translation edge-correction weights for off-diagonal pairs
        overlap = np.maximum((width - dx) * (height - dy), 1e-12)
        weights = area / overlap
        np.fill_diagonal(weights, 0.0)
        np.fill_diagonal(dists, np.inf)

        k_vals = np.empty(r_grid.size, dtype=np.float64)
        norm = area / (n_pts * (n_pts - 1.0))
        for idx, r in enumerate(r_grid):
            k_vals[idx] = norm * float(np.sum(weights[dists <= r]))
        return k_vals

    k_obs = _ripley_k_translation(coords)
    l_obs = np.sqrt(np.maximum(k_obs, 0.0) / math.pi)
    h_obs = l_obs - r_grid

    # Pair-correlation function g(r) = (1 / (2*pi*r)) * dK/dr
    if r_grid.size >= 2:
        dk_dr = np.gradient(k_obs, r_grid)
        g_obs = dk_dr / (2.0 * math.pi * r_grid)
    else:
        g_obs = np.array([k_obs[0] / (math.pi * r_grid[0] * r_grid[0])], dtype=np.float64)

    rng = np.random.default_rng(seed)
    h_sims = np.zeros((max(n_simulations, 1), r_grid.size), dtype=np.float64)
    if n_simulations > 0:
        for s in range(n_simulations):
            sim_pts = np.column_stack(
                [
                    rng.uniform(min_xy[0], max_xy[0], size=n),
                    rng.uniform(min_xy[1], max_xy[1], size=n),
                ]
            )
            k_sim = _ripley_k_translation(sim_pts)
            h_sims[s] = np.sqrt(np.maximum(k_sim, 0.0) / math.pi) - r_grid
        env_lo = np.percentile(h_sims, 2.5, axis=0)
        env_hi = np.percentile(h_sims, 97.5, axis=0)
    else:
        env_lo = np.zeros_like(r_grid)
        env_hi = np.zeros_like(r_grid)

    above = int(np.sum(h_obs > env_hi))
    below = int(np.sum(h_obs < env_lo))
    peak_idx = int(np.argmax(np.abs(h_obs)))
    if above > below and float(np.mean(h_obs)) > 0:
        pattern = "clustered"
    elif below > above and float(np.mean(h_obs)) < 0:
        pattern = "regular/dispersed"
    else:
        pattern = "random/CSR"

    rows = []
    for idx in range(r_grid.size):
        rows.append(
            {
                "radius": float(r_grid[idx]),
                "ripley_k": float(k_obs[idx]),
                "besag_l_minus_r": float(h_obs[idx]),
                "pair_corr_g": float(g_obs[idx]),
                "csr_env_low": float(env_lo[idx]),
                "csr_env_high": float(env_hi[idx]),
            }
        )

    if output_file is not None:
        _write_csv(
            output_file,
            ["radius", "ripley_k", "besag_l_minus_r", "pair_corr_g", "csr_env_low", "csr_env_high"],
            rows,
        )

    lines = [
        "# Spatial Point-Pattern Analysis Log (Ripley's K & Besag's L)",
        f"- Points: {n}, Bounding box: {width:.3f} x {height:.3f} (area={area:.3f}, density={n / area:.4f})",
        f"- Radii evaluated: {r_grid.size} in [{r_grid[0]:.4f}, {r_grid[-1]:.4f}], CSR simulations: {n_simulations} (seed={seed})",
        f"- Overall spatial pattern classification: {pattern}",
        f"- Peak |L(r)-r| = {h_obs[peak_idx]:+.4f} at r = {r_grid[peak_idx]:.4f} "
        f"(radii above CSR upper envelope: {above}, below lower envelope: {below})",
        "",
        "## Multi-Scale Ripley Statistics",
    ]
    for r in rows:
        lines.append(
            f"- r={r['radius']:.4f}: K(r)={r['ripley_k']:.4f}, L(r)-r={r['besag_l_minus_r']:+.4f}, "
            f"g(r)={r['pair_corr_g']:.3f}, CSR 95%=[{r['csr_env_low']:+.4f}, {r['csr_env_high']:+.4f}]"
        )
    if output_file is not None:
        lines.append(f"\nRipley statistics saved to: {output_file}")
    return "\n".join(lines)


def quantify_tissue_niche_diversity(
    coordinates,
    cell_types,
    neighborhood_method="knn",
    k=10,
    radius=None,
    output_file=None,
):
    """Quantify local cellular microenvironment diversity (Shannon entropy, Simpson index, Pielou evenness).

    Parameters
    ----------
    coordinates : array-like of shape (n_cells, 2) or (n_cells, 3)
        Spatial coordinates of individual cells.
    cell_types : sequence of str or int
        Cell-type label for each cell.
    neighborhood_method : str, optional
        Neighborhood definition ('knn' or 'radius'; default: 'knn').
    k : int, optional
        Number of nearest neighbors when neighborhood_method='knn' (default: 10).
    radius : float, optional
        Neighborhood radius when neighborhood_method='radius' (default: None).
    output_file : str, optional
        Optional path to save per-cell diversity metrics as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing global and per-cell-type niche diversity statistics.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    labels = [str(ct) for ct in cell_types]
    if len(labels) != n:
        raise ValueError(f"len(cell_types) ({len(labels)}) must match number of coordinates ({n})")

    method_norm = neighborhood_method.lower()
    tree = spatial.cKDTree(coords)
    if method_norm == "knn":
        if k < 1 or k >= n:
            raise ValueError(f"k must satisfy 1 <= k < n_cells ({n}), got k={k}")
        _, nbr_indices = tree.query(coords, k=k + 1)
        neighborhoods = [nbr_indices[i].tolist() for i in range(n)]
    elif method_norm == "radius":
        if radius is None or radius <= 0:
            raise ValueError("radius must be positive when neighborhood_method='radius'")
        neighborhoods = tree.query_ball_point(coords, r=float(radius))
    else:
        raise ValueError("neighborhood_method must be 'knn' or 'radius'")

    unique_types = sorted(set(labels))
    n_types = len(unique_types)
    type_to_int = {t: idx for idx, t in enumerate(unique_types)}
    encoded = np.asarray([type_to_int[t] for t in labels], dtype=np.int64)
    max_entropy = math.log(n_types) if n_types > 1 else 0.0

    shannon = np.zeros(n, dtype=np.float64)
    simpson = np.zeros(n, dtype=np.float64)
    evenness = np.zeros(n, dtype=np.float64)
    nbr_sizes = np.zeros(n, dtype=np.int64)

    rows = []
    for i, nbrs in enumerate(neighborhoods):
        nbr_arr = np.asarray(nbrs, dtype=np.int64)
        if nbr_arr.size == 0:
            nbr_arr = np.array([i], dtype=np.int64)
        counts = np.bincount(encoded[nbr_arr], minlength=n_types).astype(np.float64)
        probs = counts / counts.sum()
        nz = probs[probs > 0]
        h_val = float(-np.sum(nz * np.log(nz)))
        d_val = float(1.0 - np.sum(probs * probs))
        e_val = h_val / max_entropy if max_entropy > 0 else 0.0
        shannon[i] = h_val
        simpson[i] = d_val
        evenness[i] = e_val
        nbr_sizes[i] = nbr_arr.size
        rows.append(
            {
                "cell_index": i,
                "cell_type": labels[i],
                "neighborhood_size": int(nbr_arr.size),
                "shannon_entropy": h_val,
                "simpson_diversity": d_val,
                "pielou_evenness": e_val,
                "effective_types": math.exp(h_val),
            }
        )

    if output_file is not None:
        _write_csv(
            output_file,
            [
                "cell_index",
                "cell_type",
                "neighborhood_size",
                "shannon_entropy",
                "simpson_diversity",
                "pielou_evenness",
                "effective_types",
            ],
            rows,
        )

    global_counts = np.bincount(encoded, minlength=n_types).astype(np.float64)
    global_probs = global_counts / n
    global_shannon = float(-np.sum(global_probs[global_probs > 0] * np.log(global_probs[global_probs > 0])))

    lines = [
        "# Tissue Niche Diversity Analysis Log",
        f"- Cells: {n}, Distinct cell types: {n_types}, Neighborhood method: {neighborhood_method}",
        f"- Mean neighborhood size: {float(np.mean(nbr_sizes)):.2f}",
        f"- Global tissue Shannon entropy: {global_shannon:.4f} (max={max_entropy:.4f})",
        f"- Local niche mean Shannon entropy: {float(np.mean(shannon)):.4f} ± {float(np.std(shannon)):.4f}",
        f"- Local niche mean Simpson diversity: {float(np.mean(simpson)):.4f} ± {float(np.std(simpson)):.4f}",
        f"- Local niche mean Pielou evenness: {float(np.mean(evenness)):.4f}",
        "",
        "## Per-Cell-Type Microenvironment Diversity Summary",
    ]
    for t_idx, ct in enumerate(unique_types):
        mask = encoded == t_idx
        lines.append(
            f"- {ct} (n={int(np.sum(mask))}): mean Shannon={float(np.mean(shannon[mask])):.4f}, "
            f"mean Simpson={float(np.mean(simpson[mask])):.4f}, mean evenness={float(np.mean(evenness[mask])):.4f}"
        )
    if output_file is not None:
        lines.append(f"\nPer-cell niche diversity metrics saved to: {output_file}")
    return "\n".join(lines)


def compute_spatial_ligand_receptor_signaling(
    coordinates,
    expression_matrix,
    gene_names,
    lr_pairs,
    weight_method="knn",
    k=6,
    radius=None,
    sigma=None,
    n_permutations=199,
    seed=42,
    output_file=None,
):
    """Score spatially constrained ligand-receptor cell-cell communication across a tissue graph.

    For each directed ligand-receptor pair (L, R), computes the spatially weighted sender-receiver
    interaction score S_{L->R} = (1 / S0) * sum_{i,j} w_{ij} * x_{i,L} * x_{j,R} with spatial
    permutation significance testing and Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    coordinates : array-like of shape (n_spots, 2) or (n_spots, 3)
        Spatial coordinates of cells or spots.
    expression_matrix : array-like of shape (n_spots, n_genes)
        Non-negative expression matrix (spots x genes).
    gene_names : list of str
        Gene names corresponding to columns of expression_matrix.
    lr_pairs : list of tuple of (str, str)
        List of (ligand_gene, receptor_gene) pairs to evaluate.
    weight_method : str, optional
        Spatial interaction graph method ('knn', 'radius', 'gaussian', or 'delaunay'; default: 'knn').
    k : int, optional
        Number of nearest neighbors for 'knn' or 'gaussian' (default: 6).
    radius : float, optional
        Interaction radius for 'radius' weights (default: None).
    sigma : float, optional
        Gaussian distance decay length scale (default: None).
    n_permutations : int, optional
        Number of spatial permutations for one-sided p-value estimation (default: 199).
    seed : int, optional
        Random seed for deterministic permutation testing (default: 42).
    output_file : str, optional
        Optional path to save ligand-receptor scores as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing spatially weighted signaling scores, z-scores, p-values, and FDR q-values.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    expr, names = _validate_expression(expression_matrix, n, gene_names)
    if not lr_pairs:
        raise ValueError("lr_pairs must contain at least one (ligand, receptor) pair")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    gene_to_idx = {g: idx for idx, g in enumerate(names)}
    validated_pairs: list[tuple[str, str, int, int]] = []
    for pair in lr_pairs:
        if len(pair) != 2:
            raise ValueError(f"Each entry in lr_pairs must be a 2-tuple (ligand, receptor), got {pair}")
        lig, rec = str(pair[0]), str(pair[1])
        if lig not in gene_to_idx or rec not in gene_to_idx:
            raise ValueError(f"Ligand-receptor pair ({lig}, {rec}) contains genes not found in gene_names")
        validated_pairs.append((lig, rec, gene_to_idx[lig], gene_to_idx[rec]))

    W = _build_spatial_weights(coords, method=weight_method, k=k, radius=radius, sigma=sigma, row_standardize=True)
    s0 = float(W.sum())
    if s0 <= 0:
        raise ValueError("Spatial weight matrix has zero total weight; adjust k or radius")
    W_coo = W.tocoo()

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n) for _ in range(n_permutations)]

    rows: list[dict[str, Any]] = []
    p_vals: list[float] = []

    for lig, rec, l_idx, r_idx in validated_pairs:
        x_l = expr[:, l_idx]
        x_r = expr[:, r_idx]
        obs_score = float(np.dot(x_l, W.dot(x_r))) / s0

        active_edges = int(np.sum((x_l[W_coo.row] > 0) & (x_r[W_coo.col] > 0)))
        active_frac = active_edges / float(W.nnz) if W.nnz > 0 else 0.0

        null_scores = np.empty(n_permutations, dtype=np.float64)
        for p_idx, perm in enumerate(perms):
            # Permute receptor spatial positions relative to ligand positions to test spatial coupling
            x_r_perm = x_r[perm]
            null_scores[p_idx] = float(np.dot(x_l, W.dot(x_r_perm))) / s0

        null_mean = float(np.mean(null_scores))
        null_std = float(np.std(null_scores, ddof=1))
        z_score = (obs_score - null_mean) / null_std if null_std > 1e-12 else 0.0
        p_val = (int(np.sum(null_scores >= obs_score - 1e-12)) + 1.0) / (n_permutations + 1.0)
        p_vals.append(p_val)

        rows.append(
            {
                "ligand": lig,
                "receptor": rec,
                "signaling_score": obs_score,
                "null_mean": null_mean,
                "z_score": z_score,
                "active_edge_fraction": active_frac,
                "p_value": p_val,
                "q_value_fdr": 1.0,
            }
        )

    q_vals = _benjamini_hochberg(np.asarray(p_vals, dtype=np.float64))
    for row, q in zip(rows, q_vals, strict=True):
        row["q_value_fdr"] = float(q)

    rows.sort(key=lambda r: r["z_score"], reverse=True)
    if output_file is not None:
        _write_csv(
            output_file,
            [
                "ligand",
                "receptor",
                "signaling_score",
                "null_mean",
                "z_score",
                "active_edge_fraction",
                "p_value",
                "q_value_fdr",
            ],
            rows,
        )

    n_sig = sum(1 for r in rows if r["q_value_fdr"] < 0.05)
    lines = [
        "# Spatial Ligand-Receptor Cell-Cell Communication Log",
        f"- Spots/cells: {n}, L-R pairs evaluated: {len(rows)}, Weight method: {weight_method} (edges={W.nnz})",
        f"- Permutations: {n_permutations} (seed={seed}), Significant pairs (FDR < 0.05): {n_sig}/{len(rows)}",
        "",
        "## Ranked Ligand-Receptor Interactions",
    ]
    for r in rows:
        lines.append(
            f"- {r['ligand']} -> {r['receptor']}: score={r['signaling_score']:.4f} (null={r['null_mean']:.4f}), "
            f"z={r['z_score']:.3f}, active_edges={100.0 * r['active_edge_fraction']:.1f}%, "
            f"p={r['p_value']:.4g}, FDR q={r['q_value_fdr']:.4g}"
        )
    if output_file is not None:
        lines.append(f"\nSignaling table saved to: {output_file}")
    return "\n".join(lines)


def analyze_spatial_tissue_boundary_gradient(
    coordinates,
    expression_matrix,
    region_labels,
    target_region,
    gene_names=None,
    n_bins=5,
    output_file=None,
):
    """Profile gene expression gradients as a function of Euclidean distance from a target tissue region boundary.

    Computes exact nearest-neighbor distances from all non-target cells to the target region (e.g.,
    tumor core or anatomical landmark), evaluates Spearman rank correlations and linear slopes, and
    summarizes expression across concentric distance bins.

    Parameters
    ----------
    coordinates : array-like of shape (n_cells, 2) or (n_cells, 3)
        Spatial coordinates of cells or spots.
    expression_matrix : array-like of shape (n_cells,) or (n_cells, n_genes)
        Expression measurements across cells.
    region_labels : sequence of str or int
        Anatomical or tissue region label for each cell.
    target_region : str or int
        Label of the reference region from whose boundary distances are measured.
    gene_names : list of str, optional
        Names of genes corresponding to columns of expression_matrix.
    n_bins : int, optional
        Number of concentric distance bins for gradient profiling (default: 5).
    output_file : str, optional
        Optional path to save per-gene gradient statistics as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing distance statistics, Spearman correlations, linear slopes, and bin profiles.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    expr, names = _validate_expression(expression_matrix, n, gene_names)
    reg = [str(r) for r in region_labels]
    if len(reg) != n:
        raise ValueError(f"len(region_labels) ({len(reg)}) must match number of coordinates ({n})")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")

    target_str = str(target_region)
    target_mask = np.asarray([r == target_str for r in reg], dtype=bool)
    non_target_mask = ~target_mask
    n_target = int(np.sum(target_mask))
    n_outer = int(np.sum(non_target_mask))
    if n_target == 0:
        raise ValueError(f"target_region '{target_str}' not found in region_labels")
    if n_outer < 3:
        raise ValueError(f"At least 3 non-target cells are required to measure boundary gradients, found {n_outer}")

    tree = spatial.cKDTree(coords[target_mask])
    dists, _ = tree.query(coords[non_target_mask], k=1)
    outer_expr = expr[non_target_mask]

    bin_edges = np.quantile(dists, np.linspace(0.0, 1.0, n_bins + 1))
    bin_edges[0] -= 1e-9
    bin_edges[-1] += 1e-9

    rows: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for g_idx, g_name in enumerate(names):
        y = outer_expr[:, g_idx]
        if float(np.std(y)) <= 1e-15 or float(np.std(dists)) <= 1e-15:
            rho, p_val, slope = 0.0, 1.0, 0.0
        else:
            sp = stats.spearmanr(dists, y)
            rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
            p_val = float(sp.pvalue) if np.isfinite(sp.pvalue) else 1.0
            slope = float(np.cov(dists, y, ddof=0)[0, 1] / np.var(dists))

        bin_means = []
        for b in range(n_bins):
            b_mask = (dists > bin_edges[b]) & (dists <= bin_edges[b + 1])
            bin_means.append(float(np.mean(y[b_mask])) if np.any(b_mask) else float("nan"))

        p_vals.append(p_val)
        rows.append(
            {
                "gene": g_name,
                "spearman_rho": rho,
                "linear_slope": slope,
                "near_bin_mean": bin_means[0],
                "far_bin_mean": bin_means[-1],
                "p_value": p_val,
                "q_value_fdr": 1.0,
                "bin_means": bin_means,
            }
        )

    q_vals = _benjamini_hochberg(np.asarray(p_vals, dtype=np.float64))
    for row, q in zip(rows, q_vals, strict=True):
        row["q_value_fdr"] = float(q)

    rows.sort(key=lambda r: abs(r["spearman_rho"]), reverse=True)
    if output_file is not None:
        csv_rows = [{k_col: v for k_col, v in r.items() if k_col != "bin_means"} for r in rows]
        _write_csv(
            output_file,
            ["gene", "spearman_rho", "linear_slope", "near_bin_mean", "far_bin_mean", "p_value", "q_value_fdr"],
            csv_rows,
        )

    lines = [
        "# Spatial Tissue Boundary Gradient Analysis Log",
        f"- Target region: '{target_str}' (n={n_target} cells), Surrounding cells analyzed: {n_outer}",
        f"- Distance to boundary range: [{float(np.min(dists)):.4f}, {float(np.max(dists)):.4f}] "
        f"(median={float(np.median(dists)):.4f})",
        f"- Concentric quantile bins: {n_bins}",
        "",
        "## Gene Expression Gradients (ranked by |Spearman rho|)",
    ]
    for r in rows:
        trend = "increasing away from boundary" if r["spearman_rho"] > 0 else "enriched near boundary"
        lines.append(
            f"- {r['gene']}: rho={r['spearman_rho']:+.4f} ({trend}), slope={r['linear_slope']:+.4f}/unit, "
            f"near_mean={r['near_bin_mean']:.3f} -> far_mean={r['far_bin_mean']:.3f}, "
            f"p={r['p_value']:.4g}, FDR q={r['q_value_fdr']:.4g}"
        )
    if output_file is not None:
        lines.append(f"\nBoundary gradient results saved to: {output_file}")
    return "\n".join(lines)


def _deterministic_kmeans(features: np.ndarray, n_clusters: int, seed: int = 42, max_iter: int = 100) -> np.ndarray:
    """Run deterministic k-means++ clustering in pure NumPy."""
    n = features.shape[0]
    rng = np.random.default_rng(seed)
    centers = np.empty((n_clusters, features.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = features[first_idx]

    sq_dists = np.sum((features - centers[0]) ** 2, axis=1)
    for c in range(1, n_clusters):
        total = float(np.sum(sq_dists))
        if total <= 1e-15:
            next_idx = int(rng.integers(0, n))
        else:
            probs = sq_dists / total
            next_idx = int(rng.choice(n, p=probs))
        centers[c] = features[next_idx]
        new_sq = np.sum((features - centers[c]) ** 2, axis=1)
        sq_dists = np.minimum(sq_dists, new_sq)

    labels = np.zeros(n, dtype=np.int64)
    for _ in range(max_iter):
        # Assign each point to nearest center
        dmat = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dmat, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(n_clusters):
            members = features[labels == c]
            if members.shape[0] > 0:
                centers[c] = np.mean(members, axis=0)
    return labels


def _mean_silhouette_score(features: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean silhouette score in pure NumPy/SciPy."""
    unique_labels = np.unique(labels)
    if unique_labels.size < 2 or unique_labels.size >= features.shape[0]:
        return 0.0
    dmat = spatial.distance.cdist(features, features, metric="euclidean")
    n = features.shape[0]
    sil = np.zeros(n, dtype=np.float64)
    for i in range(n):
        own = labels == labels[i]
        own_count = int(np.sum(own))
        if own_count <= 1:
            sil[i] = 0.0
            continue
        a_i = float(np.sum(dmat[i, own])) / (own_count - 1.0)
        b_i = float("inf")
        for lbl in unique_labels:
            if lbl == labels[i]:
                continue
            other = labels == lbl
            b_i = min(b_i, float(np.mean(dmat[i, other])))
        denom = max(a_i, b_i)
        sil[i] = (b_i - a_i) / denom if denom > 1e-15 else 0.0
    return float(np.mean(sil))


def segment_spatial_tissue_domains(
    coordinates,
    expression_matrix,
    n_domains=4,
    spatial_weight=0.5,
    k=8,
    n_pcs=10,
    seed=42,
    output_file=None,
):
    """Segment spatial transcriptomics spots into coherent tissue domains via spatially smoothed PCA + k-means++.

    Parameters
    ----------
    coordinates : array-like of shape (n_spots, 2) or (n_spots, 3)
        Spatial coordinates of spots or cells.
    expression_matrix : array-like of shape (n_spots, n_genes)
        Expression matrix (spots x genes).
    n_domains : int, optional
        Number of spatial tissue domains to identify (default: 4).
    spatial_weight : float, optional
        Spatial neighborhood smoothing weight alpha in [0.0, 1.0] (default: 0.5).
    k : int, optional
        Number of spatial nearest neighbors for smoothing and coherence scoring (default: 8).
    n_pcs : int, optional
        Maximum number of principal components to retain before smoothing (default: 10).
    seed : int, optional
        Random seed for deterministic k-means++ initialization (default: 42).
    output_file : str, optional
        Optional path to save per-spot domain assignments as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing domain sizes, spatial coherence, silhouette score, and centroids.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    expr, _ = _validate_expression(expression_matrix, n)
    if n_domains < 2 or n_domains > n:
        raise ValueError(f"n_domains must satisfy 2 <= n_domains <= n_spots ({n}), got {n_domains}")
    if not (0.0 <= spatial_weight <= 1.0):
        raise ValueError(f"spatial_weight must be in [0.0, 1.0], got {spatial_weight}")

    # Standardize features per gene
    mean = np.mean(expr, axis=0)
    std = np.std(expr, axis=0)
    std_safe = np.where(std > 1e-12, std, 1.0)
    z_expr = (expr - mean) / std_safe

    # PCA via SVD
    u, s, _ = np.linalg.svd(z_expr, full_matrices=False)
    n_comp = min(max(int(n_pcs), 1), u.shape[1])
    pcs = u[:, :n_comp] * s[:n_comp]

    # Spatial smoothing on k-NN graph
    k_eff = min(max(int(k), 1), n - 1)
    W = _build_spatial_weights(coords, method="knn", k=k_eff, row_standardize=True)
    smoothed = (1.0 - spatial_weight) * pcs + spatial_weight * W.dot(pcs)

    labels = _deterministic_kmeans(smoothed, n_clusters=n_domains, seed=seed)

    # Spatial coherence: fraction of k-NN neighbors sharing the same domain
    tree = spatial.cKDTree(coords)
    _, nbrs = tree.query(coords, k=k_eff + 1)
    same_fracs = []
    for i in range(n):
        n_idx = nbrs[i, 1:]
        same_fracs.append(float(np.mean(labels[n_idx] == labels[i])))
    spatial_coherence = float(np.mean(same_fracs))
    sil_score = _mean_silhouette_score(smoothed, labels)

    if output_file is not None:
        rows = [
            {
                "spot_index": i,
                "x": float(coords[i, 0]),
                "y": float(coords[i, 1]),
                "domain_id": int(labels[i]),
                "local_coherence": float(same_fracs[i]),
            }
            for i in range(n)
        ]
        _write_csv(output_file, ["spot_index", "x", "y", "domain_id", "local_coherence"], rows)

    lines = [
        "# Spatial Tissue Domain Segmentation Log",
        f"- Spots: {n}, Genes: {expr.shape[1]}, Retained PCs: {n_comp}",
        f"- Parameters: n_domains={n_domains}, spatial_weight={spatial_weight}, k={k_eff}, seed={seed}",
        f"- Spatial coherence (same-domain k-NN fraction): {spatial_coherence:.4f}",
        f"- Mean silhouette score (smoothed feature space): {sil_score:.4f}",
        "",
        "## Identified Spatial Domains",
    ]
    for d in range(n_domains):
        d_mask = labels == d
        cnt = int(np.sum(d_mask))
        if cnt > 0:
            centroid = np.mean(coords[d_mask], axis=0)
            coh_d = float(np.mean(np.asarray(same_fracs)[d_mask]))
            coord_str = ", ".join(f"{c:.2f}" for c in centroid)
            lines.append(
                f"- Domain {d}: {cnt} spots ({100.0 * cnt / n:.1f}%), centroid=({coord_str}), coherence={coh_d:.3f}"
            )
        else:
            lines.append(f"- Domain {d}: 0 spots (0.0%)")
    if output_file is not None:
        lines.append(f"\nDomain assignments saved to: {output_file}")
    return "\n".join(lines)


def quantify_spatial_colocalization_crosscorr(
    coordinates,
    expression_matrix,
    gene_names,
    gene_pairs=None,
    weight_method="knn",
    k=6,
    radius=None,
    n_permutations=199,
    seed=42,
    output_file=None,
):
    """Quantify bivariate spatial colocalization using Lee's L statistic and aspatial Pearson correlation.

    Lee's L combines spatial autocorrelation smoothing with bivariate cross-correlation to distinguish
    spatially structured co-expression/juxtacrine colocalization from aspatial cell-level correlation.

    Parameters
    ----------
    coordinates : array-like of shape (n_spots, 2) or (n_spots, 3)
        Spatial coordinates of spots or cells.
    expression_matrix : array-like of shape (n_spots, n_genes)
        Expression matrix across spots/cells.
    gene_names : list of str
        Names of genes/markers corresponding to columns of expression_matrix.
    gene_pairs : list of tuple of (str, str), optional
        Specific gene pairs to test. If None, evaluates all unique unordered pairs.
    weight_method : str, optional
        Spatial weight graph method ('knn', 'radius', 'gaussian', or 'delaunay'; default: 'knn').
    k : int, optional
        Number of nearest neighbors when weight_method is 'knn' or 'gaussian' (default: 6).
    radius : float, optional
        Distance radius when weight_method='radius' (default: None).
    n_permutations : int, optional
        Number of spatial permutations for empirical two-sided p-values (default: 199).
    seed : int, optional
        Random seed for deterministic permutations (default: 42).
    output_file : str, optional
        Optional path to save bivariate colocalization table as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing Lee's L, aspatial Pearson r, permutation p-values, and FDR q-values.

    """
    coords = _validate_coordinates(coordinates)
    n = coords.shape[0]
    expr, names = _validate_expression(expression_matrix, n, gene_names)
    if len(names) < 2:
        raise ValueError("At least 2 genes are required for bivariate colocalization analysis")
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    gene_to_idx = {g: i for i, g in enumerate(names)}
    if gene_pairs is None:
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    else:
        pairs = [(str(a), str(b)) for a, b in gene_pairs]
        for a, b in pairs:
            if a not in gene_to_idx or b not in gene_to_idx:
                raise ValueError(f"Gene pair ({a}, {b}) contains genes not present in gene_names")
    if not pairs:
        raise ValueError("No valid gene pairs provided")

    # Lee's L uses row-standardized spatial weights V (including self or neighbors;
    # standard spatial lag V = row-standardized W)
    V = _build_spatial_weights(coords, method=weight_method, k=k, radius=radius, row_standardize=True)
    v_row_sq_sum = float(np.sum(np.asarray(V.sum(axis=1)).ravel() ** 2))
    if v_row_sq_sum <= 0:
        raise ValueError("Spatial weight matrix has zero row sums; adjust k or radius")
    scale = n / v_row_sq_sum

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n) for _ in range(n_permutations)]

    rows: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for g1, g2 in pairs:
        x = expr[:, gene_to_idx[g1]]
        y = expr[:, gene_to_idx[g2]]
        zx = x - np.mean(x)
        zy = y - np.mean(y)
        nx = float(np.linalg.norm(zx))
        ny = float(np.linalg.norm(zy))

        if nx <= 1e-15 or ny <= 1e-15:
            lee_l = 0.0
            pearson_r = 0.0
            p_val = 1.0
        else:
            vx = V.dot(zx)
            vy = V.dot(zy)
            lee_l = scale * float(np.dot(vx, vy)) / (nx * ny)
            pearson_r = float(np.dot(zx, zy)) / (nx * ny)
            extreme = 0
            for perm in perms:
                vy_p = V.dot(zy[perm])
                l_p = scale * float(np.dot(vx, vy_p)) / (nx * ny)
                if abs(l_p) >= abs(lee_l) - 1e-12:
                    extreme += 1
            p_val = (extreme + 1.0) / (n_permutations + 1.0)

        p_vals.append(p_val)
        rows.append(
            {
                "gene_1": g1,
                "gene_2": g2,
                "lees_l": lee_l,
                "pearson_r": pearson_r,
                "p_value": p_val,
                "q_value_fdr": 1.0,
            }
        )

    q_vals = _benjamini_hochberg(np.asarray(p_vals, dtype=np.float64))
    for row, q in zip(rows, q_vals, strict=True):
        row["q_value_fdr"] = float(q)

    rows.sort(key=lambda r: abs(r["lees_l"]), reverse=True)
    if output_file is not None:
        _write_csv(output_file, ["gene_1", "gene_2", "lees_l", "pearson_r", "p_value", "q_value_fdr"], rows)

    lines = [
        "# Spatial Bivariate Colocalization Log (Lee's L & Pearson r)",
        f"- Spots/cells: {n}, Gene pairs tested: {len(rows)}, Weight method: {weight_method} (edges={V.nnz})",
        f"- Permutations: {n_permutations} (seed={seed})",
        "",
        "## Pairwise Colocalization Results (ranked by |Lee's L|)",
    ]
    for r in rows:
        rel = "colocalized" if r["lees_l"] > 0 else "spatially segregated"
        lines.append(
            f"- ({r['gene_1']}, {r['gene_2']}): Lee's L={r['lees_l']:+.4f} ({rel}), "
            f"Pearson r={r['pearson_r']:+.4f}, p={r['p_value']:.4g}, FDR q={r['q_value_fdr']:.4g}"
        )
    if output_file is not None:
        lines.append(f"\nColocalization results saved to: {output_file}")
    return "\n".join(lines)


def evaluate_spatial_expression_deconvolution_nnls(
    spot_expression,
    reference_signatures,
    cell_type_names=None,
    gene_names=None,
    normalize_proportions=True,
    output_file=None,
):
    """Deconvolve multi-cellular spatial transcriptomics spots into cell-type proportions via NNLS.

    Solves min_{w >= 0} ||S w - y_i||_2^2 per spot using SciPy non-negative least squares,
    where S is the (n_genes, n_cell_types) single-cell reference signature matrix and y_i is
    the expression profile of spot i.

    Parameters
    ----------
    spot_expression : array-like of shape (n_spots, n_genes)
        Spatial spot expression matrix.
    reference_signatures : array-like of shape (n_genes, n_cell_types)
        Reference cell-type signature matrix (mean expression per gene and cell type).
    cell_type_names : list of str, optional
        Names of the reference cell types (length n_cell_types).
    gene_names : list of str, optional
        Names of the shared marker genes (length n_genes).
    normalize_proportions : bool, optional
        Whether to normalize non-negative weights per spot to sum to 1 (default: True).
    output_file : str, optional
        Optional path to save per-spot deconvolved proportions and fit diagnostics as CSV (default: None).

    Returns
    -------
    str
        Research log summarizing per-cell-type tissue abundances, dominant spot counts, and reconstruction fit.

    """
    spots = np.asarray(spot_expression, dtype=np.float64)
    sig = np.asarray(reference_signatures, dtype=np.float64)
    if spots.ndim != 2:
        raise ValueError(f"spot_expression must be 2D (n_spots, n_genes), got shape {spots.shape}")
    if sig.ndim != 2:
        raise ValueError(f"reference_signatures must be 2D (n_genes, n_cell_types), got shape {sig.shape}")
    n_spots, n_genes = spots.shape
    if sig.shape[0] != n_genes:
        raise ValueError(
            f"Number of genes in reference_signatures ({sig.shape[0]}) must match spot_expression ({n_genes})"
        )
    n_types = sig.shape[1]
    if n_spots == 0 or n_genes == 0 or n_types == 0:
        raise ValueError("spot_expression and reference_signatures must be non-empty")
    if not (np.all(np.isfinite(spots)) and np.all(np.isfinite(sig))):
        raise ValueError("Inputs must contain only finite numeric values")
    if gene_names is not None and len(gene_names) != n_genes:
        raise ValueError(f"len(gene_names) ({len(gene_names)}) must match n_genes ({n_genes})")

    if cell_type_names is None:
        ct_names = [f"cell_type_{i}" for i in range(n_types)]
    else:
        if len(cell_type_names) != n_types:
            raise ValueError(f"len(cell_type_names) ({len(cell_type_names)}) must match n_cell_types ({n_types})")
        ct_names = [str(c) for c in cell_type_names]

    proportions = np.zeros((n_spots, n_types), dtype=np.float64)
    r2_scores = np.zeros(n_spots, dtype=np.float64)
    rmse_scores = np.zeros(n_spots, dtype=np.float64)
    dominant = []
    rows = []

    for i in range(n_spots):
        y = spots[i]
        weights, residual_norm = optimize.nnls(sig, y)
        y_hat = sig @ weights
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else (1.0 if ss_res <= 1e-15 else 0.0)
        rmse = float(residual_norm) / math.sqrt(n_genes)

        if normalize_proportions:
            w_sum = float(np.sum(weights))
            props = weights / w_sum if w_sum > 1e-15 else np.zeros_like(weights)
        else:
            props = weights

        proportions[i] = props
        r2_scores[i] = r2
        rmse_scores[i] = rmse
        dom_ct = ct_names[int(np.argmax(props))] if float(np.max(props)) > 0 else "unassigned"
        dominant.append(dom_ct)

        row: dict[str, Any] = {
            "spot_index": i,
            "dominant_cell_type": dom_ct,
            "r2": r2,
            "rmse": rmse,
        }
        for c_idx, ct in enumerate(ct_names):
            row[ct] = float(props[c_idx])
        rows.append(row)

    if output_file is not None:
        _write_csv(output_file, ["spot_index", "dominant_cell_type", "r2", "rmse", *ct_names], rows)

    lines = [
        "# Spatial Transcriptomics Spot Deconvolution Log (NNLS)",
        f"- Spots deconvolved: {n_spots}, Marker genes: {n_genes}, Reference cell types: {n_types}",
        f"- Simplex normalization: {normalize_proportions}",
        f"- Reconstruction quality: mean R²={float(np.mean(r2_scores)):.4f} "
        f"(median={float(np.median(r2_scores)):.4f}), mean RMSE={float(np.mean(rmse_scores)):.4f}",
        "",
        "## Estimated Tissue-Wide Cell-Type Abundance",
    ]
    for c_idx, ct in enumerate(ct_names):
        col = proportions[:, c_idx]
        dom_cnt = sum(1 for d in dominant if d == ct)
        lines.append(
            f"- {ct}: mean={float(np.mean(col)):.4f}, median={float(np.median(col)):.4f}, "
            f"max={float(np.max(col)):.4f}, dominant_spots={dom_cnt}/{n_spots}"
        )
    if output_file is not None:
        lines.append(f"\nPer-spot deconvolution results saved to: {output_file}")
    return "\n".join(lines)
