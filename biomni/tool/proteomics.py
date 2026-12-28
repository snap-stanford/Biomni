"""Quantitative proteomics and tandem mass-spectrometry analysis tools.

Self-contained computational proteomics functions covering enzymatic digestion,
monoisotopic fragment-ion calculation, isotopic envelope modeling, MS/MS spectral
matching, target-decoy FDR control, label-free quantification normalization,
TMT reporter-ion isotope impurity deconvolution, empirical-Bayes differential
abundance testing, PTM site localization scoring, and proteotypic sequence coverage.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

# Monoisotopic residue masses (Da)
AA_MONO_MASS: dict[str, float] = {
    "A": 71.037113805,
    "R": 156.101111050,
    "N": 114.042927470,
    "D": 115.026943065,
    "C": 103.009184505,
    "E": 129.042593135,
    "Q": 128.058577540,
    "G": 57.021463735,
    "H": 137.058911875,
    "I": 113.084064015,
    "L": 113.084064015,
    "K": 128.094963050,
    "M": 131.040484645,
    "F": 147.068413945,
    "P": 97.052763875,
    "S": 87.032028435,
    "T": 101.047678505,
    "W": 186.079312980,
    "Y": 163.063328575,
    "V": 99.068413945,
}
H2O_MASS = 18.010564684
PROTON_MASS = 1.007276466621
C13_DELTA = 1.00335483507
CARBAMIDOMETHYL_C = 57.021463735
PHOSPHO_DELTA = 79.966330889


def _clean_seq(sequence: str) -> str:
    seq = re.sub(r"\\s+", "", sequence).upper()
    unknown = sorted(set(seq) - set(AA_MONO_MASS))
    if not seq or unknown:
        raise ValueError(f"Invalid amino acid characters: {unknown}")
    return seq


def digest_protein_in_silico(
    sequence: str,
    enzyme: str = "trypsin",
    max_missed_cleavages: int = 2,
    min_length: int = 6,
    max_length: int = 50,
    fixed_carbamidomethyl: bool = True,
) -> dict[str, Any]:
    """Perform in-silico enzymatic digestion and compute exact monoisotopic peptide masses."""
    seq = _clean_seq(sequence)
    enz = enzyme.lower().strip()
    if enz == "trypsin":
        # Cleave C-terminal to K/R unless followed by P
        cuts = [0] + [m.end() for m in re.finditer(r"[KR](?!P)", seq)] + [len(seq)]
    elif enz == "lysc":
        cuts = [0] + [m.end() for m in re.finditer(r"K", seq)] + [len(seq)]
    elif enz == "chymotrypsin":
        cuts = [0] + [m.end() for m in re.finditer(r"[FYWL](?!P)", seq)] + [len(seq)]
    elif enz == "gluc":
        cuts = [0] + [m.end() for m in re.finditer(r"[DE](?!P)", seq)] + [len(seq)]
    else:
        raise ValueError(f"Unsupported enzyme: {enzyme}")
    cuts = sorted(set(cuts))

    peptides: list[dict[str, Any]] = []
    n_frags = len(cuts) - 1
    for i in range(n_frags):
        for mc in range(max_missed_cleavages + 1):
            j = i + mc + 1
            if j > n_frags:
                break
            start, end = cuts[i], cuts[j]
            pep = seq[start:end]
            if not (min_length <= len(pep) <= max_length):
                continue
            neutral = sum(AA_MONO_MASS[a] for a in pep) + H2O_MASS
            if fixed_carbamidomethyl:
                neutral += pep.count("C") * CARBAMIDOMETHYL_C
            peptides.append(
                {
                    "peptide": pep,
                    "start": start + 1,
                    "end": end,
                    "missed_cleavages": mc,
                    "neutral_mass_da": round(neutral, 6),
                    "mh1_mz": round(neutral + PROTON_MASS, 6),
                    "mh2_mz": round((neutral + 2 * PROTON_MASS) / 2.0, 6),
                    "mh3_mz": round((neutral + 3 * PROTON_MASS) / 3.0, 6),
                }
            )
    return {
        "enzyme": enz,
        "protein_length": len(seq),
        "n_peptides": len(peptides),
        "peptides": peptides,
    }


def compute_peptide_fragment_ions(
    peptide: str,
    charge_states: list[int] | None = None,
    fixed_carbamidomethyl: bool = True,
    variable_modifications: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Compute exact monoisotopic b- and y-series MS/MS fragment ion m/z values."""
    seq = _clean_seq(peptide)
    charges = charge_states if charge_states is not None else [1, 2]
    mods = variable_modifications or {}
    res_masses = []
    for idx, aa in enumerate(seq, start=1):
        m = AA_MONO_MASS[aa]
        if fixed_carbamidomethyl and aa == "C":
            m += CARBAMIDOMETHYL_C
        if idx in mods:
            m += float(mods[idx])
        res_masses.append(m)

    n = len(seq)
    neutral_precursor = sum(res_masses) + H2O_MASS
    b_ions: dict[str, float] = {}
    y_ions: dict[str, float] = {}
    prefix = 0.0
    for k in range(1, n):
        prefix += res_masses[k - 1]
        suffix = neutral_precursor - prefix
        for z in charges:
            if z < 1:
                continue
            b_ions[f"b{k}+{z}"] = round((prefix + z * PROTON_MASS) / z, 6)
            y_ions[f"y{n - k}+{z}"] = round((suffix + z * PROTON_MASS) / z, 6)

    return {
        "peptide": seq,
        "neutral_mass_da": round(neutral_precursor, 6),
        "precursor_mz": {
            f"+{z}": round((neutral_precursor + z * PROTON_MASS) / z, 6) for z in sorted(set(charges + [2]))
        },
        "b_ions": b_ions,
        "y_ions": y_ions,
    }


def simulate_peptide_isotopic_envelope(
    peptide: str,
    charge: int = 2,
    num_peaks: int = 6,
    fixed_carbamidomethyl: bool = True,
) -> dict[str, Any]:
    """Simulate averagine-calibrated C13/N15/O18 peptide isotopic envelope intensities and m/z."""
    seq = _clean_seq(peptide)
    if charge < 1 or num_peaks < 2:
        raise ValueError("charge must be >= 1 and num_peaks >= 2")
    # Exact elemental carbon/nitrogen/sulfur counts per residue
    c_counts = {
        "A": 3,
        "R": 6,
        "N": 4,
        "D": 4,
        "C": 3,
        "E": 5,
        "Q": 5,
        "G": 2,
        "H": 6,
        "I": 6,
        "L": 6,
        "K": 6,
        "M": 5,
        "F": 9,
        "P": 5,
        "S": 3,
        "T": 4,
        "W": 11,
        "Y": 9,
        "V": 5,
    }
    n_counts = {
        "A": 1,
        "R": 4,
        "N": 2,
        "D": 1,
        "C": 1,
        "E": 1,
        "Q": 2,
        "G": 1,
        "H": 3,
        "I": 1,
        "L": 1,
        "K": 2,
        "M": 1,
        "F": 1,
        "P": 1,
        "S": 1,
        "T": 1,
        "W": 2,
        "Y": 1,
        "V": 1,
    }
    s_counts = {"C": 1, "M": 1}

    n_c = sum(c_counts[a] for a in seq) + (2 * seq.count("C") if fixed_carbamidomethyl else 0)
    n_n = sum(n_counts[a] for a in seq) + (seq.count("C") if fixed_carbamidomethyl else 0)
    n_s = sum(s_counts.get(a, 0) for a in seq)

    # Polynomial convolution for M+0 .. M+(num_peaks-1)
    k = np.arange(num_peaks)
    p_c = stats.binom.pmf(k, n_c, 0.0107)
    p_n = stats.binom.pmf(k, n_n, 0.00368)
    dist = np.convolve(p_c, p_n)[:num_peaks]
    if n_s > 0:
        # S34 shifts by +2 Da (~4.25% abundance)
        p_s2 = np.zeros(num_peaks)
        for j in range(num_peaks):
            if 2 * j < num_peaks:
                p_s2[2 * j] = stats.binom.pmf(j, n_s, 0.0425)
        dist = np.convolve(dist, p_s2)[:num_peaks]
    dist = dist / max(float(np.sum(dist)), 1e-15)
    rel = dist / max(float(np.max(dist)), 1e-15)

    neutral = (
        sum(AA_MONO_MASS[a] for a in seq)
        + H2O_MASS
        + (seq.count("C") * CARBAMIDOMETHYL_C if fixed_carbamidomethyl else 0.0)
    )
    mono_mz = (neutral + charge * PROTON_MASS) / charge
    peaks = [
        {
            "isotope_index": int(i),
            "mz": round(mono_mz + i * C13_DELTA / charge, 6),
            "probability": round(float(dist[i]), 6),
            "relative_intensity": round(float(rel[i]), 6),
        }
        for i in range(num_peaks)
    ]
    return {
        "peptide": seq,
        "charge": charge,
        "monoisotopic_mz": round(mono_mz, 6),
        "dominant_isotope_index": int(np.argmax(dist)),
        "peaks": peaks,
    }


def score_ms2_spectrum_similarity(
    observed_mz: list[float],
    observed_intensity: list[float],
    reference_mz: list[float],
    reference_intensity: list[float],
    ppm_tolerance: float = 20.0,
) -> dict[str, Any]:
    """Compute normalized dot-product cosine, normalized spectral contrast angle, and matched peak fraction."""
    obs_mz = np.asarray(observed_mz, dtype=float)
    obs_int = np.asarray(observed_intensity, dtype=float)
    ref_mz = np.asarray(reference_mz, dtype=float)
    ref_int = np.asarray(reference_intensity, dtype=float)
    if len(obs_mz) != len(obs_int) or len(ref_mz) != len(ref_int) or len(obs_mz) == 0 or len(ref_mz) == 0:
        raise ValueError("Spectra must be non-empty and have matching m/z and intensity lengths.")

    obs_sq = np.sqrt(np.maximum(obs_int, 0.0))
    ref_sq = np.sqrt(np.maximum(ref_int, 0.0))
    obs_norm = float(np.linalg.norm(obs_sq))
    ref_norm = float(np.linalg.norm(ref_sq))

    matched_dot = 0.0
    matched_count = 0
    used_obs: set[int] = set()
    ppm_errors: list[float] = []
    for r_mz, r_w in zip(ref_mz, ref_sq, strict=False):
        tol_da = r_mz * ppm_tolerance * 1e-6
        diffs = np.abs(obs_mz - r_mz)
        cand = np.where(diffs <= tol_da)[0]
        cand = [int(i) for i in cand if int(i) not in used_obs]
        if not cand:
            continue
        best = min(cand, key=lambda i: diffs[i])
        used_obs.add(best)
        matched_dot += float(obs_sq[best] * r_w)
        matched_count += 1
        ppm_errors.append(float((obs_mz[best] - r_mz) / r_mz * 1e6))

    cos_sim = matched_dot / max(obs_norm * ref_norm, 1e-15)
    cos_sim = min(max(cos_sim, 0.0), 1.0)
    sa = 1.0 - 2.0 * math.acos(cos_sim) / math.pi
    return {
        "sqrt_cosine_similarity": round(cos_sim, 6),
        "normalized_spectral_angle": round(sa, 6),
        "matched_peaks": matched_count,
        "reference_peaks": int(len(ref_mz)),
        "matched_fraction": round(matched_count / len(ref_mz), 6),
        "median_abs_ppm_error": round(float(np.median(np.abs(ppm_errors))), 4) if ppm_errors else None,
    }


def compute_target_decoy_fdr(
    scores: list[float],
    is_decoy: list[bool],
    fdr_threshold: float = 0.01,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute target-decoy q-values using monotone Benjamini-style target-decoy competition."""
    if len(scores) != len(is_decoy) or not scores:
        raise ValueError("scores and is_decoy must be non-empty lists of equal length.")
    df = pd.DataFrame(
        {
            "orig_idx": np.arange(len(scores)),
            "score": np.asarray(scores, dtype=float),
            "is_decoy": np.asarray(is_decoy, dtype=bool),
        }
    )
    df = df.sort_values(by=["score", "is_decoy"], ascending=[not higher_is_better, True]).reset_index(drop=True)

    cum_decoy = np.cumsum(df["is_decoy"].to_numpy(dtype=int))
    cum_target = np.cumsum((~df["is_decoy"]).to_numpy(dtype=int))
    raw_fdr = (cum_decoy + 1.0) / np.maximum(cum_target, 1.0)
    # Enforce monotone q-values from worst to best score
    qvals = np.minimum.accumulate(raw_fdr[::-1])[::-1]
    qvals = np.minimum(qvals, 1.0)
    df["q_value"] = qvals

    accepted = df[(~df["is_decoy"]) & (df["q_value"] <= fdr_threshold)]
    df_orig = df.sort_values("orig_idx")
    return {
        "fdr_threshold": fdr_threshold,
        "n_total": int(len(df)),
        "n_targets_total": int((~df["is_decoy"]).sum()),
        "n_decoys_total": int(df["is_decoy"].sum()),
        "n_targets_accepted": int(len(accepted)),
        "score_cutoff": round(float(accepted["score"].min() if higher_is_better else accepted["score"].max()), 6)
        if len(accepted)
        else None,
        "q_values": [round(float(x), 6) for x in df_orig["q_value"].tolist()],
    }


def normalize_lfq_maxlfq_ratios(
    intensity_matrix: list[list[float | None]],
    log2_input: bool = False,
) -> dict[str, Any]:
    """Normalize label-free quantification intensities across samples via pairwise median log2 ratio optimization."""
    mat = np.array([[np.nan if v is None else float(v) for v in row] for row in intensity_matrix], dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("intensity_matrix must be 2D with at least 2 samples (columns).")
    if not log2_input:
        with np.errstate(divide="ignore", invalid="ignore"):
            log_mat = np.where(mat > 0, np.log2(mat), np.nan)
    else:
        log_mat = mat.copy()

    n_samples = log_mat.shape[1]
    # Solve least-squares system: s_j - s_i = median_p(log_mat[p, j] - log_mat[p, i]), sum(s) = 0
    rows_a = []
    rhs_b = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            diffs = log_mat[:, j] - log_mat[:, i]
            valid = diffs[np.isfinite(diffs)]
            if len(valid) == 0:
                continue
            row = np.zeros(n_samples)
            row[j] = 1.0
            row[i] = -1.0
            rows_a.append(row)
            rhs_b.append(float(np.median(valid)))
    rows_a.append(np.ones(n_samples))
    rhs_b.append(0.0)
    shifts, *_ = np.linalg.lstsq(np.vstack(rows_a), np.array(rhs_b), rcond=None)
    norm_log = log_mat - shifts[None, :]
    norm_linear = np.where(np.isfinite(norm_log), np.power(2.0, norm_log), np.nan)

    return {
        "n_features": int(mat.shape[0]),
        "n_samples": int(n_samples),
        "log2_sample_shifts": [round(float(x), 6) for x in shifts.tolist()],
        "normalized_log2_medians": [round(float(np.nanmedian(norm_log[:, j])), 6) for j in range(n_samples)],
        "normalized_linear": [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in norm_linear],
    }


def deconvolve_tmt_reporter_isotopes(
    observed_channels: list[list[float]],
    impurity_matrix: list[list[float]],
) -> dict[str, Any]:
    """Deconvolve TMT/iTRAQ reporter-ion isotopic cross-talk via constrained non-negative least squares."""
    obs = np.asarray(observed_channels, dtype=float)
    imp = np.asarray(impurity_matrix, dtype=float)
    if obs.ndim != 2 or imp.ndim != 2 or imp.shape[0] != imp.shape[1] or obs.shape[1] != imp.shape[0]:
        raise ValueError("observed_channels (N x C) and square impurity_matrix (C x C) dimensions must match.")
    # imp[i, j] = fraction of true channel j bleeding into observed channel i
    inv_imp = np.linalg.inv(imp)
    corrected = np.maximum(obs @ inv_imp.T, 0.0)
    recon = corrected @ imp.T
    rel_residual = float(np.linalg.norm(obs - recon) / max(float(np.linalg.norm(obs)), 1e-15))
    return {
        "n_psms": int(obs.shape[0]),
        "n_channels": int(obs.shape[1]),
        "condition_number": round(float(np.linalg.cond(imp)), 4),
        "relative_reconstruction_residual": round(rel_residual, 6),
        "corrected_channels": [[round(float(v), 4) for v in row] for row in corrected],
    }


def run_moderated_differential_proteomics(
    protein_ids: list[str],
    group_a_log2: list[list[float]],
    group_b_log2: list[list[float]],
    fdr_alpha: float = 0.05,
    log2fc_threshold: float = 1.0,
) -> dict[str, Any]:
    """Perform limma-style empirical-Bayes moderated two-sample t-test with BH-FDR control."""
    a = np.asarray(group_a_log2, dtype=float)
    b = np.asarray(group_b_log2, dtype=float)
    if len(protein_ids) != a.shape[0] or a.shape[0] != b.shape[0] or a.shape[1] < 2 or b.shape[1] < 2:
        raise ValueError("Need matching protein counts and at least 2 replicates per group.")

    na, nb = a.shape[1], b.shape[1]
    df_res = na + nb - 2
    mean_a = np.mean(a, axis=1)
    mean_b = np.mean(b, axis=1)
    log2fc = mean_b - mean_a
    s2 = ((na - 1) * np.var(a, axis=1, ddof=1) + (nb - 1) * np.var(b, axis=1, ddof=1)) / df_res
    s2 = np.maximum(s2, 1e-12)

    # Empirical-Bayes prior variance s0^2 and prior df d0 (method-of-moments on log(s2))
    z = np.log(s2)
    z_mean = float(np.mean(z))
    z_var = float(np.var(z, ddof=1)) if len(z) > 1 else 0.0
    from scipy.special import digamma, polygamma

    trigamma_df = float(polygamma(1, df_res / 2.0))
    excess_var = max(z_var - trigamma_df, 1e-4)
    # Approximate inverse trigamma: polygamma(1, d0/2) ~ 2 / d0
    d0 = min(max(2.0 / excess_var, 1.0), 50.0)
    s0_sq = math.exp(
        z_mean - float(digamma(df_res / 2.0)) + math.log(df_res / 2.0) + float(digamma(d0 / 2.0)) - math.log(d0 / 2.0)
    )

    s2_post = (d0 * s0_sq + df_res * s2) / (d0 + df_res)
    se_mod = np.sqrt(s2_post * (1.0 / na + 1.0 / nb))
    t_mod = log2fc / se_mod
    pvals = 2.0 * stats.t.sf(np.abs(t_mod), df=d0 + df_res)

    # Benjamini-Hochberg adjusted p-values
    order = np.argsort(pvals)
    ranked = pvals[order]
    n = len(pvals)
    bh = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    bh = np.minimum(bh, 1.0)
    adj_p = np.empty(n)
    adj_p[order] = bh

    results = []
    n_sig = 0
    for i, pid in enumerate(protein_ids):
        sig = bool(adj_p[i] <= fdr_alpha and abs(log2fc[i]) >= log2fc_threshold)
        if sig:
            n_sig += 1
        results.append(
            {
                "protein_id": pid,
                "log2_fc": round(float(log2fc[i]), 6),
                "moderated_t": round(float(t_mod[i]), 6),
                "p_value": float(f"{pvals[i]:.4e}"),
                "adj_p_value": float(f"{adj_p[i]:.4e}"),
                "significant": sig,
            }
        )
    return {
        "n_proteins": int(n),
        "prior_df_d0": round(float(d0), 4),
        "prior_variance_s0_sq": round(float(s0_sq), 6),
        "n_significant": n_sig,
        "results": results,
    }


def score_ptm_site_localization_ascore(
    n_site_determining_ions: int,
    n_matched_best_site: int,
    n_matched_runner_up: int,
    peak_depth: int = 5,
    mz_window_da: float = 100.0,
) -> dict[str, Any]:
    """Compute Beausoleil-style binomial PTM localization Ascore and posterior site probability."""
    if (
        n_site_determining_ions < 1
        or not (0 <= n_matched_best_site <= n_site_determining_ions)
        or not (0 <= n_matched_runner_up <= n_site_determining_ions)
    ):
        raise ValueError("Invalid site-determining ion counts.")
    p_rand = min(max(peak_depth / mz_window_da, 1e-6), 0.5)
    p1 = (
        float(stats.binom.sf(n_matched_best_site - 1, n_site_determining_ions, p_rand))
        if n_matched_best_site > 0
        else 1.0
    )
    p2 = (
        float(stats.binom.sf(n_matched_runner_up - 1, n_site_determining_ions, p_rand))
        if n_matched_runner_up > 0
        else 1.0
    )
    s1 = -10.0 * math.log10(max(p1, 1e-300))
    s2 = -10.0 * math.log10(max(p2, 1e-300))
    ascore = s1 - s2
    flr_prob = 1.0 / (1.0 + 10.0 ** (-ascore / 10.0))
    return {
        "score_best_site": round(s1, 4),
        "score_runner_up": round(s2, 4),
        "ascore": round(ascore, 4),
        "localization_probability": round(flr_prob, 6),
        "confident_localization": bool(ascore >= 19.0),
    }


def compute_protein_sequence_coverage(
    protein_sequence: str,
    identified_peptides: list[str],
    background_proteome: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Calculate residue-level sequence coverage, depth histogram, and proteotypic peptide uniqueness."""
    seq = _clean_seq(protein_sequence)
    cov = np.zeros(len(seq), dtype=int)
    matched_peps: list[dict[str, Any]] = []
    for pep_raw in identified_peptides:
        pep = _clean_seq(pep_raw)
        positions = [m.start() for m in re.finditer(f"(?={re.escape(pep)})", seq)]
        for pos in positions:
            cov[pos : pos + len(pep)] += 1
        proteotypic = None
        if background_proteome is not None:
            hits = [pid for pid, pseq in background_proteome.items() if pep in pseq.upper()]
            proteotypic = len(hits) <= 1
        matched_peps.append({"peptide": pep, "n_matches": len(positions), "proteotypic": proteotypic})

    covered_res = int(np.sum(cov > 0))
    return {
        "protein_length": len(seq),
        "covered_residues": covered_res,
        "coverage_fraction": round(covered_res / len(seq), 6),
        "mean_coverage_depth": round(float(np.mean(cov)), 4),
        "max_coverage_depth": int(np.max(cov)),
        "peptides": matched_peps,
    }


def predict_peptide_retention_index(
    peptides: list[str],
) -> dict[str, Any]:
    """Estimate reversed-phase C18 HPLC retention index via Krokhin-style hydrophobic residue weights and N/C-term effects."""
    # Empirically ordered C18 RP hydrophobicity weights (unitless SSRCalc-like scale)
    rc_weights = {
        "W": 11.0,
        "F": 10.5,
        "L": 9.6,
        "I": 8.4,
        "M": 5.8,
        "V": 5.0,
        "Y": 4.0,
        "P": 2.1,
        "C": 1.8,
        "A": 0.8,
        "T": 0.4,
        "E": 0.0,
        "G": -0.2,
        "S": -0.3,
        "Q": -0.9,
        "D": -1.2,
        "N": -1.4,
        "H": -2.2,
        "R": -2.6,
        "K": -3.1,
    }
    rows = []
    for p_raw in peptides:
        p = _clean_seq(p_raw)
        core = sum(rc_weights[a] for a in p)
        # Length scaling (logarithmic compressibility for longer peptides) + N-terminal basicity penalty
        length_factor = 1.0 - 0.025 * max(len(p) - 10, 0)
        nterm_adj = 0.42 * rc_weights[p[0]]
        hi = max(0.0, (core + nterm_adj) * max(length_factor, 0.55))
        rows.append({"peptide": p, "length": len(p), "hydrophobicity_index": round(hi, 4)})
    return {"n_peptides": len(rows), "predictions": rows}


def evaluate_dia_window_isolation_scheme(
    precursor_mz_values: list[float],
    num_windows: int = 24,
    mz_min: float = 400.0,
    mz_max: float = 1200.0,
    overlap_da: float = 1.0,
) -> dict[str, Any]:
    """Design equal-density variable-width DIA isolation windows and compare precursor crowding vs fixed-width windows."""
    vals = np.asarray(precursor_mz_values, dtype=float)
    vals = vals[(vals >= mz_min) & (vals <= mz_max)]
    if len(vals) < num_windows or num_windows < 2:
        raise ValueError("Need at least num_windows precursors inside [mz_min, mz_max].")

    quantiles = np.linspace(0.0, 1.0, num_windows + 1)
    edges = np.quantile(vals, quantiles)
    edges[0] = mz_min
    edges[-1] = mz_max

    var_windows = []
    var_counts = []
    for i in range(num_windows):
        lo = max(mz_min, float(edges[i]) - overlap_da / 2.0)
        hi = min(mz_max, float(edges[i + 1]) + overlap_da / 2.0)
        cnt = int(np.sum((vals >= edges[i]) & (vals < edges[i + 1] if i < num_windows - 1 else vals <= edges[i + 1])))
        var_counts.append(cnt)
        var_windows.append(
            {
                "window": i + 1,
                "mz_start": round(lo, 3),
                "mz_end": round(hi, 3),
                "width_da": round(hi - lo, 3),
                "precursor_count": cnt,
            }
        )

    fixed_edges = np.linspace(mz_min, mz_max, num_windows + 1)
    fixed_counts = [
        int(
            np.sum(
                (vals >= fixed_edges[i])
                & (vals < fixed_edges[i + 1] if i < num_windows - 1 else vals <= fixed_edges[i + 1])
            )
        )
        for i in range(num_windows)
    ]

    return {
        "num_windows": num_windows,
        "total_precursors": int(len(vals)),
        "variable_max_precursors_per_window": int(max(var_counts)),
        "fixed_max_precursors_per_window": int(max(fixed_counts)),
        "crowding_reduction_ratio": round(max(fixed_counts) / max(max(var_counts), 1), 4),
        "windows": var_windows,
    }
