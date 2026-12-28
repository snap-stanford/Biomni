"""Computational metabolomics and mass-spectrometry analysis tools for Biomni.

Implements 14 self-contained, deterministic algorithms covering the core LC-MS / GC-MS
untargeted and targeted metabolomics workflow using standard scientific Python libraries
(NumPy, SciPy, Pandas) with no external binary dependencies:

1. calculate_monoisotopic_mass_and_isotopes
2. annotate_ms1_adducts_and_formulas
3. compute_msms_spectral_similarity
4. calibrate_kovats_retention_index
5. integrate_chromatographic_peaks
6. normalize_metabolomics_abundances
7. correct_qc_loess_signal_drift
8. impute_metabolomics_missing_values
9. run_univariate_metabolite_volcano
10. compute_plsda_vip_biomarkers
11. run_metabolic_pathway_enrichment
12. correct_13c_isotopologue_natural_abundance
13. classify_lipids_kendrick_mass_defect
14. diagnose_metabolomics_batch_effects
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

# IUPAC monoisotopic atomic masses (Da) and natural stable isotope distributions
# Format: symbol -> (monoisotopic_mass, [(delta_nominal_mass, natural_abundance), ...])
ATOMIC_ISOTOPES: dict[str, tuple[float, list[tuple[int, float]]]] = {
    "C": (12.0000000, [(0, 0.9893), (1, 0.0107)]),
    "H": (1.007825032, [(0, 0.999885), (1, 0.000115)]),
    "N": (14.003074005, [(0, 0.99636), (1, 0.00364)]),
    "O": (15.994914620, [(0, 0.99757), (1, 0.00038), (2, 0.00205)]),
    "P": (30.973761998, [(0, 1.0)]),
    "S": (31.972071174, [(0, 0.9499), (1, 0.0075), (2, 0.0425), (4, 0.0001)]),
    "F": (18.998403163, [(0, 1.0)]),
    "Cl": (34.968852682, [(0, 0.7576), (2, 0.2424)]),
    "Br": (78.9183376, [(0, 0.5069), (2, 0.4931)]),
    "I": (126.9044719, [(0, 1.0)]),
    "Na": (22.989769282, [(0, 1.0)]),
    "K": (38.963706486, [(0, 0.932581), (1, 0.000117), (2, 0.067302)]),
    "Si": (27.976926535, [(0, 0.92223), (1, 0.04685), (2, 0.03092)]),
}

ELECTRON_MASS = 0.000548579909
PROTON_MASS = 1.007276466621
C13_DELTA = 1.003354835

# Common ESI positive and negative adducts: (multiplier, mass_offset_Da, charge)
ADDUCT_TABLE: dict[str, dict[str, tuple[float, float, int]]] = {
    "positive": {
        "[M+H]+": (1.0, PROTON_MASS, 1),
        "[M+Na]+": (1.0, 22.9892207, 1),
        "[M+K]+": (1.0, 38.9631579, 1),
        "[M+NH4]+": (1.0, 18.0338255, 1),
        "[M+H-H2O]+": (1.0, -17.0032882, 1),
        "[M+ACN+H]+": (1.0, 42.0338255, 1),
        "[2M+H]+": (2.0, PROTON_MASS, 1),
        "[M+2H]2+": (0.5, PROTON_MASS, 2),
    },
    "negative": {
        "[M-H]-": (1.0, -PROTON_MASS, 1),
        "[M+Cl]-": (1.0, 34.9694013, 1),
        "[M+FA-H]-": (1.0, 44.9982028, 1),
        "[M+HAc-H]-": (1.0, 59.0138529, 1),
        "[M-H2O-H]-": (1.0, -19.01839, 1),
        "[2M-H]-": (2.0, -PROTON_MASS, 1),
        "[M-2H]2-": (0.5, -PROTON_MASS, 2),
    },
}

_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _parse_formula(formula: str) -> dict[str, int]:
    """Parse a chemical formula string such as 'C6H12O6' into element counts."""
    cleaned = formula.strip()
    if not cleaned:
        raise ValueError("Chemical formula cannot be empty.")
    counts: dict[str, int] = {}
    pos = 0
    for match in _FORMULA_RE.finditer(cleaned):
        if match.start() != pos:
            raise ValueError(f"Invalid chemical formula syntax near '{cleaned[pos:]}'")
        pos = match.end()
        elem = match.group(1)
        if elem not in ATOMIC_ISOTOPES:
            raise ValueError(f"Unsupported element '{elem}' in formula '{formula}'.")
        num = int(match.group(2)) if match.group(2) else 1
        counts[elem] = counts.get(elem, 0) + num
    if pos != len(cleaned):
        raise ValueError(f"Trailing unparsed characters in formula '{formula}'.")
    return counts


def _exact_neutral_mass(counts: dict[str, int]) -> float:
    return sum(ATOMIC_ISOTOPES[el][0] * n for el, n in counts.items())


def _convolve_isotopes(counts: dict[str, int], max_shift: int = 6) -> np.ndarray:
    """Compute exact discrete nominal-shift isotope envelope via polynomial convolution."""
    dist = np.zeros(max_shift + 1, dtype=float)
    dist[0] = 1.0
    for elem, n_atoms in counts.items():
        if n_atoms <= 0:
            continue
        atom_poly = np.zeros(max_shift + 1, dtype=float)
        for dm, ab in ATOMIC_ISOTOPES[elem][1]:
            if dm <= max_shift:
                atom_poly[dm] += ab
        # Binary exponentiation of truncated polynomial
        base = atom_poly.copy()
        res = np.zeros(max_shift + 1, dtype=float)
        res[0] = 1.0
        exp = n_atoms
        while exp > 0:
            if exp & 1:
                res = np.convolve(res, base)[: max_shift + 1]
            exp >>= 1
            if exp > 0:
                base = np.convolve(base, base)[: max_shift + 1]
        dist = np.convolve(dist, res)[: max_shift + 1]
    return dist


def calculate_monoisotopic_mass_and_isotopes(
    formula: str,
    ion_mode: str = "neutral",
    max_isotope_shift: int = 5,
) -> str:
    """Calculate exact monoisotopic mass, average mass, DBE, and M+0..M+k isotope envelope.

    Parameters
    ----------
    formula : str
        Molecular formula (e.g., 'C6H12O6', 'C8H10N4O2', 'C16H32O2').
    ion_mode : str, default='neutral'
        Ionization state: 'neutral', '[M+H]+', '[M-H]-', '[M+Na]+', or '[M+NH4]+'.
    max_isotope_shift : int, default=5
        Maximum nominal mass shift k for the M+0 .. M+k isotope distribution.

    Returns
    -------
    str
        Research log summarizing exact mass, ion m/z, DBE, and normalized isotope envelope.
    """
    counts = _parse_formula(formula)
    neutral_mass = _exact_neutral_mass(counts)

    # Average molecular weight from natural isotope abundances
    avg_mass = 0.0
    for el, n in counts.items():
        mono, isos = ATOMIC_ISOTOPES[el]
        avg_shift = sum(dm * ab for dm, ab in isos)
        avg_mass += n * (mono + avg_shift)

    # Double bond equivalents (RDB/DBE)
    c = counts.get("C", 0) + counts.get("Si", 0)
    h = counts.get("H", 0) + counts.get("F", 0) + counts.get("Cl", 0) + counts.get("Br", 0) + counts.get("I", 0)
    n_el = counts.get("N", 0) + counts.get("P", 0)
    dbe = c - h / 2.0 + n_el / 2.0 + 1.0

    # Ion m/z calculation
    mode_offsets = {
        "neutral": (1.0, 0.0, 0),
        "[M+H]+": ADDUCT_TABLE["positive"]["[M+H]+"],
        "[M+Na]+": ADDUCT_TABLE["positive"]["[M+Na]+"],
        "[M+NH4]+": ADDUCT_TABLE["positive"]["[M+NH4]+"],
        "[M-H]-": ADDUCT_TABLE["negative"]["[M-H]-"],
    }
    if ion_mode not in mode_offsets:
        raise ValueError(f"Unsupported ion_mode '{ion_mode}'. Choose from {list(mode_offsets)}.")
    mult, offset, charge = mode_offsets[ion_mode]
    ion_mz = neutral_mass * mult + offset

    envelope = _convolve_isotopes(counts, max_shift=max(1, int(max_isotope_shift)))
    rel = envelope / envelope[0] * 100.0 if envelope[0] > 0 else envelope

    lines = [
        f"# Monoisotopic Mass & Isotope Envelope: {formula}",
        f"Element composition: {counts}",
        f"Exact neutral monoisotopic mass: {neutral_mass:.6f} Da",
        f"Average molecular mass: {avg_mass:.4f} Da",
        f"Double Bond Equivalents (DBE): {dbe:.1f}",
        f"Ion mode: {ion_mode} -> m/z = {ion_mz:.6f} (charge={charge})",
        "",
        "## Theoretical Isotope Envelope",
        "Shift | Approx m/z | Abs Prob | Rel Intensity (%)",
    ]
    for k in range(len(envelope)):
        mz_k = ion_mz + k * C13_DELTA / max(1, charge)
        lines.append(f"M+{k:<3d} | {mz_k:10.5f} | {envelope[k]:8.5f} | {rel[k]:8.3f}%")
    return "\n".join(lines)


def annotate_ms1_adducts_and_formulas(
    observed_mz: float,
    candidate_library: list[dict[str, str]],
    polarity: str = "positive",
    ppm_tolerance: float = 10.0,
    observed_m1_ratio: float | None = None,
) -> str:
    """Annotate an observed MS1 precursor m/z against a metabolite library across ESI adducts.

    Matches exact theoretical m/z values within ``ppm_tolerance`` and optionally scores
    candidate agreement against an observed M+1 / M+0 isotope intensity ratio.

    Parameters
    ----------
    observed_mz : float
        Measured precursor m/z from high-resolution mass spectrometry.
    candidate_library : list[dict[str, str]]
        List of dicts with keys ``name`` and ``formula`` (and optional ``id``).
    polarity : str, default='positive'
        Ionization polarity: 'positive' or 'negative'.
    ppm_tolerance : float, default=10.0
        Maximum allowed absolute mass error in parts per million (ppm).
    observed_m1_ratio : float | None, default=None
        Optional observed M+1 / M+0 intensity ratio (e.g., 0.066 for 6 carbons).

    Returns
    -------
    str
        Ranked annotation table sorted by combined mass and isotope error.
    """
    pol = polarity.lower().strip()
    if pol not in ADDUCT_TABLE:
        raise ValueError("polarity must be 'positive' or 'negative'.")
    adducts = ADDUCT_TABLE[pol]

    hits: list[dict[str, Any]] = []
    for entry in candidate_library:
        name = str(entry.get("name", "Unknown"))
        formula = str(entry["formula"])
        cid = str(entry.get("id", ""))
        counts = _parse_formula(formula)
        mono = _exact_neutral_mass(counts)
        iso = _convolve_isotopes(counts, max_shift=2)
        pred_m1 = float(iso[1] / iso[0]) if iso[0] > 0 else 0.0

        for adduct_name, (mult, offset, _z) in adducts.items():
            theo_mz = mono * mult + offset
            ppm_err = (observed_mz - theo_mz) / theo_mz * 1e6
            if abs(ppm_err) <= ppm_tolerance:
                iso_err = abs(observed_m1_ratio - pred_m1) if observed_m1_ratio is not None else 0.0
                score = abs(ppm_err) + (iso_err * 100.0 if observed_m1_ratio is not None else 0.0)
                hits.append(
                    {
                        "id": cid,
                        "name": name,
                        "formula": formula,
                        "adduct": adduct_name,
                        "theo_mz": theo_mz,
                        "ppm_err": ppm_err,
                        "pred_m1": pred_m1,
                        "iso_err": iso_err,
                        "score": score,
                    }
                )

    hits.sort(key=lambda h: (h["score"], abs(h["ppm_err"])))

    lines = [
        f"# MS1 Precursor Annotation (m/z={observed_mz:.5f}, {pol}, tol=±{ppm_tolerance:.1f} ppm)",
        f"Library size: {len(candidate_library)} compounds | Matches found: {len(hits)}",
    ]
    if observed_m1_ratio is not None:
        lines.append(f"Observed M+1/M+0 ratio filter: {observed_m1_ratio:.4f}")
    if not hits:
        lines.append("No candidate metabolite matched within the specified ppm tolerance.")
        return "\n".join(lines)

    lines.append("")
    lines.append("Rank | Name | Formula | Adduct | Theo m/z | Error (ppm) | Pred M+1/M+0")
    for rank, h in enumerate(hits[:25], start=1):
        lines.append(
            f"{rank:4d} | {h['name']} | {h['formula']} | {h['adduct']} | "
            f"{h['theo_mz']:.5f} | {h['ppm_err']:+.2f} | {h['pred_m1']:.4f}"
        )
    return "\n".join(lines)


def compute_msms_spectral_similarity(
    query_peaks: list[tuple[float, float]],
    library_peaks: list[tuple[float, float]],
    query_precursor_mz: float | None = None,
    library_precursor_mz: float | None = None,
    mz_tolerance: float = 0.02,
    intensity_power: float = 0.5,
    mz_power: float = 0.0,
) -> str:
    """Compute standard cosine and GNPS-style modified cosine MS/MS spectral similarity.

    Uses maximum-weight bipartite matching (Hungarian algorithm) over fragment peak pairs
    matching directly (|mz_q - mz_l| <= tol) or via precursor mass shift for modified cosine.

    Parameters
    ----------
    query_peaks : list[tuple[float, float]]
        Query fragment spectrum as ``(mz, intensity)`` pairs.
    library_peaks : list[tuple[float, float]]
        Reference library spectrum as ``(mz, intensity)`` pairs.
    query_precursor_mz : float | None, default=None
        Query precursor m/z (enables modified cosine neutral-loss shift matching).
    library_precursor_mz : float | None, default=None
        Reference precursor m/z.
    mz_tolerance : float, default=0.02
        Fragment m/z matching window in Da.
    intensity_power : float, default=0.5
        Exponent applied to intensities (0.5 = square-root weighting).
    mz_power : float, default=0.0
        Exponent applied to m/z weighting.

    Returns
    -------
    str
        Research log with standard cosine score, modified cosine score, and matched fragments.
    """
    if not query_peaks or not library_peaks:
        raise ValueError("Both query_peaks and library_peaks must be non-empty.")

    q_arr = np.asarray(query_peaks, dtype=float)
    l_arr = np.asarray(library_peaks, dtype=float)
    q_w = (q_arr[:, 0] ** mz_power) * (np.maximum(q_arr[:, 1], 0.0) ** intensity_power)
    l_w = (l_arr[:, 0] ** mz_power) * (np.maximum(l_arr[:, 1], 0.0) ** intensity_power)
    norm_q = float(np.linalg.norm(q_w))
    norm_l = float(np.linalg.norm(l_w))
    if norm_q == 0.0 or norm_l == 0.0:
        raise ValueError("Spectrum intensities must contain positive values.")

    def _match_score(shifts: list[float]) -> tuple[float, list[tuple[int, int, float]]]:
        nq, nl = len(q_arr), len(l_arr)
        weight_mat = np.zeros((nq, nl), dtype=float)
        shift_used = np.zeros((nq, nl), dtype=float)
        for i in range(nq):
            for j in range(nl):
                best_s = None
                for s in shifts:
                    if abs((q_arr[i, 0] - l_arr[j, 0]) - s) <= mz_tolerance:
                        best_s = s
                        break
                if best_s is not None:
                    weight_mat[i, j] = q_w[i] * l_w[j]
                    shift_used[i, j] = best_s
        row_ind, col_ind = optimize.linear_sum_assignment(-weight_mat)
        matched = [
            (int(r), int(c), float(shift_used[r, c]))
            for r, c in zip(row_ind, col_ind, strict=True)
            if weight_mat[r, c] > 0.0
        ]
        score = sum(weight_mat[r, c] for r, c, _ in matched) / (norm_q * norm_l)
        return float(min(1.0, score)), matched

    std_cos, std_matches = _match_score([0.0])
    mod_cos = std_cos
    mod_matches = std_matches
    precursor_shift = 0.0
    if query_precursor_mz is not None and library_precursor_mz is not None:
        precursor_shift = float(query_precursor_mz - library_precursor_mz)
        mod_cos, mod_matches = _match_score([0.0, precursor_shift])

    lines = [
        "# MS/MS Spectral Similarity Analysis",
        f"Query peaks: {len(q_arr)} | Library peaks: {len(l_arr)} | m/z tol: ±{mz_tolerance:.4f} Da",
        f"Weighting: m/z^{mz_power} * intensity^{intensity_power}",
        f"Standard Cosine Similarity: {std_cos:.4f} ({len(std_matches)} direct fragment matches)",
    ]
    if query_precursor_mz is not None and library_precursor_mz is not None:
        lines.append(
            f"Modified Cosine Similarity (delta_m/z={precursor_shift:+.4f} Da): "
            f"{mod_cos:.4f} ({len(mod_matches)} matched fragments)"
        )
    if mod_matches:
        lines.append("\nMatched fragment pairs (query_mz -> library_mz, shift):")
        for qi, li, sh in mod_matches[:15]:
            lines.append(
                f"- {q_arr[qi, 0]:.4f} (I={q_arr[qi, 1]:.1f}) <-> "
                f"{l_arr[li, 0]:.4f} (I={l_arr[li, 1]:.1f}) [shift={sh:+.4f}]"
            )
    return "\n".join(lines)


def calibrate_kovats_retention_index(
    alkane_standards: list[tuple[int, float]],
    query_retention_times: list[float],
    mode: str = "temperature_programmed",
) -> str:
    """Compute Kovats or Van den Dool-Kratz retention indices from n-alkane standards.

    Parameters
    ----------
    alkane_standards : list[tuple[int, float]]
        Calibration pairs ``(carbon_number, retention_time)`` for n-alkanes (e.g., ``[(10, 4.2), ...]``).
    query_retention_times : list[float]
        Analyte retention times to convert to retention index (RI) units.
    mode : str, default='temperature_programmed'
        'temperature_programmed' (linear Van den Dool-Kratz) or 'isothermal' (logarithmic Kovats).

    Returns
    -------
    str
        Research log with calibrated retention indices and bracketing alkane diagnostics.
    """
    if len(alkane_standards) < 2:
        raise ValueError("At least two n-alkane calibration standards are required.")
    if mode not in {"temperature_programmed", "isothermal"}:
        raise ValueError("mode must be 'temperature_programmed' or 'isothermal'.")

    stds = sorted(alkane_standards, key=lambda x: x[1])
    carbons = np.array([s[0] for s in stds], dtype=float)
    rts = np.array([s[1] for s in stds], dtype=float)
    if np.any(np.diff(rts) <= 0):
        raise ValueError("Alkane retention times must be strictly increasing.")

    lines = [
        f"# Retention Index Calibration ({mode})",
        f"Alkane standards: C{int(carbons[0])} (RT={rts[0]:.3f}) to C{int(carbons[-1])} (RT={rts[-1]:.3f})",
        "",
        "Query RT | Retention Index (RI) | Bracket",
    ]
    for rt in query_retention_times:
        idx = int(np.searchsorted(rts, rt)) - 1
        extrap = ""
        if idx < 0:
            idx = 0
            extrap = " [extrapolated low]"
        elif idx >= len(rts) - 1:
            idx = len(rts) - 2
            extrap = " [extrapolated high]"
        c0, c1 = carbons[idx], carbons[idx + 1]
        t0, t1 = rts[idx], rts[idx + 1]
        if mode == "isothermal":
            if rt <= 0 or t0 <= 0 or t1 <= 0:
                raise ValueError("Isothermal Kovats RI requires strictly positive retention times.")
            frac = (math.log(rt) - math.log(t0)) / (math.log(t1) - math.log(t0))
        else:
            frac = (rt - t0) / (t1 - t0)
        ri = 100.0 * (c0 + (c1 - c0) * frac)
        lines.append(f"{rt:8.3f} | {ri:20.2f} | C{int(c0)}-C{int(c1)}{extrap}")
    return "\n".join(lines)


def integrate_chromatographic_peaks(
    retention_times: list[float],
    intensities: list[float],
    min_snr: float = 3.0,
    min_prominence: float | None = None,
    baseline_percentile: float = 10.0,
) -> str:
    """Detect and integrate LC-MS/GC-MS extracted ion chromatogram (EIC) peaks.

    Performs rolling-quantile baseline estimation, peak apex localization, FWHM estimation,
    signal-to-noise ratio (SNR) computation, and trapezoidal peak area integration.

    Parameters
    ----------
    retention_times : list[float]
        Monotonically increasing scan retention times (seconds or minutes).
    intensities : list[float]
        Corresponding ion intensities at each scan.
    min_snr : float, default=3.0
        Minimum signal-to-noise ratio required to report a peak.
    min_prominence : float | None, default=None
        Optional minimum peak prominence above baseline.
    baseline_percentile : float, default=10.0
        Percentile used to estimate baseline and noise floor.

    Returns
    -------
    str
        Research log reporting detected peak apex RT, bounds, height, area, FWHM, and SNR.
    """
    rt = np.asarray(retention_times, dtype=float)
    y = np.asarray(intensities, dtype=float)
    if len(rt) != len(y) or len(rt) < 5:
        raise ValueError("retention_times and intensities must have identical length >= 5.")

    baseline = float(np.percentile(y, baseline_percentile))
    y_corr = np.maximum(y - baseline, 0.0)
    # Robust noise estimate from lower half of baseline-corrected points (MAD)
    low_vals = y_corr[y_corr <= np.percentile(y_corr, 50.0)]
    mad = float(np.median(np.abs(low_vals - np.median(low_vals)))) if len(low_vals) else 0.0
    noise = max(1.4826 * mad, float(np.std(low_vals)) if len(low_vals) > 1 else 0.0, 1e-9)

    prom = min_prominence if min_prominence is not None else min_snr * noise
    peaks: list[dict[str, float]] = []

    for i in range(1, len(y_corr) - 1):
        if y_corr[i] > y_corr[i - 1] and y_corr[i] >= y_corr[i + 1]:
            height = float(y_corr[i])
            snr = height / noise
            if height < prom or snr < min_snr:
                continue
            # Find valley/baseline boundaries left and right
            left = i
            while left > 0 and y_corr[left - 1] <= y_corr[left] and y_corr[left - 1] > 0.02 * height:
                left -= 1
            right = i
            while right < len(y_corr) - 1 and y_corr[right + 1] <= y_corr[right] and y_corr[right + 1] > 0.02 * height:
                right += 1
            area = float(integrate.trapezoid(y_corr[left : right + 1], rt[left : right + 1]))
            # FWHM estimation
            half_h = 0.5 * height
            l_half = rt[left]
            for k in range(i, left, -1):
                if y_corr[k - 1] <= half_h <= y_corr[k]:
                    frac = (half_h - y_corr[k - 1]) / max(y_corr[k] - y_corr[k - 1], 1e-12)
                    l_half = rt[k - 1] + frac * (rt[k] - rt[k - 1])
                    break
            r_half = rt[right]
            for k in range(i, right):
                if y_corr[k + 1] <= half_h <= y_corr[k]:
                    frac = (half_h - y_corr[k + 1]) / max(y_corr[k] - y_corr[k + 1], 1e-12)
                    r_half = rt[k + 1] - frac * (rt[k + 1] - rt[k])
                    break
            fwhm = max(0.0, float(r_half - l_half))
            peaks.append(
                {
                    "apex_rt": float(rt[i]),
                    "rt_start": float(rt[left]),
                    "rt_end": float(rt[right]),
                    "height": height,
                    "area": area,
                    "fwhm": fwhm,
                    "snr": snr,
                }
            )

    peaks.sort(key=lambda p: p["area"], reverse=True)
    lines = [
        "# Chromatographic Peak Integration Summary",
        f"Scans: {len(rt)} | Estimated baseline: {baseline:.2f} | Noise sigma: {noise:.3f}",
        f"Detected peaks (SNR >= {min_snr}): {len(peaks)}",
    ]
    if peaks:
        lines.append("\nPeak | Apex RT | RT Window | Height | Area | FWHM | SNR")
        for idx, p in enumerate(peaks, start=1):
            lines.append(
                f"{idx:4d} | {p['apex_rt']:7.3f} | [{p['rt_start']:.3f}, {p['rt_end']:.3f}] | "
                f"{p['height']:8.2f} | {p['area']:10.2f} | {p['fwhm']:6.3f} | {p['snr']:6.1f}"
            )
    return "\n".join(lines)


def normalize_metabolomics_abundances(
    abundance_matrix: dict[str, list[float]],
    method: str = "pqn",
    log_transform: bool = True,
    output_csv: str | None = None,
) -> str:
    """Normalize a metabolite abundance matrix (rows=samples, columns=features).

    Supports Probabilistic Quotient Normalization (PQN, Dieterle et al. 2006),
    Total Ion Current (TIC) sum normalization, and median-fold-change normalization,
    followed by optional log2 transformation and autoscaling diagnostics.

    Parameters
    ----------
    abundance_matrix : dict[str, list[float]]
        Mapping from feature name to list of sample intensities (equal length across features).
    method : str, default='pqn'
        Normalization method: 'pqn', 'tic', or 'median'.
    log_transform : bool, default=True
        If True, apply log2(x + 1) after sample-wise dilution normalization.
    output_csv : str | None, default=None
        Optional filepath to save the normalized table as CSV.

    Returns
    -------
    str
        Research log reporting per-sample dilution factors, pre/post CV reduction, and preview.
    """
    df = pd.DataFrame(abundance_matrix, dtype=float)
    if df.empty or df.shape[0] < 2:
        raise ValueError("abundance_matrix must contain at least 2 samples and 1 feature.")
    if (df.values < 0).any():
        raise ValueError("Abundance values must be non-negative.")

    raw_cv = float(np.nanmedian(df.std(axis=0, ddof=1) / np.maximum(df.mean(axis=0), 1e-12)))
    m = method.lower().strip()
    if m == "tic":
        row_sums = df.sum(axis=1).replace(0.0, np.nan)
        factors = row_sums / float(np.nanmedian(row_sums))
    elif m == "median":
        row_med = df.median(axis=1).replace(0.0, np.nan)
        factors = row_med / float(np.nanmedian(row_med))
    elif m == "pqn":
        # TIC-scale first, compute median reference spectrum, then take median quotient per sample
        row_sums = df.sum(axis=1).replace(0.0, np.nan)
        tic_df = df.div(row_sums / float(np.nanmedian(row_sums)), axis=0)
        ref_spec = tic_df.median(axis=0).replace(0.0, np.nan)
        quotients = df.div(ref_spec, axis=1)
        factors = quotients.median(axis=1).replace(0.0, np.nan)
    else:
        raise ValueError("method must be one of 'pqn', 'tic', or 'median'.")

    norm_df = df.div(factors, axis=0)
    post_cv = float(np.nanmedian(norm_df.std(axis=0, ddof=1) / np.maximum(norm_df.mean(axis=0), 1e-12)))
    final_df = np.log2(norm_df + 1.0) if log_transform else norm_df

    if output_csv:
        final_df.to_csv(output_csv, index=False)

    lines = [
        f"# Metabolomics Abundance Normalization ({m.upper()})",
        f"Samples: {df.shape[0]} | Features: {df.shape[1]} | log2(x+1): {log_transform}",
        f"Sample dilution factors: {[round(float(x), 4) for x in factors.tolist()]}",
        f"Median feature CV before normalization: {raw_cv:.4f}",
        f"Median feature CV after {m.upper()} normalization: {post_cv:.4f}",
    ]
    if output_csv:
        lines.append(f"Saved normalized matrix to: {output_csv}")
    return "\n".join(lines)


def correct_qc_loess_signal_drift(
    injection_order: list[int],
    is_qc: list[bool],
    feature_intensities: dict[str, list[float]],
    bandwidth: float = 0.75,
    max_qc_rsd_pct: float = 30.0,
) -> str:
    """Correct LC-MS injection-order signal drift using QC-RLSC (tricube LOESS regression).

    Fits a local linear regression (LOESS) to pooled quality-control (QC) samples along the
    injection sequence for each feature, rescales all study and QC injections to the median
    QC intensity, and flags features whose post-correction QC RSD exceeds ``max_qc_rsd_pct``.

    Parameters
    ----------
    injection_order : list[int]
        Run injection indices for each sample.
    is_qc : list[bool]
        Boolean mask indicating pooled QC injections.
    feature_intensities : dict[str, list[float]]
        Mapping from feature name to raw intensities aligned with ``injection_order``.
    bandwidth : float, default=0.75
        LOESS smoothing span fraction in (0, 1].
    max_qc_rsd_pct : float, default=30.0
        QC relative standard deviation (%) threshold for feature retention.

    Returns
    -------
    str
        Research log summarizing pre/post QC RSD (%) and retained vs flagged features.
    """
    order = np.asarray(injection_order, dtype=float)
    qc_mask = np.asarray(is_qc, dtype=bool)
    if len(order) != len(qc_mask) or qc_mask.sum() < 3:
        raise ValueError("At least 3 QC injections aligned with injection_order are required.")

    qc_x = order[qc_mask]
    n_qc = len(qc_x)
    k_span = max(3, int(math.ceil(min(1.0, max(0.1, bandwidth)) * n_qc)))

    def _loess_predict(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
        preds = np.empty(len(x_eval), dtype=float)
        for idx, x0 in enumerate(x_eval):
            dists = np.abs(x_train - x0)
            h = np.sort(dists)[min(k_span - 1, len(dists) - 1)]
            h = max(float(h), 1e-9)
            u = np.clip(dists / h, 0.0, 1.0)
            w = (1.0 - u**3) ** 3
            if np.sum(w > 0) < 2:
                preds[idx] = float(np.median(y_train))
                continue
            X = np.column_stack([np.ones_like(x_train), x_train - x0])
            W = w[:, None]
            xtwx = X.T @ (W * X) + np.diag([1e-12, 1e-12])
            xtwy = X.T @ (w * y_train)
            beta = np.linalg.solve(xtwx, xtwy)
            preds[idx] = float(beta[0])
        return preds

    lines = [
        f"# QC-RLSC LOESS Signal Drift Correction (span={bandwidth:.2f}, QC n={n_qc}/{len(order)})",
        "Feature | Pre-QC RSD% | Post-QC RSD% | Status",
    ]
    passed = 0
    for feat, vals in feature_intensities.items():
        y = np.asarray(vals, dtype=float)
        if len(y) != len(order):
            raise ValueError(f"Feature '{feat}' length {len(y)} != injection_order length {len(order)}.")
        qc_y = y[qc_mask]
        pre_rsd = float(np.std(qc_y, ddof=1) / max(np.mean(qc_y), 1e-12) * 100.0)
        trend = np.maximum(_loess_predict(qc_x, qc_y, order), 1e-9)
        median_qc = float(np.median(qc_y))
        corr = y / trend * median_qc
        qc_corr = corr[qc_mask]
        post_rsd = float(np.std(qc_corr, ddof=1) / max(np.mean(qc_corr), 1e-12) * 100.0)
        ok = post_rsd <= max_qc_rsd_pct
        if ok:
            passed += 1
        lines.append(f"{feat} | {pre_rsd:10.2f}% | {post_rsd:11.2f}% | {'PASS' if ok else 'FAIL'}")

    lines.append(f"\nRetained features (QC RSD <= {max_qc_rsd_pct:.1f}%): {passed}/{len(feature_intensities)}")
    return "\n".join(lines)


def impute_metabolomics_missing_values(
    abundance_matrix: dict[str, list[float | None]],
    method: str = "qrilc",
    k_neighbors: int = 5,
    random_seed: int = 42,
) -> str:
    """Impute missing metabolomics intensities via QRILC (MNAR left-censored) or kNN (MAR).

    Parameters
    ----------
    abundance_matrix : dict[str, list[float | None]]
        Feature-to-sample intensity dictionary (missing entries as ``None`` or ``NaN``).
    method : str, default='qrilc'
        'qrilc' (Quantile Regression Imputation of Left-Censored data), 'knn', or 'half_min'.
    k_neighbors : int, default=5
        Number of neighbors when ``method='knn'``.
    random_seed : int, default=42
        Random seed for deterministic QRILC left-tail draws.

    Returns
    -------
    str
        Research log detailing missingness rates, imputed summary statistics, and method notes.
    """
    df = pd.DataFrame(abundance_matrix, dtype=float)
    n_samples, n_feats = df.shape
    total_missing = int(df.isna().sum().sum())
    if total_missing == 0:
        return f"# Missing Value Imputation ({method})\nNo missing values detected across {n_samples}x{n_feats} matrix."

    m = method.lower().strip()
    out = df.copy()
    rng = np.random.default_rng(random_seed)

    if m == "half_min":
        for col in out.columns:
            obs = out[col].dropna()
            fill = 0.5 * float(obs.min()) if len(obs) else 0.0
            out[col] = out[col].fillna(fill)
    elif m == "qrilc":
        # Estimate truncated Gaussian parameters in log2 space per sample/feature
        log_df = np.log2(out.where(out > 0))
        for col in out.columns:
            miss_idx = out[col].isna()
            if not miss_idx.any():
                continue
            obs = log_df.loc[~miss_idx, col].dropna().values
            if len(obs) < 2:
                fill = 0.5 * float(out[col].dropna().min()) if out[col].notna().any() else 1e-3
                out.loc[miss_idx, col] = fill
                continue
            q_miss = float(miss_idx.mean())
            obs_sorted = np.sort(obs)
            probs = np.linspace(q_miss + 1e-3, 1.0 - 1e-3, len(obs_sorted))
            z_theo = stats.norm.ppf(probs)
            slope, intercept = np.polyfit(z_theo, obs_sorted, 1)
            sigma = max(float(slope), float(np.std(obs_sorted)) * 0.25, 1e-3)
            mu = float(intercept)
            # Draw from left tail below truncation quantile
            u_low = rng.uniform(1e-4, max(q_miss, 0.05), size=int(miss_idx.sum()))
            draws = mu + sigma * stats.norm.ppf(u_low)
            out.loc[miss_idx, col] = np.power(2.0, draws)
    elif m == "knn":
        col_means = out.mean(axis=0).fillna(0.0)
        work = out.fillna(col_means).values
        k = max(1, min(int(k_neighbors), n_samples - 1))
        for i in range(n_samples):
            for j in range(n_feats):
                if np.isnan(df.iat[i, j]):
                    valid_rows = [r for r in range(n_samples) if r != i and not np.isnan(df.iat[r, j])]
                    if not valid_rows:
                        out.iat[i, j] = float(col_means.iloc[j])
                        continue
                    dists = np.array([np.linalg.norm(work[i] - work[r]) for r in valid_rows])
                    nn_order = np.argsort(dists)[: min(k, len(valid_rows))]
                    w = 1.0 / np.maximum(dists[nn_order], 1e-6)
                    vals = np.array([df.iat[valid_rows[idx], j] for idx in nn_order])
                    out.iat[i, j] = float(np.sum(w * vals) / np.sum(w))
    else:
        raise ValueError("method must be one of 'qrilc', 'knn', or 'half_min'.")

    lines = [
        f"# Metabolomics Missing Value Imputation ({m.upper()})",
        f"Matrix shape: {n_samples} samples x {n_feats} features",
        f"Imputed entries: {total_missing} ({total_missing / (n_samples * n_feats) * 100:.2f}%)",
        "Feature | Missing | Obs Median | Imputed Mean",
    ]
    for col in df.columns:
        miss = df[col].isna()
        if miss.any():
            obs_med = float(df.loc[~miss, col].median()) if (~miss).any() else float("nan")
            imp_mean = float(out.loc[miss, col].mean())
            lines.append(f"{col} | {int(miss.sum()):7d} | {obs_med:10.3f} | {imp_mean:12.3f}")
    return "\n".join(lines)


def run_univariate_metabolite_volcano(
    abundance_matrix: dict[str, list[float]],
    group_labels: list[str],
    case_label: str,
    control_label: str,
    fdr_threshold: float = 0.05,
    log2fc_threshold: float = 1.0,
) -> str:
    """Perform Welch t-test volcano analysis with Benjamini-Hochberg FDR adjustment.

    Parameters
    ----------
    abundance_matrix : dict[str, list[float]]
        Mapping from metabolite name to non-negative intensity values across samples.
    group_labels : list[str]
        Class label per sample matching the abundance lists.
    case_label : str
        Treatment / disease group name.
    control_label : str
        Reference / control group name.
    fdr_threshold : float, default=0.05
        Benjamini-Hochberg adjusted p-value cutoff.
    log2fc_threshold : float, default=1.0
        Absolute log2 fold-change cutoff.

    Returns
    -------
    str
        Research log summarizing differential metabolites, log2FC, p-values, and BH-FDR.
    """
    df = pd.DataFrame(abundance_matrix, dtype=float)
    labels = np.asarray(group_labels)
    case_mask = labels == case_label
    ctrl_mask = labels == control_label
    if case_mask.sum() < 2 or ctrl_mask.sum() < 2:
        raise ValueError("Both case and control groups require at least 2 samples.")

    rows = []
    for feat in df.columns:
        x_case = df.loc[case_mask, feat].dropna().values
        x_ctrl = df.loc[ctrl_mask, feat].dropna().values
        mean_case = float(np.mean(x_case))
        mean_ctrl = float(np.mean(x_ctrl))
        log2fc = math.log2(max(mean_case, 1e-12) / max(mean_ctrl, 1e-12))
        t_stat, p_val = stats.ttest_ind(np.log2(x_case + 1.0), np.log2(x_ctrl + 1.0), equal_var=False)
        if np.isnan(p_val):
            p_val = 1.0
        rows.append(
            {
                "metabolite": feat,
                "log2fc": float(log2fc),
                "t_stat": float(0.0 if np.isnan(t_stat) else t_stat),
                "p_value": float(p_val),
            }
        )

    res = pd.DataFrame(rows)
    # Benjamini-Hochberg step-up FDR
    n = len(res)
    order = np.argsort(res["p_value"].values)
    ranked_p = res["p_value"].values[order]
    bh = np.minimum.accumulate((ranked_p * n / np.arange(1, n + 1))[::-1])[::-1]
    bh = np.clip(bh, 0.0, 1.0)
    fdr = np.empty(n, dtype=float)
    fdr[order] = bh
    res["fdr"] = fdr
    res["direction"] = np.where(
        (res["fdr"] <= fdr_threshold) & (res["log2fc"] >= log2fc_threshold),
        "UP",
        np.where((res["fdr"] <= fdr_threshold) & (res["log2fc"] <= -log2fc_threshold), "DOWN", "NS"),
    )
    res = res.sort_values(["fdr", "p_value"]).reset_index(drop=True)

    n_up = int((res["direction"] == "UP").sum())
    n_dn = int((res["direction"] == "DOWN").sum())
    lines = [
        f"# Univariate Differential Metabolite Analysis ({case_label} vs {control_label})",
        f"Samples: {int(case_mask.sum())} {case_label} vs {int(ctrl_mask.sum())} {control_label} | Features: {n}",
        f"Significant (FDR <= {fdr_threshold}, |log2FC| >= {log2fc_threshold}): {n_up} UP, {n_dn} DOWN",
        "",
        "Metabolite | log2FC | Welch t | p-value | BH-FDR | Call",
    ]
    for _, r in res.head(30).iterrows():
        lines.append(
            f"{r['metabolite']} | {r['log2fc']:+6.3f} | {r['t_stat']:+7.3f} | "
            f"{r['p_value']:.3e} | {r['fdr']:.3e} | {r['direction']}"
        )
    return "\n".join(lines)


def compute_plsda_vip_biomarkers(
    abundance_matrix: dict[str, list[float]],
    binary_labels: list[int],
    n_components: int = 2,
    vip_threshold: float = 1.0,
) -> str:
    """Fit a NIPALS PLS-DA model and compute Variable Importance in Projection (VIP) scores.

    Also reports R2Y (explained response variance) and leave-one-out cross-validated Q2Y.

    Parameters
    ----------
    abundance_matrix : dict[str, list[float]]
        Mapping from feature name to sample abundances.
    binary_labels : list[int]
        Binary class indicators (0 or 1) per sample.
    n_components : int, default=2
        Number of latent PLS components.
    vip_threshold : float, default=1.0
        VIP cutoff used to highlight discriminant biomarkers.

    Returns
    -------
    str
        Research log with R2Y, LOOCV Q2Y, and ranked metabolite VIP scores.
    """
    df = pd.DataFrame(abundance_matrix, dtype=float)
    y_raw = np.asarray(binary_labels, dtype=float)
    n_samples, p = df.shape
    if len(y_raw) != n_samples or len(np.unique(y_raw)) != 2:
        raise ValueError("binary_labels must match sample count and contain exactly 2 classes.")
    n_comp = max(1, min(int(n_components), n_samples - 2, p))

    def _fit_pls1(X_mat: np.ndarray, y_vec: np.ndarray, k: int):
        x_mean = X_mat.mean(axis=0)
        x_std = np.where(X_mat.std(axis=0, ddof=1) > 1e-12, X_mat.std(axis=0, ddof=1), 1.0)
        Xs = (X_mat - x_mean) / x_std
        y_mean = float(y_vec.mean())
        yc = y_vec - y_mean

        X_res = Xs.copy()
        y_res = yc.copy()
        W = np.zeros((X_mat.shape[1], k))
        T = np.zeros((X_mat.shape[0], k))
        P = np.zeros((X_mat.shape[1], k))
        q = np.zeros(k)
        ssy = np.zeros(k)

        for a in range(k):
            w = X_res.T @ y_res
            wn = float(np.linalg.norm(w))
            if wn < 1e-12:
                break
            w /= wn
            t = X_res @ w
            tt = float(t @ t)
            if tt < 1e-12:
                break
            p_vec = (X_res.T @ t) / tt
            qa = float((y_res @ t) / tt)
            W[:, a] = w
            T[:, a] = t
            P[:, a] = p_vec
            q[a] = qa
            ssy[a] = (qa**2) * tt
            X_res -= np.outer(t, p_vec)
            y_res -= t * qa

        # Regression coefficients in standardized space: B = W (P^T W)^(-1) q
        ptw = P.T @ W
        B = W @ np.linalg.pinv(ptw) @ q
        return x_mean, x_std, y_mean, W, ssy, B

    X_all = df.values
    x_mean, x_std, y_mean, W, ssy, B = _fit_pls1(X_all, y_raw, n_comp)
    yc_all = y_raw - y_mean
    tss = float(np.sum(yc_all**2))
    y_hat = y_mean + ((X_all - x_mean) / x_std) @ B
    r2y = 1.0 - float(np.sum((y_raw - y_hat) ** 2)) / max(tss, 1e-12)

    # Leave-one-out Q2Y
    loo_preds = np.zeros(n_samples, dtype=float)
    for i in range(n_samples):
        mask = np.ones(n_samples, dtype=bool)
        mask[i] = False
        xm, xs, ym, _, _, b_i = _fit_pls1(X_all[mask], y_raw[mask], n_comp)
        loo_preds[i] = ym + ((X_all[i] - xm) / xs) @ b_i
    q2y = 1.0 - float(np.sum((y_raw - loo_preds) ** 2)) / max(tss, 1e-12)

    # VIP score formula: sqrt(p * sum_a(SSY_a * w_{ja}^2) / sum_a(SSY_a))
    total_ssy = max(float(np.sum(ssy)), 1e-12)
    vip_scores = np.sqrt(p * (W**2 @ ssy) / total_ssy)
    order = np.argsort(vip_scores)[::-1]

    lines = [
        f"# PLS-DA Multivariate Biomarker Ranking ({n_comp} components)",
        f"Samples: {n_samples} | Features: {p} | R2Y = {r2y:.4f} | LOOCV Q2Y = {q2y:.4f}",
        f"Features with VIP >= {vip_threshold:.2f}: {int(np.sum(vip_scores >= vip_threshold))}/{p}",
        "",
        "Rank | Feature | VIP Score | Std Coef",
    ]
    for rank, idx in enumerate(order[:25], start=1):
        lines.append(f"{rank:4d} | {df.columns[idx]} | {vip_scores[idx]:9.4f} | {B[idx]:+8.4f}")
    return "\n".join(lines)


def run_metabolic_pathway_enrichment(
    significant_metabolites: list[str],
    background_metabolites: list[str],
    pathway_definitions: dict[str, list[str]],
    pathway_topology_weights: dict[str, dict[str, float]] | None = None,
) -> str:
    """Run hypergeometric Over-Representation Analysis (ORA) and topology impact scoring.

    Parameters
    ----------
    significant_metabolites : list[str]
        Differential metabolite IDs or names.
    background_metabolites : list[str]
        Complete detected metabolite universe.
    pathway_definitions : dict[str, list[str]]
        Mapping from pathway name to member metabolite IDs.
    pathway_topology_weights : dict[str, dict[str, float]] | None, default=None
        Optional relative-betweenness/centrality weights per pathway (MetaboAnalyst-style impact).

    Returns
    -------
    str
        Research log ranking enriched pathways by Fisher/hypergeometric p-value, BH-FDR, and impact.
    """
    bg = set(background_metabolites) | set(significant_metabolites)
    sig = set(significant_metabolites) & bg
    M = len(bg)
    N = len(sig)
    if M == 0 or N == 0:
        raise ValueError("significant_metabolites and background_metabolites must be non-empty.")

    rows = []
    for pname, members in pathway_definitions.items():
        pm = set(members) & bg
        K = len(pm)
        if K == 0:
            continue
        hits = sorted(pm & sig)
        k = len(hits)
        # Right-tail hypergeometric p-value P(X >= k)
        pval = float(stats.hypergeom.sf(k - 1, M, K, N)) if k > 0 else 1.0
        expected = K * N / M
        fold_enrich = k / max(expected, 1e-12)
        if pathway_topology_weights and pname in pathway_topology_weights:
            w_map = pathway_topology_weights[pname]
            total_w = sum(w_map.get(m, 0.0) for m in pm)
            impact = sum(w_map.get(m, 0.0) for m in hits) / max(total_w, 1e-12)
        else:
            impact = k / K
        rows.append(
            {
                "pathway": pname,
                "hits": k,
                "pathway_size": K,
                "expected": expected,
                "fold_enrichment": fold_enrich,
                "impact": impact,
                "p_value": pval,
                "matched_list": hits,
            }
        )

    if not rows:
        return "# Metabolic Pathway Enrichment\nNo pathway members overlapped with the background universe."

    res = pd.DataFrame(rows)
    n_pw = len(res)
    order = np.argsort(res["p_value"].values)
    rp = res["p_value"].values[order]
    bh = np.clip(np.minimum.accumulate((rp * n_pw / np.arange(1, n_pw + 1))[::-1])[::-1], 0.0, 1.0)
    fdr = np.empty(n_pw, dtype=float)
    fdr[order] = bh
    res["fdr"] = fdr
    res = res.sort_values(["p_value", "impact"], ascending=[True, False]).reset_index(drop=True)

    lines = [
        "# Metabolic Pathway Over-Representation & Topology Analysis",
        f"Significant hits: {N} | Background universe: {M} | Pathways tested: {n_pw}",
        "",
        "Pathway | Hits/Size | FoldEnrich | Impact | p-value | BH-FDR",
    ]
    for _, r in res.iterrows():
        lines.append(
            f"{r['pathway']} | {int(r['hits'])}/{int(r['pathway_size'])} | "
            f"{r['fold_enrichment']:10.2f} | {r['impact']:6.3f} | {r['p_value']:.3e} | {r['fdr']:.3e}"
        )
    return "\n".join(lines)


def correct_13c_isotopologue_natural_abundance(
    formula: str,
    observed_mid: list[float],
    n_labeled_carbons: int | None = None,
) -> str:
    """Correct 13C stable-isotope tracing Mass Isotopologue Distributions (MID) for natural abundance.

    Builds the exact natural-abundance transition matrix for both unlabeled backbone carbons
    and non-carbon heteroatoms (H, N, O, S, Si), then solves the non-negative least-squares
    deconvolution problem to recover true tracer-derived 13C isotopologue fractions and
    Fractional Enrichment (FE).

    Parameters
    ----------
    formula : str
        Molecular formula of the measured metabolite or derivatized fragment (e.g., 'C3H6O3').
    observed_mid : list[float]
        Measured M+0 .. M+n peak intensities or fractions (length = n_labeled_carbons + 1).
    n_labeled_carbons : int | None, default=None
        Number of tracer-eligible carbon atoms (defaults to total C count in ``formula``).

    Returns
    -------
    str
        Research log with corrected M+0..M+n isotopologue fractions, residual norm, and fractional enrichment.
    """
    counts = _parse_formula(formula)
    total_c = counts.get("C", 0)
    n_c = total_c if n_labeled_carbons is None else int(n_labeled_carbons)
    if n_c <= 0 or n_c > total_c:
        raise ValueError(f"n_labeled_carbons ({n_c}) must be in [1, {total_c}].")
    obs = np.asarray(observed_mid, dtype=float)
    if len(obs) != n_c + 1 or np.sum(obs) <= 0:
        raise ValueError(f"observed_mid must have length {n_c + 1} with positive sum.")
    obs_norm = obs / float(np.sum(obs))

    # Heteroatom + non-tracer carbon background isotope vector
    bg_counts = dict(counts)
    bg_counts["C"] = total_c - n_c
    bg_iso = _convolve_isotopes(bg_counts, max_shift=n_c)

    # Build lower-triangular natural-abundance correction matrix A where obs ~= A @ true_mid
    p_c13 = 0.0107
    A = np.zeros((n_c + 1, n_c + 1), dtype=float)
    for j in range(n_c + 1):
        # j carbons are 13C-labeled; remaining (n_c - j) carbons carry natural 13C abundance
        rem_c = n_c - j
        c_nat = np.array([stats.binom.pmf(k, rem_c, p_c13) for k in range(n_c + 1 - j)])
        col_dist = np.convolve(c_nat, bg_iso)[: n_c + 1 - j]
        A[j:, j] = col_dist

    sol, residual = optimize.nnls(A, obs_norm)
    corrected = sol / max(float(np.sum(sol)), 1e-12)
    frac_enrichment = float(np.sum(np.arange(n_c + 1) * corrected) / n_c)

    lines = [
        f"# 13C-MFA Natural Abundance Isotopologue Correction ({formula}, C_tracer={n_c})",
        f"NNLS residual L2 norm: {residual:.6f}",
        f"Fractional 13C Enrichment (FE): {frac_enrichment * 100.0:.2f}%",
        "",
        "Isotopologue | Raw Fraction | Corrected Fraction",
    ]
    for k in range(n_c + 1):
        lines.append(f"M+{k:<10d} | {obs_norm[k]:12.5f} | {corrected[k]:18.5f}")
    return "\n".join(lines)


def classify_lipids_kendrick_mass_defect(
    observed_masses: list[float],
    reference_classes: dict[str, tuple[float, float]] | None = None,
    kmd_tolerance: float = 0.015,
) -> str:
    """Compute CH2-scaled Kendrick Mass (KM) and Kendrick Mass Defect (KMD) for lipidomics.

    Homologous lipid series differing by CH2 units share identical KMD values (within mass
    accuracy tolerance), enabling rapid lipid-class grouping from high-resolution MS1 peaks.

    Parameters
    ----------
    observed_masses : list[float]
        Measured neutral or adducted lipid masses (Da).
    reference_classes : dict[str, tuple[float, float]] | None, default=None
        Optional mapping from class name to ``(nominal_kmd_center, expected_mass_min)``.
        Defaults to canonical neutral-mass KMD centers for common lipid classes.
    kmd_tolerance : float, default=0.015
        Maximum allowed |KMD - reference_kmd| for class assignment.

    Returns
    -------
    str
        Research log with Kendrick Mass, Nominal KM, KMD, and homologous-series class calls.
    """
    if not observed_masses:
        raise ValueError("observed_masses cannot be empty.")
    ch2_exact = ATOMIC_ISOTOPES["C"][0] + 2.0 * ATOMIC_ISOTOPES["H"][0]  # 14.015650064
    scale = 14.0 / ch2_exact

    # Canonical neutral-mass KMD centers derived directly from exact IUPAC formulas
    if reference_classes is None:
        canonical_formulas = {
            "FattyAcid_sat": ("C16H32O2", 140.0),
            "Ceramide_d18:1": ("C34H67NO3", 480.0),
            "PC_sat": ("C40H80NO8P", 650.0),
            "PE_sat": ("C37H74NO8P", 600.0),
            "TAG_sat": ("C51H98O6", 700.0),
        }
        refs = {}
        for cls_name, (f_str, min_m) in canonical_formulas.items():
            km_ref = _exact_neutral_mass(_parse_formula(f_str)) * scale
            refs[cls_name] = (round(km_ref) - km_ref, min_m)
    else:
        refs = reference_classes

    lines = [
        f"# Lipidomics Kendrick Mass Defect (CH2 base = {ch2_exact:.6f} Da)",
        "Exact Mass | Kendrick Mass | Nominal KM | KMD | Matched Class",
    ]
    for m in observed_masses:
        km = m * scale
        nkm = round(km)
        kmd = nkm - km
        best_cls = "Unassigned"
        best_err = kmd_tolerance
        for cls_name, (ref_kmd, min_m) in refs.items():
            if m >= min_m and abs(kmd - ref_kmd) <= best_err:
                best_err = abs(kmd - ref_kmd)
                best_cls = cls_name
        lines.append(f"{m:10.5f} | {km:13.5f} | {nkm:10d} | {kmd:+.5f} | {best_cls}")
    return "\n".join(lines)


def diagnose_metabolomics_batch_effects(
    abundance_matrix: dict[str, list[float]],
    batch_labels: list[str],
    biological_labels: list[str] | None = None,
) -> str:
    """Quantify metabolomics batch effects via PCA variance-explained ANOVA and silhouette score.

    Computes principal components on autoscaled log2 abundances, tests association between
    top PCs and analytical batch via one-way ANOVA F-tests (and biological group if provided),
    and computes mean batch silhouette width to diagnose whether batch correction is needed.

    Parameters
    ----------
    abundance_matrix : dict[str, list[float]]
        Mapping from feature name to sample intensity lists.
    batch_labels : list[str]
        Analytical batch identifier per sample.
    biological_labels : list[str] | None, default=None
        Optional biological condition label per sample to compare biological vs batch signal.

    Returns
    -------
    str
        Research log summarizing PCA variance ratios, batch vs biology ANOVA R2/p-values, and recommendation.
    """
    df = pd.DataFrame(abundance_matrix, dtype=float)
    batches = np.asarray(batch_labels)
    n_samples, n_feats = df.shape
    if len(batches) != n_samples or len(np.unique(batches)) < 2:
        raise ValueError("batch_labels must match sample count and include at least 2 batches.")

    X = np.log2(np.maximum(df.values, 0.0) + 1.0)
    X_std = np.where(X.std(axis=0, ddof=1) > 1e-12, X.std(axis=0, ddof=1), 1.0)
    Xz = (X - X.mean(axis=0)) / X_std
    U, S, _ = np.linalg.svd(Xz, full_matrices=False)
    var_exp = (S**2) / max(float(np.sum(S**2)), 1e-12)
    n_pcs = min(3, U.shape[1])
    scores = U[:, :n_pcs] * S[:n_pcs]

    def _anova_eta2(vals: np.ndarray, grp: np.ndarray) -> tuple[float, float]:
        uniq = np.unique(grp)
        groups = [vals[grp == g] for g in uniq]
        f_stat, p_val = stats.f_oneway(*groups)
        grand = float(np.mean(vals))
        ss_between = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups)
        ss_total = float(np.sum((vals - grand) ** 2))
        eta2 = ss_between / max(ss_total, 1e-12)
        return float(eta2), float(1.0 if np.isnan(p_val) else p_val)

    # Batch silhouette score on PC1-PC2 space
    coords = scores[:, : min(2, n_pcs)]
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    sil_vals = []
    uniq_b = np.unique(batches)
    for i in range(n_samples):
        same = [j for j in range(n_samples) if j != i and batches[j] == batches[i]]
        a_i = float(np.mean(dmat[i, same])) if same else 0.0
        b_i = min(float(np.mean(dmat[i, batches == b])) for b in uniq_b if b != batches[i])
        sil_vals.append((b_i - a_i) / max(a_i, b_i, 1e-12))
    batch_sil = float(np.mean(sil_vals))

    lines = [
        "# Metabolomics Batch Effect Diagnostics (PCA + ANOVA + Silhouette)",
        f"Samples: {n_samples} | Features: {n_feats} | Batches: {len(uniq_b)}",
        f"Batch silhouette width (PC1-PC2): {batch_sil:+.4f}",
        "",
        "PC | VarExplained | Batch Eta2 (p-value)" + (" | Biology Eta2 (p-value)" if biological_labels else ""),
    ]
    pc1_batch_p = 1.0
    for k in range(n_pcs):
        b_eta, b_p = _anova_eta2(scores[:, k], batches)
        if k == 0:
            pc1_batch_p = b_p
        row_str = f"PC{k + 1} | {var_exp[k] * 100:11.2f}% | {b_eta:.3f} (p={b_p:.3e})"
        if biological_labels is not None:
            bio_eta, bio_p = _anova_eta2(scores[:, k], np.asarray(biological_labels))
            row_str += f" | {bio_eta:.3f} (p={bio_p:.3e})"
        lines.append(row_str)

    severity = (
        "SEVERE (batch correction strongly recommended)"
        if (batch_sil > 0.25 or pc1_batch_p < 0.01)
        else "MILD/ACCEPTABLE"
    )
    lines.append(f"\nDiagnosis: {severity}")
    return "\n".join(lines)
