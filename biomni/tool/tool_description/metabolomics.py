description = [
    {
        "description": "Calculate exact monoisotopic mass, average molecular mass, double bond equivalents (DBE), ESI ion m/z, and M+0..M+k theoretical isotope envelope for a chemical formula.",
        "name": "calculate_monoisotopic_mass_and_isotopes",
        "optional_parameters": [
            {
                "default": "neutral",
                "description": "Ionization state: 'neutral', '[M+H]+', '[M-H]-', '[M+Na]+', or '[M+NH4]+'",
                "name": "ion_mode",
                "type": "str",
            },
            {
                "default": 5,
                "description": "Maximum nominal isotope shift k for M+0..M+k distribution",
                "name": "max_isotope_shift",
                "type": "int",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Molecular formula string (e.g., 'C6H12O6', 'C8H10N4O2')",
                "name": "formula",
                "type": "str",
            }
        ],
    },
    {
        "description": "Annotate an observed MS1 precursor m/z against a candidate metabolite library across positive or negative ESI adducts with optional M+1/M+0 isotope ratio filtering.",
        "name": "annotate_ms1_adducts_and_formulas",
        "optional_parameters": [
            {
                "default": "positive",
                "description": "Ionization polarity: 'positive' or 'negative'",
                "name": "polarity",
                "type": "str",
            },
            {
                "default": 10.0,
                "description": "Maximum allowed absolute mass error in parts per million (ppm)",
                "name": "ppm_tolerance",
                "type": "float",
            },
            {
                "default": None,
                "description": "Optional observed M+1 / M+0 isotope intensity ratio for candidate disambiguation",
                "name": "observed_m1_ratio",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Measured high-resolution MS1 precursor m/z",
                "name": "observed_mz",
                "type": "float",
            },
            {
                "default": None,
                "description": "List of candidate dicts containing 'name' and 'formula' (and optional 'id')",
                "name": "candidate_library",
                "type": "list",
            },
        ],
    },
    {
        "description": "Compute standard cosine and GNPS-style modified cosine MS/MS spectral similarity via optimal bipartite fragment matching.",
        "name": "compute_msms_spectral_similarity",
        "optional_parameters": [
            {
                "default": None,
                "description": "Query precursor m/z enabling neutral-loss shifted modified cosine matching",
                "name": "query_precursor_mz",
                "type": "float",
            },
            {
                "default": None,
                "description": "Library precursor m/z enabling neutral-loss shifted modified cosine matching",
                "name": "library_precursor_mz",
                "type": "float",
            },
            {
                "default": 0.02,
                "description": "Fragment m/z tolerance window in Daltons",
                "name": "mz_tolerance",
                "type": "float",
            },
            {
                "default": 0.5,
                "description": "Intensity weighting exponent (0.5 for square-root scaling)",
                "name": "intensity_power",
                "type": "float",
            },
            {
                "default": 0.0,
                "description": "Fragment m/z weighting exponent",
                "name": "mz_power",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Query MS/MS spectrum as list of (mz, intensity) tuples",
                "name": "query_peaks",
                "type": "list",
            },
            {
                "default": None,
                "description": "Reference library MS/MS spectrum as list of (mz, intensity) tuples",
                "name": "library_peaks",
                "type": "list",
            },
        ],
    },
    {
        "description": "Compute Kovats (isothermal) or Van den Dool-Kratz (temperature-programmed) retention indices from n-alkane calibration standards.",
        "name": "calibrate_kovats_retention_index",
        "optional_parameters": [
            {
                "default": "temperature_programmed",
                "description": "Interpolation mode: 'temperature_programmed' or 'isothermal'",
                "name": "mode",
                "type": "str",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "List of (carbon_number, retention_time) calibration pairs for n-alkanes",
                "name": "alkane_standards",
                "type": "list",
            },
            {
                "default": None,
                "description": "List of analyte retention times to convert to retention index units",
                "name": "query_retention_times",
                "type": "list",
            },
        ],
    },
    {
        "description": "Detect and integrate extracted ion chromatogram (EIC) peaks with baseline subtraction, SNR estimation, FWHM, and trapezoidal area.",
        "name": "integrate_chromatographic_peaks",
        "optional_parameters": [
            {
                "default": 3.0,
                "description": "Minimum signal-to-noise ratio required to call a chromatographic peak",
                "name": "min_snr",
                "type": "float",
            },
            {
                "default": None,
                "description": "Optional minimum peak height prominence above baseline",
                "name": "min_prominence",
                "type": "float",
            },
            {
                "default": 10.0,
                "description": "Intensity percentile used to estimate baseline offset",
                "name": "baseline_percentile",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Monotonically increasing scan retention times",
                "name": "retention_times",
                "type": "list",
            },
            {
                "default": None,
                "description": "Ion intensity values aligned with retention_times",
                "name": "intensities",
                "type": "list",
            },
        ],
    },
    {
        "description": "Normalize a metabolite abundance matrix using Probabilistic Quotient Normalization (PQN), Total Ion Current (TIC), or median normalization with optional log2 scaling.",
        "name": "normalize_metabolomics_abundances",
        "optional_parameters": [
            {
                "default": "pqn",
                "description": "Normalization algorithm: 'pqn', 'tic', or 'median'",
                "name": "method",
                "type": "str",
            },
            {
                "default": True,
                "description": "Whether to apply log2(x + 1) transform after dilution normalization",
                "name": "log_transform",
                "type": "bool",
            },
            {
                "default": None,
                "description": "Optional CSV output filepath for the normalized abundance matrix",
                "name": "output_csv",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Dict mapping feature names to equal-length lists of non-negative sample intensities",
                "name": "abundance_matrix",
                "type": "dict",
            }
        ],
    },
    {
        "description": "Correct LC-MS injection-order signal drift using QC-RLSC tricube LOESS regression and evaluate pre/post QC RSD (%).",
        "name": "correct_qc_loess_signal_drift",
        "optional_parameters": [
            {
                "default": 0.75,
                "description": "LOESS smoothing bandwidth fraction in (0, 1]",
                "name": "bandwidth",
                "type": "float",
            },
            {
                "default": 30.0,
                "description": "Maximum post-correction QC RSD (%) for retaining a feature",
                "name": "max_qc_rsd_pct",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "List of sequential run injection indices",
                "name": "injection_order",
                "type": "list",
            },
            {
                "default": None,
                "description": "Boolean mask identifying pooled QC injections",
                "name": "is_qc",
                "type": "list",
            },
            {
                "default": None,
                "description": "Dict mapping feature names to raw intensity lists aligned with injection_order",
                "name": "feature_intensities",
                "type": "dict",
            },
        ],
    },
    {
        "description": "Impute missing metabolomics feature intensities via left-censored QRILC, kNN, or half-minimum imputation.",
        "name": "impute_metabolomics_missing_values",
        "optional_parameters": [
            {
                "default": "qrilc",
                "description": "Imputation method: 'qrilc', 'knn', or 'half_min'",
                "name": "method",
                "type": "str",
            },
            {
                "default": 5,
                "description": "Number of nearest neighbors when method='knn'",
                "name": "k_neighbors",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for reproducible QRILC left-tail draws",
                "name": "random_seed",
                "type": "int",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Dict mapping feature names to sample intensity lists containing None/NaN missing entries",
                "name": "abundance_matrix",
                "type": "dict",
            }
        ],
    },
    {
        "description": "Run univariate Welch t-test differential metabolite volcano analysis with Benjamini-Hochberg FDR correction.",
        "name": "run_univariate_metabolite_volcano",
        "optional_parameters": [
            {
                "default": 0.05,
                "description": "Benjamini-Hochberg FDR significance threshold",
                "name": "fdr_threshold",
                "type": "float",
            },
            {
                "default": 1.0,
                "description": "Absolute log2 fold-change threshold for UP/DOWN calls",
                "name": "log2fc_threshold",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Dict mapping metabolite names to sample intensity lists",
                "name": "abundance_matrix",
                "type": "dict",
            },
            {
                "default": None,
                "description": "List of group labels per sample",
                "name": "group_labels",
                "type": "list",
            },
            {
                "default": None,
                "description": "Case / treatment group label",
                "name": "case_label",
                "type": "str",
            },
            {
                "default": None,
                "description": "Control / reference group label",
                "name": "control_label",
                "type": "str",
            },
        ],
    },
    {
        "description": "Fit a NIPALS PLS-DA model to rank discriminant metabolite biomarkers by Variable Importance in Projection (VIP) with R2Y and LOOCV Q2Y.",
        "name": "compute_plsda_vip_biomarkers",
        "optional_parameters": [
            {
                "default": 2,
                "description": "Number of PLS latent components",
                "name": "n_components",
                "type": "int",
            },
            {
                "default": 1.0,
                "description": "VIP score threshold for highlighting candidate biomarkers",
                "name": "vip_threshold",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Dict mapping metabolite names to sample abundance lists",
                "name": "abundance_matrix",
                "type": "dict",
            },
            {
                "default": None,
                "description": "Binary class indicators (0 or 1) per sample",
                "name": "binary_labels",
                "type": "list",
            },
        ],
    },
    {
        "description": "Perform hypergeometric metabolic pathway Over-Representation Analysis (ORA) with BH-FDR adjustment and optional topology impact scoring.",
        "name": "run_metabolic_pathway_enrichment",
        "optional_parameters": [
            {
                "default": None,
                "description": "Optional dict mapping pathway name to {metabolite: centrality_weight} for topology impact",
                "name": "pathway_topology_weights",
                "type": "dict",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "List of significant differential metabolite IDs or names",
                "name": "significant_metabolites",
                "type": "list",
            },
            {
                "default": None,
                "description": "Complete detected background metabolite universe",
                "name": "background_metabolites",
                "type": "list",
            },
            {
                "default": None,
                "description": "Dict mapping pathway names to lists of member metabolites",
                "name": "pathway_definitions",
                "type": "dict",
            },
        ],
    },
    {
        "description": "Correct 13C stable-isotope tracing Mass Isotopologue Distributions (MID) for natural abundance via NNLS deconvolution and compute fractional enrichment.",
        "name": "correct_13c_isotopologue_natural_abundance",
        "optional_parameters": [
            {
                "default": None,
                "description": "Number of tracer-eligible carbons (defaults to total C count in formula)",
                "name": "n_labeled_carbons",
                "type": "int",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Chemical formula of the measured metabolite or fragment (e.g., 'C3H6O3')",
                "name": "formula",
                "type": "str",
            },
            {
                "default": None,
                "description": "Observed M+0..M+n peak intensities or fractions",
                "name": "observed_mid",
                "type": "list",
            },
        ],
    },
    {
        "description": "Compute CH2-scaled Kendrick Mass and Kendrick Mass Defect (KMD) to group and classify homologous lipid series from high-resolution MS1 masses.",
        "name": "classify_lipids_kendrick_mass_defect",
        "optional_parameters": [
            {
                "default": None,
                "description": "Optional dict mapping lipid class names to (kmd_center, min_mass) tuples",
                "name": "reference_classes",
                "type": "dict",
            },
            {
                "default": 0.015,
                "description": "Maximum allowed absolute KMD deviation for class assignment",
                "name": "kmd_tolerance",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "List of observed exact lipid neutral masses in Daltons",
                "name": "observed_masses",
                "type": "list",
            }
        ],
    },
    {
        "description": "Diagnose analytical batch effects in metabolomics datasets via PCA variance-explained ANOVA Eta2/p-values and batch silhouette width.",
        "name": "diagnose_metabolomics_batch_effects",
        "optional_parameters": [
            {
                "default": None,
                "description": "Optional biological group labels per sample to contrast biological vs batch variance",
                "name": "biological_labels",
                "type": "list",
            }
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Dict mapping feature names to sample intensity lists",
                "name": "abundance_matrix",
                "type": "dict",
            },
            {
                "default": None,
                "description": "Batch identifier per sample",
                "name": "batch_labels",
                "type": "list",
            },
        ],
    },
]
