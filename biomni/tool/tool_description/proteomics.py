description = [
    {
        "name": "digest_protein_in_silico",
        "description": "Perform in-silico enzymatic digestion (trypsin, LysC, chymotrypsin, GluC) and compute exact monoisotopic peptide masses and +1/+2/+3 m/z values.",
        "required_parameters": [
            {"name": "sequence", "type": "str", "description": "Protein amino-acid sequence in one-letter IUPAC code."}
        ],
        "optional_parameters": [
            {
                "name": "enzyme",
                "type": "str",
                "default": "trypsin",
                "description": "Protease cleavage rule: trypsin, lysc, chymotrypsin, or gluc.",
            },
            {
                "name": "max_missed_cleavages",
                "type": "int",
                "default": 2,
                "description": "Maximum allowed missed cleavage sites.",
            },
            {"name": "min_length", "type": "int", "default": 6, "description": "Minimum peptide residue length."},
            {"name": "max_length", "type": "int", "default": 50, "description": "Maximum peptide residue length."},
            {
                "name": "fixed_carbamidomethyl",
                "type": "bool",
                "default": True,
                "description": "Apply +57.021464 Da fixed modification to cysteines.",
            },
        ],
    },
    {
        "name": "compute_peptide_fragment_ions",
        "description": "Compute exact monoisotopic b- and y-series MS/MS fragment ion m/z values for a peptide sequence with optional variable modifications.",
        "required_parameters": [{"name": "peptide", "type": "str", "description": "Peptide amino-acid sequence."}],
        "optional_parameters": [
            {
                "name": "charge_states",
                "type": "list[int]",
                "default": [1, 2],
                "description": "Fragment ion charge states to compute.",
            },
            {
                "name": "fixed_carbamidomethyl",
                "type": "bool",
                "default": True,
                "description": "Apply carbamidomethylation on cysteines.",
            },
            {
                "name": "variable_modifications",
                "type": "dict[int, float]",
                "default": None,
                "description": "Optional 1-indexed residue mass shifts in Da.",
            },
        ],
    },
    {
        "name": "simulate_peptide_isotopic_envelope",
        "description": "Simulate C13/N15/S34 peptide isotopic envelope probabilities and m/z positions via polynomial convolution.",
        "required_parameters": [{"name": "peptide", "type": "str", "description": "Peptide amino-acid sequence."}],
        "optional_parameters": [
            {"name": "charge", "type": "int", "default": 2, "description": "Precursor charge state."},
            {
                "name": "num_peaks",
                "type": "int",
                "default": 6,
                "description": "Number of isotopic peaks starting at M+0.",
            },
            {
                "name": "fixed_carbamidomethyl",
                "type": "bool",
                "default": True,
                "description": "Include carbamidomethyl C2H3NO atoms on cysteines.",
            },
        ],
    },
    {
        "name": "score_ms2_spectrum_similarity",
        "description": "Compute square-root cosine similarity, normalized spectral contrast angle, and ppm mass accuracy between observed and reference MS/MS spectra.",
        "required_parameters": [
            {"name": "observed_mz", "type": "list[float]", "description": "Observed fragment m/z array."},
            {"name": "observed_intensity", "type": "list[float]", "description": "Observed fragment intensity array."},
            {"name": "reference_mz", "type": "list[float]", "description": "Reference fragment m/z array."},
            {
                "name": "reference_intensity",
                "type": "list[float]",
                "description": "Reference fragment intensity array.",
            },
        ],
        "optional_parameters": [
            {
                "name": "ppm_tolerance",
                "type": "float",
                "default": 20.0,
                "description": "Fragment matching mass tolerance in ppm.",
            }
        ],
    },
    {
        "name": "compute_target_decoy_fdr",
        "description": "Compute monotone target-decoy q-values and accepted target PSM count at a specified FDR threshold.",
        "required_parameters": [
            {"name": "scores", "type": "list[float]", "description": "PSM identification scores."},
            {"name": "is_decoy", "type": "list[bool]", "description": "Boolean decoy flags aligned with scores."},
        ],
        "optional_parameters": [
            {"name": "fdr_threshold", "type": "float", "default": 0.01, "description": "Target q-value threshold."},
            {
                "name": "higher_is_better",
                "type": "bool",
                "default": True,
                "description": "Whether higher scores indicate stronger matches.",
            },
        ],
    },
    {
        "name": "normalize_lfq_maxlfq_ratios",
        "description": "Normalize label-free quantification intensities across samples by solving pairwise median log2 ratio shifts.",
        "required_parameters": [
            {
                "name": "intensity_matrix",
                "type": "list[list[float | None]]",
                "description": "Feature-by-sample intensity matrix with None for missing values.",
            }
        ],
        "optional_parameters": [
            {
                "name": "log2_input",
                "type": "bool",
                "default": False,
                "description": "Whether input values are already log2-transformed.",
            }
        ],
    },
    {
        "name": "deconvolve_tmt_reporter_isotopes",
        "description": "Correct TMT/iTRAQ reporter-ion isotopic bleed-through across multiplexing channels using non-negative matrix deconvolution.",
        "required_parameters": [
            {
                "name": "observed_channels",
                "type": "list[list[float]]",
                "description": "PSM-by-channel observed reporter intensities.",
            },
            {
                "name": "impurity_matrix",
                "type": "list[list[float]]",
                "description": "Square channel impurity mixing matrix.",
            },
        ],
        "optional_parameters": [],
    },
    {
        "name": "run_moderated_differential_proteomics",
        "description": "Run limma-style empirical-Bayes moderated two-sample t-tests with Benjamini-Hochberg FDR adjustment across log2 protein abundances.",
        "required_parameters": [
            {"name": "protein_ids", "type": "list[str]", "description": "Protein identifiers."},
            {
                "name": "group_a_log2",
                "type": "list[list[float]]",
                "description": "Control group log2 abundances (N_proteins x N_a).",
            },
            {
                "name": "group_b_log2",
                "type": "list[list[float]]",
                "description": "Treatment group log2 abundances (N_proteins x N_b).",
            },
        ],
        "optional_parameters": [
            {
                "name": "fdr_alpha",
                "type": "float",
                "default": 0.05,
                "description": "BH-adjusted p-value significance cutoff.",
            },
            {
                "name": "log2fc_threshold",
                "type": "float",
                "default": 1.0,
                "description": "Minimum absolute log2 fold-change cutoff.",
            },
        ],
    },
    {
        "name": "score_ptm_site_localization_ascore",
        "description": "Calculate binomial PTM site-localization Ascore and posterior site probability from site-determining fragment ion matches.",
        "required_parameters": [
            {
                "name": "n_site_determining_ions",
                "type": "int",
                "description": "Total theoretical site-determining ions.",
            },
            {
                "name": "n_matched_best_site",
                "type": "int",
                "description": "Matched ions supporting the top candidate site.",
            },
            {
                "name": "n_matched_runner_up",
                "type": "int",
                "description": "Matched ions supporting the second candidate site.",
            },
        ],
        "optional_parameters": [
            {"name": "peak_depth", "type": "int", "default": 5, "description": "Retained top peaks per 100 Da window."},
            {"name": "mz_window_da", "type": "float", "default": 100.0, "description": "Window width in Da."},
        ],
    },
    {
        "name": "compute_protein_sequence_coverage",
        "description": "Calculate residue-level protein sequence coverage, depth statistics, and proteotypic peptide uniqueness against an optional background proteome.",
        "required_parameters": [
            {"name": "protein_sequence", "type": "str", "description": "Target protein sequence."},
            {"name": "identified_peptides", "type": "list[str]", "description": "Observed peptide sequences."},
        ],
        "optional_parameters": [
            {
                "name": "background_proteome",
                "type": "dict[str, str]",
                "default": None,
                "description": "Optional mapping of protein IDs to sequences for uniqueness checks.",
            }
        ],
    },
    {
        "name": "predict_peptide_retention_index",
        "description": "Estimate reversed-phase C18 HPLC retention indices from amino-acid hydrophobicity, peptide length compressibility, and N-terminal effects.",
        "required_parameters": [{"name": "peptides", "type": "list[str]", "description": "List of peptide sequences."}],
        "optional_parameters": [],
    },
    {
        "name": "evaluate_dia_window_isolation_scheme",
        "description": "Construct equal-density variable-width DIA mass-spectrometry isolation windows and quantify precursor crowding reduction versus fixed windows.",
        "required_parameters": [
            {
                "name": "precursor_mz_values",
                "type": "list[float]",
                "description": "Observed precursor m/z distribution.",
            }
        ],
        "optional_parameters": [
            {"name": "num_windows", "type": "int", "default": 24, "description": "Number of DIA isolation windows."},
            {"name": "mz_min", "type": "float", "default": 400.0, "description": "Lower m/z scan bound."},
            {"name": "mz_max", "type": "float", "default": 1200.0, "description": "Upper m/z scan bound."},
            {"name": "overlap_da", "type": "float", "default": 1.0, "description": "Window edge overlap in Da."},
        ],
    },
]
