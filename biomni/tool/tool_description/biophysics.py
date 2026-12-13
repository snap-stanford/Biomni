description = [
    {
        "description": "Predicts intrinsically disordered regions (IDRs) in a protein sequence using IUPred2A.",
        "name": "predict_protein_disorder_regions",
        "optional_parameters": [
            {
                "default": 0.5,
                "description": "The disorder score threshold above which a residue is considered disordered",
                "name": "threshold",
                "type": "float",
            },
            {
                "default": "disorder_prediction_results.csv",
                "description": "Filename to save the per-residue disorder scores",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "The amino acid sequence of the protein to analyze",
                "name": "protein_sequence",
                "type": "str",
            }
        ],
    },
    {
        "description": "Quantifies cell morphology and cytoskeletal organization from fluorescence microscopy images.",
        "name": "analyze_cell_morphology_and_cytoskeleton",
        "optional_parameters": [
            {
                "default": "./results",
                "description": "Directory to save output files",
                "name": "output_dir",
                "type": "str",
            },
            {
                "default": "otsu",
                "description": "Method for cell segmentation ('otsu', 'adaptive', or 'manual')",
                "name": "threshold_method",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Path to the fluorescence microscopy image file",
                "name": "image_path",
                "type": "str",
            }
        ],
    },
    {
        "description": "Quantify tissue deformation and flow dynamics from microscopy image sequence.",
        "name": "analyze_tissue_deformation_flow",
        "optional_parameters": [
            {
                "default": "results",
                "description": "Directory to save results",
                "name": "output_dir",
                "type": "str",
            },
            {
                "default": 1.0,
                "description": "Physical scale of pixels (e.g., μm/pixel) for proper scaling of metrics",
                "name": "pixel_scale",
                "type": "float",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Sequence of microscopy images "
                "(either a list of file paths or a "
                "3D numpy array [time, height, "
                "width])",
                "name": "image_sequence",
                "type": "list or numpy.ndarray",
            }
        ],
    },
    {
        "description": "Computes biological electron-transfer rates via nonadiabatic Marcus theory and Page-Moser-Dutton tunneling with detailed-balance diagnostics.",
        "name": "compute_marcus_electron_transfer_rates",
        "optional_parameters": [
            {
                "default": None,
                "description": "Electronic coupling matrix element V_DA in eV for nonadiabatic Marcus rate",
                "name": "coupling_ev",
                "type": "float",
            },
            {
                "default": None,
                "description": "Edge-to-edge cofactor distance in Angstroms for Page-Moser-Dutton rate",
                "name": "edge_distance_angstrom",
                "type": "float",
            },
            {
                "default": 0.76,
                "description": "Protein packing density in [0, 1] for Page-Moser-Dutton decay",
                "name": "packing_density",
                "type": "float",
            },
            {
                "default": 298.15,
                "description": "Temperature in Kelvin",
                "name": "temperature_k",
                "type": "float",
            },
            {
                "default": "marcus_et_results.json",
                "description": "Output JSON path for saving structured electron-transfer results",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Reaction standard free energy change dG0 in eV",
                "name": "delta_g0_ev",
                "type": "float",
            },
            {
                "default": None,
                "description": "Marcus reorganization energy lambda in eV",
                "name": "reorganization_energy_ev",
                "type": "float",
            },
        ],
    },
    {
        "description": "Solves continuous-time biochemical master equations with Wegscheider thermodynamic cycle-affinity audits, stationary fluxes, absorbing quantum yields, MFPTs, and matrix-exponential transients.",
        "name": "solve_biochemical_master_equation",
        "optional_parameters": [
            {
                "default": None,
                "description": "Optional list of N state names",
                "name": "state_names",
                "type": "list[str]",
            },
            {
                "default": None,
                "description": "Optional initial state distribution vector of length N summing to 1",
                "name": "initial_population",
                "type": "list[float]",
            },
            {
                "default": None,
                "description": "Optional absorbing target states (names or indices) for quantum yields and MFPT",
                "name": "absorbing_targets",
                "type": "list[str] | list[int]",
            },
            {
                "default": None,
                "description": "Optional list of time points (in s) for transient matrix-exponential populations",
                "name": "time_points",
                "type": "list[float]",
            },
            {
                "default": 298.15,
                "description": "Temperature in Kelvin",
                "name": "temperature_k",
                "type": "float",
            },
            {
                "default": "master_equation_results.json",
                "description": "Output JSON path for saving structured master-equation diagnostics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Square N x N rate matrix K where K[i][j] (i != j) is the rate i -> j in s^-1",
                "name": "transition_rates",
                "type": "list[list[float]]",
            }
        ],
    },
]
