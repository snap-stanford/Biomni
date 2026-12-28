description = [
    {
        "description": "Compute Global Moran's I and Geary's C spatial autocorrelation statistics for spatially variable genes across 2D/3D tissue coordinates with permutation p-values and Benjamini-Hochberg FDR correction.",
        "name": "compute_spatial_autocorrelation_morans_i",
        "optional_parameters": [
            {
                "default": None,
                "description": "Names of genes corresponding to columns of expression_matrix",
                "name": "gene_names",
                "type": "list",
            },
            {
                "default": "knn",
                "description": "Spatial graph construction method ('knn', 'radius', 'gaussian', or 'delaunay')",
                "name": "weight_method",
                "type": "str",
            },
            {
                "default": 6,
                "description": "Number of nearest neighbors for 'knn' or 'gaussian' weights",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Distance threshold for 'radius' spatial weights",
                "name": "radius",
                "type": "float",
            },
            {
                "default": None,
                "description": "Gaussian kernel bandwidth for distance-weighted spatial graphs",
                "name": "sigma",
                "type": "float",
            },
            {
                "default": 199,
                "description": "Number of spatial permutations for empirical p-value estimation",
                "name": "n_permutations",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic permutation testing",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-gene autocorrelation results",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "2D or 3D spatial coordinates of spots or cells, shape (n_spots, 2) or (n_spots, 3)",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Expression matrix of shape (n_spots,) or (n_spots, n_genes)",
                "name": "expression_matrix",
                "type": "list or numpy.ndarray",
            },
        ],
    },
    {
        "description": "Detect local spatial expression hotspots and coldspots across a tissue section using Getis-Ord Gi* statistics and Benjamini-Hochberg FDR classification.",
        "name": "detect_spatial_hotspots_getis_ord",
        "optional_parameters": [
            {
                "default": "knn",
                "description": "Spatial neighborhood method ('knn', 'radius', 'gaussian', or 'delaunay')",
                "name": "weight_method",
                "type": "str",
            },
            {
                "default": 6,
                "description": "Number of nearest neighbors when weight_method is 'knn' or 'gaussian'",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Distance radius when weight_method is 'radius'",
                "name": "radius",
                "type": "float",
            },
            {
                "default": 0.05,
                "description": "FDR significance threshold for classifying hotspots and coldspots",
                "name": "alpha",
                "type": "float",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-spot Gi* statistics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of spots or cells, shape (n_spots, 2) or (n_spots, 3)",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "1D expression vector of length n_spots for a single gene or marker",
                "name": "expression_values",
                "type": "list or numpy.ndarray",
            },
        ],
    },
    {
        "description": "Quantify pairwise cell-type spatial neighborhood enrichment or depletion over Delaunay, k-NN, or radius graphs via deterministic label-permutation testing.",
        "name": "analyze_spatial_neighborhood_enrichment",
        "optional_parameters": [
            {
                "default": "delaunay",
                "description": "Spatial adjacency graph method ('delaunay', 'knn', or 'radius')",
                "name": "graph_method",
                "type": "str",
            },
            {
                "default": 6,
                "description": "Number of nearest neighbors when graph_method is 'knn'",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Distance threshold when graph_method is 'radius'",
                "name": "radius",
                "type": "float",
            },
            {
                "default": 200,
                "description": "Number of label permutations for null expectation and enrichment z-scores",
                "name": "n_permutations",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic permutation testing",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for pairwise enrichment statistics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of individual cells or spots",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Cell-type label sequence of length n_cells",
                "name": "cell_types",
                "type": "list",
            },
        ],
    },
    {
        "description": "Compute multi-scale Ripley's K(r), Besag's L(r)-r, and pair-correlation g(r) point-pattern functions with translation edge correction and CSR Monte Carlo envelopes.",
        "name": "compute_ripleys_k_and_l_functions",
        "optional_parameters": [
            {
                "default": None,
                "description": "Explicit list of radii at which to evaluate K(r) and L(r)",
                "name": "radii",
                "type": "list",
            },
            {
                "default": 15,
                "description": "Number of linearly spaced radii when radii is not provided",
                "name": "n_radii",
                "type": "int",
            },
            {
                "default": 49,
                "description": "Number of Complete Spatial Randomness (CSR) Monte Carlo simulations for 95% envelopes",
                "name": "n_simulations",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic CSR simulations",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for Ripley's K/L/g statistics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "2D spatial coordinates of points (cell centroids or transcripts), shape (n_points, 2)",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
        ],
    },
    {
        "description": "Quantify local cellular microenvironment niche diversity (Shannon entropy, Simpson diversity, Pielou evenness, and effective cell-type richness) across a tissue.",
        "name": "quantify_tissue_niche_diversity",
        "optional_parameters": [
            {
                "default": "knn",
                "description": "Local neighborhood definition ('knn' or 'radius')",
                "name": "neighborhood_method",
                "type": "str",
            },
            {
                "default": 10,
                "description": "Number of nearest neighbors when neighborhood_method is 'knn'",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Neighborhood radius when neighborhood_method is 'radius'",
                "name": "radius",
                "type": "float",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-cell diversity metrics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of individual cells",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Cell-type label sequence of length n_cells",
                "name": "cell_types",
                "type": "list",
            },
        ],
    },
    {
        "description": "Score spatially constrained ligand-receptor cell-cell communication across a tissue spatial graph with permutation significance testing and FDR correction.",
        "name": "compute_spatial_ligand_receptor_signaling",
        "optional_parameters": [
            {
                "default": "knn",
                "description": "Spatial interaction graph method ('knn', 'radius', 'gaussian', or 'delaunay')",
                "name": "weight_method",
                "type": "str",
            },
            {
                "default": 6,
                "description": "Number of nearest neighbors for 'knn' or 'gaussian' weights",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Interaction radius when weight_method is 'radius'",
                "name": "radius",
                "type": "float",
            },
            {
                "default": None,
                "description": "Gaussian distance decay length scale",
                "name": "sigma",
                "type": "float",
            },
            {
                "default": 199,
                "description": "Number of spatial permutations for p-value estimation",
                "name": "n_permutations",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic permutation testing",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for ligand-receptor interaction scores",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of cells or spots",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Non-negative expression matrix of shape (n_spots, n_genes)",
                "name": "expression_matrix",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Gene names corresponding to columns of expression_matrix",
                "name": "gene_names",
                "type": "list",
            },
            {
                "default": None,
                "description": "List of (ligand_gene, receptor_gene) pairs to evaluate",
                "name": "lr_pairs",
                "type": "list",
            },
        ],
    },
    {
        "description": "Profile gene expression gradients as a function of Euclidean distance from a target tissue region boundary (e.g., tumor-stroma interface) using Spearman correlation, linear slopes, and concentric bins.",
        "name": "analyze_spatial_tissue_boundary_gradient",
        "optional_parameters": [
            {
                "default": None,
                "description": "Gene names corresponding to columns of expression_matrix",
                "name": "gene_names",
                "type": "list",
            },
            {
                "default": 5,
                "description": "Number of concentric distance bins for gradient profiling",
                "name": "n_bins",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-gene boundary gradient statistics",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of cells or spots",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Expression matrix of shape (n_cells,) or (n_cells, n_genes)",
                "name": "expression_matrix",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Region label for each cell or spot",
                "name": "region_labels",
                "type": "list",
            },
            {
                "default": None,
                "description": "Label of the reference target region from whose boundary distances are computed",
                "name": "target_region",
                "type": "str",
            },
        ],
    },
    {
        "description": "Segment spatial transcriptomics spots into spatially coherent tissue domains via spatially smoothed PCA and deterministic k-means++ clustering, reporting spatial coherence and silhouette score.",
        "name": "segment_spatial_tissue_domains",
        "optional_parameters": [
            {
                "default": 4,
                "description": "Number of spatial tissue domains to identify",
                "name": "n_domains",
                "type": "int",
            },
            {
                "default": 0.5,
                "description": "Spatial smoothing weight alpha in [0.0, 1.0]",
                "name": "spatial_weight",
                "type": "float",
            },
            {
                "default": 8,
                "description": "Number of spatial nearest neighbors for graph smoothing and coherence evaluation",
                "name": "k",
                "type": "int",
            },
            {
                "default": 10,
                "description": "Maximum number of principal components retained before spatial smoothing",
                "name": "n_pcs",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic k-means++ initialization",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-spot domain assignments",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of spots or cells",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Expression matrix of shape (n_spots, n_genes)",
                "name": "expression_matrix",
                "type": "list or numpy.ndarray",
            },
        ],
    },
    {
        "description": "Quantify bivariate spatial colocalization and segregation between gene or marker pairs using Lee's L spatial cross-correlation statistic and aspatial Pearson correlation.",
        "name": "quantify_spatial_colocalization_crosscorr",
        "optional_parameters": [
            {
                "default": None,
                "description": "Specific list of (gene_1, gene_2) tuples to evaluate; defaults to all unique pairs",
                "name": "gene_pairs",
                "type": "list",
            },
            {
                "default": "knn",
                "description": "Spatial weight graph method ('knn', 'radius', 'gaussian', or 'delaunay')",
                "name": "weight_method",
                "type": "str",
            },
            {
                "default": 6,
                "description": "Number of nearest neighbors when weight_method is 'knn' or 'gaussian'",
                "name": "k",
                "type": "int",
            },
            {
                "default": None,
                "description": "Distance radius when weight_method is 'radius'",
                "name": "radius",
                "type": "float",
            },
            {
                "default": 199,
                "description": "Number of spatial permutations for empirical two-sided p-value estimation",
                "name": "n_permutations",
                "type": "int",
            },
            {
                "default": 42,
                "description": "Random seed for deterministic permutations",
                "name": "seed",
                "type": "int",
            },
            {
                "default": None,
                "description": "Optional CSV output path for bivariate colocalization results",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial coordinates of spots or cells",
                "name": "coordinates",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Expression matrix of shape (n_spots, n_genes)",
                "name": "expression_matrix",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Names of genes or markers corresponding to columns of expression_matrix",
                "name": "gene_names",
                "type": "list",
            },
        ],
    },
    {
        "description": "Deconvolve multi-cellular spatial transcriptomics spots into cell-type proportions from a single-cell reference signature matrix using non-negative least squares (NNLS).",
        "name": "evaluate_spatial_expression_deconvolution_nnls",
        "optional_parameters": [
            {
                "default": None,
                "description": "Names of reference cell types corresponding to columns of reference_signatures",
                "name": "cell_type_names",
                "type": "list",
            },
            {
                "default": None,
                "description": "Names of shared marker genes corresponding to rows of reference_signatures",
                "name": "gene_names",
                "type": "list",
            },
            {
                "default": True,
                "description": "Whether to normalize non-negative spot weights to simplex proportions summing to 1",
                "name": "normalize_proportions",
                "type": "bool",
            },
            {
                "default": None,
                "description": "Optional CSV output path for per-spot cell-type proportions and reconstruction fit",
                "name": "output_file",
                "type": "str",
            },
        ],
        "required_parameters": [
            {
                "default": None,
                "description": "Spatial spot expression matrix of shape (n_spots, n_genes)",
                "name": "spot_expression",
                "type": "list or numpy.ndarray",
            },
            {
                "default": None,
                "description": "Reference cell-type signature matrix of shape (n_genes, n_cell_types)",
                "name": "reference_signatures",
                "type": "list or numpy.ndarray",
            },
        ],
    },
]
