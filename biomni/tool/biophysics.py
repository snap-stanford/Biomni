def predict_protein_disorder_regions(protein_sequence, threshold=0.5, output_file="disorder_prediction_results.csv"):
    """Predicts intrinsically disordered regions (IDRs) in a protein sequence using IUPred2A.

    Parameters
    ----------
    protein_sequence : str
        The amino acid sequence of the protein to analyze
    threshold : float, optional
        The disorder score threshold above which a residue is considered disordered (default: 0.5)
    output_file : str, optional
        Filename to save the per-residue disorder scores (default: "disorder_prediction_results.csv")

    Returns
    -------
    str
        A research log summarizing the prediction process and results

    """
    import csv
    import re

    import requests

    # Clean the input sequence
    protein_sequence = "".join(re.findall(r"[A-Za-z]", protein_sequence))

    # Step 1: Submit the sequence to IUPred2A web server
    url = "https://iupred2a.elte.hu/iupred2a"
    payload = {
        "seq": protein_sequence,
        "iupred2": "long",  # Use IUPred2 long disorder prediction
        "anchor2": "no",  # Don't use ANCHOR2 prediction
    }

    try:
        response = requests.post(url, data=payload)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return f"Error accessing IUPred2A server: {str(e)}"

    # Step 2: Parse the results to extract disorder scores
    result_lines = response.text.split("\n")
    scores = []

    for line in result_lines:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) >= 3:
            try:
                position = int(parts[0])
                residue = parts[1]
                score = float(parts[2])
                scores.append((position, residue, score))
            except (ValueError, IndexError):
                continue

    if not scores:
        return "No valid prediction data was returned from the server."

    # Step 3: Identify disordered regions
    disordered_regions = []
    current_region = []

    for pos, _, score in scores:
        if score >= threshold:
            if not current_region:
                current_region = [pos]
            elif pos == current_region[-1] + 1:
                current_region.append(pos)
            else:
                if len(current_region) > 1:
                    disordered_regions.append((current_region[0], current_region[-1]))
                current_region = [pos]
        elif current_region and len(current_region) > 1:
            disordered_regions.append((current_region[0], current_region[-1]))
            current_region = []
        elif current_region:
            current_region = []

    # Add the last region if it exists
    if current_region and len(current_region) > 1:
        disordered_regions.append((current_region[0], current_region[-1]))

    # Step 4: Save results to CSV
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Position", "Amino_Acid", "Disorder_Score", "Is_Disordered"])
        for pos, aa, score in scores:
            is_disordered = "Yes" if score >= threshold else "No"
            writer.writerow([pos, aa, score, is_disordered])

    # Step 5: Generate the research log
    total_residues = len(scores)
    disordered_count = sum(1 for _, _, score in scores if score >= threshold)
    disordered_percentage = (disordered_count / total_residues) * 100 if total_residues > 0 else 0

    log = f"""
Intrinsically Disordered Region (IDR) Prediction Research Log:
=============================================================
Analysis performed using IUPred2A algorithm (long disorder mode)
Protein sequence length: {total_residues} amino acids
Disorder threshold: {threshold}

Results Summary:
- {disordered_count} residues ({disordered_percentage:.2f}%) predicted as disordered
- {len(disordered_regions)} distinct disordered regions identified

Disordered Regions:
"""

    if disordered_regions:
        for start, end in disordered_regions:
            length = end - start + 1
            log += f"- Region {start}-{end} (length: {length} residues)\n"
    else:
        log += "- No significant disordered regions found\n"

    log += f"\nDetailed per-residue scores saved to: {output_file}"

    return log


def analyze_cell_morphology_and_cytoskeleton(image_path, output_dir="./results", threshold_method="otsu"):
    """Quantifies cell morphology and cytoskeletal organization from fluorescence microscopy images.

    Parameters
    ----------
    image_path : str
        Path to the fluorescence microscopy image file
    output_dir : str, optional
        Directory to save output files (default: './results')
    threshold_method : str, optional
        Method for cell segmentation ('otsu', 'adaptive', or 'manual') (default: 'otsu')

    Returns
    -------
    str
        Research log summarizing the analysis steps and results

    """
    import os
    from datetime import datetime

    import cv2
    import numpy as np
    import pandas as pd
    from skimage import exposure, feature, filters, io, measure, morphology
    from skimage.color import rgb2gray

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Start log
    log = f"Cell Morphology and Cytoskeleton Analysis Log - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    log += f"Analyzing image: {image_path}\n\n"

    # Load image
    log += "Step 1: Loading and preprocessing image\n"
    try:
        image = io.imread(image_path)
        # Convert to grayscale if RGB
        if len(image.shape) > 2:
            gray_image = rgb2gray(image)
            log += "- Converted RGB image to grayscale\n"
        else:
            gray_image = image

        # Enhance contrast
        gray_image = exposure.equalize_hist(gray_image)
        log += "- Enhanced image contrast\n"
    except Exception as e:
        return f"Error loading image: {str(e)}"

    # Segment cells
    log += "\nStep 2: Segmenting cells from background\n"
    if threshold_method == "otsu":
        thresh = filters.threshold_otsu(gray_image)
        binary = gray_image > thresh
        log += f"- Applied Otsu thresholding (threshold value: {thresh:.4f})\n"
    elif threshold_method == "adaptive":
        binary = filters.threshold_local(gray_image, block_size=35, offset=0.05)
        binary = gray_image > binary
        log += "- Applied adaptive thresholding\n"
    else:  # manual
        thresh = 0.5  # Default value, can be parameterized
        binary = gray_image > thresh
        log += f"- Applied manual thresholding (threshold value: {thresh:.4f})\n"

    # Clean up binary image
    binary = morphology.remove_small_objects(binary, min_size=100)
    binary = morphology.remove_small_holes(binary, area_threshold=100)
    binary = morphology.binary_closing(binary, morphology.disk(3))
    log += "- Applied morphological operations to clean segmentation\n"

    # Label cells
    labeled_cells, num_cells = measure.label(binary, return_num=True)
    log += f"- Identified {num_cells} cell regions\n"

    # Analyze cell properties
    log += "\nStep 3: Analyzing cell morphology\n"
    cell_props = measure.regionprops_table(
        labeled_cells,
        gray_image,
        properties=(
            "area",
            "perimeter",
            "major_axis_length",
            "minor_axis_length",
            "eccentricity",
            "orientation",
            "solidity",
        ),
    )

    # Convert to DataFrame for easier manipulation
    cell_df = pd.DataFrame(cell_props)

    # Calculate additional metrics
    if len(cell_df) > 0:
        cell_df["aspect_ratio"] = cell_df["major_axis_length"] / cell_df["minor_axis_length"]
        cell_df["circularity"] = (4 * np.pi * cell_df["area"]) / (cell_df["perimeter"] ** 2)

        # Summary statistics
        log += f"- Average cell area: {cell_df['area'].mean():.2f} pixels\n"
        log += f"- Average aspect ratio: {cell_df['aspect_ratio'].mean():.2f}\n"
        log += f"- Average circularity: {cell_df['circularity'].mean():.2f}\n"
        log += f"- Average eccentricity: {cell_df['eccentricity'].mean():.2f}\n"
    else:
        log += "- No cells detected for morphological analysis\n"

    # Analyze cytoskeletal organization
    log += "\nStep 4: Analyzing cytoskeletal organization\n"

    # Edge detection to highlight cytoskeletal fibers
    edges = feature.canny(gray_image, sigma=2)

    # Use Hough transform to detect lines (cytoskeletal fibers)
    if np.any(edges):
        lines = cv2.HoughLinesP(
            edges.astype(np.uint8),
            1,
            np.pi / 180,
            threshold=10,
            minLineLength=10,
            maxLineGap=5,
        )

        if lines is not None:
            # Calculate line orientations
            orientations = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 - x1 != 0:  # Avoid division by zero
                    angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                    orientations.append(angle)

            if orientations:
                # Convert to numpy array for calculations
                orientations = np.array(orientations)

                # Calculate alignment metrics
                mean_orientation = np.mean(orientations)
                # Normalize angles to -90 to 90 degrees
                norm_angles = np.mod(orientations + 90, 180) - 90
                std_orientation = np.std(norm_angles)

                # Order parameter (measure of alignment, 1 = perfectly aligned, 0 = random)
                # Convert angles to radians for calculation
                rad_angles = np.radians(norm_angles)
                order_parameter = np.sqrt(np.mean(np.cos(2 * rad_angles)) ** 2 + np.mean(np.sin(2 * rad_angles)) ** 2)

                log += f"- Detected {len(orientations)} cytoskeletal fibers\n"
                log += f"- Mean fiber orientation: {mean_orientation:.2f} degrees\n"
                log += f"- Standard deviation of orientation: {std_orientation:.2f} degrees\n"
                log += f"- Order parameter (alignment): {order_parameter:.4f} (0=random, 1=aligned)\n"

                # Add fiber data to dataframe
                fiber_df = pd.DataFrame({"fiber_orientation": orientations})
            else:
                log += "- No fiber orientations could be calculated\n"
                fiber_df = pd.DataFrame()
        else:
            log += "- No cytoskeletal fibers detected\n"
            fiber_df = pd.DataFrame()
    else:
        log += "- No edges detected for cytoskeletal analysis\n"
        fiber_df = pd.DataFrame()

    # Save results
    log += "\nStep 5: Saving results\n"

    # Save cell morphology data
    if len(cell_df) > 0:
        cell_csv_path = os.path.join(output_dir, "cell_morphology_data.csv")
        cell_df.to_csv(cell_csv_path, index=False)
        log += f"- Cell morphology data saved to: {cell_csv_path}\n"

    # Save fiber orientation data
    if len(fiber_df) > 0:
        fiber_csv_path = os.path.join(output_dir, "fiber_orientation_data.csv")
        fiber_df.to_csv(fiber_csv_path, index=False)
        log += f"- Fiber orientation data saved to: {fiber_csv_path}\n"

    # Save segmentation image
    if num_cells > 0:
        segmentation_path = os.path.join(output_dir, "cell_segmentation.png")
        io.imsave(segmentation_path, labeled_cells.astype(np.uint8) * 50)
        log += f"- Cell segmentation image saved to: {segmentation_path}\n"

    # Summary
    log += "\nAnalysis Summary:\n"
    log += f"- Processed image: {image_path}\n"
    log += f"- Detected {num_cells} cells\n"
    if len(cell_df) > 0:
        log += f"- Cell size range: {cell_df['area'].min():.1f} to {cell_df['area'].max():.1f} pixels\n"
        log += f"- Cell shape: average aspect ratio = {cell_df['aspect_ratio'].mean():.2f}\n"
    if "order_parameter" in locals():
        log += f"- Cytoskeletal organization: alignment parameter = {order_parameter:.4f}\n"

    return log


def analyze_tissue_deformation_flow(image_sequence, output_dir="results", pixel_scale=1.0):
    """Quantify tissue deformation and flow dynamics from microscopy image sequence.

    Parameters
    ----------
    image_sequence : list or numpy.ndarray
        Sequence of microscopy images (either a list of file paths or a 3D numpy array [time, height, width])
    output_dir : str, optional
        Directory to save results (default: "results")
    pixel_scale : float, optional
        Physical scale of pixels (e.g., μm/pixel) for proper scaling of metrics (default: 1.0)

    Returns
    -------
    str
        Research log summarizing the analysis steps and results

    """
    import os
    from datetime import datetime

    import cv2
    import numpy as np

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load images if paths are provided
    if isinstance(image_sequence[0], str):
        loaded_images = []
        for img_path in image_sequence:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return f"Error: Could not load image {img_path}"
            loaded_images.append(img)
        frames = np.array(loaded_images)
    else:
        frames = image_sequence
        # Convert to grayscale if needed
        if len(frames.shape) > 3:  # Has color channels
            frames = np.array(
                [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) if frame.shape[-1] == 3 else frame for frame in frames]
            )

    # Parameters for optical flow
    lk_params = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    }

    # Metrics storage
    num_frames = len(frames)
    flow_fields = []
    divergence_maps = []
    curl_maps = []
    strain_maps = []

    # Log initialization
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = f"Tissue Deformation and Flow Analysis - {timestamp}\n"
    log += f"Number of frames analyzed: {num_frames}\n"
    log += f"Image dimensions: {frames[0].shape[0]}x{frames[0].shape[1]} pixels\n"
    log += f"Pixel scale: {pixel_scale} units/pixel\n\n"
    log += "Analysis Steps:\n"

    # Create feature points grid (evenly spaced points)
    y, x = np.mgrid[0 : frames[0].shape[0] : 20, 0 : frames[0].shape[1] : 20]
    feature_points = np.stack((x.flatten(), y.flatten()), axis=1).astype(np.float32)

    for i in range(num_frames - 1):
        log += f"Processing frame pair {i} and {i + 1}...\n"

        # Calculate optical flow using Lucas-Kanade
        prev_frame = frames[i]
        next_frame = frames[i + 1]

        # Compute flow for the grid points
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(prev_frame, next_frame, feature_points, None, **lk_params)

        # Filter valid points
        valid_idx = status.flatten() == 1
        valid_prev_points = feature_points[valid_idx]
        valid_next_points = next_points[valid_idx]

        # Calculate displacement vectors
        displacement = valid_next_points - valid_prev_points
        points = valid_prev_points

        # Interpolate flow field to full image resolution
        flow_field = np.zeros((frames[0].shape[0], frames[0].shape[1], 2), dtype=np.float32)

        # Simple nearest-neighbor interpolation for demonstration
        # In a production system, you might use more sophisticated interpolation
        for j, (x, y) in enumerate(points.astype(int)):
            if 0 <= y < flow_field.shape[0] and 0 <= x < flow_field.shape[1]:
                flow_field[y, x] = displacement[j]

        # Calculate derivatives for deformation analysis
        u = flow_field[:, :, 0]  # x-component of flow
        v = flow_field[:, :, 1]  # y-component of flow

        # Calculate divergence (expansion/contraction)
        # Using central differences for derivatives
        u_x = cv2.Sobel(u, cv2.CV_64F, 1, 0, ksize=3) / (8.0 * pixel_scale)
        v_y = cv2.Sobel(v, cv2.CV_64F, 0, 1, ksize=3) / (8.0 * pixel_scale)
        divergence = u_x + v_y

        # Calculate curl (rotation)
        u_y = cv2.Sobel(u, cv2.CV_64F, 0, 1, ksize=3) / (8.0 * pixel_scale)
        v_x = cv2.Sobel(v, cv2.CV_64F, 1, 0, ksize=3) / (8.0 * pixel_scale)
        curl = v_x - u_y

        # Calculate strain tensor components
        strain_xx = u_x
        strain_yy = v_y
        strain_xy = 0.5 * (u_y + v_x)

        # Magnitude of strain tensor (Frobenius norm)
        strain_magnitude = np.sqrt(strain_xx**2 + strain_yy**2 + 2 * strain_xy**2)

        # Store results
        flow_fields.append(flow_field)
        divergence_maps.append(divergence)
        curl_maps.append(curl)
        strain_maps.append(strain_magnitude)

        # Visualize flow field
        flow_viz = np.zeros((frames[0].shape[0], frames[0].shape[1], 3), dtype=np.uint8)
        flow_viz[..., 0] = next_frame  # Use next frame as background
        flow_viz[..., 1] = next_frame
        flow_viz[..., 2] = next_frame

        # Draw flow vectors for visualization
        step = 20
        for y in range(0, flow_field.shape[0], step):
            for x in range(0, flow_field.shape[1], step):
                dx, dy = flow_field[y, x]
                if abs(dx) > 0.5 or abs(dy) > 0.5:  # Only draw significant flow
                    cv2.arrowedLine(
                        flow_viz,
                        (x, y),
                        (int(x + dx), int(y + dy)),
                        (0, 255, 0),  # Green
                        1,
                        tipLength=0.3,
                    )

        # Save visualizations
        flow_viz_path = os.path.join(output_dir, f"flow_viz_{i:03d}.png")
        divergence_path = os.path.join(output_dir, f"divergence_{i:03d}.npy")
        curl_path = os.path.join(output_dir, f"curl_{i:03d}.npy")
        strain_path = os.path.join(output_dir, f"strain_{i:03d}.npy")

        cv2.imwrite(flow_viz_path, flow_viz)
        np.save(divergence_path, divergence)
        np.save(curl_path, curl)
        np.save(strain_path, strain_magnitude)

    # Calculate summary statistics
    mean_divergence = np.mean([np.mean(div) for div in divergence_maps])
    max_divergence = np.max([np.max(div) for div in divergence_maps])
    mean_curl = np.mean([np.mean(np.abs(c)) for c in curl_maps])
    mean_strain = np.mean([np.mean(s) for s in strain_maps])

    # Add summary to log
    log += "\nAnalysis Results:\n"
    log += f"Mean tissue divergence: {mean_divergence:.6f} (expansion/contraction rate)\n"
    log += f"Maximum divergence: {max_divergence:.6f}\n"
    log += f"Mean absolute curl: {mean_curl:.6f} (rotation rate)\n"
    log += f"Mean strain magnitude: {mean_strain:.6f} (deformation intensity)\n\n"

    # Save summary data
    summary_data = {
        "mean_divergence": mean_divergence,
        "max_divergence": max_divergence,
        "mean_curl": mean_curl,
        "mean_strain": mean_strain,
    }
    summary_path = os.path.join(output_dir, "deformation_summary.npy")
    np.save(summary_path, summary_data)

    log += "Files Generated:\n"
    log += f"- Flow visualization images: {output_dir}/flow_viz_*.png\n"
    log += f"- Divergence maps: {output_dir}/divergence_*.npy\n"
    log += f"- Curl maps: {output_dir}/curl_*.npy\n"
    log += f"- Strain maps: {output_dir}/strain_*.npy\n"
    log += f"- Summary statistics: {output_dir}/deformation_summary.npy\n"

    return log


def compute_marcus_electron_transfer_rates(
    delta_g0_ev: float,
    reorganization_energy_ev: float,
    coupling_ev: float | None = None,
    edge_distance_angstrom: float | None = None,
    packing_density: float = 0.76,
    temperature_k: float = 298.15,
    output_file: str = "marcus_et_results.json",
) -> str:
    """Compute biological electron-transfer rates via Marcus theory and Moser-Dutton tunneling.

    Parameters
    ----------
    delta_g0_ev : float
        Reaction standard free energy change dG0 in eV (negative is exergonic).
    reorganization_energy_ev : float
        Marcus reorganization energy lambda in eV (must be > 0).
    coupling_ev : float | None, optional
        Electronic coupling matrix element V_DA in eV for nonadiabatic Marcus rate.
    edge_distance_angstrom : float | None, optional
        Edge-to-edge cofactor distance R in Angstroms for Page-Moser-Dutton rate.
    packing_density : float, optional
        Protein packing density rho in [0, 1] for Page-Moser-Dutton decay (default: 0.76).
    temperature_k : float, optional
        Temperature in Kelvin (default: 298.15).
    output_file : str, optional
        Path to save JSON output summary (default: "marcus_et_results.json"). Set empty to skip saving.

    Returns
    -------
    str
        Research log summarizing activation barrier, regime, rates, and detailed-balance check.

    """
    import json
    import math
    import os

    if reorganization_energy_ev <= 0.0:
        raise ValueError("reorganization_energy_ev must be positive")
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive")
    if coupling_ev is None and edge_distance_angstrom is None:
        raise ValueError("Provide at least one of coupling_ev or edge_distance_angstrom")
    if edge_distance_angstrom is not None and edge_distance_angstrom < 0.0:
        raise ValueError("edge_distance_angstrom must be non-negative")
    if not (0.0 <= packing_density <= 1.0):
        raise ValueError("packing_density must lie in [0, 1]")

    kb_ev = 8.617333262e-5
    hbar_ev_s = 6.582119569e-16
    kbt = kb_ev * temperature_k

    dg_act = ((delta_g0_ev + reorganization_energy_ev) ** 2) / (4.0 * reorganization_energy_ev)
    if math.isclose(-delta_g0_ev, reorganization_energy_ev, rel_tol=1e-6, abs_tol=1e-9):
        regime = "activationless"
    elif -delta_g0_ev > reorganization_energy_ev:
        regime = "inverted"
    else:
        regime = "normal"

    db_ratio = math.exp(-delta_g0_ev / kbt)
    payload: dict[str, object] = {
        "delta_g0_ev": float(delta_g0_ev),
        "reorganization_energy_ev": float(reorganization_energy_ev),
        "temperature_k": float(temperature_k),
        "kbt_ev": float(kbt),
        "activation_free_energy_ev": float(dg_act),
        "marcus_regime": regime,
        "detailed_balance_k_fwd_over_k_rev": float(db_ratio),
    }

    log_lines = [
        "Marcus & Moser-Dutton Electron Transfer Analysis Log:",
        "====================================================",
        f"- dG0 = {delta_g0_ev:.6f} eV, lambda = {reorganization_energy_ev:.6f} eV, T = {temperature_k:.2f} K",
        f"- Activation free energy dG^dagger = {dg_act:.6f} eV ({regime} regime)",
        f"- Thermodynamic detailed-balance ratio k_fwd / k_rev = {db_ratio:.6e}",
    ]

    if coupling_ev is not None:
        pref = (
            (2.0 * math.pi / hbar_ev_s) * (coupling_ev**2) / math.sqrt(4.0 * math.pi * reorganization_energy_ev * kbt)
        )
        k_marcus_fwd = pref * math.exp(-dg_act / kbt)
        k_marcus_rev = k_marcus_fwd / db_ratio
        payload["nonadiabatic_marcus"] = {
            "coupling_ev": float(coupling_ev),
            "k_fwd_s_inv": float(k_marcus_fwd),
            "k_rev_s_inv": float(k_marcus_rev),
        }
        log_lines.append(
            f"- Nonadiabatic Marcus rate (V_DA = {coupling_ev:.3e} eV): "
            f"k_fwd = {k_marcus_fwd:.6e} s^-1, k_rev = {k_marcus_rev:.6e} s^-1"
        )

    if edge_distance_angstrom is not None:
        beta_dec = 1.2 - 0.8 * packing_density
        log10_k_md = (
            13.0
            - beta_dec * (edge_distance_angstrom - 3.6)
            - 3.1
            * (298.15 / temperature_k)
            * ((delta_g0_ev + reorganization_energy_ev) ** 2)
            / reorganization_energy_ev
        )
        k_md_fwd = 10.0**log10_k_md
        k_md_rev = k_md_fwd / db_ratio
        payload["moser_dutton"] = {
            "edge_distance_angstrom": float(edge_distance_angstrom),
            "packing_density": float(packing_density),
            "decay_slope_per_angstrom_log10": float(beta_dec),
            "k_fwd_s_inv": float(k_md_fwd),
            "k_rev_s_inv": float(k_md_rev),
        }
        log_lines.append(
            f"- Moser-Dutton rate (R = {edge_distance_angstrom:.2f} A, rho = {packing_density:.2f}): "
            f"k_fwd = {k_md_fwd:.6e} s^-1, k_rev = {k_md_rev:.6e} s^-1"
        )

    if output_file:
        out_dir = os.path.dirname(output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        log_lines.append(f"- Structured results saved to: {output_file}")

    return "\n".join(log_lines)


def solve_biochemical_master_equation(
    transition_rates: list[list[float]],
    state_names: list[str] | None = None,
    initial_population: list[float] | None = None,
    absorbing_targets: list[str] | list[int] | None = None,
    time_points: list[float] | None = None,
    temperature_k: float = 298.15,
    output_file: str = "master_equation_results.json",
) -> str:
    """Solve continuous-time biochemical master equations with cycle-affinity and quantum-yield diagnostics.

    Parameters
    ----------
    transition_rates : list[list[float]]
        Square N x N rate matrix K where K[i][j] (i != j) is the transition rate i -> j in s^-1.
    state_names : list[str] | None, optional
        Labels for the N states (defaults to ["S0", "S1", ...]).
    initial_population : list[float] | None, optional
        Initial state distribution vector of length N summing to 1.
    absorbing_targets : list[str] | list[int] | None, optional
        Optional absorbing target states (names or 0-based indices) for splitting probability & MFPT analysis.
    time_points : list[float] | None, optional
        Optional list of non-negative times (in s) at which to evaluate transient P(t) = exp(Q_col t) P(0).
    temperature_k : float, optional
        Temperature in Kelvin for reporting cycle affinities in kcal/mol (default: 298.15).
    output_file : str, optional
        Path to save JSON output summary (default: "master_equation_results.json"). Set empty to skip saving.

    Returns
    -------
    str
        Research log summarizing Wegscheider cycle audit, steady state / splitting yields, and transients.

    """
    import json
    import math
    import os
    from collections import deque

    import numpy as np
    from scipy.linalg import expm

    rates = np.asarray(transition_rates, dtype=np.float64)
    if rates.ndim != 2 or rates.shape[0] != rates.shape[1] or rates.shape[0] < 2:
        raise ValueError("transition_rates must be a square N x N matrix with N >= 2")
    n = rates.shape[0]
    np.fill_diagonal(rates, 0.0)
    if np.any(rates < 0.0) or not np.all(np.isfinite(rates)):
        raise ValueError("Off-diagonal transition rates must be finite and non-negative")

    if state_names is None:
        names = [f"S{i}" for i in range(n)]
    else:
        if len(state_names) != n:
            raise ValueError("state_names length must match transition_rates dimension")
        names = list(state_names)
    name_to_idx = {nm: idx for idx, nm in enumerate(names)}

    if initial_population is None:
        p0 = np.zeros(n, dtype=np.float64)
        p0[0] = 1.0
    else:
        p0 = np.asarray(initial_population, dtype=np.float64)
        if p0.shape != (n,) or np.any(p0 < 0.0) or not math.isclose(float(np.sum(p0)), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("initial_population must be non-negative of length N and sum to 1")
        p0 = p0 / np.sum(p0)

    # Column-stochastic continuous-time generator: dP/dt = Q_col @ P
    out_rate = np.sum(rates, axis=1)
    q_col = rates.T - np.diag(out_rate)
    # Row generator Q_row = q_col.T (Q_row[i, j] = k_{i->j}, row sums zero)
    q_row = q_col.T

    # Wegscheider cycle-affinity audit on reversible pairs (k_ij > 0 and k_ji > 0)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    rev_edges: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if rates[i, j] > 0.0 and rates[j, i] > 0.0:
                w = math.log(rates[i, j] / rates[j, i])
                adj[i].append((j, w))
                adj[j].append((i, -w))
                rev_edges.append((i, j, w))

    pot = np.full(n, np.nan, dtype=np.float64)
    tree_edges: set[tuple[int, int]] = set()
    for root in range(n):
        if not np.isnan(pot[root]):
            continue
        pot[root] = 0.0
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v, w_uv in adj[u]:
                if np.isnan(pot[v]):
                    pot[v] = pot[u] + w_uv
                    tree_edges.add((min(u, v), max(u, v)))
                    queue.append(v)

    cycle_affinities_kbt: list[float] = []
    for i, j, w_ij in rev_edges:
        if (i, j) not in tree_edges:
            cycle_affinities_kbt.append(float(pot[i] + w_ij - pot[j]))
    max_abs_affinity = max((abs(a) for a in cycle_affinities_kbt), default=0.0)
    detailed_balance_holds = max_abs_affinity <= 1e-8
    rt_kcal = 1.98720425864083e-3 * temperature_k

    payload: dict[str, object] = {
        "n_states": n,
        "state_names": names,
        "temperature_k": float(temperature_k),
        "wegscheider_audit": {
            "num_reversible_pairs": len(rev_edges),
            "num_independent_cycles": len(cycle_affinities_kbt),
            "cycle_affinities_kbt": cycle_affinities_kbt,
            "max_abs_affinity_kbt": float(max_abs_affinity),
            "max_abs_affinity_kcal_per_mol": float(max_abs_affinity * rt_kcal),
            "detailed_balance_holds": bool(detailed_balance_holds),
        },
    }

    log_lines = [
        "Biochemical Master-Equation Analysis Log:",
        "=========================================",
        f"- Network size: {n} states ({', '.join(names)})",
        f"- Reversible pairs: {len(rev_edges)}, independent cycles: {len(cycle_affinities_kbt)}, "
        f"max |cycle affinity| = {max_abs_affinity:.3e} k_B T "
        f"({'detailed balance holds' if detailed_balance_holds else 'thermodynamic cycle violation / driven'})",
    ]

    if absorbing_targets:
        abs_indices = []
        for item in absorbing_targets:
            if isinstance(item, int):
                if not (0 <= item < n):
                    raise ValueError(f"Absorbing index out of range: {item}")
                abs_indices.append(item)
            elif item in name_to_idx:
                abs_indices.append(name_to_idx[item])
            else:
                raise ValueError(f"Unknown absorbing target: {item}")
        abs_set = sorted(set(abs_indices))
        trans_idx = [i for i in range(n) if i not in abs_set]
        if not trans_idx:
            raise ValueError("At least one transient state is required when absorbing_targets are provided")
        q_tt = q_row[np.ix_(trans_idx, trans_idx)]
        q_ta = q_row[np.ix_(trans_idx, abs_set)]
        # Splitting probabilities: Q_TT @ H = -Q_TA, MFPT: Q_TT @ tau = -1
        splitting = np.linalg.solve(q_tt, -q_ta)
        mfpt = np.linalg.solve(q_tt, -np.ones(len(trans_idx), dtype=np.float64))

        p0_trans = p0[trans_idx]
        p0_abs = p0[abs_set]
        yields = p0_abs + p0_trans @ splitting
        mean_abs_time = float(p0_trans @ mfpt)
        payload["absorbing_analysis"] = {
            "transient_states": [names[i] for i in trans_idx],
            "absorbing_states": [names[i] for i in abs_set],
            "target_quantum_yields": {names[a]: float(yields[k]) for k, a in enumerate(abs_set)},
            "mean_first_passage_time_s": {names[t]: float(mfpt[k]) for k, t in enumerate(trans_idx)},
            "initial_weighted_mfpt_s": mean_abs_time,
        }
        yield_str = ", ".join(f"{names[a]}={yields[k]:.4f}" for k, a in enumerate(abs_set))
        log_lines.append(f"- Absorbing splitting probabilities (quantum yields): {yield_str}")
        log_lines.append(f"- Initial-state-weighted mean time to absorption: {mean_abs_time:.6e} s")
    else:
        # Stationary distribution via Q_col p = 0, sum(p) = 1
        a_sys = np.vstack([q_col[:-1, :], np.ones((1, n), dtype=np.float64)])
        rhs = np.zeros(n, dtype=np.float64)
        rhs[-1] = 1.0
        p_ss = np.linalg.solve(a_sys, rhs)
        p_ss = np.maximum(p_ss, 0.0)
        p_ss /= np.sum(p_ss)

        net_fluxes = {}
        entropy_prod = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if rates[i, j] > 0.0 or rates[j, i] > 0.0:
                    j_ij = float(p_ss[i] * rates[i, j] - p_ss[j] * rates[j, i])
                    net_fluxes[f"{names[i]}->{names[j]}"] = j_ij
                    if rates[i, j] > 0.0 and rates[j, i] > 0.0 and p_ss[i] > 0.0 and p_ss[j] > 0.0:
                        entropy_prod += j_ij * math.log((p_ss[i] * rates[i, j]) / (p_ss[j] * rates[j, i]))

        eigs = np.linalg.eigvals(q_col).real
        eigs_sorted = np.sort(eigs)[::-1]
        spectral_gap = float(-eigs_sorted[1]) if n >= 2 else 0.0

        payload["stationary_analysis"] = {
            "stationary_distribution": {names[i]: float(p_ss[i]) for i in range(n)},
            "net_pairwise_fluxes_s_inv": net_fluxes,
            "entropy_production_rate_kb_per_s": float(entropy_prod),
            "spectral_gap_s_inv": spectral_gap,
        }
        ss_str = ", ".join(f"{names[i]}={p_ss[i]:.4f}" for i in range(n))
        log_lines.append(f"- Stationary distribution: {ss_str}")
        log_lines.append(f"- Spectral relaxation gap: {spectral_gap:.6e} s^-1, EPR = {entropy_prod:.6e} k_B/s")

    if time_points:
        t_arr = [float(t) for t in time_points]
        if any(t < 0.0 for t in t_arr):
            raise ValueError("time_points must be non-negative")
        trajectories = {}
        for t in t_arr:
            pt = expm(q_col * t) @ p0
            trajectories[f"{t:.6g}"] = [float(val) for val in pt]
        payload["transient_populations"] = trajectories
        log_lines.append(f"- Transient populations P(t) computed at {len(t_arr)} time points")

    if output_file:
        out_dir = os.path.dirname(output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        log_lines.append(f"- Structured results saved to: {output_file}")

    return "\n".join(log_lines)
