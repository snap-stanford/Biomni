"""Biophysical electron-transfer, redox network, and enzyme kinetics benchmark."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from biomni.task.base_task import base_task

KB_EV_PER_K = 8.617333262e-5
HBAR_EV_S = 6.582119569e-16
PLANCK_EV_S = 4.135667696e-15


def _marcus_rate(dg0_ev: float, lam_ev: float, v_ev: float, temp_k: float) -> float:
    pref = (2.0 * math.pi / HBAR_EV_S) * (v_ev**2) / math.sqrt(4.0 * math.pi * lam_ev * KB_EV_PER_K * temp_k)
    dg_act = ((dg0_ev + lam_ev) ** 2) / (4.0 * lam_ev)
    return pref * math.exp(-dg_act / (KB_EV_PER_K * temp_k))


def _moser_dutton_rate(
    dg0_ev: float,
    lam_ev: float,
    r_angstrom: float,
    rho: float = 0.76,
    temp_k: float = 298.15,
) -> float:
    # Hopfield / Page-Moser-Dutton Moser-1999 empirical protein ET log10 rate law (1/s):
    # log10(k) = 13.0 - (1.2 - 0.8 * rho) * (R - 3.6) - 3.1 * (dG + lam)^2 / lam  (at 298 K; scaled by 298.15/T)
    beta_slope = 1.2 - 0.8 * rho
    barrier_term = 3.1 * (298.15 / temp_k) * ((dg0_ev + lam_ev) ** 2) / lam_ev
    log10_k = 13.0 - beta_slope * (r_angstrom - 3.6) - barrier_term
    return 10.0**log10_k


def _build_questions() -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []

    # Track 1 (10 questions): Marcus & Moser-Dutton electron transfer in metalloproteins
    marcus_specs = [
        (-0.20, 0.80, 1.0e-3, 298.15, "activation_barrier_ev"),
        (-0.80, 0.80, 5.0e-4, 298.15, "activationless_rate"),
        (-1.40, 0.80, 5.0e-4, 298.15, "inverted_region_rate"),
        (-0.35, 0.90, 2.0e-3, 310.0, "detailed_balance_ratio"),
        (-0.15, 0.75, 1.5e-3, 298.15, "forward_rate"),
        (-1.10, 0.70, 8.0e-4, 298.15, "activation_barrier_ev"),
        (-0.50, 1.00, 1.0e-3, 298.15, "forward_rate"),
        (-0.30, 0.85, 10.5, 298.15, "moser_dutton_rate"),
        (-0.80, 0.80, 14.0, 298.15, "moser_dutton_rate"),
        (-0.45, 0.90, 8.6, 298.15, "moser_dutton_distance_ratio"),
    ]
    for idx, (dg0, lam, param, temp_k, qtype) in enumerate(marcus_specs, 1):
        if qtype == "activation_barrier_ev":
            val = ((dg0 + lam) ** 2) / (4.0 * lam)
            prompt = (
                f"[Track: Marcus Electron Transfer #{idx}] An intraprotein electron transfer step has "
                f"reaction free energy dG0 = {dg0:.2f} eV and reorganization energy lambda = {lam:.2f} eV. "
                "Using Marcus theory, compute the activation free energy dG^dagger (in eV)."
            )
            distractors = [val * 0.5, val + 0.12, abs(dg0) / 2.0, val * 1.85]
            unit = "eV"
        elif qtype in {"activationless_rate", "inverted_region_rate", "forward_rate"}:
            val = _marcus_rate(dg0, lam, param, temp_k)
            prompt = (
                f"[Track: Marcus Electron Transfer #{idx}] Compute the nonadiabatic Marcus electron-transfer "
                f"rate constant k_ET (in s^-1) at T = {temp_k:.2f} K for dG0 = {dg0:.2f} eV, "
                f"lambda = {lam:.2f} eV, and electronic coupling V_DA = {param:.1e} eV "
                "(use k_B = 8.617333262e-5 eV/K and hbar = 6.582119569e-16 eV*s)."
            )
            distractors = [val * 0.12, val * 7.5, val * 0.035, val * 28.0]
            unit = "s^-1"
        elif qtype == "detailed_balance_ratio":
            val = math.exp(-dg0 / (KB_EV_PER_K * temp_k))
            prompt = (
                f"[Track: Marcus Electron Transfer #{idx}] For an elementary reversible redox hop with "
                f"dG0 = {dg0:.2f} eV at T = {temp_k:.1f} K, what is the thermodynamic detailed-balance "
                "ratio k_forward / k_reverse?"
            )
            distractors = [math.sqrt(val), 1.0 / val, val * 0.1, val * 10.0]
            unit = "dimensionless"
        elif qtype == "moser_dutton_rate":
            val = _moser_dutton_rate(dg0, lam, param, rho=0.76, temp_k=temp_k)
            prompt = (
                f"[Track: Marcus Electron Transfer #{idx}] Using the Page-Moser-Dutton empirical protein "
                "tunneling law log10(k_ET) = 13.0 - (1.2 - 0.8*rho)*(R - 3.6) - 3.1*(dG0 + lambda)^2 / lambda, "
                f"compute k_ET (in s^-1) at T = {temp_k:.2f} K for edge-to-edge distance R = {param:.1f} A, "
                f"packing density rho = 0.76, dG0 = {dg0:.2f} eV, and lambda = {lam:.2f} eV."
            )
            distractors = [val * 0.08, val * 12.0, val * 0.25, val * 4.5]
            unit = "s^-1"
        else:
            # Increasing R by 2.0 A at rho = 0.76 reduces rate by factor 10^(beta * 2.0)
            beta_slope = 1.2 - 0.8 * 0.76
            val = 10.0 ** (beta_slope * 2.0)
            prompt = (
                f"[Track: Marcus Electron Transfer #{idx}] Under the Page-Moser-Dutton tunneling law with "
                f"protein packing density rho = 0.76 (starting from R = {param:.1f} A, dG0 = {dg0:.2f} eV, "
                f"lambda = {lam:.2f} eV at T = {temp_k:.2f} K), by what factor k(R) / k(R + 2.0 A) does the "
                "electron-transfer rate decrease when the edge-to-edge distance increases by 2.0 A?"
            )
            distractors = [val * 0.3, val * 3.2, math.exp(2.0), val**2]
            unit = "dimensionless"
        questions.append({"prompt": prompt, "value": val, "distractors": distractors, "unit": unit, "track": "marcus"})

    # Track 2 (10 questions): Master-equation kinetics, detailed balance, splitting probabilities, MFPT
    # Q11: 2-state reversible binding / redox equilibrium P_2^* = k12 / (k12 + k21)
    for k12, k21 in [(300.0, 100.0), (45.0, 155.0)]:
        val = k12 / (k12 + k21)
        questions.append(
            {
                "prompt": (
                    f"[Track: Master-Equation Network] A two-state enzyme switches reversibly between closed (1) "
                    f"and open (2) conformations with rates k_12 = {k12:.1f} s^-1 and k_21 = {k21:.1f} s^-1. "
                    "What is the steady-state probability of occupying state 2?"
                ),
                "value": val,
                "distractors": [1.0 - val, k12 / k21, 0.5 * val, min(0.99, val + 0.2)],
                "unit": "dimensionless",
                "track": "master_equation",
            }
        )

    # Q13-Q14: 3-state cycle Wegscheider affinity and clockwise vs reversible steady-state flux
    # Cycle 1->2->3->1 with (k12, k21, k23, k32, k31, k13)
    k12, k21, k23, k32, k31, k13 = 10.0, 2.0, 12.0, 3.0, 8.0, 1.0
    cycle_ratio = (k12 * k23 * k31) / (k21 * k32 * k13)  # = 960 / 6 = 160
    questions.append(
        {
            "prompt": (
                "[Track: Master-Equation Network] A 3-state biochemical cycle 1 <-> 2 <-> 3 <-> 1 has forward rates "
                f"k_12={k12}, k_23={k23}, k_31={k31} s^-1 and reverse rates k_21={k21}, k_32={k32}, k_13={k13} s^-1. "
                "Compute the dimensionless thermodynamic cycle affinity A = ln[(k_12 * k_23 * k_31) / (k_21 * k_32 * k_13)]."
            ),
            "value": math.log(cycle_ratio),
            "distractors": [cycle_ratio, math.log10(cycle_ratio), 0.0, math.log(cycle_ratio) / 2.0],
            "unit": "k_B T",
            "track": "master_equation",
        }
    )
    # Compute exact 3-state stationary net cycle flux J = k12*p1 - k21*p2
    Q = np.array(
        [
            [-(k12 + k13), k21, k31],
            [k12, -(k21 + k23), k32],
            [k13, k23, -(k31 + k32)],
        ]
    )
    A_mat = np.vstack([Q[:-1, :], np.ones((1, 3))])
    p_ss = np.linalg.solve(A_mat, np.array([0.0, 0.0, 1.0]))
    j_cycle = float(k12 * p_ss[0] - k21 * p_ss[1])
    questions.append(
        {
            "prompt": (
                "[Track: Master-Equation Network] For the same 3-state cycle (k_12=10, k_21=2, k_23=12, k_32=3, "
                "k_31=8, k_13=1 s^-1), compute the steady-state net cycle flux J = k_12*p_1 - k_21*p_2 (in s^-1)."
            ),
            "value": j_cycle,
            "distractors": [j_cycle * 0.4, j_cycle * 2.2, k12 * float(p_ss[0]), 0.0],
            "unit": "s^-1",
            "track": "master_equation",
        }
    )

    # Q15-Q17: Electron bifurcation / absorbing splitting probability (quantum yield) & MFPT
    # State 1 (donor) <-> State 2 (bifurcation cofactor) -> A (high-potential trap) or B (low-potential trap)
    for idx_b, (k12_b, k21_b, k2A, k2B) in enumerate([(200.0, 50.0, 300.0, 100.0), (120.0, 80.0, 150.0, 450.0)], 1):
        # Starting at 1, splitting probability to trap A equals k2A / (k2A + k2B) since 1->2 is recurrent back to 2!
        # Wait: add irreversible loss k1_loss = 25 s^-1 from state 1 to make competition nontrivial!
        k1_loss = 25.0
        # Generator on transient {1, 2} -> absorbing {A, B, L}:
        # p_A(1) = (k12 / (k12 + k1_loss)) * p_A(2)
        # p_A(2) = (k2A + k21 * p_A(1)) / (k21 + k2A + k2B)
        # Solve 2x2 linear system Q_TT h = -r_A
        Q_TT = np.array(
            [
                [-(k12_b + k1_loss), k12_b],
                [k21_b, -(k21_b + k2A + k2B)],
            ]
        )
        r_A = np.array([0.0, k2A])
        h_A = np.linalg.solve(Q_TT, -r_A)
        mfpt_vec = np.linalg.solve(Q_TT, -np.ones(2))
        questions.append(
            {
                "prompt": (
                    f"[Track: Master-Equation Network] A bifurcating cofactor network starts in state 1 with "
                    f"k_12={k12_b:.0f} s^-1, k_21={k21_b:.0f} s^-1, irreversible recombination loss from state 1 "
                    f"k_1,loss={k1_loss:.0f} s^-1, and productive trapping from state 2 to acceptors A and B with "
                    f"k_2A={k2A:.0f} s^-1 and k_2B={k2B:.0f} s^-1. Starting in state 1, what is the quantum yield "
                    "(splitting probability) into acceptor A?"
                ),
                "value": float(h_A[0]),
                "distractors": [
                    k2A / (k2A + k2B),
                    float(h_A[0]) * 0.55,
                    min(0.98, float(h_A[0]) * 1.45),
                    float(h_A[1]),
                ],
                "unit": "dimensionless",
                "track": "master_equation",
            }
        )
        if idx_b == 1:
            questions.append(
                {
                    "prompt": (
                        "[Track: Master-Equation Network] For the first bifurcating network above "
                        "(k_12=200, k_21=50, k_1,loss=25, k_2A=300, k_2B=100 s^-1), what is the mean "
                        "absorption time (mean first-passage time in s) starting from state 1?"
                    ),
                    "value": float(mfpt_vec[0]),
                    "distractors": [
                        1.0 / (k12_b + k1_loss),
                        float(mfpt_vec[1]),
                        float(mfpt_vec[0]) * 2.1,
                        float(mfpt_vec[0]) * 0.4,
                    ],
                    "unit": "s",
                    "track": "master_equation",
                }
            )

    # Q18: Transient occupancy P(t) = exp(Q t)
    # 2-state relaxation k12 = 30 s^-1, k21 = 10 s^-1, P(0) = [1, 0], at t = 0.025 s
    lam_relax = 30.0 + 10.0
    t_eval = 0.025
    p2_t = (30.0 / 40.0) * (1.0 - math.exp(-lam_relax * t_eval))
    questions.append(
        {
            "prompt": (
                "[Track: Master-Equation Network] A two-state redox dyad with k_12 = 30 s^-1 and k_21 = 10 s^-1 "
                "starts purely in state 1 at t = 0. Compute the population P_2(t) at t = 0.025 s."
            ),
            "value": p2_t,
            "distractors": [0.75, 1.0 - p2_t, 0.75 * (1.0 - math.exp(-30.0 * t_eval)), p2_t * 0.5],
            "unit": "dimensionless",
            "track": "master_equation",
        }
    )

    # Q19-Q20: Spectral relaxation rate & stationary entropy production
    # Entropy production rate sigma = sum_{i<j} (k_ij p_i - k_ji p_j) ln((k_ij p_i) / (k_ji p_j))
    fluxes_3 = [(k12, k21, 0, 1), (k23, k32, 1, 2), (k31, k13, 2, 0)]
    sigma_epr = sum(
        (kf * p_ss[i] - kr * p_ss[j]) * math.log((kf * p_ss[i]) / (kr * p_ss[j])) for kf, kr, i, j in fluxes_3
    )
    questions.append(
        {
            "prompt": (
                "[Track: Master-Equation Network] For the non-equilibrium 3-state cycle (k_12=10, k_21=2, "
                "k_23=12, k_32=3, k_31=8, k_13=1 s^-1), compute the steady-state Schnakenberg entropy "
                "production rate sigma = J * A (in k_B / s)."
            ),
            "value": float(sigma_epr),
            "distractors": [float(sigma_epr) * 0.35, float(sigma_epr) * 2.4, j_cycle, math.log(cycle_ratio)],
            "unit": "k_B/s",
            "track": "master_equation",
        }
    )
    # Irreversible linear chain 1 -> 2 -> 3 with rates k1=50 s^-1, k2=80 s^-1: mean arrival time at 3 from 1
    questions.append(
        {
            "prompt": (
                "[Track: Master-Equation Network] An irreversible sequential electron-transfer chain 1 -> 2 -> 3 "
                "has forward rate constants k_1 = 50 s^-1 and k_2 = 80 s^-1. Starting in state 1, what is the "
                "mean first-passage time (in ms) to reach state 3?"
            ),
            "value": (1.0 / 50.0 + 1.0 / 80.0) * 1000.0,
            "distractors": [1000.0 / 50.0, 1000.0 / 80.0, 1000.0 / 130.0, 50.0],
            "unit": "ms",
            "track": "master_equation",
        }
    )

    # Track 3 (10 questions): Allosteric & Michaelis-Menten / Hill / MWC enzyme kinetics
    # Q21-Q22: Michaelis-Menten rate and Haldane equilibrium constant
    km, vmax, s_conc = 2.5, 120.0, 7.5
    v_mm = vmax * s_conc / (km + s_conc)
    questions.append(
        {
            "prompt": (
                f"[Track: Biochemical Enzyme Kinetics] An enzyme follows Michaelis-Menten kinetics with "
                f"V_max = {vmax:.1f} uM/s and K_m = {km:.1f} mM. What is the initial velocity (in uM/s) at [S] = {s_conc:.1f} mM?"
            ),
            "value": v_mm,
            "distractors": [vmax * 0.5, v_mm * 0.65, vmax, v_mm * 1.25],
            "unit": "uM/s",
            "track": "enzyme_kinetics",
        }
    )
    # Haldane relation: Keq = (V_f * K_mP) / (V_r * K_mS)
    vf, vr, kmp, kms = 80.0, 20.0, 4.0, 1.0
    keq_haldane = (vf * kmp) / (vr * kms)
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] For a reversible Uni-Uni enzyme with V_max,f = 80 uM/s, "
                "K_m,S = 1.0 mM, V_max,r = 20 uM/s, and K_m,P = 4.0 mM, compute the thermodynamic equilibrium "
                "constant K_eq = [P]_eq / [S]_eq using the Haldane relationship."
            ),
            "value": keq_haldane,
            "distractors": [1.0, vf / vr, (vf * kms) / (vr * kmp), keq_haldane * 2.5],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )

    # Q23-Q24: Competitive vs uncompetitive inhibition apparent Km and rate
    ki_val, i_conc = 0.5, 1.5  # alpha = 1 + 1.5/0.5 = 4
    v_comp = vmax * s_conc / (km * (1.0 + i_conc / ki_val) + s_conc)
    questions.append(
        {
            "prompt": (
                f"[Track: Biochemical Enzyme Kinetics] Adding a competitive inhibitor at [I] = {i_conc:.1f} mM with "
                f"K_i = {ki_val:.1f} mM to the enzyme above (V_max={vmax:.1f} uM/s, K_m={km:.1f} mM, [S]={s_conc:.1f} mM) "
                "reduces the initial velocity (in uM/s) to what value?"
            ),
            "value": v_comp,
            "distractors": [v_mm / 4.0, v_mm, v_comp * 1.6, v_comp * 0.5],
            "unit": "uM/s",
            "track": "enzyme_kinetics",
        }
    )
    # Hill equation saturation
    k05, n_hill, l_conc = 2.0, 3.0, 4.0
    y_hill = (l_conc**n_hill) / (k05**n_hill + l_conc**n_hill)
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] A cooperative protein obeys the Hill equation with "
                "K_0.5 = 2.0 mM and Hill coefficient n_H = 3. What is the fractional saturation Y at [L] = 4.0 mM?"
            ),
            "value": y_hill,
            "distractors": [4.0 / 6.0, 0.5, 0.75, 1.0 - y_hill],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )

    # Q25-Q26: Monod-Wyman-Changeux (MWC) tetramer fractional saturation and R-state fraction
    L0, c_mwc, alpha_mwc, n_sub = 1000.0, 0.02, 10.0, 4
    num_y = alpha_mwc * (1.0 + alpha_mwc) ** (n_sub - 1) + L0 * c_mwc * alpha_mwc * (1.0 + c_mwc * alpha_mwc) ** (
        n_sub - 1
    )
    den_y = (1.0 + alpha_mwc) ** n_sub + L0 * (1.0 + c_mwc * alpha_mwc) ** n_sub
    y_mwc = num_y / den_y
    r_frac = (1.0 + alpha_mwc) ** n_sub / den_y
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] A homotetrameric MWC protein (n = 4) has allosteric constant "
                "L_0 = [T_0]/[R_0] = 1000 and nonexclusive binding ratio c = K_R / K_T = 0.02. At normalized ligand "
                "concentration alpha = [L]/K_R = 10, compute the fractional ligand saturation Y_bar."
            ),
            "value": y_mwc,
            "distractors": [alpha_mwc / (1.0 + alpha_mwc), 0.5, y_mwc * 0.6, r_frac],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] Under the exact same MWC tetramer parameters "
                "(n = 4, L_0 = 1000, c = 0.02, alpha = 10), what is the fraction of tetramers in the active R state?"
            ),
            "value": r_frac,
            "distractors": [1.0 - r_frac, 1.0 / (1.0 + L0), y_mwc, r_frac * 0.4],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )

    # Q27-Q28: Metabolic Control Analysis (MCA) elasticity & flux control summation
    # Linear 2-step pathway S -> X -> P, fixed S and P, irreversible v1 = k1*S / (1 + X/Ki), v2 = k2*X
    # eps1_X = d ln v1 / d ln X = -(X/Ki) / (1 + X/Ki), eps2_X = 1.0
    # C_1^J = eps2_X / (eps2_X - eps1_X)
    x_over_ki = 1.5
    eps1_x = -x_over_ki / (1.0 + x_over_ki)
    eps2_x = 1.0
    c1_j = eps2_x / (eps2_x - eps1_x)
    c2_j = -eps1_x / (eps2_x - eps1_x)
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] In a steady-state two-enzyme pathway S -> X -> P, enzyme 2 "
                "has elasticity epsilon_2^X = 1.0 and enzyme 1 experiences product feedback inhibition with "
                "epsilon_1^X = -0.60 at steady state. Using Metabolic Control Analysis, compute the flux control "
                "coefficient C_1^J of enzyme 1."
            ),
            "value": c1_j,
            "distractors": [c2_j, 0.5, 1.0, abs(eps1_x)],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] In the same pathway (epsilon_1^X = -0.60, epsilon_2^X = 1.0), "
                "what is the metabolite concentration control coefficient C_1^X of enzyme 1 on intermediate X?"
            ),
            "value": 1.0 / (eps2_x - eps1_x),
            "distractors": [-1.0 / (eps2_x - eps1_x), c1_j, c2_j, 1.6],
            "unit": "dimensionless",
            "track": "enzyme_kinetics",
        }
    )

    # Q29-Q30: Arrhenius / Eyring transition-state factor & substrate inhibition peak
    # Substrate inhibition v(S) = Vmax * S / (Km + S + S^2/Ksi) -> peak at S* = sqrt(Km * Ksi)
    km_si, ksi_si = 2.0, 18.0
    s_peak = math.sqrt(km_si * ksi_si)
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] An enzyme exhibiting uncompetitive substrate inhibition "
                "follows v([S]) = V_max * [S] / (K_m + [S] + [S]^2 / K_si) with K_m = 2.0 mM and K_si = 18.0 mM. "
                "At what substrate concentration [S]* (in mM) is the reaction velocity maximized?"
            ),
            "value": s_peak,
            "distractors": [(km_si + ksi_si) / 2.0, km_si, ksi_si, math.sqrt(ksi_si / km_si)],
            "unit": "mM",
            "track": "enzyme_kinetics",
        }
    )
    # Eyring transmission factor k = (kB T / h) * exp(-dG_act / (kB T)) at 298.15 K, dG_act = 0.65 eV
    k_eyring = (KB_EV_PER_K * 298.15 / PLANCK_EV_S) * math.exp(-0.65 / (KB_EV_PER_K * 298.15))
    questions.append(
        {
            "prompt": (
                "[Track: Biochemical Enzyme Kinetics] Using Eyring transition-state theory with transmission "
                "coefficient kappa = 1, compute the unimolecular catalytic rate constant k_cat (in s^-1) at "
                "T = 298.15 K for activation free energy dG^dagger = 0.65 eV "
                "(use k_B = 8.617333262e-5 eV/K and h = 4.135667696e-15 eV*s)."
            ),
            "value": k_eyring,
            "distractors": [k_eyring * 0.15, k_eyring * 8.0, k_eyring * 0.02, k_eyring * 35.0],
            "unit": "s^-1",
            "track": "enzyme_kinetics",
        }
    )

    return questions


def _format_val(v: float) -> str:
    if v == 0.0:
        return "0.0000"
    av = abs(v)
    if av >= 1e4 or av < 1e-3:
        return f"{v:.4e}"
    return f"{v:.4f}"


class biophysical_kinetics_bench(base_task):
    """Self-contained quantitative biophysics and redox-kinetics benchmark (30 tasks)."""

    def __init__(self, track: str = "all", seed: int = 42):
        valid_tracks = {"all", "marcus", "master_equation", "enzyme_kinetics"}
        if track not in valid_tracks:
            raise ValueError(f"track must be one of {sorted(valid_tracks)}")

        self.dataset = f"biophysical_kinetics:{track}"
        raw_questions = _build_questions()
        if track != "all":
            raw_questions = [q for q in raw_questions if q["track"] == track]

        self.prompt = (
            "The following is a quantitative biophysics multiple-choice problem.\n"
            "Please answer by responding with the letter of the correct answer.\n\n"
            "Question: {question}\n"
            "Options:\n"
            "{options}\n\n"
            "You MUST include the letter of the correct answer within the following tags:\n"
            "[ANSWER] and [/ANSWER]. For example, '[ANSWER]A[/ANSWER]',\n"
            "where A is the correct letter. Always answer in exactly this format\n"
            "of a single letter between the two tags."
        )

        rng = np.random.default_rng(seed)
        queries = []
        options_letters = []
        answers = []
        numeric_targets = []
        tracks = []

        for q in raw_questions:
            choices = [q["value"], *q["distractors"]]
            order = rng.permutation(len(choices))
            ordered = [choices[i] for i in order]
            correct_idx = int(np.where(order == 0)[0][0])
            correct_letter = chr(ord("A") + correct_idx)
            unit_suffix = f" {q['unit']}" if q["unit"] != "dimensionless" else ""
            formatted_opts = "\n".join(
                f"{chr(ord('A') + i)}. {_format_val(val)}{unit_suffix}" for i, val in enumerate(ordered)
            )
            queries.append(q["prompt"])
            options_letters.append(formatted_opts)
            answers.append(correct_letter)
            numeric_targets.append(float(q["value"]))
            tracks.append(q["track"])

        self.query = np.array(queries, dtype=object)
        self.options = np.array(options_letters, dtype=object)
        self.answer = np.array(answers, dtype=object)
        self.numeric_target = np.array(numeric_targets, dtype=np.float64)
        self.track = np.array(tracks, dtype=object)

    def __len__(self) -> int:
        return len(self.query)

    def get_example(self, index: int | None = None) -> dict[str, Any]:
        if index is None:
            index = int(np.random.randint(len(self.query)))
        return {
            "prompt": self.prompt.format(question=self.query[index], options=self.options[index]),
            "answer": str(self.answer[index]),
            "numeric_target": float(self.numeric_target[index]),
            "track": str(self.track[index]),
        }

    def get_iterator(self):
        for i in range(len(self.query)):
            yield self.get_example(i)

    @staticmethod
    def _extract_choice(raw: str) -> str:
        text = str(raw).strip()
        m = re.search(r"\[ANSWER\]\s*([A-E])\s*\[/ANSWER\]", text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        if len(text) == 1 and text.upper() in {"A", "B", "C", "D", "E"}:
            return text.upper()
        m_plain = re.search(r"\b([A-E])\b", text.upper())
        return m_plain.group(1) if m_plain else ""

    def evaluate(self, response: list[str] | np.ndarray) -> dict[str, Any]:
        parsed = np.array([self._extract_choice(r) for r in response], dtype=object)
        ground_truth = self.answer
        if len(parsed) != len(ground_truth):
            raise ValueError(f"Expected {len(ground_truth)} responses, received {len(parsed)}")
        correct = parsed == ground_truth
        per_track = {}
        for tr in sorted(set(self.track.tolist())):
            mask = self.track == tr
            per_track[tr] = float(np.mean(correct[mask]))
        return {
            "accuracy": float(np.mean(correct)),
            "num_correct": int(np.sum(correct)),
            "num_total": int(len(ground_truth)),
            "per_track_accuracy": per_track,
        }

    def output_class(self):
        from pydantic import BaseModel, Field

        class MultipleChoiceOutput(BaseModel):
            """Multiple choice output."""

            choice: str | None = Field(
                description="Multiple choice answer letter inside [ANSWER]...[/ANSWER], e.g. 'A'."
            )

        return MultipleChoiceOutput


BiophysicalKineticsBench = biophysical_kinetics_bench
