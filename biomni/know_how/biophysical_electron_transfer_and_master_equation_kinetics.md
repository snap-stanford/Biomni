# Biophysical Electron Transfer and Master-Equation Redox Kinetics

---

## Metadata

**Short Description**: Quantitative protocols for computing nonadiabatic Marcus and Moser-Dutton electron-transfer rates, auditing Wegscheider thermodynamic cycle consistency, and solving continuous-time biochemical master equations.

**Authors**: Xiao Huang

**Affiliations**: Department of Chemistry, Duke University

**ORCID**: 0000-0002-8680-7029

**Contact**: xiao.huang@duke.edu; sean.huangxiao@gmail.com

**Version**: 1.0

**Last Updated**: December 2026

**License**: CC BY 4.0

**Commercial Use**: ✅ Allowed

**Source**: https://github.com/snap-stanford/Biomni

**Citation**: Marcus, R.A. (1956). J. Chem. Phys. 24, 966; Page, C.C., Moser, C.C., Chen, X., and Dutton, P.L. (1999). Nature 402, 47-52; Schnakenberg, J. (1976). Rev. Mod. Phys. 48, 571.

---

## Overview

Quantitative modeling of biological charge transfer and metabolic reaction networks requires combining quantum-mechanical rate theory for elementary redox hops with continuous-time Markov master equations for multi-cofactor assemblies. This guide summarizes validated workflows using Biomni's biophysical kinetics tools (`compute_marcus_electron_transfer_rates` and `solve_biochemical_master_equation`), sign conventions for electrochemical midpoint potentials, and thermodynamic consistency checks.

## Recommended Workflow

### Step 1: Standardize Thermodynamics and Reorganization Energy
- Convert redox midpoint potentials $E_m$ measured against SCE (+0.241 V vs SHE) or Ag/AgCl sat. KCl (+0.197 V vs SHE) to the Standard Hydrogen Electrode (SHE) scale before computing reaction driving forces.
- Under reduction-potential conventions, electron transfer from donor $D$ to acceptor $A$ has $\Delta G^\circ = -n F (E_m^{\circ}(A) - E_m^{\circ}(D))$; in electron-volts ($n=1$), $\Delta G^\circ_{\mathrm{eV}} = -(E_m^{\circ}(A) - E_m^{\circ}(D))$.
- Measure edge-to-edge distance $R$ strictly between conjugated porphyrin macrocycles or iron-sulfur core clusters, excluding flexible heme propionate carboxylates and solvent atoms.

### Step 2: Evaluate Elementary Rates via Marcus and Moser-Dutton Models

```python
from biomni.tool.biophysics import compute_marcus_electron_transfer_rates

log = compute_marcus_electron_transfer_rates(
    delta_g0_ev=-0.25,
    reorganization_energy_ev=0.80,
    coupling_ev=1.0e-3,
    edge_distance_angstrom=10.5,
    packing_density=0.76,
    temperature_k=298.15,
    output_file="marcus_et_results.json",
)
print(log)
```

- Check whether $-\Delta G^\circ > \lambda$ (Marcus inverted region), where increasing exergonicity slows the rate instead of accelerating it.
- Always pair forward and reverse rates via exact detailed balance: $k_{\mathrm{fwd}} / k_{\mathrm{rev}} = \exp(-\Delta G^\circ / (k_B T))$.

### Step 3: Audit Cycle Consistency and Solve the Master Equation

```python
from biomni.tool.biophysics import solve_biochemical_master_equation

# 3-state closed cycle or open bifurcating network
rates = [
    [0.0, 200.0, 0.0, 25.0],
    [50.0, 0.0, 300.0, 100.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
]
log = solve_biochemical_master_equation(
    transition_rates=rates,
    state_names=["Donor", "Bifurcating", "AcceptorA", "LossOrB"],
    initial_population=[1.0, 0.0, 0.0, 0.0],
    absorbing_targets=["AcceptorA", "LossOrB"],
    time_points=[0.0, 0.002, 0.01, 0.05],
    output_file="master_equation_results.json",
)
print(log)
```

## Best Practices & Common Pitfalls

1. **Detailed Balance in Closed Cycles**: Every reversible thermodynamic cycle in an undriven network must satisfy Wegscheider's condition $\sum_{(i\to j)\in C} \ln(k_{ij}/k_{ji}) = 0$. Non-zero cycle affinities indicate either an external chemical/photonic driving force or noisy experimental rates requiring projection before equilibrium analysis.
2. **Sign Convention Errors**: Mixing oxidation and reduction potentials flips the sign of $\Delta G^\circ$, inverting forward and reverse Marcus rates by $\exp(2 |\Delta G^\circ| / k_B T)$.
3. **Completed-Only Bias in Absorbing Networks**: When estimating branching quantum yields or mean first-passage times from finite-time transients, use the exact linear absorption systems $Q_{TT} H = -Q_{TA}$ and $Q_{TT}\tau = -\mathbf{1}$ rather than renormalizing truncated trajectories.
