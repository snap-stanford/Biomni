"""Offline unit tests for biophysical kinetics benchmark, tools, descriptions, and know-how."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from biomni.know_how.loader import KnowHowLoader
from biomni.task.biophysical_kinetics_bench import (
    BiophysicalKineticsBench,
    biophysical_kinetics_bench,
)
from biomni.tool.biophysics import (
    compute_marcus_electron_transfer_rates,
    solve_biochemical_master_equation,
)
from biomni.tool.tool_description.biophysics import description as biophysics_descriptions
from biomni.tool.tool_registry import ToolRegistry


class TestBiophysicalKinetics(unittest.TestCase):
    def test_benchmark_full_suite_and_perfect_eval(self):
        bench = biophysical_kinetics_bench(track="all", seed=42)
        self.assertIs(BiophysicalKineticsBench, biophysical_kinetics_bench)
        self.assertEqual(len(bench), 30)

        items = list(bench.get_iterator())
        self.assertEqual(len(items), 30)
        for item in items:
            self.assertIn("[ANSWER]", item["prompt"])
            self.assertIn(item["answer"], {"A", "B", "C", "D", "E"})

        perfect_responses = [f"[ANSWER]{item['answer']}[/ANSWER]" for item in items]
        metrics = bench.evaluate(perfect_responses)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["num_correct"], 30)
        self.assertEqual(metrics["num_total"], 30)
        self.assertEqual(
            set(metrics["per_track_accuracy"].keys()),
            {"marcus", "master_equation", "enzyme_kinetics"},
        )
        for acc in metrics["per_track_accuracy"].values():
            self.assertAlmostEqual(acc, 1.0)

        # Deterministic seeding
        bench2 = biophysical_kinetics_bench(track="all", seed=42)
        self.assertTrue(np.array_equal(bench.answer, bench2.answer))

        # Single-track filtering
        marcus_only = biophysical_kinetics_bench(track="marcus", seed=42)
        self.assertEqual(len(marcus_only), 10)

    def test_marcus_tool_regimes_and_detailed_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "marcus_inverted.json"
            log = compute_marcus_electron_transfer_rates(
                delta_g0_ev=-1.20,
                reorganization_energy_ev=0.80,
                coupling_ev=1.0e-3,
                edge_distance_angstrom=10.0,
                packing_density=0.76,
                temperature_k=298.15,
                output_file=str(out_path),
            )
            self.assertIn("inverted regime", log)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["marcus_regime"], "inverted")
            expected_dg_act = ((-1.20 + 0.80) ** 2) / (4.0 * 0.80)
            self.assertAlmostEqual(data["activation_free_energy_ev"], expected_dg_act, places=12)

            k_fwd = data["nonadiabatic_marcus"]["k_fwd_s_inv"]
            k_rev = data["nonadiabatic_marcus"]["k_rev_s_inv"]
            self.assertAlmostEqual(k_fwd / k_rev, data["detailed_balance_k_fwd_over_k_rev"], places=6)

            # Activationless check
            log_actless = compute_marcus_electron_transfer_rates(
                delta_g0_ev=-0.80,
                reorganization_energy_ev=0.80,
                coupling_ev=1.0e-3,
                output_file="",
            )
            self.assertIn("activationless regime", log_actless)

    def test_master_equation_cycle_and_absorbing_yields(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Closed cycle with Wegscheider violation
            rates_cycle = [
                [0.0, 10.0, 1.0],
                [2.0, 0.0, 12.0],
                [8.0, 3.0, 0.0],
            ]
            out_cycle = Path(tmp) / "cycle.json"
            log_cycle = solve_biochemical_master_equation(
                transition_rates=rates_cycle,
                state_names=["S1", "S2", "S3"],
                time_points=[0.0, 0.05, 0.5],
                output_file=str(out_cycle),
            )
            self.assertIn("thermodynamic cycle violation", log_cycle)
            cdata = json.loads(out_cycle.read_text(encoding="utf-8"))
            self.assertFalse(cdata["wegscheider_audit"]["detailed_balance_holds"])
            self.assertAlmostEqual(
                cdata["wegscheider_audit"]["max_abs_affinity_kbt"],
                math.log(160.0),
                places=8,
            )
            ss = cdata["stationary_analysis"]["stationary_distribution"]
            self.assertAlmostEqual(sum(ss.values()), 1.0, places=10)
            self.assertGreater(cdata["stationary_analysis"]["entropy_production_rate_kb_per_s"], 0.0)
            for pt in cdata["transient_populations"].values():
                self.assertAlmostEqual(sum(pt), 1.0, places=10)

            # 2. Equilibrium reversible chain satisfies detailed balance
            rates_eq = [
                [0.0, 6.0, 2.0],
                [3.0, 0.0, 4.0],
                [0.5, 2.0, 0.0],  # 6*4*0.5 = 12, 3*2*2 = 12 -> zero affinity
            ]
            out_eq = Path(tmp) / "eq.json"
            solve_biochemical_master_equation(rates_eq, output_file=str(out_eq))
            edata = json.loads(out_eq.read_text(encoding="utf-8"))
            self.assertTrue(edata["wegscheider_audit"]["detailed_balance_holds"])
            self.assertAlmostEqual(edata["stationary_analysis"]["entropy_production_rate_kb_per_s"], 0.0, places=10)

            # 3. Absorbing bifurcation splitting probabilities sum to 1
            rates_abs = [
                [0.0, 200.0, 0.0, 25.0],
                [50.0, 0.0, 300.0, 100.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
            out_abs = Path(tmp) / "abs.json"
            solve_biochemical_master_equation(
                transition_rates=rates_abs,
                state_names=["Donor", "Bifurcating", "AcceptorA", "LossOrB"],
                initial_population=[1.0, 0.0, 0.0, 0.0],
                absorbing_targets=["AcceptorA", "LossOrB"],
                output_file=str(out_abs),
            )
            adata = json.loads(out_abs.read_text(encoding="utf-8"))
            yields = adata["absorbing_analysis"]["target_quantum_yields"]
            self.assertAlmostEqual(sum(yields.values()), 1.0, places=10)
            self.assertGreater(yields["AcceptorA"], 0.5)

    def test_tool_descriptions_and_know_how_loader(self):
        registry = ToolRegistry({"biophysics": biophysics_descriptions})
        for tool_name in ["compute_marcus_electron_transfer_rates", "solve_biochemical_master_equation"]:
            tool = registry.get_tool_by_name(tool_name)
            self.assertIsNotNone(tool, f"{tool_name} missing from biophysics tool_description")

        loader = KnowHowLoader()
        doc_id = "biophysical_electron_transfer_and_master_equation_kinetics"
        self.assertIn(doc_id, loader.documents)
        doc = loader.documents[doc_id]
        self.assertEqual(doc["metadata"].get("authors"), "Xiao Huang")
        self.assertEqual(doc["metadata"].get("license"), "CC BY 4.0")


if __name__ == "__main__":
    unittest.main()
