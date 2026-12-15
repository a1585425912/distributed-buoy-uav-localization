"""Unit tests for VHF/K/M/N sensitivity sweeps and buoy-drift impact analyses."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_uav import (  # noqa: E402
    SimulationConfig,
    build_custom_system,
    is_connected_graph,
    run_drift_impact_analysis,
    run_vhf_frequency_sweep,
)


class TestSensitivityAndDrift(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")

    def test_1_vhf_sweep_runs_full_band(self) -> None:
        rows = run_vhf_frequency_sweep(
            self.config, freqs_mhz=(30.0, 150.0, 300.0), num_trials=3
        )
        self.assertEqual(len(rows), 3)
        # Electrical aperture grows monotonically with carrier frequency
        self.assertLess(rows[0]["mean_aperture_lambda"], rows[1]["mean_aperture_lambda"])
        self.assertLess(rows[1]["mean_aperture_lambda"], rows[2]["mean_aperture_lambda"])
        # HPBW narrows as frequency increases
        self.assertGreater(rows[0]["mean_hpbw_deg"], rows[2]["mean_hpbw_deg"])
        for r in rows:
            self.assertGreater(r["min_rayleigh_ratio"], 0.9)
            self.assertLess(r["doa_rmse_pw_deg"], 1.5)

    def test_2_custom_km_topologies_connected_and_valid(self) -> None:
        for k_val, m_val in [(2, 8), (3, 8), (4, 8), (6, 8), (8, 8), (4, 4), (4, 16)]:
            field, topo, _ = build_custom_system(self.config, k_val, m_val)
            self.assertEqual(field.num_subarrays, k_val)
            self.assertEqual(topo.num_nodes, k_val * m_val)
            self.assertTrue(is_connected_graph(topo.global_adjacency))
            self.assertTrue(is_connected_graph(topo.master_adjacency))

    def test_3_drift_ablation_interface2_dominates_interface3(self) -> None:
        res = run_drift_impact_analysis(
            self.config, drift_speeds_mps=(0.0, 0.3), ref_speed_mps=0.3
        )
        abl = res["ablations"]
        rmse_static = abl["static"]["traj"].summary["dist_pos_rmse_m"]
        rmse_oracle = abl["oracle"]["traj"].summary["dist_pos_rmse_m"]
        rmse_if3 = abl["interface3_only"]["traj"].summary["dist_pos_rmse_m"]
        rmse_if2 = abl["interface2_only"]["traj"].summary["dist_pos_rmse_m"]
        rmse_uncal = abl["uncalibrated"]["traj"].summary["dist_pos_rmse_m"]

        self.assertLess(rmse_static, 1.0)
        self.assertLess(rmse_oracle, 1.0)
        self.assertGreater(rmse_if3, rmse_oracle)
        self.assertGreater(rmse_if2, rmse_if3)
        self.assertGreater(rmse_uncal, rmse_if3)


if __name__ == "__main__":
    unittest.main()
