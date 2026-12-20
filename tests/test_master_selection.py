"""Unit tests for subarray master-node selection strategies."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_uav import (  # noqa: E402
    PHYSICAL_STRATEGIES,
    SimulationConfig,
    build_stage1_system,
    re_elect_subarray_masters,
    run_master_strategy_comparison,
)


class TestMasterSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
        cls.field, _, _ = build_stage1_system(cls.config)

    def test_1_centroid_nearest_minimizes_offset_and_star_energy(self) -> None:
        metrics_by_strat = {}
        for strat in PHYSICAL_STRATEGIES:
            _, _, m = re_elect_subarray_masters(
                self.field,
                strategy=strat,
                comm_radius_m=self.config.comm_radius_m,
                rng=np.random.default_rng(10),
            )
            metrics_by_strat[strat] = m

        cen_m = metrics_by_strat["centroid_nearest"]
        edge_m = metrics_by_strat["current_edge"]
        self.assertLess(cen_m["mean_centroid_offset_m"], edge_m["mean_centroid_offset_m"])
        self.assertLess(cen_m["total_star_energy_m2"], edge_m["total_star_energy_m2"])
        for strat, m in metrics_by_strat.items():
            self.assertGreaterEqual(m["mean_centroid_offset_m"], cen_m["mean_centroid_offset_m"] - 1e-12)

    def test_2_minimax_radius_minimizes_worst_slave_distance(self) -> None:
        metrics_by_strat = {
            strat: re_elect_subarray_masters(
                self.field,
                strategy=strat,
                comm_radius_m=self.config.comm_radius_m,
                rng=np.random.default_rng(10),
            )[2]
            for strat in PHYSICAL_STRATEGIES
        }
        mm_rad = metrics_by_strat["minimax_radius"]["mean_max_star_dist_m"]
        for strat, m in metrics_by_strat.items():
            self.assertLessEqual(mm_rad, m["mean_max_star_dist_m"] + 1e-12)

    def test_3_centroid_master_reduces_exact_spherical_bias(self) -> None:
        study = run_master_strategy_comparison(self.config, num_trials=6, num_geom_seeds=2)
        by_s = {r["strategy"]: r for r in study["strategy_rows"]}
        self.assertLess(by_s["centroid_nearest"]["pos_rmse_exact_m"], by_s["current_edge"]["pos_rmse_exact_m"])
        self.assertLess(by_s["centroid_nearest"]["doa_rmse_exact_deg"], by_s["current_edge"]["doa_rmse_exact_deg"])
        self.assertLess(by_s["virtual_centroid"]["pos_rmse_exact_m"], by_s["current_edge"]["pos_rmse_exact_m"])
        self.assertGreater(by_s["virtual_centroid"]["xl_gain_exact_db"], by_s["current_edge"]["xl_gain_exact_db"])

    def test_4_composite_comm_improves_links_and_spherical_accuracy(self) -> None:
        _, _, m_edge = re_elect_subarray_masters(
            self.field,
            strategy="current_edge",
            comm_radius_m=self.config.comm_radius_m,
            rng=np.random.default_rng(10),
        )
        _, topo_comp, m_comp = re_elect_subarray_masters(
            self.field,
            strategy="composite_comm",
            comm_radius_m=self.config.comm_radius_m,
            rng=np.random.default_rng(10),
        )
        self.assertLess(m_comp["mean_centroid_offset_m"], m_edge["mean_centroid_offset_m"])
        self.assertLess(m_comp["mean_max_star_dist_m"], m_edge["mean_max_star_dist_m"])
        self.assertLess(m_comp["total_star_energy_m2"], m_edge["total_star_energy_m2"])
        self.assertLess(topo_comp.spectral_gap_rho, 1.0)


if __name__ == "__main__":
    unittest.main()
