"""Unit tests for M>=4 DoF lower bound and XL-MIMO global near-field focusing."""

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
    SimulationConfig,
    build_stage1_system,
    evaluate_xl_nearfield_metrics,
    run_xl_drift_focusing_sweep,
    run_xl_vhf_focusing_sweep,
)


class TestXLFocusing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
        cls.field, cls.topology, cls.uav_model = build_stage1_system(cls.config)

    def test_1_min_elements_per_subarray_lower_bound_is_4(self) -> None:
        d3 = self.config.to_dict()
        d3["elements_per_subarray"] = 3
        with self.assertRaises(ValueError):
            SimulationConfig.from_dict(d3)

        d4 = self.config.to_dict()
        d4["elements_per_subarray"] = 4
        cfg4 = SimulationConfig.from_dict(d4)
        self.assertEqual(cfg4.elements_per_subarray, 4)

    def test_2_ideal_focus_reaches_full_coherent_gain(self) -> None:
        uav_pos = self.uav_model.position(22, self.config.frame_interval_s)
        res = evaluate_xl_nearfield_metrics(
            self.field, uav_pos, uav_pos, frame_idx=0, dt=0.0, compute_resolution=True
        )
        self.assertAlmostEqual(res["focus_efficiency"], 1.0, places=10)
        self.assertAlmostEqual(
            res["effective_xl_gain_db"], float(10.0 * np.log10(32.0)), places=10
        )
        self.assertGreater(res["spot_width_x_3db_m"], 0.1)
        self.assertGreater(res["depth_of_focus_z_3db_m"], res["spot_width_x_3db_m"])

    def test_3_vhf_spot_width_narrows_with_frequency(self) -> None:
        rows = run_xl_vhf_focusing_sweep(
            self.config, freqs_mhz=(30.0, 150.0, 300.0), num_trials=3
        )
        self.assertEqual(len(rows), 3)
        self.assertGreater(rows[0]["spot_width_x_3db_m"], rows[1]["spot_width_x_3db_m"])
        self.assertGreater(rows[1]["spot_width_x_3db_m"], rows[2]["spot_width_x_3db_m"])
        self.assertGreater(rows[0]["depth_of_focus_z_3db_m"], rows[2]["depth_of_focus_z_3db_m"])

    def test_4_drift_degrades_xl_focusing_gain_and_oracle_restores(self) -> None:
        res = run_xl_drift_focusing_sweep(
            self.config, drift_speeds_mps=(0.0, 0.3), ref_speed_mps=0.3
        )
        abl = res["ablation_xl"]
        ideal_db = float(10.0 * np.log10(32.0))
        self.assertGreater(abl["static"]["mean_eff_gain_db"], ideal_db - 1.5)
        self.assertGreater(abl["oracle"]["mean_eff_gain_db"], ideal_db - 1.5)
        self.assertLess(abl["uncalibrated"]["mean_eff_gain_db"], abl["static"]["mean_eff_gain_db"] - 5.0)
        self.assertLess(abl["interface3_only"]["mean_eff_gain_db"], abl["oracle"]["mean_eff_gain_db"] - 5.0)


if __name__ == "__main__":
    unittest.main()
