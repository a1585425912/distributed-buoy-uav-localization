"""Unit tests for intra-subarray Master-Slave broadcast phase and frequency synchronization."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from maritime_xl import (  # noqa: E402
    OscillatorState,
    SyncConfig,
    apply_sync_to_uav_snapshots,
    az_el_from_vector,
    build_default_maritime_array,
    build_irregular_maritime_array,
    build_subarray_neighbor_graph,
    compute_sync_crlb,
    estimate_subarray_doa_music,
    generate_channel,
    precompute_2d_doa_grid,
    sample_oscillator_states,
    simulate_subarray_master_slave_sync,
    wrap_angle,
)


class TestSubarraySync(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = build_default_maritime_array()
        cls.sa0 = cls.geom.subarrays[0]
        cls.uav_pos = np.array([20.0, 15.0, 100.0], dtype=float)
        cls.cfg = SyncConfig()

    def test_1_neighbor_graph_and_tree_structure(self) -> None:
        # 1-hop star
        star = build_subarray_neighbor_graph(self.sa0.offsets, comm_range_m=None)
        self.assertEqual(star["master_index"], 4)
        self.assertEqual(star["max_hop"], 1)
        self.assertEqual(star["hop_depths"][4], 0)
        self.assertTrue(np.all(star["tree_parents"][np.arange(9) != 4] == 4))

        # 2-hop neighbor tree (comm_range_m = 1.2 m reaches axial neighbors at 1.0 m, not diagonal 1.414 m)
        tree2 = build_subarray_neighbor_graph(self.sa0.offsets, comm_range_m=1.2)
        self.assertEqual(tree2["master_index"], 4)
        self.assertEqual(tree2["max_hop"], 2)
        self.assertEqual(int(np.sum(tree2["hop_depths"] == 1)), 4)
        self.assertEqual(int(np.sum(tree2["hop_depths"] == 2)), 4)

    def test_2_noiseless_ml_and_lr_exact_cfo_phase_recovery(self) -> None:
        rng = np.random.default_rng(101)
        cfo = rng.uniform(-400.0, 400.0, size=self.sa0.offsets.shape[0])
        phi0 = rng.uniform(-np.pi, np.pi, size=self.sa0.offsets.shape[0])
        osc = OscillatorState(cfo_hz=cfo, init_phase_rad=phi0)

        for method in ("lr", "ml"):
            for comm_range in (None, 1.2):
                res = simulate_subarray_master_slave_sync(
                    self.sa0.offsets,
                    osc,
                    self.cfg,
                    sync_snr_db=np.inf,
                    method=method,
                    comm_range_m=comm_range,
                    rng=rng,
                )
                self.assertLess(float(np.max(np.abs(res.cfo_err_hz))), 1e-3)
                self.assertLess(
                    float(np.max(np.abs(np.rad2deg(res.phase_err_listen_mid_rad)))), 1e-2
                )

    def test_3_downconversion_sign_exact_cancellation_in_uav_listening(self) -> None:
        rng = np.random.default_rng(202)
        osc = sample_oscillator_states(
            self.sa0.offsets.shape[0], cfo_std_hz=200.0, rng=rng
        )
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
        h_sub0 = ch["h_subarrays"][0]
        true_az, true_el = az_el_from_vector(self.uav_pos - self.sa0.center)
        grid_2d = precompute_2d_doa_grid(self.sa0.offsets, self.geom.wavelength)

        # ML sync (noiseless sync link, high UAV SNR) cancels LO phase & CFO completely
        res_ml = simulate_subarray_master_slave_sync(
            self.sa0.offsets, osc, self.cfg, sync_snr_db=np.inf, method="ml", rng=rng
        )
        self.assertGreater(float(np.min(res_ml.combining_efficiency_curve)), 0.999999)
        uav_ml = apply_sync_to_uav_snapshots(
            h_sub0, uav_snr_db=40.0, osc_state=osc, sync_res=res_ml, sync_cfg=self.cfg, rng=rng
        )
        doa_ml = estimate_subarray_doa_music(
            uav_ml["Y_synced"], self.sa0.offsets, self.geom.wavelength, grid_2d=grid_2d
        )
        ang_err_ml = np.rad2deg(
            np.hypot(
                np.cos(true_el) * wrap_angle(doa_ml["az"] - true_az),
                doa_ml["el"] - true_el,
            )
        )
        self.assertLess(float(ang_err_ml), 0.15)

        # Unsynced and phase-only fail to track CFO across the 10 ms listening window
        for bad_method in ("none", "phase_only"):
            res_bad = simulate_subarray_master_slave_sync(
                self.sa0.offsets, osc, self.cfg, sync_snr_db=np.inf, method=bad_method, rng=rng
            )
            self.assertLess(float(np.mean(res_bad.combining_efficiency_curve)), 0.5)

    def test_4_ml_approaches_rife_boorstyn_crlb(self) -> None:
        rng = np.random.default_rng(303)
        sync_snr_db = 15.0
        crlb = compute_sync_crlb(self.cfg, sync_snr_db, max_hop=1)
        cfo_sq_errs = []
        phi_sq_errs = []
        for _ in range(50):
            osc = sample_oscillator_states(
                self.sa0.offsets.shape[0], cfo_std_hz=150.0, rng=rng
            )
            res = simulate_subarray_master_slave_sync(
                self.sa0.offsets, osc, self.cfg, sync_snr_db=sync_snr_db, method="ml", rng=rng
            )
            mask = np.arange(self.sa0.offsets.shape[0]) != res.master_index
            cfo_sq_errs.extend((res.cfo_err_hz[mask] ** 2).tolist())
            phi_sq_errs.extend((res.phase_err_listen_mid_rad[mask] ** 2).tolist())

        cfo_rmse = float(np.sqrt(np.mean(cfo_sq_errs)))
        phi_rmse_deg = float(np.rad2deg(np.sqrt(np.mean(phi_sq_errs))))
        self.assertGreater(cfo_rmse, 0.75 * crlb["cfo_rmse_hz"])
        self.assertLess(cfo_rmse, 1.5 * crlb["cfo_rmse_hz"])
        self.assertGreater(phi_rmse_deg, 0.75 * crlb["phase_mid_rmse_deg"])
        self.assertLess(phi_rmse_deg, 1.5 * crlb["phase_mid_rmse_deg"])

    def test_5_irregular_subarray_sync_works_with_known_distances(self) -> None:
        rng = np.random.default_rng(404)
        geom_irr = build_irregular_maritime_array(
            subarray_radius_m=2.2, min_spacing_m=0.6, center_jitter_std_m=5.0, seed=101
        )
        sa0 = geom_irr.subarrays[0]
        osc = sample_oscillator_states(sa0.offsets.shape[0], cfo_std_hz=150.0, rng=rng)
        res = simulate_subarray_master_slave_sync(
            sa0.offsets, osc, self.cfg, sync_snr_db=20.0, method="ml", rng=rng
        )
        mask = np.arange(sa0.offsets.shape[0]) != res.master_index
        phi_rmse_deg = float(np.rad2deg(np.sqrt(np.mean(res.phase_err_listen_mid_rad[mask] ** 2))))
        self.assertLess(phi_rmse_deg, 3.0)

        ch = generate_channel(geom_irr, self.uav_pos, rician_k_db=np.inf, rng=rng)
        uav = apply_sync_to_uav_snapshots(
            ch["h_subarrays"][0], uav_snr_db=20.0, osc_state=osc, sync_res=res, sync_cfg=self.cfg, rng=rng
        )
        grid_2d = precompute_2d_doa_grid(sa0.offsets, geom_irr.wavelength)
        doa = estimate_subarray_doa_music(uav["Y_synced"], sa0.offsets, geom_irr.wavelength, grid_2d=grid_2d)
        true_az, true_el = az_el_from_vector(self.uav_pos - sa0.center)
        ang_err_deg = float(
            np.rad2deg(
                np.hypot(
                    np.cos(true_el) * wrap_angle(doa["az"] - true_az),
                    doa["el"] - true_el,
                )
            )
        )
        self.assertLess(ang_err_deg, 1.0)


if __name__ == "__main__":
    unittest.main()
