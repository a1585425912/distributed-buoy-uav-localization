"""Unit tests for the Stage-1 distributed maritime buoy UAV localization package."""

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
    BuoyFieldModel,
    LinearDriftModel,
    OracleCalibration,
    SimulationConfig,
    StaticInitialCalibration,
    angular_error_rad,
    build_metropolis_hastings_weights,
    build_stage1_system,
    estimate_doa_2d_music,
    farfield_steering_vector,
    generate_subarray_snapshots,
    is_connected_graph,
    run_distributed_consensus,
    run_trajectory_simulation,
    theta_phi_from_vector,
    unit_vector_from_theta_phi,
)


class TestDistributedUAVStage1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
        cls.field, cls.topology, cls.uav_model = build_stage1_system(cls.config)

    def test_1_spherical_coordinates_md_convention(self) -> None:
        thetas = np.deg2rad([10.0, 35.0, 60.0, 80.0])
        phis = np.deg2rad([0.0, 75.0, 195.0, 315.0])
        for th, ph in zip(thetas, phis):
            u = unit_vector_from_theta_phi(th, ph)
            expected = np.array(
                [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)],
                dtype=float,
            )
            np.testing.assert_allclose(u, expected, atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=12)
            th_rec, ph_rec = theta_phi_from_vector(u)
            self.assertAlmostEqual(th_rec, float(th), places=12)
            self.assertAlmostEqual(ph_rec, float(ph), places=12)

    def test_2_topology_and_metropolis_hastings(self) -> None:
        topo = self.topology
        self.assertTrue(is_connected_graph(topo.global_adjacency))
        self.assertTrue(is_connected_graph(topo.master_adjacency))

        # Verify disjoint partition V = union V_k
        all_nodes = [gid for v_k in topo.subarray_node_sets for gid in v_k]
        self.assertEqual(len(all_nodes), topo.num_nodes)
        self.assertEqual(set(all_nodes), set(range(topo.num_nodes)))

        # Verify intra-subarray slave-to-master edges
        for k, v_k in enumerate(topo.subarray_node_sets):
            r_k = topo.master_indices[k]
            for gid in v_k:
                if gid != r_k:
                    self.assertTrue(topo.global_adjacency[r_k, gid])

        # Verify doubly-stochastic symmetric MH weights and spectral gap
        W = topo.mh_weights
        np.testing.assert_allclose(W, W.T, atol=1e-12)
        np.testing.assert_allclose(np.sum(W, axis=1), np.ones(topo.num_subarrays), atol=1e-12)
        np.testing.assert_allclose(np.sum(W, axis=0), np.ones(topo.num_subarrays), atol=1e-12)
        self.assertTrue(np.all(np.diag(W) > 0.0))
        self.assertLess(topo.spectral_gap_rho, 1.0)

        # Verify MH formula on an unequal-degree 4-node paw graph:
        # 0-1, 0-2, 1-2, 2-3 => degrees d = [2, 2, 3, 1]
        paw_adj = np.array(
            [
                [0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=bool,
        )
        W_paw = build_metropolis_hastings_weights(paw_adj)
        expected_paw = np.array(
            [
                [1 - 1 / 3 - 1 / 4, 1 / 3, 1 / 4, 0.0],
                [1 / 3, 1 - 1 / 3 - 1 / 4, 1 / 4, 0.0],
                [1 / 4, 1 / 4, 1 - 1 / 4 - 1 / 4 - 1 / 4, 1 / 4],
                [0.0, 0.0, 1 / 4, 1 - 1 / 4],
            ],
            dtype=float,
        )
        np.testing.assert_allclose(W_paw, expected_paw, atol=1e-12)

    def test_3_sparse_subarray_constraints_and_far_field(self) -> None:
        lam = self.config.wavelength
        for sa in self.field.subarrays:
            np.testing.assert_allclose(sa.initial_rel_positions[0], np.zeros(3), atol=1e-12)
            self.assertGreater(sa.min_spacing_m, 0.5 * lam)
            self.assertGreaterEqual(sa.aperture_m, self.config.aperture_min_m)
            self.assertLessEqual(sa.aperture_m, self.config.aperture_max_m)
            self.assertGreaterEqual(sa.aspect_ratio, 0.35)

        dt = self.config.frame_interval_s
        for t in range(self.config.num_frames):
            uav_pos = self.uav_model.position(t, dt)
            ff = self.field.check_far_field(uav_pos, t, dt)
            self.assertTrue(ff["all_far_field"], msg=f"Far-field violated at frame {t}: {ff}")

    def test_4_2d_music_high_snr_accuracy(self) -> None:
        rng = np.random.default_rng(12345)
        sa = self.field.subarrays[0]
        theta_true = np.deg2rad(43.27)
        phi_true = np.deg2rad(218.64)
        u_true = unit_vector_from_theta_phi(theta_true, phi_true)

        snap = generate_subarray_snapshots(
            true_rel_positions=sa.initial_rel_positions,
            true_u=u_true,
            range_m=300.0,
            wavelength=self.field.wavelength,
            num_snapshots=300,
            snr_db=40.0,
            rng=rng,
            snr_mode="fixed_snr",
        )
        est = estimate_doa_2d_music(
            Y_k=snap["Y"],
            known_rel_positions=sa.initial_rel_positions,
            wavelength=self.field.wavelength,
            theta_step_deg=1.0,
            phi_step_deg=1.0,
            refine=True,
            top_k_peaks=3,
        )
        ang_err_deg = float(np.rad2deg(angular_error_rad(u_true, est.u_hat)))
        self.assertLess(ang_err_deg, 0.05)

        # Noise subspace orthogonality check on noiseless steering vector
        a_true = farfield_steering_vector(sa.initial_rel_positions, u_true, self.field.wavelength)
        orth_proj = float(np.linalg.norm(est.U_N.conj().T @ a_true) / np.linalg.norm(a_true))
        self.assertLess(orth_proj, 0.03)

    def test_5_distributed_consensus_convergence(self) -> None:
        uav_pos = np.array([25.0, -35.0, 190.0], dtype=float)
        masters = np.vstack([self.field.true_master_position(k, 0, 0.0) for k in range(4)])
        u_trues = np.vstack([self.field.true_doa(k, uav_pos, 0, 0.0)[2] for k in range(4)])

        res = run_distributed_consensus(
            u_hats=u_trues,
            known_master_positions=masters,
            mh_weights=self.topology.mh_weights,
            num_iterations=25,
            record_history=True,
        )
        self.assertIsNotNone(res.history)
        # tau=0 single-node P_k^perp is rank 2 -> pos_gap_to_central[0] must be NaN cleanly
        self.assertTrue(np.isnan(res.history.pos_gap_to_central[0]))
        self.assertGreater(res.history.matrix_disagreement[0], 0.1)
        self.assertLess(res.history.matrix_disagreement[-1], 1e-8)
        self.assertLess(res.history.vector_disagreement[-1], 1e-6)
        max_gap = float(np.max(np.linalg.norm(res.pos_estimates - res.pos_centralized[None, :], axis=1)))
        self.assertLess(max_gap, 1e-8)
        self.assertLess(float(np.linalg.norm(res.pos_centralized - uav_pos)), 1e-10)

    def test_6_end_to_end_stage1_trajectory_and_velocity(self) -> None:
        res = run_trajectory_simulation(
            self.config,
            field=self.field,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(777),
        )
        self.assertTrue(res.summary["all_far_field"])
        self.assertLess(res.summary["dist_pos_rmse_m"], 2.5)
        self.assertLess(res.summary["max_consensus_gap_m"], 1e-6)

        mean_vel = np.mean([np.mean(fr.vel_estimates, axis=0) for fr in res.frames[1:]], axis=0)
        np.testing.assert_allclose(mean_vel, np.array(self.config.uav_velocity_mps), atol=1.5)

    def test_7_stage2_reserved_interfaces(self) -> None:
        # Inject non-zero buoy drift via Interface 1
        rng = np.random.default_rng(555)
        drift_vels = []
        for sa in self.field.subarrays:
            m_k = sa.initial_positions.shape[0]
            v = np.zeros((m_k, 3), dtype=float)
            v[:, 0] = rng.uniform(0.25, 0.45, size=m_k)
            v[:, 1] = rng.uniform(-0.35, 0.35, size=m_k)
            drift_vels.append(v)
        drift_model = LinearDriftModel(drift_vels)

        field_uncal = BuoyFieldModel(
            subarrays=self.field.subarrays,
            wavelength=self.field.wavelength,
            drift_model=drift_model,
            calibration=StaticInitialCalibration(self.field.subarrays),
        )
        dt = self.config.frame_interval_s
        last_t = self.config.num_frames - 1

        # Verify Interfaces 2 & 3 expose non-zero mismatch/anchor error under drift
        mismatch_norm = float(np.linalg.norm(field_uncal.intra_subarray_mismatch(0, last_t, dt)))
        anchor_norm = float(np.linalg.norm(field_uncal.master_anchor_error(0, last_t, dt)))
        self.assertGreater(mismatch_norm, 0.1)
        self.assertGreater(anchor_norm, 1.0)

        res_uncal = run_trajectory_simulation(
            self.config,
            field=field_uncal,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(888),
            record_consensus_history=False,
        )

        field_oracle = BuoyFieldModel(
            subarrays=self.field.subarrays,
            wavelength=self.field.wavelength,
            drift_model=drift_model,
            calibration=None,
        )
        field_oracle.set_calibration(OracleCalibration(field_oracle))
        self.assertAlmostEqual(
            float(np.linalg.norm(field_oracle.intra_subarray_mismatch(0, last_t, dt))), 0.0, places=12
        )
        self.assertAlmostEqual(
            float(np.linalg.norm(field_oracle.master_anchor_error(0, last_t, dt))), 0.0, places=12
        )

        res_oracle = run_trajectory_simulation(
            self.config,
            field=field_oracle,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(888),
            record_consensus_history=False,
        )

        self.assertGreater(res_uncal.summary["dist_pos_rmse_m"], res_oracle.summary["dist_pos_rmse_m"] + 1.0)
        self.assertLess(res_oracle.summary["dist_pos_rmse_m"], 2.5)

    def test_8_exact_spherical_wave_model(self) -> None:
        res = run_trajectory_simulation(
            self.config,
            field=self.field,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(777),
            record_consensus_history=False,
            wave_model="exact_spherical",
        )
        self.assertEqual(res.summary["wave_model"], "exact_spherical")
        self.assertLess(res.summary["max_consensus_gap_m"], 1e-6)
        self.assertLess(res.summary["dist_pos_rmse_m"], 5.0)
        with self.assertRaises(ValueError):
            run_trajectory_simulation(
                self.config,
                field=self.field,
                topology=self.topology,
                uav_model=self.uav_model,
                record_consensus_history=False,
                wave_model="invalid_model",
            )


if __name__ == "__main__":
    unittest.main()
