"""Unit tests for the unified Stage-1 Sync -> MUSIC/Consensus -> Jamming pipeline."""

from __future__ import annotations

from dataclasses import replace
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
    JammingConfig,
    LinearDriftModel,
    NetworkOscillatorState,
    OracleCalibration,
    SimulationConfig,
    Stage1PipelineConfig,
    StaticInitialCalibration,
    SyncPipelineConfig,
    build_stage1_pipeline_system,
    compute_nearfield_mrt_weights,
    evaluate_uav_jamming,
    run_network_synchronization,
    run_stage1_baseline_comparison,
    run_stage1_closed_loop,
    sample_network_oscillators,
)


class TestStage1Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sim_cfg = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
        cls.pipeline_cfg = Stage1PipelineConfig(
            sim_config=cls.sim_cfg,
            sync_config=SyncPipelineConfig(),
            jamming_config=JammingConfig(),
            wave_model="exact_spherical",
            master_strategy="centroid_nearest",
            use_centroid_reference=True,
        )
        cls.field, cls.topology, cls.uav_model, _ = build_stage1_pipeline_system(cls.pipeline_cfg)

    def test_1_noiseless_two_tier_sync_is_exact(self) -> None:
        rng = np.random.default_rng(101)
        osc = sample_network_oscillators(4, 8, cfo_std_hz=150.0, rng=rng)
        noiseless_cfg = SyncPipelineConfig(
            sync_mode="two_tier_ml",
            inter_master_sync_snr_db=np.inf,
            intra_subarray_sync_snr_db=np.inf,
        )
        res = run_network_synchronization(
            field=self.field,
            topology=self.topology,
            frame_idx=0,
            dt=self.sim_cfg.frame_interval_s,
            num_listen_snapshots=self.sim_cfg.num_snapshots,
            sync_cfg=noiseless_cfg,
            osc_state=osc,
            rng=rng,
        )
        self.assertLess(float(np.max(np.abs(res.residual_cfo_hz))), 1e-5)
        self.assertLess(float(np.max(np.abs(res.rx_phase_err_rad))), 1e-6)
        self.assertLess(float(np.max(np.abs(res.jam_phase_err_rad))), 1e-6)
        self.assertAlmostEqual(res.sync_combining_efficiency_jam, 1.0, places=10)

    def test_2_sync_modes_ordering(self) -> None:
        effs = {}
        for mode in ("two_tier_ml", "phase_only", "unsynced"):
            vals = []
            for s in range(10):
                rng = np.random.default_rng(200 + s)
                osc = sample_network_oscillators(4, 8, cfo_std_hz=150.0, rng=rng)
                cfg_m = SyncPipelineConfig(sync_mode=mode)
                res = run_network_synchronization(
                    field=self.field,
                    topology=self.topology,
                    frame_idx=0,
                    dt=self.sim_cfg.frame_interval_s,
                    num_listen_snapshots=self.sim_cfg.num_snapshots,
                    sync_cfg=cfg_m,
                    osc_state=osc,
                    rng=rng,
                )
                vals.append(res.sync_combining_efficiency_jam)
            effs[mode] = float(np.mean(vals))

        self.assertGreater(effs["two_tier_ml"], 0.90)
        self.assertLess(effs["phase_only"], 0.25)
        self.assertLess(effs["unsynced"], 0.25)

    def test_3_jamming_ideal_reaches_coherent_ceiling(self) -> None:
        uav_pos = self.uav_model.position(15, self.sim_cfg.frame_interval_s)
        true_all = np.stack([self.field.true_positions(k, 15, self.sim_cfg.frame_interval_s) for k in range(4)], axis=0)
        p_rep = np.tile(uav_pos[None, :], (4, 1))
        w = compute_nearfield_mrt_weights(
            known_positions_all=true_all,
            consensus_uav_pos_per_subarray=p_rep,
            wavelength=self.field.wavelength,
            total_tx_power_w=1.0,
            weight_mode="mrt_equal_power",
        )
        jam = evaluate_uav_jamming(
            true_positions_all=true_all,
            uav_pos_true=uav_pos,
            weights=w,
            jam_phase_err_rad=np.zeros((4, 8), dtype=float),
            wavelength=self.field.wavelength,
            total_tx_power_w=1.0,
            weight_mode="mrt_equal_power",
        )
        self.assertGreater(jam.coherent_efficiency, 0.9999)
        self.assertAlmostEqual(jam.jamming_gain_db, float(10.0 * np.log10(32.0)), delta=0.05)

    def test_4_end2end_pipeline_scheme_ordering(self) -> None:
        short_sim = replace(self.sim_cfg, num_frames=10)
        short_cfg = replace(self.pipeline_cfg, sim_config=short_sim)
        comp = run_stage1_baseline_comparison(
            short_cfg,
            schemes=("ideal", "two_tier_ml", "intra_only_ml", "phase_only", "unsynced"),
            field=self.field,
            topology=self.topology,
            uav_model=self.uav_model,
        )
        s_ideal = comp["ideal"].summary
        s_full = comp["two_tier_ml"].summary
        s_intra = comp["intra_only_ml"].summary
        s_phase = comp["phase_only"].summary
        s_unsync = comp["unsynced"].summary

        self.assertLess(s_full["dist_pos_rmse_m"], 0.95)
        self.assertGreater(s_full["mean_jamming_gain_db"], 11.5)
        self.assertGreater(s_ideal["mean_jamming_gain_db"] - s_full["mean_jamming_gain_db"], -0.2)
        self.assertGreater(s_full["mean_jamming_gain_db"], s_intra["mean_jamming_gain_db"] + 2.0)
        self.assertGreater(s_full["mean_jamming_gain_db"], s_phase["mean_jamming_gain_db"] + 8.0)
        self.assertGreater(s_full["mean_jamming_gain_db"], s_unsync["mean_jamming_gain_db"] + 8.0)

    def test_5_stage2_drift_couples_into_sync_and_jamming(self) -> None:
        short_sim = replace(self.sim_cfg, num_frames=16)
        short_cfg = replace(self.pipeline_cfg, sim_config=short_sim)
        rng = np.random.default_rng(777)
        vels = []
        for sa in self.field.subarrays:
            m_k = sa.initial_positions.shape[0]
            ang = rng.uniform(0.0, 2.0 * np.pi, size=m_k)
            spd = rng.uniform(0.25, 0.40, size=m_k)
            vels.append(np.column_stack([spd * np.cos(ang), spd * np.sin(ang), np.zeros(m_k)]))
        drift_model = LinearDriftModel(vels)

        field_uncal = BuoyFieldModel(
            subarrays=self.field.subarrays,
            wavelength=self.field.wavelength,
            drift_model=drift_model,
            calibration=StaticInitialCalibration(self.field.subarrays),
        )
        res_uncal = run_stage1_closed_loop(
            short_cfg,
            field=field_uncal,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(9100),
            record_consensus_history=False,
        )

        field_oracle = BuoyFieldModel(
            subarrays=self.field.subarrays,
            wavelength=self.field.wavelength,
            drift_model=drift_model,
            calibration=None,
        )
        field_oracle.set_calibration(OracleCalibration(field_oracle))
        res_oracle = run_stage1_closed_loop(
            short_cfg,
            field=field_oracle,
            topology=self.topology,
            uav_model=self.uav_model,
            rng=np.random.default_rng(9100),
            record_consensus_history=False,
        )

        self.assertGreater(res_uncal.summary["dist_pos_rmse_m"], 20.0)
        self.assertLess(res_oracle.summary["dist_pos_rmse_m"], 0.95)
        self.assertGreater(
            res_oracle.summary["mean_jamming_gain_db"],
            res_uncal.summary["mean_jamming_gain_db"] + 6.0,
        )

    def test_6_noiseless_decentralized_consensus_sync_is_exact_including_splay_state(self) -> None:
        noiseless_cfg = SyncPipelineConfig(
            sync_mode="decentralized_consensus_ml",
            inter_master_sync_snr_db=np.inf,
            intra_subarray_sync_snr_db=np.inf,
            consensus_sync_iterations=25,
        )
        # 1) Random oscillators
        rng = np.random.default_rng(303)
        osc_rand = sample_network_oscillators(4, 8, cfo_std_hz=150.0, rng=rng)
        res_rand = run_network_synchronization(
            field=self.field,
            topology=self.topology,
            frame_idx=0,
            dt=self.sim_cfg.frame_interval_s,
            num_listen_snapshots=self.sim_cfg.num_snapshots,
            sync_cfg=noiseless_cfg,
            osc_state=osc_rand,
            rng=rng,
        )
        self.assertEqual(res_rand.root_subarray_idx, -1)
        self.assertTrue(np.all(res_rand.master_tree_parents == -1))
        self.assertIsNotNone(res_rand.sync_consensus_history)
        cfo_spread = float(np.max(res_rand.residual_cfo_hz) - np.min(res_rand.residual_cfo_hz))
        self.assertLess(cfo_spread, 1e-5)
        self.assertGreater(res_rand.sync_combining_efficiency_jam, 0.99999999)

        # 2) Adversarial 4-ring splay-state phases [0, pi/2, pi, -pi/2] at jam_time_s
        splay_cfo = np.zeros((4, 8), dtype=float)
        splay_phi0 = np.tile(np.array([0.0, 0.5 * np.pi, np.pi, -0.5 * np.pi])[:, None], (1, 8))
        osc_splay = NetworkOscillatorState(cfo_hz=splay_cfo, init_phase_rad=splay_phi0)
        res_splay = run_network_synchronization(
            field=self.field,
            topology=self.topology,
            frame_idx=0,
            dt=self.sim_cfg.frame_interval_s,
            num_listen_snapshots=self.sim_cfg.num_snapshots,
            sync_cfg=noiseless_cfg,
            osc_state=osc_splay,
            rng=rng,
        )
        self.assertGreater(res_splay.sync_combining_efficiency_jam, 0.99999999)

    def test_7_decentralized_consensus_matches_or_beats_centralized_tree(self) -> None:
        short_sim = replace(self.sim_cfg, num_frames=10)
        short_cfg = replace(self.pipeline_cfg, sim_config=short_sim)
        comp = run_stage1_baseline_comparison(
            short_cfg,
            schemes=("decentralized_consensus_ml", "two_tier_ml", "intra_only_ml", "unsynced"),
            field=self.field,
            topology=self.topology,
            uav_model=self.uav_model,
        )
        s_dec = comp["decentralized_consensus_ml"].summary
        s_tree = comp["two_tier_ml"].summary
        s_intra = comp["intra_only_ml"].summary
        s_unsync = comp["unsynced"].summary

        self.assertGreater(s_dec["sync_mean_efficiency"], 0.98)
        self.assertLess(s_dec["dist_pos_rmse_m"], 0.90)
        self.assertGreater(s_dec["mean_jamming_gain_db"], 12.0)
        self.assertGreaterEqual(s_dec["mean_jamming_gain_db"], s_tree["mean_jamming_gain_db"] - 0.5)
        self.assertGreater(s_dec["mean_jamming_gain_db"], s_intra["mean_jamming_gain_db"] + 2.0)
        self.assertGreater(s_dec["mean_jamming_gain_db"], s_unsync["mean_jamming_gain_db"] + 8.0)


if __name__ == "__main__":
    unittest.main()
