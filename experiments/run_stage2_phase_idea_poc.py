"""Stage-2 Proof-of-Concept: Fast-scale small phase offset vs slow-scale drift accumulation.

Tests five schemes on a 46-frame (22.5 s) trajectory with common ocean current +
differential buoy drift using the unified Stage-1 decentralized consensus closed loop:
  1. uncalibrated       : Static t=0 coordinates (shows fast-scale -> slow-scale breakdown)
  2. scalar_phase_track : Direction-independent scalar phase tracker per slave buoy
  3. dual_ts_if2_only   : Passive Dual-Timescale Phase-to-Position EKF (Interface 2 only, zero GPS)
  4. dual_ts_full       : Passive EKF (Interface 2) + medium-scale master anchor filter (Interface 3)
  5. oracle             : Exact true buoy coordinates (theoretical upper bound)
"""

from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_uav import (  # noqa: E402
    BuoyCalibrationInterface,
    BuoyFieldModel,
    ConstantVelocityUAV,
    JammingConfig,
    LinearDriftModel,
    MusicGridCache,
    OracleCalibration,
    SimulationConfig,
    Stage1PipelineConfig,
    StaticInitialCalibration,
    SyncPipelineConfig,
    angular_error_rad,
    apply_rx_sync_residual,
    build_stage1_pipeline_system,
    compute_nearfield_mrt_weights,
    estimate_doa_2d_music,
    evaluate_uav_jamming,
    run_distributed_consensus,
    run_network_synchronization,
    sample_network_oscillators,
    wrap_angle,
)
from distributed_uav.signal_model import generate_snapshots_for_wave_model  # noqa: E402


class DynamicMutableCalibration(BuoyCalibrationInterface):
    """Mutable calibration updated on the medium timescale by Stage-2 estimators."""

    def __init__(self, subarrays) -> None:
        self._rel = [sa.initial_rel_positions.copy() for sa in subarrays]
        self._master = [sa.initial_positions[0].copy() for sa in subarrays]

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        _ = frame_idx, dt
        return self._rel[subarray_idx].copy()

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        _ = frame_idx, dt
        return self._master[subarray_idx].copy()

    def set_rel_positions(self, subarray_idx: int, rel_pos: np.ndarray) -> None:
        arr = np.asarray(rel_pos, dtype=float).copy()
        arr[0, :] = 0.0
        arr[:, 2] = 0.0
        self._rel[subarray_idx] = arr

    def set_master_position(self, subarray_idx: int, master_pos: np.ndarray) -> None:
        arr = np.asarray(master_pos, dtype=float).copy()
        arr[2] = 0.0
        self._master[subarray_idx] = arr


class PassiveDualTimescaleSlaveEKF:
    """4-state [dx, dy, vx_rel, vy_rel] batch EKF per slave buoy from fast-scale phase residuals."""

    def __init__(
        self,
        subarrays,
        wavelength: float,
        dt: float,
        update_window_frames: int = 4,
    ) -> None:
        self.k_count = len(subarrays)
        self.m_per = subarrays[0].initial_positions.shape[0]
        self.wavelength = float(wavelength)
        self.k0 = 2.0 * np.pi / self.wavelength
        self.dt = float(dt)
        self.window = int(update_window_frames)

        # State x[k, m] = [dx, dy, vx, vy] (relative to local master)
        self.state = np.zeros((self.k_count, self.m_per, 4), dtype=float)
        self.P = np.zeros((self.k_count, self.m_per, 4, 4), dtype=float)
        for k, sa in enumerate(subarrays):
            for m in range(1, self.m_per):
                self.state[k, m, 0] = sa.initial_rel_positions[m, 0]
                self.state[k, m, 1] = sa.initial_rel_positions[m, 1]
                self.P[k, m] = np.diag([0.02, 0.02, 0.04, 0.04])

        # Constant-velocity transition matrix over dt
        self.F = np.array(
            [
                [1.0, 0.0, self.dt, 0.0],
                [0.0, 1.0, 0.0, self.dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        # Process noise tuned for slow buoy drift (~0.01 m/s^2 random walk)
        q_pos = 1e-5
        q_vel = 4e-5
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel])
        self.r_meas_var = 0.06  # rad^2 (~14 deg effective 1-frame phase std)

        # Medium-timescale observation buffer: list of (H_row (4,), residual_rad)
        self.buffers: list[list[list[tuple[np.ndarray, float]]]] = [
            [[] for _ in range(self.m_per)] for _ in range(self.k_count)
        ]

    def predict_fast_step(self) -> None:
        """Advance EKF state & covariance by one fast frame dt."""
        for k in range(self.k_count):
            for m in range(1, self.m_per):
                self.state[k, m] = self.F @ self.state[k, m]
                self.P[k, m] = self.F @ self.P[k, m] @ self.F.T + self.Q

    def current_rel_positions(self, subarray_idx: int) -> np.ndarray:
        out = np.zeros((self.m_per, 3), dtype=float)
        out[1:, 0] = self.state[subarray_idx, 1:, 0]
        out[1:, 1] = self.state[subarray_idx, 1:, 1]
        return out

    def record_frame_observations(
        self,
        subarray_idx: int,
        u_s_vec: np.ndarray,
        uav_pos_est: np.ndarray,
        known_master_pos: np.ndarray,
    ) -> None:
        """Extract fast-scale wrapped phase residual per slave and buffer for medium-scale update."""
        rel_est = self.current_rel_positions(subarray_idx)
        pos_est = known_master_pos[None, :] + rel_est
        r_hat = np.linalg.norm(uav_pos_est[None, :] - pos_est, axis=1)
        u_vec = uav_pos_est - known_master_pos
        u_vec = u_vec / max(float(np.linalg.norm(u_vec)), 1e-15)

        u0_conj = np.conj(u_s_vec[0])
        for m in range(1, self.m_per):
            phi_obs = float(np.angle(u_s_vec[m] * u0_conj))
            # Predicted arrival phase diff is -k0 * (r_hat[m] - r_hat[0])
            res_rad = float(wrap_angle(phi_obs + self.k0 * (r_hat[m] - r_hat[0])))
            if abs(res_rad) > 2.0:
                continue  # Gate outliers

            b_vec = rel_est[m] / max(float(np.linalg.norm(rel_est[m])), 1e-3)
            h_xy = self.k0 * (u_vec[:2] + b_vec[:2])
            H_row = np.array([h_xy[0], h_xy[1], 0.0, 0.0], dtype=float)
            self.buffers[subarray_idx][m].append((H_row, res_rad))

    def apply_medium_scale_update(self, frame_idx: int) -> bool:
        """Every W frames, run batch Kalman update per slave using buffered multi-angle residuals."""
        if (frame_idx + 1) % self.window != 0:
            return False

        for k in range(self.k_count):
            for m in range(1, self.m_per):
                obs_list = self.buffers[k][m]
                if len(obs_list) < 2:
                    obs_list.clear()
                    continue
                H_mat = np.vstack([item[0] for item in obs_list])  # (W_eff, 4)
                y_res = np.array([item[1] for item in obs_list], dtype=float)  # (W_eff,)
                R_mat = self.r_meas_var * np.eye(len(obs_list), dtype=float)

                P_cur = self.P[k, m]
                S = H_mat @ P_cur @ H_mat.T + R_mat
                K_gain = np.linalg.solve(S.T, (P_cur @ H_mat.T).T).T  # P H^T S^{-1}
                self.state[k, m] = self.state[k, m] + K_gain @ y_res
                I_KH = np.eye(4) - K_gain @ H_mat
                self.P[k, m] = I_KH @ P_cur @ I_KH.T + K_gain @ R_mat @ K_gain.T
                obs_list.clear()
        return True


class MediumScaleMasterAnchorKF:
    """Low-rate (medium timescale) 4-state [x, y, vx, vy] Kalman filter for master anchors."""

    def __init__(
        self,
        subarrays,
        dt: float,
        update_window_frames: int = 4,
        meas_std_m: float = 0.15,
    ) -> None:
        self.k_count = len(subarrays)
        self.dt = float(dt)
        self.window = int(update_window_frames)
        self.state = np.zeros((self.k_count, 4), dtype=float)
        self.P = np.zeros((self.k_count, 4, 4), dtype=float)
        for k, sa in enumerate(subarrays):
            self.state[k, 0] = sa.initial_positions[0, 0]
            self.state[k, 1] = sa.initial_positions[0, 1]
            self.P[k] = np.diag([0.05, 0.05, 0.25, 0.25])

        self.F = np.array(
            [
                [1.0, 0.0, self.dt, 0.0],
                [0.0, 1.0, 0.0, self.dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        self.Q = np.diag([1e-4, 1e-4, 2e-4, 2e-4])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        self.R = (meas_std_m ** 2) * np.eye(2, dtype=float)
        self.meas_std_m = float(meas_std_m)

    def predict_fast_step(self) -> None:
        for k in range(self.k_count):
            self.state[k] = self.F @ self.state[k]
            self.P[k] = self.F @ self.P[k] @ self.F.T + self.Q

    def current_master_positions(self) -> np.ndarray:
        out = np.zeros((self.k_count, 3), dtype=float)
        out[:, 0] = self.state[:, 0]
        out[:, 1] = self.state[:, 1]
        return out

    def update_medium_step(
        self, frame_idx: int, true_masters: np.ndarray, rng: np.random.Generator
    ) -> None:
        if (frame_idx + 1) % self.window != 0:
            return
        for k in range(self.k_count):
            z = true_masters[k, :2] + rng.normal(0.0, self.meas_std_m, size=2)
            innov = z - self.H @ self.state[k]
            S = self.H @ self.P[k] @ self.H.T + self.R
            K_gain = np.linalg.solve(S.T, (self.P[k] @ self.H.T).T).T
            self.state[k] = self.state[k] + K_gain @ innov
            I_KH = np.eye(4) - K_gain @ self.H
            self.P[k] = I_KH @ self.P[k] @ I_KH.T + K_gain @ self.R @ K_gain.T


def _build_realistic_drift_model(subarrays, seed: int) -> LinearDriftModel:
    """Common ocean current + subarray drift + intra-subarray differential drift."""
    rng = np.random.default_rng(seed)
    v_common = np.array([0.22, 0.14, 0.0], dtype=float)
    velocities = []
    for sa in subarrays:
        m_k = sa.initial_positions.shape[0]
        ang_sub = float(rng.uniform(0.0, 2.0 * np.pi))
        spd_sub = float(rng.uniform(0.05, 0.09))
        v_sub = np.array([spd_sub * np.cos(ang_sub), spd_sub * np.sin(ang_sub), 0.0], dtype=float)

        v_mat = np.tile((v_common + v_sub)[None, :], (m_k, 1))
        # Individual slave differential drift around local master
        ang_rel = rng.uniform(0.0, 2.0 * np.pi, size=m_k - 1)
        spd_rel = rng.uniform(0.06, 0.11, size=m_k - 1)
        v_mat[1:, 0] += spd_rel * np.cos(ang_rel)
        v_mat[1:, 1] += spd_rel * np.sin(ang_rel)
        velocities.append(v_mat)
    return LinearDriftModel(velocities)


def _run_scheme(
    scheme: str,
    pipeline_cfg: Stage1PipelineConfig,
    base_subarrays,
    topology,
    uav_model,
    drift_model: LinearDriftModel,
    seed: int,
) -> dict:
    """Run one Stage-2 scheme with matched oscillator/noise RNG sequences."""
    sim_cfg = pipeline_cfg.sim_config
    sync_cfg = pipeline_cfg.sync_config
    jam_cfg = pipeline_cfg.jamming_config
    k_count = len(base_subarrays)
    m_per = base_subarrays[0].initial_positions.shape[0]
    dt = float(sim_cfg.frame_interval_s)
    k0 = 2.0 * np.pi / pipeline_cfg.sim_config.wavelength

    if scheme == "oracle":
        field = BuoyFieldModel(base_subarrays, sim_cfg.wavelength, drift_model=drift_model)
        field.set_calibration(OracleCalibration(field))
        calib = None
    elif scheme == "uncalibrated":
        field = BuoyFieldModel(
            base_subarrays,
            sim_cfg.wavelength,
            drift_model=drift_model,
            calibration=StaticInitialCalibration(base_subarrays),
        )
        calib = None
    else:
        calib = DynamicMutableCalibration(base_subarrays)
        field = BuoyFieldModel(
            base_subarrays,
            sim_cfg.wavelength,
            drift_model=drift_model,
            calibration=calib,
        )

    slave_ekf = (
        PassiveDualTimescaleSlaveEKF(base_subarrays, sim_cfg.wavelength, dt, update_window_frames=4)
        if scheme in ("dual_ts_if2_only", "dual_ts_full")
        else None
    )
    master_kf = (
        MediumScaleMasterAnchorKF(base_subarrays, dt, update_window_frames=4, meas_std_m=0.15)
        if scheme == "dual_ts_full"
        else None
    )
    scalar_phase = np.zeros((k_count, m_per), dtype=float)

    rng = np.random.default_rng(seed)
    rng_anchor = np.random.default_rng(seed + 777)
    grid_cache = MusicGridCache()

    times = []
    doa_rmse_t = []
    pos_rmse_t = []
    jam_gain_t = []
    oracle_gain_t = []
    eff_phase_err_deg_t = []
    intra_pos_err_t = []
    anchor_err_t = []

    for t in range(sim_cfg.num_frames):
        # Fast-timescale prediction step for t >= 1
        if t > 0:
            if slave_ekf is not None:
                slave_ekf.predict_fast_step()
                for k in range(k_count):
                    calib.set_rel_positions(k, slave_ekf.current_rel_positions(k))
            if master_kf is not None:
                master_kf.predict_fast_step()
                cur_m = master_kf.current_master_positions()
                for k in range(k_count):
                    calib.set_master_position(k, cur_m[k])

        uav_pos = uav_model.position(t, dt)

        # --- Slot 1 + Slot 2b Sync ---
        osc_state = sample_network_oscillators(k_count, m_per, sync_cfg.cfo_std_hz, rng)
        sync_res = run_network_synchronization(
            field=field,
            topology=topology,
            frame_idx=t,
            dt=dt,
            num_listen_snapshots=sim_cfg.num_snapshots,
            sync_cfg=sync_cfg,
            osc_state=osc_state,
            rng=rng,
        )

        # Gather true & known coordinates
        true_all = np.stack([field.true_positions(k, t, dt) for k in range(k_count)], axis=0)
        known_all = np.empty((k_count, m_per, 3), dtype=float)
        for k in range(k_count):
            km = field.known_master_position(k, t, dt)
            kr = field.known_rel_positions(k, t, dt)
            known_all[k] = km[None, :] + kr

        # Measure true effective intra-subarray phase mismatch (for diagnostics)
        eff_errs_rad = []
        for k in range(k_count):
            e_km = field.intra_subarray_mismatch(k, t, dt)
            _, _, u_k, _ = field.true_doa(k, uav_pos, t, dt)
            rel_known = field.known_rel_positions(k, t, dt)
            for m in range(1, m_per):
                b_hat = rel_known[m] / max(float(np.linalg.norm(rel_known[m])), 1e-3)
                psi = float(k0 * np.dot(u_k + b_hat, e_km[m]))
                if scheme == "scalar_phase_track":
                    psi = float(wrap_angle(psi - scalar_phase[k, m]))
                else:
                    psi = abs(psi)
                eff_errs_rad.append(abs(psi))

        # --- Slot 2a: Listening & 2D-MUSIC ---
        u_hats = np.empty((k_count, 3), dtype=float)
        consensus_anchors = np.empty((k_count, 3), dtype=float)
        doa_sq_k = []
        u_s_list = []

        for k in range(k_count):
            _, _, u_k, r_k = field.true_doa(k, uav_pos, t, dt)
            true_rel = field.true_rel_positions(k, t, dt)
            known_rel = field.known_rel_positions(k, t, dt)
            known_centroid = np.mean(known_all[k], axis=0)
            consensus_anchors[k] = known_centroid
            music_offsets = known_all[k] - known_centroid[None, :]

            snap = generate_snapshots_for_wave_model(
                wave_model=pipeline_cfg.wave_model,
                true_positions=true_all[k],
                true_rel_positions=true_rel,
                uav_pos=uav_pos,
                true_u=u_k,
                range_m=r_k,
                wavelength=field.wavelength,
                num_snapshots=sim_cfg.num_snapshots,
                snr_db=sim_cfg.snr_db,
                rng=rng,
                snr_mode=sim_cfg.snr_mode,
                signal_power=sim_cfg.signal_power,
                path_loss_ref_range_m=sim_cfg.path_loss_ref_range_m,
            )
            Y_rx = apply_rx_sync_residual(snap["Y"], sync_res.rx_phase_err_rad[k])
            if scheme == "scalar_phase_track":
                Y_rx = Y_rx * np.exp(-1j * scalar_phase[k, :, None])

            est = estimate_doa_2d_music(
                Y_k=Y_rx,
                known_rel_positions=music_offsets,
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=sim_cfg.music_theta_step_deg,
                phi_step_deg=sim_cfg.music_phi_step_deg,
                refine=sim_cfg.music_refine,
                top_k_peaks=sim_cfg.music_top_k_peaks,
            )
            u_hats[k] = est.u_hat
            u_s_list.append(est.U_S[:, 0])
            diff_ref = uav_pos - np.mean(true_all[k], axis=0)
            u_ref = diff_ref / max(float(np.linalg.norm(diff_ref)), 1e-15)
            doa_sq_k.append(float(np.rad2deg(angular_error_rad(u_ref, est.u_hat))) ** 2)

        # --- Slot 2b: Consensus Localization ---
        cons_res = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=consensus_anchors,
            mh_weights=topology.mh_weights,
            num_iterations=sim_cfg.consensus_iterations,
            record_history=False,
        )
        pos_errs_k = np.linalg.norm(cons_res.pos_estimates - uav_pos[None, :], axis=1)

        # --- Slot 3: Near-Field Jamming ---
        w_jam = compute_nearfield_mrt_weights(
            known_positions_all=known_all,
            consensus_uav_pos_per_subarray=cons_res.pos_estimates,
            wavelength=field.wavelength,
            total_tx_power_w=jam_cfg.total_tx_power_w,
            weight_mode=jam_cfg.weight_mode,
        )
        if scheme == "scalar_phase_track":
            w_jam = w_jam * np.exp(-1j * scalar_phase)

        jam_res = evaluate_uav_jamming(
            true_positions_all=true_all,
            uav_pos_true=uav_pos,
            weights=w_jam,
            jam_phase_err_rad=sync_res.jam_phase_err_rad,
            wavelength=field.wavelength,
            total_tx_power_w=jam_cfg.total_tx_power_w,
            weight_mode=jam_cfg.weight_mode,
        )

        # --- Fast-scale observation extraction + Medium-scale calibration update ---
        if scheme == "scalar_phase_track":
            for k in range(k_count):
                p_est_k = cons_res.pos_estimates[k]
                r_hat = np.linalg.norm(p_est_k[None, :] - known_all[k], axis=1)
                u0_c = np.conj(u_s_list[k][0])
                for m in range(1, m_per):
                    phi_obs = float(np.angle(u_s_list[k][m] * u0_c))
                    res_inc = float(wrap_angle(phi_obs + k0 * (r_hat[m] - r_hat[0])))
                    if abs(res_inc) < 2.2:
                        scalar_phase[k, m] = float(wrap_angle(scalar_phase[k, m] + 0.65 * res_inc))
        elif slave_ekf is not None:
            for k in range(k_count):
                slave_ekf.record_frame_observations(
                    subarray_idx=k,
                    u_s_vec=u_s_list[k],
                    uav_pos_est=cons_res.pos_estimates[k],
                    known_master_pos=field.known_master_position(k, t, dt),
                )
            if slave_ekf.apply_medium_scale_update(t):
                for k in range(k_count):
                    calib.set_rel_positions(k, slave_ekf.current_rel_positions(k))

        if master_kf is not None:
            master_kf.update_medium_step(t, true_all[:, 0, :], rng_anchor)
            cur_m = master_kf.current_master_positions()
            for k in range(k_count):
                calib.set_master_position(k, cur_m[k])

        intra_err = float(
            np.sqrt(
                np.mean(
                    [
                        np.sum(field.intra_subarray_mismatch(k, t, dt)[1:] ** 2, axis=1)
                        for k in range(k_count)
                    ]
                )
            )
        )
        anchor_err = float(
            np.sqrt(
                np.mean([np.sum(field.master_anchor_error(k, t, dt) ** 2) for k in range(k_count)])
            )
        )

        times.append(float(t * dt))
        doa_rmse_t.append(float(np.sqrt(np.mean(doa_sq_k))))
        pos_rmse_t.append(float(np.sqrt(np.mean(pos_errs_k ** 2))))
        jam_gain_t.append(jam_res.jamming_gain_db)
        oracle_gain_t.append(jam_res.oracle_gain_db)
        eff_phase_err_deg_t.append(float(np.rad2deg(np.sqrt(np.mean(np.square(eff_errs_rad))))))
        intra_pos_err_t.append(intra_err)
        anchor_err_t.append(anchor_err)

    return {
        "scheme": scheme,
        "times": times,
        "doa_rmse_t": doa_rmse_t,
        "pos_rmse_t": pos_rmse_t,
        "jam_gain_t": jam_gain_t,
        "oracle_gain_t": oracle_gain_t,
        "eff_phase_err_deg_t": eff_phase_err_deg_t,
        "intra_pos_err_t": intra_pos_err_t,
        "anchor_err_t": anchor_err_t,
        "summary": {
            "doa_rmse_deg": float(np.sqrt(np.mean(np.square(doa_rmse_t)))),
            "pos_rmse_m": float(np.sqrt(np.mean(np.square(pos_rmse_t)))),
            "pos_max_m": float(np.max(pos_rmse_t)),
            "mean_jamming_gain_db": float(np.mean(jam_gain_t)),
            "final_eff_phase_err_deg": float(eff_phase_err_deg_t[-1]),
            "final_intra_pos_err_m": float(intra_pos_err_t[-1]),
            "final_anchor_err_m": float(anchor_err_t[-1]),
        },
    }


def _plot_poc(results: dict[str, dict], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "oracle": ("Oracle (Exact True Buoys)", "#111111", "--"),
        "dual_ts_full": ("Dual-TS Phase EKF (IF2) + Anchor KF (IF3)", "#0072b2", "-"),
        "dual_ts_if2_only": ("Dual-TS Phase EKF (IF2 Only, Zero GPS)", "#2ca02c", "-."),
        "scalar_phase_track": ("Scalar Phase Tracker (Direction-Free)", "#ff7f0e", ":"),
        "uncalibrated": ("Uncalibrated Static Model", "#d62728", "-"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)
    ax_ph, ax_doa, ax_pos, ax_jam = axes.ravel()

    for key, res in results.items():
        label, color, ls = meta[key]
        ts = res["times"]
        if key != "oracle":
            ax_ph.plot(ts, res["eff_phase_err_deg_t"], color=color, linestyle=ls, linewidth=1.8, label=label)
        ax_doa.semilogy(ts, np.maximum(res["doa_rmse_t"], 1e-2), color=color, linestyle=ls, linewidth=1.7, label=label)
        ax_pos.semilogy(ts, np.maximum(res["pos_rmse_t"], 5e-2), color=color, linestyle=ls, linewidth=1.7, label=label)
        ax_jam.plot(ts, res["jam_gain_t"], color=color, linestyle=ls, linewidth=1.7, label=label)

    ax_ph.axhline(90.0, color="#666666", linestyle="--", linewidth=1.2, label="90 deg (lambda/4 breakdown)")
    ax_ph.set_xlabel("Time (s)")
    ax_ph.set_ylabel("Effective Intra-Subarray Phase Error RMS (deg)")
    ax_ph.set_title("(a) Fast-Scale Small Phase Offset -> Slow-Scale Large Phase Error")
    ax_ph.grid(True, linestyle=":", alpha=0.5)
    ax_ph.legend(loc="upper left", fontsize=7.6)

    ax_doa.set_xlabel("Time (s)")
    ax_doa.set_ylabel("2D-MUSIC DOA RMSE (deg)")
    ax_doa.set_title("(b) Local 2D-MUSIC DOA Accuracy Under Buoy Drift")
    ax_doa.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_doa.legend(loc="upper left", fontsize=7.6)

    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("3D Localization RMSE (m)")
    ax_pos.set_title("(c) Decentralized Consensus 3D Localization Error")
    ax_pos.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_pos.legend(loc="upper left", fontsize=7.6)

    ax_jam.axhline(0.0, color="#666666", linestyle=":", linewidth=1.2, label="Single-Buoy Ref (0 dB)")
    ax_jam.set_xlabel("Time (s)")
    ax_jam.set_ylabel("Near-Field Coherent Jamming Gain (dB)")
    ax_jam.set_title("(d) Closed-Loop Near-Field UAV Jamming Gain")
    ax_jam.grid(True, linestyle=":", alpha=0.5)
    ax_jam.legend(loc="lower left", fontsize=7.4)

    fig.suptitle(
        "Stage-2 POC: Treating Buoy Drift as Fast-Scale Small Phase Offset & Dual-Timescale Calibration",
        fontsize=12.2,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    base_cfg = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
    sim_cfg = replace(
        base_cfg,
        num_frames=46,
        uav_initial_pos_m=(-180.0, -135.0, 180.0),
        uav_velocity_mps=(16.0, 12.0, 0.0),
    )
    pipeline_cfg = Stage1PipelineConfig(
        sim_config=sim_cfg,
        sync_config=SyncPipelineConfig(sync_mode="decentralized_consensus_ml"),
        jamming_config=JammingConfig(),
        wave_model="exact_spherical",
        master_strategy="centroid_nearest",
        use_centroid_reference=True,
    )
    base_field, topology, uav_model, _ = build_stage1_pipeline_system(pipeline_cfg)
    drift_model = _build_realistic_drift_model(base_field.subarrays, seed=2026)

    schemes = ("uncalibrated", "scalar_phase_track", "dual_ts_if2_only", "dual_ts_full", "oracle")
    results = {}
    print("=== Stage-2 POC: Fast-Scale Phase Offset -> Medium-Scale Drift Calibration (22.5 s) ===")
    for sch in schemes:
        res = _run_scheme(
            scheme=sch,
            pipeline_cfg=pipeline_cfg,
            base_subarrays=base_field.subarrays,
            topology=topology,
            uav_model=uav_model,
            drift_model=drift_model,
            seed=sim_cfg.seed + 1000,
        )
        results[sch] = res
        s = res["summary"]
        print(
            f"  {sch:19s} | PhaseErr_end={s['final_eff_phase_err_deg']:6.1f} deg | "
            f"Intra_end={s['final_intra_pos_err_m']:4.2f} m | Anchor_end={s['final_anchor_err_m']:4.2f} m | "
            f"DOA={s['doa_rmse_deg']:5.2f} deg | Pos={s['pos_rmse_m']:6.2f} m | "
            f"JamGain={s['mean_jamming_gain_db']:5.2f} dB"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"stage2_phase_poc_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "fig_stage2_phase_poc.png"
    _plot_poc(results, fig_path)

    # Save frame CSV & summary JSON
    rows = []
    for sch, res in results.items():
        for i, t_s in enumerate(res["times"]):
            rows.append(
                {
                    "scheme": sch,
                    "time_s": t_s,
                    "eff_phase_err_deg": res["eff_phase_err_deg_t"][i],
                    "intra_pos_err_m": res["intra_pos_err_t"][i],
                    "anchor_err_m": res["anchor_err_t"][i],
                    "doa_rmse_deg": res["doa_rmse_t"][i],
                    "pos_rmse_m": res["pos_rmse_t"][i],
                    "jam_gain_db": res["jam_gain_t"][i],
                }
            )
    with (out_dir / "frame_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {sch: res["summary"] for sch, res in results.items()}
    summary["elapsed_s"] = time.perf_counter() - t0
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Stage-2 POC results and figure to: {out_dir} ({summary['elapsed_s']:.2f} s)")


if __name__ == "__main__":
    main()
