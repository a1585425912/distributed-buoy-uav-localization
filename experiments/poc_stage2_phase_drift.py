"""Proof-of-Concept Simulation for Stage-2 Dual-Timescale Drift Calibration.

Hypothesis tested:
  On the fast UAV timescale (Delta T = 0.5 s), ocean buoy drift manifests as a small
  quasi-static phase offset (<< pi/2), whereas on the slow buoy timescale (5-20 s) it
  accumulates into large phase errors (> pi) that break 2D-MUSIC and coherent jamming.
  By passively observing fast-timescale small phase residuals + two-way inter-master
  sum-phase baseline shifts and updating geometry on a medium timescale (every W=4 frames),
  the entire Sync -> MUSIC/Consensus -> Coherent UAV Jamming loop remains locked without GPS.
"""

from __future__ import annotations

import argparse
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
    OracleCalibration,
    SimulationConfig,
    Stage1PipelineConfig,
    StaticDriftModel,
    StaticInitialCalibration,
    SyncPipelineConfig,
    angular_error_rad,
    build_stage1_pipeline_system,
    compute_nearfield_mrt_weights,
    compute_sample_covariance,
    decompose_subspaces,
    estimate_doa_2d_music,
    evaluate_uav_jamming,
    run_distributed_consensus,
    run_network_synchronization,
    sample_network_oscillators,
    wrap_angle,
)
from distributed_uav.music import MusicGridCache  # noqa: E402
from distributed_uav.signal_model import generate_snapshots_for_wave_model  # noqa: E402
from distributed_uav.sync import apply_rx_sync_residual  # noqa: E402


class DualTimescaleDriftCalibrator(BuoyCalibrationInterface):
    """Passive GPS-free dual-timescale calibrator for Stage-2 Interfaces 2 & 3."""

    def __init__(
        self,
        subarrays,
        wavelength: float,
        master_adjacency: np.ndarray,
        medium_window_frames: int = 4,
    ) -> None:
        self.subarrays = tuple(subarrays)
        self.k_count = len(self.subarrays)
        self.m_per = int(self.subarrays[0].initial_positions.shape[0])
        self.wavelength = float(wavelength)
        self.k0 = 2.0 * np.pi / self.wavelength
        self.master_adj = np.asarray(master_adjacency, dtype=bool)
        self.medium_window = int(medium_window_frames)

        # Interface 2: per-slave 4D state [dx, dy, vx_rel, vy_rel]
        self.slave_state = np.zeros((self.k_count, self.m_per, 4), dtype=float)
        self.slave_cov = np.zeros((self.k_count, self.m_per, 4, 4), dtype=float)
        for k, sa in enumerate(self.subarrays):
            for m in range(1, self.m_per):
                self.slave_state[k, m, 0] = float(sa.initial_rel_positions[m, 0])
                self.slave_state[k, m, 1] = float(sa.initial_rel_positions[m, 1])
                self.slave_cov[k, m] = np.diag([1e-4, 1e-4, 0.02, 0.02])

        # Interface 3: coupled 4K state for master anchors [x_0, y_0, vx_0, vy_0, ..., x_{K-1}, ...]
        self.master_state = np.zeros(4 * self.k_count, dtype=float)
        for k, sa in enumerate(self.subarrays):
            self.master_state[4 * k + 0] = float(sa.initial_positions[0, 0])
            self.master_state[4 * k + 1] = float(sa.initial_positions[0, 1])
        cov_blocks = [np.diag([1e-4, 1e-4, 0.03, 0.03]) for _ in range(self.k_count)]
        self.master_cov = np.block(
            [
                [cov_blocks[i] if i == j else np.zeros((4, 4)) for j in range(self.k_count)]
                for i in range(self.k_count)
            ]
        )

        self._last_pred_frame = 0
        self._buffer: list[dict] = []

    def predict_to_frame(self, frame_idx: int, dt: float) -> None:
        """Fast-timescale constant-velocity extrapolation up to frame_idx."""
        if frame_idx <= self._last_pred_frame:
            return
        steps = frame_idx - self._last_pred_frame
        tau = float(steps) * float(dt)

        F = np.array(
            [
                [1.0, 0.0, tau, 0.0],
                [0.0, 1.0, 0.0, tau],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        # Small process noise to track slow ocean current variations
        q_pos = 1e-4 * tau
        q_vel = 4e-4 * tau
        Q = np.diag([q_pos, q_pos, q_vel, q_vel])

        for k in range(self.k_count):
            for m in range(1, self.m_per):
                self.slave_state[k, m] = F @ self.slave_state[k, m]
                self.slave_cov[k, m] = F @ self.slave_cov[k, m] @ F.T + Q

        F_glob = np.kron(np.eye(self.k_count), F)
        Q_glob = np.kron(np.eye(self.k_count), Q)
        self.master_state = F_glob @ self.master_state
        self.master_cov = F_glob @ self.master_cov @ F_glob.T + Q_glob
        self._last_pred_frame = frame_idx

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        self.predict_to_frame(frame_idx, dt)
        rel = np.zeros((self.m_per, 3), dtype=float)
        rel[1:, 0] = self.slave_state[subarray_idx, 1:, 0]
        rel[1:, 1] = self.slave_state[subarray_idx, 1:, 1]
        return rel

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        self.predict_to_frame(frame_idx, dt)
        idx = 4 * subarray_idx
        return np.array([self.master_state[idx], self.master_state[idx + 1], 0.0], dtype=float)

    def observe_and_maybe_update(
        self,
        frame_idx: int,
        dt: float,
        u_s_list: list[np.ndarray],
        p_u_cons_per_k: np.ndarray,
        u_hats: np.ndarray,
        known_all: np.ndarray,
        consensus_anchors: np.ndarray,
        sum_phase_rad: np.ndarray | None,
    ) -> bool:
        """Buffer fast-timescale passive residuals; run medium-timescale KF every W frames."""
        self._buffer.append(
            {
                "frame_idx": int(frame_idx),
                "u_s_list": [u.copy() for u in u_s_list],
                "p_u_cons": p_u_cons_per_k.copy(),
                "u_hats": u_hats.copy(),
                "known_all": known_all.copy(),
                "anchors": consensus_anchors.copy(),
                "sum_phase": None if sum_phase_rad is None else sum_phase_rad.copy(),
            }
        )
        if len(self._buffer) < self.medium_window:
            return False

        t_end = int(frame_idx)
        self._medium_update_slaves(t_end, dt)
        self._medium_update_masters(t_end, dt)
        self._buffer.clear()
        return True

    def _medium_update_slaves(self, t_end: int, dt: float) -> None:
        """Batch Kalman update of Interface 2 (intra-subarray relative positions & velocities)."""
        r_var_phase = 0.06 ** 2  # ~3.4 deg phase residual std
        for k in range(self.k_count):
            for m in range(1, self.m_per):
                H_rows = []
                y_res = []
                for item in self._buffer:
                    dt_lag = float(t_end - item["frame_idx"]) * float(dt)
                    p_u = item["p_u_cons"][k]
                    p_km = item["known_all"][k, m]
                    p_k0 = item["known_all"][k, 0]
                    rel_km = p_km - p_k0

                    r_km = max(float(np.linalg.norm(p_u - p_km)), 1e-3)
                    r_k0 = max(float(np.linalg.norm(p_u - p_k0)), 1e-3)
                    phi_pred = -self.k0 * (r_km - r_k0)

                    u_s = item["u_s_list"][k]
                    phi_meas = float(np.angle(u_s[m] * np.conj(u_s[0])))
                    innov = float(wrap_angle(phi_meas - phi_pred))
                    if abs(innov) > 2.2:
                        continue

                    u_km = (p_u - p_km) / r_km
                    d_km = rel_km / max(float(np.linalg.norm(rel_km)), 1e-6)
                    g_xy = self.k0 * (u_km[:2] + d_km[:2])
                    # delta_p(t_obs) = delta_p(t_end) - dt_lag * delta_v(t_end)
                    H_rows.append(np.array([g_xy[0], g_xy[1], -dt_lag * g_xy[0], -dt_lag * g_xy[1]]))
                    y_res.append(innov)

                if not H_rows:
                    continue
                H = np.vstack(H_rows)
                y = np.asarray(y_res, dtype=float)
                R = r_var_phase * np.eye(len(y_res))
                P = self.slave_cov[k, m]
                S = H @ P @ H.T + R
                K_gain = P @ H.T @ np.linalg.inv(S)
                self.slave_state[k, m] = self.slave_state[k, m] + K_gain @ y
                I_KH = np.eye(4) - K_gain @ H
                self.slave_cov[k, m] = I_KH @ P @ I_KH.T + K_gain @ R @ K_gain.T

    def _medium_update_masters(self, t_end: int, dt: float) -> None:
        """Batch Kalman update of Interface 3 using two-way sum-phase distances + bearing rays."""
        H_rows = []
        y_res = []
        r_diag = []

        for item in self._buffer:
            dt_lag = float(t_end - item["frame_idx"]) * float(dt)
            known_all = item["known_all"]
            masters = known_all[:, 0, :]  # (K, 3)

            # 1) Two-way inter-master sum-phase baseline measurements
            sp = item["sum_phase"]
            if sp is not None:
                for i in range(self.k_count):
                    for j in range(i + 1, self.k_count):
                        if not self.master_adj[i, j]:
                            continue
                        dd = -float(sp[i, j]) / (2.0 * self.k0)
                        if abs(dd) > 0.38:
                            continue
                        diff_ij = masters[i, :2] - masters[j, :2]
                        dist_ij = max(float(np.linalg.norm(diff_ij)), 1e-6)
                        e_ij = diff_ij / dist_ij
                        row = np.zeros(4 * self.k_count, dtype=float)
                        row[4 * i : 4 * i + 2] = e_ij
                        row[4 * i + 2 : 4 * i + 4] = -dt_lag * e_ij
                        row[4 * j : 4 * j + 2] = -e_ij
                        row[4 * j + 2 : 4 * j + 4] = dt_lag * e_ij
                        H_rows.append(row)
                        y_res.append(dd)
                        r_diag.append(0.03 ** 2)

            # 2) Consensus bearing-ray residuals (resolves shear/aspect ratio without GPS)
            u_hats = item["u_hats"]
            anchors = item["anchors"]
            p_u_mean = np.mean(item["p_u_cons"], axis=0)
            P_perps = [np.eye(3) - np.outer(u_hats[k], u_hats[k]) for k in range(self.k_count)]
            A_sum = np.sum(P_perps, axis=0)
            A_inv = np.linalg.pinv(A_sum)

            # Map master perturbations through exact consensus sensitivity
            # r_ray_k = P_k^perp (p_hat_u - anchor_k) = P_k^perp (delta_r_k - A_sum^-1 sum_j P_j^perp delta_r_j)
            for k in range(self.k_count):
                r_ray = P_perps[k] @ (p_u_mean - anchors[k])
                # Two horizontal rows (x, y) capture the informative 2D ray constraints cleanly
                for coord in (0, 1):
                    row = np.zeros(4 * self.k_count, dtype=float)
                    for j in range(self.k_count):
                        # Sensitivity of r_ray[coord] to 2D delta_r_j = (dx_j, dy_j)
                        M_kj = (P_perps[k] if j == k else np.zeros((3, 3))) - (
                            P_perps[k] @ A_inv @ P_perps[j]
                        )
                        g = M_kj[coord, :2]
                        row[4 * j : 4 * j + 2] = g
                        row[4 * j + 2 : 4 * j + 4] = -dt_lag * g
                    H_rows.append(row)
                    y_res.append(float(r_ray[coord]))
                    r_diag.append(0.45 ** 2)

        # Soft zero-mean translation gauge constraint (cannot observe common current without GPS)
        for coord in (0, 1):
            row = np.zeros(4 * self.k_count, dtype=float)
            for k in range(self.k_count):
                row[4 * k + coord] = 1.0 / float(self.k_count)
            cur_mean = float(np.mean([self.master_state[4 * k + coord] - self.subarrays[k].initial_positions[0, coord] for k in range(self.k_count)]))
            H_rows.append(row)
            y_res.append(-cur_mean)
            r_diag.append(1e-3 ** 2)

        if not H_rows:
            return
        H = np.vstack(H_rows)
        y = np.asarray(y_res, dtype=float)
        R = np.diag(r_diag)
        P = self.master_cov
        S = H @ P @ H.T + R
        K_gain = P @ H.T @ np.linalg.inv(S)
        self.master_state = self.master_state + K_gain @ y
        I_KH = np.eye(4 * self.k_count) - K_gain @ H
        self.master_cov = I_KH @ P @ I_KH.T + K_gain @ R @ K_gain.T


def _build_realistic_drift_model(field: BuoyFieldModel, seed: int = 2026) -> tuple[LinearDriftModel, np.ndarray]:
    """Create realistic ocean drift = common current + subarray shear + intra-subarray deformation."""
    rng = np.random.default_rng(seed)
    v_common = np.array([0.22, 0.14, 0.0], dtype=float)  # ~5.2 m over 20 s
    vels = []
    for sa in field.subarrays:
        m_k = sa.initial_positions.shape[0]
        ang_sub = float(rng.uniform(0.0, 2.0 * np.pi))
        spd_sub = float(rng.uniform(0.06, 0.10))
        v_sub = np.array([spd_sub * np.cos(ang_sub), spd_sub * np.sin(ang_sub), 0.0], dtype=float)

        v_arr = np.zeros((m_k, 3), dtype=float)
        v_arr[0] = v_common + v_sub
        for m in range(1, m_k):
            ang_m = float(rng.uniform(0.0, 2.0 * np.pi))
            spd_m = float(rng.uniform(0.04, 0.07))
            v_rel = np.array([spd_m * np.cos(ang_m), spd_m * np.sin(ang_m), 0.0], dtype=float)
            v_arr[m] = v_arr[0] + v_rel
        vels.append(v_arr)
    return LinearDriftModel(vels), np.stack(vels, axis=0)


def _run_poc_trajectory(
    pipeline_cfg: Stage1PipelineConfig,
    field: BuoyFieldModel,
    topology,
    uav_model: ConstantVelocityUAV,
    calibrator: DualTimescaleDriftCalibrator | None = None,
) -> dict:
    """Execute 41-frame trajectory recording phase timescale, geometry errors, localization & jamming."""
    sim_cfg = pipeline_cfg.sim_config
    sync_cfg = pipeline_cfg.sync_config
    jam_cfg = pipeline_cfg.jamming_config
    rng = np.random.default_rng(sim_cfg.seed + 1000)

    dt = float(sim_cfg.frame_interval_s)
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    grid_cache = MusicGridCache()
    k0 = 2.0 * np.pi / field.wavelength

    times = []
    fast_phase_inc_deg = []
    slow_cum_phase_deg = []
    resid_intra_phase_deg = []
    intra_pos_rmse_m = []
    inter_baseline_rmse_m = []
    doa_rmse_deg = []
    rel_pos_rmse_m = []
    abs_pos_rmse_m = []
    jam_gains_db = []
    jam_effs = []
    sync_effs = []

    prev_true_rel: np.ndarray | None = None

    for t in range(sim_cfg.num_frames):
        uav_pos = uav_model.position(t, dt)
        osc_state = sample_network_oscillators(k_count, m_per, sync_cfg.cfo_std_hz, rng)

        # Slot 1 + Slot 2b sync (uses field.known_* which triggers calibrator prediction)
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

        true_all = np.stack([field.true_positions(k, t, dt) for k in range(k_count)], axis=0)
        true_rels = np.stack([field.true_rel_positions(k, t, dt) for k in range(k_count)], axis=0)
        known_all = np.empty((k_count, m_per, 3), dtype=float)
        known_masters = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            km = field.known_master_position(k, t, dt)
            kr = field.known_rel_positions(k, t, dt)
            known_masters[k] = km
            known_all[k] = km[None, :] + kr

        # Phase timescale diagnostics
        # 1) Fast increment: max per-frame phase shift caused by 1-frame buoy drift
        if prev_true_rel is None:
            fast_phase_inc_deg.append(0.0)
        else:
            d_rel = np.linalg.norm(true_rels[:, 1:, :] - prev_true_rel[:, 1:, :], axis=-1)
            fast_phase_inc_deg.append(float(np.rad2deg(k0 * np.max(d_rel))))
        prev_true_rel = true_rels.copy()

        # 2) Cumulative drift phase error vs t=0 and residual intra-subarray phase error vs known model
        init_rels = np.stack([sa.initial_rel_positions for sa in field.subarrays], axis=0)
        cum_disp = np.linalg.norm(true_rels[:, 1:, :] - init_rels[:, 1:, :], axis=-1)
        slow_cum_phase_deg.append(float(np.rad2deg(k0 * np.sqrt(np.mean(cum_disp ** 2)))))

        res_disp = np.linalg.norm(true_all[:, 1:, :] - true_all[:, 0:1, :] - (known_all[:, 1:, :] - known_all[:, 0:1, :]), axis=-1)
        resid_intra_phase_deg.append(float(np.rad2deg(k0 * np.sqrt(np.mean(res_disp ** 2)))))
        intra_pos_rmse_m.append(float(np.sqrt(np.mean(res_disp ** 2))))

        # 3) Inter-master baseline error on edges of G_s
        bl_errs = []
        for i in range(k_count):
            for j in range(i + 1, k_count):
                if topology.master_adjacency[i, j]:
                    d_t = float(np.linalg.norm(true_all[i, 0] - true_all[j, 0]))
                    d_k = float(np.linalg.norm(known_all[i, 0] - known_all[j, 0]))
                    bl_errs.append((d_t - d_k) ** 2)
        inter_baseline_rmse_m.append(float(np.sqrt(np.mean(bl_errs))))

        # Slot 2a: Passive 2D-MUSIC + extract principal eigenvectors for calibrator
        u_hats = np.empty((k_count, 3), dtype=float)
        consensus_anchors = np.empty((k_count, 3), dtype=float)
        u_s_list: list[np.ndarray] = []
        doa_sq = []

        for k in range(k_count):
            _, _, u_k, r_k = field.true_doa(k, uav_pos, t, dt)
            known_centroid = np.mean(known_all[k], axis=0)
            consensus_anchors[k] = known_centroid
            music_offsets = known_all[k] - known_centroid[None, :]

            snap = generate_snapshots_for_wave_model(
                wave_model=pipeline_cfg.wave_model,
                true_positions=true_all[k],
                true_rel_positions=true_rels[k],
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
            R_hat = compute_sample_covariance(Y_rx)
            U_S, _, _ = decompose_subspaces(R_hat, num_sources=1)
            u_s_list.append(U_S[:, 0])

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
            diff_ref = uav_pos - np.mean(true_all[k], axis=0)
            u_ref = diff_ref / max(float(np.linalg.norm(diff_ref)), 1e-15)
            doa_sq.append(float(np.rad2deg(angular_error_rad(u_ref, est.u_hat))) ** 2)

        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=consensus_anchors,
            mh_weights=topology.mh_weights,
            num_iterations=sim_cfg.consensus_iterations,
            record_history=False,
        )

        # Evaluate localization errors (absolute and relative to buoy-array centroid)
        true_buoy_cen = np.mean(true_all, axis=(0, 1))
        known_buoy_cen = np.mean(known_all, axis=(0, 1))
        rel_errs = np.linalg.norm(
            (cons.pos_estimates - known_buoy_cen[None, :]) - (uav_pos - true_buoy_cen)[None, :],
            axis=1,
        )
        abs_errs = np.linalg.norm(cons.pos_estimates - uav_pos[None, :], axis=1)

        # Slot 3: Near-field coherent UAV jamming
        w_jam = compute_nearfield_mrt_weights(
            known_positions_all=known_all,
            consensus_uav_pos_per_subarray=cons.pos_estimates,
            wavelength=field.wavelength,
            total_tx_power_w=jam_cfg.total_tx_power_w,
            weight_mode=jam_cfg.weight_mode,
        )
        jam_res = evaluate_uav_jamming(
            true_positions_all=true_all,
            uav_pos_true=uav_pos,
            weights=w_jam,
            jam_phase_err_rad=sync_res.jam_phase_err_rad,
            wavelength=field.wavelength,
            total_tx_power_w=jam_cfg.total_tx_power_w,
            weight_mode=jam_cfg.weight_mode,
        )

        # Feed fast-timescale passive observations to medium-timescale calibrator
        if calibrator is not None:
            calibrator.observe_and_maybe_update(
                frame_idx=t,
                dt=dt,
                u_s_list=u_s_list,
                p_u_cons_per_k=cons.pos_estimates,
                u_hats=u_hats,
                known_all=known_all,
                consensus_anchors=consensus_anchors,
                sum_phase_rad=sync_res.inter_master_sum_phase_rad,
            )

        times.append(float(t * dt))
        doa_rmse_deg.append(float(np.sqrt(np.mean(doa_sq))))
        rel_pos_rmse_m.append(float(np.sqrt(np.mean(rel_errs ** 2))))
        abs_pos_rmse_m.append(float(np.sqrt(np.mean(abs_errs ** 2))))
        jam_gains_db.append(jam_res.jamming_gain_db)
        jam_effs.append(jam_res.coherent_efficiency)
        sync_effs.append(sync_res.sync_combining_efficiency_jam)

    return {
        "times": np.asarray(times),
        "fast_phase_inc_deg": np.asarray(fast_phase_inc_deg),
        "slow_cum_phase_deg": np.asarray(slow_cum_phase_deg),
        "resid_intra_phase_deg": np.asarray(resid_intra_phase_deg),
        "intra_pos_rmse_m": np.asarray(intra_pos_rmse_m),
        "inter_baseline_rmse_m": np.asarray(inter_baseline_rmse_m),
        "doa_rmse_deg": np.asarray(doa_rmse_deg),
        "rel_pos_rmse_m": np.asarray(rel_pos_rmse_m),
        "abs_pos_rmse_m": np.asarray(abs_pos_rmse_m),
        "jam_gains_db": np.asarray(jam_gains_db),
        "jam_effs": np.asarray(jam_effs),
        "sync_effs": np.asarray(sync_effs),
        "summary": {
            "max_fast_phase_inc_deg": float(np.max(fast_phase_inc_deg)),
            "final_cum_phase_deg": float(slow_cum_phase_deg[-1]),
            "mean_resid_intra_phase_deg": float(np.mean(resid_intra_phase_deg)),
            "final_resid_intra_phase_deg": float(resid_intra_phase_deg[-1]),
            "final_intra_pos_rmse_m": float(intra_pos_rmse_m[-1]),
            "final_inter_baseline_rmse_m": float(inter_baseline_rmse_m[-1]),
            "doa_rmse_deg": float(np.sqrt(np.mean(np.square(doa_rmse_deg)))),
            "rel_pos_rmse_m": float(np.sqrt(np.mean(np.square(rel_pos_rmse_m)))),
            "abs_pos_rmse_m": float(np.sqrt(np.mean(np.square(abs_pos_rmse_m)))),
            "mean_jamming_gain_db": float(np.mean(jam_gains_db)),
            "mean_jamming_eff": float(np.mean(jam_effs)),
            "mean_sync_eff": float(np.mean(sync_effs)),
        },
    }


def _plot_poc_figures(results_map: dict[str, dict], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    styles = {
        "static_ref": ("Stage-1 Static Ref (No Drift)", "#111111", "--"),
        "drift_oracle": ("Stage-2 Drift + Oracle Calib.", "#2ca02c", "--"),
        "drift_dual_timescale_poc": ("Stage-2 Drift + Passive Dual-Timescale PoC", "#0072b2", "-"),
        "drift_uncalibrated": ("Stage-2 Drift (Uncalibrated)", "#d62728", ":"),
    }

    # Figure 1: Timescale Phase Error & Geometry Tracking
    fig1, axes1 = plt.subplots(1, 3, figsize=(15.4, 4.6), dpi=160)
    t_vec = results_map["drift_uncalibrated"]["times"]

    axes1[0].plot(
        t_vec, results_map["drift_uncalibrated"]["slow_cum_phase_deg"],
        color="#d62728", linewidth=2.0, label="Slow-Timescale Cumulative Drift Phase (RMS, deg)"
    )
    axes1[0].plot(
        t_vec, results_map["drift_uncalibrated"]["fast_phase_inc_deg"],
        color="#0072b2", linewidth=2.0, label="Fast-Timescale Per-Frame Increment (Max, deg/frame)"
    )
    axes1[0].axhline(90.0, color="#555555", linestyle="--", linewidth=1.2, label="90 deg (lambda/4 Collapse Threshold)")
    axes1[0].set_xlabel("Time (s)")
    axes1[0].set_ylabel("Phase Error (deg)")
    axes1[0].set_title("(a) Fast vs Slow Timescale Drift Phase")
    axes1[0].grid(True, linestyle=":", alpha=0.5)
    axes1[0].legend(loc="upper left", fontsize=7.6)

    for key in ("drift_uncalibrated", "drift_dual_timescale_poc", "drift_oracle"):
        lbl, col, ls = styles[key]
        axes1[1].plot(t_vec, results_map[key]["resid_intra_phase_deg"], color=col, linestyle=ls, linewidth=1.9, label=lbl)
    axes1[1].axhline(90.0, color="#555555", linestyle="--", linewidth=1.1)
    axes1[1].set_xlabel("Time (s)")
    axes1[1].set_ylabel("Residual Intra-Subarray Phase Error (deg)")
    axes1[1].set_title("(b) Residual Phase Error After Dual-Timescale Calib.")
    axes1[1].grid(True, linestyle=":", alpha=0.5)
    axes1[1].legend(loc="upper left", fontsize=7.6)

    axes1[2].plot(
        t_vec, results_map["drift_uncalibrated"]["intra_pos_rmse_m"],
        color="#d62728", linestyle=":", linewidth=1.8, label="Uncalibrated Intra-Subarray RMSE (m)"
    )
    axes1[2].plot(
        t_vec, results_map["drift_dual_timescale_poc"]["intra_pos_rmse_m"],
        color="#0072b2", linestyle="-", linewidth=1.9, label="PoC Calibrated Intra-Subarray RMSE (m)"
    )
    axes1[2].plot(
        t_vec, results_map["drift_uncalibrated"]["inter_baseline_rmse_m"],
        color="#ff7f0e", linestyle=":", linewidth=1.8, label="Uncalibrated Inter-Master Baseline RMSE (m)"
    )
    axes1[2].plot(
        t_vec, results_map["drift_dual_timescale_poc"]["inter_baseline_rmse_m"],
        color="#2ca02c", linestyle="-", linewidth=1.9, label="PoC Calibrated Inter-Master Baseline RMSE (m)"
    )
    axes1[2].set_xlabel("Time (s)")
    axes1[2].set_ylabel("Relative Geometry Error (m)")
    axes1[2].set_title("(c) Interfaces 2 & 3 Passive Geometry Tracking")
    axes1[2].grid(True, linestyle=":", alpha=0.5)
    axes1[2].legend(loc="upper left", fontsize=7.2)

    fig1.suptitle("Validation of Dual-Timescale Phase Hypothesis Under 0.26 m/s Ocean Drift (20 s)", fontsize=12.0)
    fig1.tight_layout()
    fig1.savefig(fig_dir / "fig_poc1_timescale_phase_analysis.png", bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Closed-Loop DOA, Localization, and Jamming Comparison
    fig2, axes2 = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)
    ax_doa, ax_pos, ax_jam, ax_bar = axes2.ravel()

    for key in ("static_ref", "drift_oracle", "drift_dual_timescale_poc", "drift_uncalibrated"):
        lbl, col, ls = styles[key]
        res = results_map[key]
        ax_doa.semilogy(t_vec, np.maximum(res["doa_rmse_deg"], 1e-2), color=col, linestyle=ls, linewidth=1.8, label=lbl)
        ax_pos.semilogy(t_vec, np.maximum(res["rel_pos_rmse_m"], 1e-2), color=col, linestyle=ls, linewidth=1.8, label=lbl)
        ax_jam.plot(t_vec, res["jam_gains_db"], color=col, linestyle=ls, linewidth=1.8, label=lbl)

    ax_doa.set_xlabel("Time (s)")
    ax_doa.set_ylabel("2D-MUSIC DOA RMSE (deg)")
    ax_doa.set_title("(a) Local 2D-MUSIC DOA Error Under Drift")
    ax_doa.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_doa.legend(fontsize=7.8)

    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("Relative 3D Localization RMSE (m)")
    ax_pos.set_title("(b) Consensus 3D Localization Error (Buoy Frame)")
    ax_pos.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_pos.legend(fontsize=7.8)

    ax_jam.axhline(0.0, color="#666666", linestyle=":", linewidth=1.1, label="Non-Coherent Ref (0 dB)")
    ax_jam.set_xlabel("Time (s)")
    ax_jam.set_ylabel("Physical Jamming Gain (dB)")
    ax_jam.set_title("(c) 32-Buoy Coherent Near-Field UAV Jamming Gain")
    ax_jam.grid(True, linestyle=":", alpha=0.5)
    ax_jam.legend(loc="lower left", fontsize=7.6)

    keys = ["static_ref", "drift_oracle", "drift_dual_timescale_poc", "drift_uncalibrated"]
    gains = [results_map[k]["summary"]["mean_jamming_gain_db"] for k in keys]
    effs = [results_map[k]["summary"]["mean_jamming_eff"] * 100.0 for k in keys]
    cols = [styles[k][1] for k in keys]
    names = ["Static Ref\n(No Drift)", "Drift + Oracle\n(Upper Bound)", "Drift + Passive\nDual-Timescale\n(Proposed PoC)", "Drift\n(Uncalibrated)"]
    x_idx = np.arange(len(keys))
    bars = ax_bar.bar(x_idx, gains, color=cols, alpha=0.88, edgecolor="black", linewidth=0.7)
    ax_bar.axhline(0.0, color="black", linewidth=0.9)
    for bar, g, e in zip(bars, gains, effs):
        ax_bar.text(bar.get_x() + 0.5 * bar.get_width(), max(g, 0.0) + 0.4, f"{g:.2f} dB\n({e:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(names, fontsize=8.5)
    ax_bar.set_ylabel("Mean Coherent Jamming Gain (dB)")
    ax_bar.set_ylim(min(-2.0, min(gains) - 1.5), max(gains) + 3.2)
    ax_bar.set_title("(d) Mean Coherent Jamming Gain & Efficiency")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig2.suptitle("Stage-2 PoC Closed-Loop Verification: Passive Dual-Timescale Calibration vs Uncalibrated Drift", fontsize=12.0)
    fig2.tight_layout()
    fig2.savefig(fig_dir / "fig_poc2_closed_loop_validation.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage-2 Dual-Timescale Phase Drift PoC.")
    parser.add_argument("--frames", type=int, default=41, help="Number of 0.5 s frames (default 41 = 20 s).")
    parser.add_argument("--window", type=int, default=4, help="Medium-timescale update window in frames.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    base_cfg = SimulationConfig.load_json(ROOT / "configs" / "stage1_static.json")
    sim_cfg = replace(
        base_cfg,
        num_frames=int(args.frames),
        uav_initial_pos_m=(-160.0, -120.0, 180.0),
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

    field_base, topology, uav_model, _ = build_stage1_pipeline_system(pipeline_cfg)
    drift_model, _ = _build_realistic_drift_model(field_base, seed=2026)

    # 1) Static Ref
    res_static = _run_poc_trajectory(pipeline_cfg, field_base, topology, uav_model)

    # 2) Drift Uncalibrated
    field_uncal = BuoyFieldModel(
        subarrays=field_base.subarrays,
        wavelength=field_base.wavelength,
        drift_model=drift_model,
        calibration=StaticInitialCalibration(field_base.subarrays),
    )
    res_uncal = _run_poc_trajectory(pipeline_cfg, field_uncal, topology, uav_model)

    # 3) Drift + Passive Dual-Timescale PoC
    calibrator = DualTimescaleDriftCalibrator(
        subarrays=field_base.subarrays,
        wavelength=field_base.wavelength,
        master_adjacency=topology.master_adjacency,
        medium_window_frames=args.window,
    )
    field_poc = BuoyFieldModel(
        subarrays=field_base.subarrays,
        wavelength=field_base.wavelength,
        drift_model=drift_model,
        calibration=calibrator,
    )
    res_poc = _run_poc_trajectory(pipeline_cfg, field_poc, topology, uav_model, calibrator=calibrator)

    # 4) Drift + Oracle
    field_oracle = BuoyFieldModel(
        subarrays=field_base.subarrays,
        wavelength=field_base.wavelength,
        drift_model=drift_model,
        calibration=None,
    )
    field_oracle.set_calibration(OracleCalibration(field_oracle))
    res_oracle = _run_poc_trajectory(pipeline_cfg, field_oracle, topology, uav_model)

    results_map = {
        "static_ref": res_static,
        "drift_uncalibrated": res_uncal,
        "drift_dual_timescale_poc": res_poc,
        "drift_oracle": res_oracle,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"poc_stage2_phase_drift_{ts}"
    _plot_poc_figures(results_map, out_dir)

    print("=== Stage-2 Dual-Timescale Drift PoC (41 frames = 20.0 s, v_curr ~ 0.26 m/s + shear/deform) ===")
    print(
        f"Fast-timescale max phase increment : {res_uncal['summary']['max_fast_phase_inc_deg']:.2f} deg/frame\n"
        f"Slow-timescale cumulative phase    : {res_uncal['summary']['final_cum_phase_deg']:.1f} deg at t=20s"
    )
    print("\n--- 4-Way Comparison ---")
    for name, res in results_map.items():
        s = res["summary"]
        print(
            f"  {name:25s} | resid_phi={s['final_resid_intra_phase_deg']:6.1f} deg | "
            f"bl_err={s['final_inter_baseline_rmse_m']:.3f} m | DOA={s['doa_rmse_deg']:6.2f} deg | "
            f"RelPos={s['rel_pos_rmse_m']:6.2f} m | JamGain={s['mean_jamming_gain_db']:6.2f} dB "
            f"(eff={s['mean_jamming_eff']*100:4.1f}%)"
        )

    payload = {k: v["summary"] for k, v in results_map.items()}
    payload["elapsed_s"] = time.perf_counter() - t0
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved PoC summary and 2 figures to: {out_dir} ({payload['elapsed_s']:.2f} s)")


if __name__ == "__main__":
    main()
