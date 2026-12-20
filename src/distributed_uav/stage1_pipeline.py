"""Unified Stage-1 closed-loop pipeline: Sync -> 2D-MUSIC & Consensus -> Near-Field UAV Jamming."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .config import SimulationConfig
from .consensus import ConsensusHistory, estimate_velocity_finite_diff, run_distributed_consensus
from .geometry import (
    BuoyFieldModel,
    UAVMotionModel,
    angular_error_rad,
)
from .jamming import (
    JammingConfig,
    JammingResult,
    compute_nearfield_mrt_weights,
    evaluate_uav_jamming,
)
from .master_selection import re_elect_subarray_masters
from .music import MusicGridCache, estimate_doa_2d_music
from .signal_model import generate_snapshots_for_wave_model
from .simulator import build_stage1_system
from .sync import (
    NetworkOscillatorState,
    NetworkSyncResult,
    SyncConsensusHistory,
    SyncPipelineConfig,
    apply_rx_sync_residual,
    run_network_synchronization,
    sample_network_oscillators,
    wrap_angle,
)
from .topology import NetworkTopology


@dataclass(frozen=True)
class Stage1PipelineConfig:
    """End-to-end configuration for Sync -> MUSIC/Consensus -> Jamming."""

    sim_config: SimulationConfig = SimulationConfig()
    sync_config: SyncPipelineConfig = SyncPipelineConfig()
    jamming_config: JammingConfig = JammingConfig()
    wave_model: str = "exact_spherical"
    master_strategy: str = "centroid_nearest"
    use_centroid_reference: bool = True

    def __post_init__(self) -> None:
        if self.wave_model not in ("plane_wave", "exact_spherical"):
            raise ValueError("wave_model must be 'plane_wave' or 'exact_spherical'.")

    def with_sync_mode(self, sync_mode: str) -> Stage1PipelineConfig:
        return replace(self, sync_config=replace(self.sync_config, sync_mode=sync_mode))


@dataclass(frozen=True)
class Stage1FrameOutput:
    """Per-frame diagnostics across Sync, MUSIC/Consensus, and Jamming."""

    frame_idx: int
    time_s: float
    uav_pos_true: np.ndarray  # (3,)
    uav_vel_true: np.ndarray  # (3,)
    sync_result: NetworkSyncResult
    theta_true_rad: np.ndarray  # (K,)
    phi_true_rad: np.ndarray  # (K,)
    theta_hat_rad: np.ndarray  # (K,)
    phi_hat_rad: np.ndarray  # (K,)
    doa_errors_deg: np.ndarray  # (K,)
    pos_estimates: np.ndarray  # (K, 3)
    pos_centralized: np.ndarray  # (3,)
    pos_errors_m: np.ndarray  # (K,)
    pos_error_mean_m: float
    consensus_gap_m: float
    vel_estimates: np.ndarray | None  # (K, 3)
    vel_error_mean_mps: float | None
    consensus_history: ConsensusHistory | None
    jamming_result: JammingResult


@dataclass(frozen=True)
class Stage1PipelineResult:
    """Full trajectory result for the Stage-1 Sync -> MUSIC -> Jamming loop."""

    config: Stage1PipelineConfig
    frames: tuple[Stage1FrameOutput, ...]
    summary: dict


def build_stage1_pipeline_system(
    pipeline_cfg: Stage1PipelineConfig,
) -> tuple[BuoyFieldModel, NetworkTopology, UAVMotionModel, dict]:
    """Build Stage-1 system and elect physical master buoys per master_strategy."""
    base_field, _, uav_model = build_stage1_system(pipeline_cfg.sim_config)
    field, topology, master_metrics = re_elect_subarray_masters(
        base_field=base_field,
        strategy=pipeline_cfg.master_strategy,
        comm_radius_m=pipeline_cfg.sim_config.comm_radius_m,
        rng=np.random.default_rng(pipeline_cfg.sim_config.seed + 50),
    )
    return field, topology, uav_model, master_metrics


def _gather_true_and_known_positions(
    field: BuoyFieldModel, frame_idx: int, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (true_pos_all, known_pos_all, true_masters, known_anchors)."""
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    true_all = np.empty((k_count, m_per, 3), dtype=float)
    known_all = np.empty((k_count, m_per, 3), dtype=float)
    known_masters = np.empty((k_count, 3), dtype=float)
    for k in range(k_count):
        true_all[k] = field.true_positions(k, frame_idx, dt)
        km = field.known_master_position(k, frame_idx, dt)
        kr = field.known_rel_positions(k, frame_idx, dt)
        known_masters[k] = km
        known_all[k] = km[None, :] + kr
    return true_all, known_all, true_all[:, 0, :], known_masters


def run_stage1_closed_loop(
    pipeline_cfg: Stage1PipelineConfig,
    field: BuoyFieldModel | None = None,
    topology: NetworkTopology | None = None,
    uav_model: UAVMotionModel | None = None,
    rng: np.random.Generator | None = None,
    record_consensus_history: bool = True,
) -> Stage1PipelineResult:
    """Execute all frames of Slot-1 Sync -> Slot-2 MUSIC & Consensus -> Slot-3 Jamming."""
    if field is None or topology is None or uav_model is None:
        d_field, d_topo, d_uav, _ = build_stage1_pipeline_system(pipeline_cfg)
        field = d_field if field is None else field
        topology = d_topo if topology is None else topology
        uav_model = d_uav if uav_model is None else uav_model

    sim_cfg = pipeline_cfg.sim_config
    sync_cfg = pipeline_cfg.sync_config
    jam_cfg = pipeline_cfg.jamming_config

    if rng is None:
        rng = np.random.default_rng(sim_cfg.seed + 1000)

    dt = float(sim_cfg.frame_interval_s)
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    grid_cache = MusicGridCache()
    frames: list[Stage1FrameOutput] = []
    prev_pos_est: np.ndarray | None = None

    for t in range(sim_cfg.num_frames):
        uav_pos = uav_model.position(t, dt)
        uav_vel = uav_model.velocity(t, dt)

        # --- Slot 1: Network-wide TDD Synchronization ---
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

        # --- Slot 2: Passive 2D-MUSIC + Consensus Localization ---
        true_all, known_all, _, known_masters = _gather_true_and_known_positions(field, t, dt)
        theta_true = np.empty(k_count, dtype=float)
        phi_true = np.empty(k_count, dtype=float)
        theta_hat = np.empty(k_count, dtype=float)
        phi_hat = np.empty(k_count, dtype=float)
        doa_err_deg = np.empty(k_count, dtype=float)
        u_hats = np.empty((k_count, 3), dtype=float)
        consensus_anchors = np.empty((k_count, 3), dtype=float)

        for k in range(k_count):
            th_k, ph_k, u_k, r_k = field.true_doa(k, uav_pos, t, dt)
            theta_true[k] = th_k
            phi_true[k] = ph_k

            true_rel = field.true_rel_positions(k, t, dt)
            known_rel = field.known_rel_positions(k, t, dt)
            if pipeline_cfg.use_centroid_reference:
                # Re-center known offsets around known centroid (still derived solely from Interfaces 2 & 3)
                known_centroid = np.mean(known_all[k], axis=0)
                consensus_anchors[k] = known_centroid
                music_offsets = known_all[k] - known_centroid[None, :]
            else:
                consensus_anchors[k] = known_masters[k]
                music_offsets = known_rel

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
            doa_est = estimate_doa_2d_music(
                Y_k=Y_rx,
                known_rel_positions=music_offsets,
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=sim_cfg.music_theta_step_deg,
                phi_step_deg=sim_cfg.music_phi_step_deg,
                refine=sim_cfg.music_refine,
                top_k_peaks=sim_cfg.music_top_k_peaks,
            )
            theta_hat[k] = doa_est.theta_hat
            phi_hat[k] = doa_est.phi_hat
            u_hats[k] = doa_est.u_hat
            # Compare against true direction from the chosen reference anchor
            diff_ref = uav_pos - (np.mean(true_all[k], axis=0) if pipeline_cfg.use_centroid_reference else true_all[k, 0])
            u_ref_true = diff_ref / max(float(np.linalg.norm(diff_ref)), 1e-15)
            doa_err_deg[k] = float(np.rad2deg(angular_error_rad(u_ref_true, doa_est.u_hat)))

        cons_res = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=consensus_anchors,
            mh_weights=topology.mh_weights,
            num_iterations=sim_cfg.consensus_iterations,
            record_history=record_consensus_history,
        )

        pos_errs = np.linalg.norm(cons_res.pos_estimates - uav_pos[None, :], axis=1)
        cons_gap = float(
            np.max(np.linalg.norm(cons_res.pos_estimates - cons_res.pos_centralized[None, :], axis=1))
        )

        if prev_pos_est is not None:
            vel_est = estimate_velocity_finite_diff(cons_res.pos_estimates, prev_pos_est, dt)
            vel_err = float(np.mean(np.linalg.norm(vel_est - uav_vel[None, :], axis=1)))
        else:
            vel_est = None
            vel_err = None
        prev_pos_est = cons_res.pos_estimates

        # --- Slot 3: Distributed Near-Field Coherent UAV Jamming ---
        w_jam = compute_nearfield_mrt_weights(
            known_positions_all=known_all,
            consensus_uav_pos_per_subarray=cons_res.pos_estimates,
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

        frames.append(
            Stage1FrameOutput(
                frame_idx=t,
                time_s=float(t * dt),
                uav_pos_true=uav_pos,
                uav_vel_true=uav_vel,
                sync_result=sync_res,
                theta_true_rad=theta_true,
                phi_true_rad=phi_true,
                theta_hat_rad=theta_hat,
                phi_hat_rad=phi_hat,
                doa_errors_deg=doa_err_deg,
                pos_estimates=cons_res.pos_estimates,
                pos_centralized=cons_res.pos_centralized,
                pos_errors_m=pos_errs,
                pos_error_mean_m=float(np.mean(pos_errs)),
                consensus_gap_m=cons_gap,
                vel_estimates=vel_est,
                vel_error_mean_mps=vel_err,
                consensus_history=cons_res.history,
                jamming_result=jam_res,
            )
        )

    # Aggregate summary
    if sync_cfg.sync_mode == "decentralized_consensus_ml":
        cfo_errs = np.concatenate(
            [(fr.sync_result.residual_cfo_hz - np.mean(fr.sync_result.residual_cfo_hz)).ravel() for fr in frames]
        )
        jam_phase_errs = np.concatenate(
            [
                wrap_angle(
                    fr.sync_result.jam_phase_err_rad
                    - float(np.angle(np.mean(np.exp(1j * fr.sync_result.jam_phase_err_rad))))
                ).ravel()
                for fr in frames
            ]
        )
    else:
        root_k = sync_cfg.root_subarray_idx
        mask_non_root = np.ones((k_count, m_per), dtype=bool)
        mask_non_root[root_k, 0] = False
        cfo_errs = np.concatenate([fr.sync_result.residual_cfo_hz[mask_non_root] for fr in frames])
        jam_phase_errs = np.concatenate([fr.sync_result.jam_phase_err_rad[mask_non_root] for fr in frames])
    sync_effs = np.array([fr.sync_result.sync_combining_efficiency_jam for fr in frames], dtype=float)

    all_pos_errs = np.concatenate([fr.pos_errors_m for fr in frames])
    all_doa_errs = np.concatenate([fr.doa_errors_deg for fr in frames])
    vel_sq = [
        float(np.mean(np.sum((fr.vel_estimates - fr.uav_vel_true[None, :]) ** 2, axis=1)))
        for fr in frames
        if fr.vel_estimates is not None
    ]
    jam_gains_db = np.array([fr.jamming_result.jamming_gain_db for fr in frames], dtype=float)
    oracle_gains_db = np.array([fr.jamming_result.oracle_gain_db for fr in frames], dtype=float)
    jam_effs = np.array([fr.jamming_result.coherent_efficiency for fr in frames], dtype=float)

    summary = {
        "sync_mode": sync_cfg.sync_mode,
        "wave_model": pipeline_cfg.wave_model,
        "master_strategy": pipeline_cfg.master_strategy,
        "use_centroid_reference": pipeline_cfg.use_centroid_reference,
        "num_frames": sim_cfg.num_frames,
        "sync_cfo_rmse_hz": float(np.sqrt(np.mean(cfo_errs ** 2))),
        "sync_jam_phase_rmse_deg": float(np.rad2deg(np.sqrt(np.mean(jam_phase_errs ** 2)))),
        "sync_mean_efficiency": float(np.mean(sync_effs)),
        "doa_rmse_deg": float(np.sqrt(np.mean(all_doa_errs ** 2))),
        "dist_pos_rmse_m": float(np.sqrt(np.mean(all_pos_errs ** 2))),
        "dist_pos_mean_m": float(np.mean(all_pos_errs)),
        "max_consensus_gap_m": float(max(fr.consensus_gap_m for fr in frames)),
        "vel_rmse_mps": float(np.sqrt(np.mean(vel_sq))) if vel_sq else 0.0,
        "mean_jamming_gain_db": float(np.mean(jam_gains_db)),
        "min_jamming_gain_db": float(np.min(jam_gains_db)),
        "pct5_jamming_gain_db": float(np.percentile(jam_gains_db, 5)),
        "mean_oracle_gain_db": float(np.mean(oracle_gains_db)),
        "mean_jamming_efficiency": float(np.mean(jam_effs)),
        "mean_gain_loss_db": float(np.mean(jam_gains_db - oracle_gains_db)),
    }
    return Stage1PipelineResult(config=pipeline_cfg, frames=tuple(frames), summary=summary)


def run_stage1_baseline_comparison(
    pipeline_cfg: Stage1PipelineConfig,
    schemes: Sequence[str] = (
        "ideal",
        "decentralized_consensus_ml",
        "two_tier_ml",
        "intra_only_ml",
        "phase_only",
        "unsynced",
    ),
    field: BuoyFieldModel | None = None,
    topology: NetworkTopology | None = None,
    uav_model: UAVMotionModel | None = None,
) -> dict[str, Stage1PipelineResult]:
    """Run matched-seed trajectory comparison across all sync/closed-loop schemes."""
    if field is None or topology is None or uav_model is None:
        d_field, d_topo, d_uav, _ = build_stage1_pipeline_system(pipeline_cfg)
        field = d_field if field is None else field
        topology = d_topo if topology is None else topology
        uav_model = d_uav if uav_model is None else uav_model

    results: dict[str, Stage1PipelineResult] = {}
    for mode in schemes:
        cfg_m = pipeline_cfg.with_sync_mode(mode)
        res_m = run_stage1_closed_loop(
            pipeline_cfg=cfg_m,
            field=field,
            topology=topology,
            uav_model=uav_model,
            rng=np.random.default_rng(pipeline_cfg.sim_config.seed + 1000),
            record_consensus_history=True,
        )
        results[mode] = res_m
    return results


def _eval_single_point_mc(
    pipeline_cfg: Stage1PipelineConfig,
    field: BuoyFieldModel,
    topology: NetworkTopology,
    uav_pos: np.ndarray,
    num_trials: int,
    rng: np.random.Generator,
) -> dict:
    """Evaluate Monte Carlo Sync -> MUSIC/Consensus -> Jamming at one operating point."""
    sim_cfg = pipeline_cfg.sim_config
    sync_cfg = pipeline_cfg.sync_config
    jam_cfg = pipeline_cfg.jamming_config
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    grid_cache = MusicGridCache()

    true_all, known_all, _, known_masters = _gather_true_and_known_positions(field, 0, 0.0)
    true_rels = [field.true_rel_positions(k, 0, 0.0) for k in range(k_count)]
    known_rels = [field.known_rel_positions(k, 0, 0.0) for k in range(k_count)]
    doas_true = [field.true_doa(k, uav_pos, 0, 0.0) for k in range(k_count)]

    sync_effs = []
    doa_sq = []
    pos_sq = []
    jam_effs = []
    jam_gains_lin = []
    oracle_gains_lin = []

    for _ in range(num_trials):
        osc_state = sample_network_oscillators(k_count, m_per, sync_cfg.cfo_std_hz, rng)
        sync_res = run_network_synchronization(
            field=field,
            topology=topology,
            frame_idx=0,
            dt=sim_cfg.frame_interval_s,
            num_listen_snapshots=sim_cfg.num_snapshots,
            sync_cfg=sync_cfg,
            osc_state=osc_state,
            rng=rng,
        )
        sync_effs.append(sync_res.sync_combining_efficiency_jam)

        u_hats = np.empty((k_count, 3), dtype=float)
        consensus_anchors = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            _, _, u_k, r_k = doas_true[k]
            if pipeline_cfg.use_centroid_reference:
                known_centroid = np.mean(known_all[k], axis=0)
                consensus_anchors[k] = known_centroid
                music_offsets = known_all[k] - known_centroid[None, :]
                diff_ref = uav_pos - np.mean(true_all[k], axis=0)
                u_ref = diff_ref / max(float(np.linalg.norm(diff_ref)), 1e-15)
            else:
                consensus_anchors[k] = known_masters[k]
                music_offsets = known_rels[k]
                u_ref = u_k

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
            doa_sq.append(float(np.rad2deg(angular_error_rad(u_ref, est.u_hat))) ** 2)

        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=consensus_anchors,
            mh_weights=topology.mh_weights,
            num_iterations=sim_cfg.consensus_iterations,
            record_history=False,
        )
        pos_sq.extend(np.sum((cons.pos_estimates - uav_pos[None, :]) ** 2, axis=1).tolist())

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
        jam_effs.append(jam_res.coherent_efficiency)
        jam_gains_lin.append(jam_res.received_power_linear / jam_res.single_buoy_ref_power)
        oracle_gains_lin.append(jam_res.oracle_power_linear / jam_res.single_buoy_ref_power)

    return {
        "sync_mode": sync_cfg.sync_mode,
        "uav_snr_db": float(sim_cfg.snr_db),
        "inter_sync_snr_db": float(sync_cfg.inter_master_sync_snr_db),
        "intra_sync_snr_db": float(sync_cfg.intra_subarray_sync_snr_db),
        "sync_efficiency": float(np.mean(sync_effs)),
        "doa_rmse_deg": float(np.sqrt(np.mean(doa_sq))),
        "pos_rmse_m": float(np.sqrt(np.mean(pos_sq))),
        "jamming_gain_db": float(10.0 * np.log10(max(float(np.mean(jam_gains_lin)), 1e-12))),
        "oracle_gain_db": float(10.0 * np.log10(max(float(np.mean(oracle_gains_lin)), 1e-12))),
        "jamming_efficiency": float(np.mean(jam_effs)),
    }


def run_stage1_snr_sweeps(
    pipeline_cfg: Stage1PipelineConfig,
    uav_snr_list: Sequence[float] = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0),
    sync_snr_list: Sequence[float] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0),
    sweep_modes: Sequence[str] = (
        "ideal",
        "decentralized_consensus_ml",
        "two_tier_ml",
        "intra_only_ml",
        "phase_only",
    ),
    num_trials: int = 15,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run MC sweeps over UAV listening SNR and buoy-to-buoy sync SNR."""
    field, topology, uav_model, _ = build_stage1_pipeline_system(pipeline_cfg)
    mid_frame = pipeline_cfg.sim_config.num_frames // 2
    uav_pos = uav_model.position(mid_frame, pipeline_cfg.sim_config.frame_interval_s)
    if rng is None:
        rng = np.random.default_rng(pipeline_cfg.sim_config.seed + 3000)

    uav_snr_rows: list[dict] = []
    for snr_db in uav_snr_list:
        sim_s = replace(pipeline_cfg.sim_config, snr_db=float(snr_db))
        for mode in sweep_modes:
            cfg_m = replace(pipeline_cfg, sim_config=sim_s).with_sync_mode(mode)
            uav_snr_rows.append(
                _eval_single_point_mc(cfg_m, field, topology, uav_pos, num_trials=num_trials, rng=rng)
            )

    sync_snr_rows: list[dict] = []
    for sync_snr in sync_snr_list:
        for mode in ("decentralized_consensus_ml", "two_tier_ml", "intra_only_ml", "phase_only"):
            sync_s = replace(
                pipeline_cfg.sync_config,
                sync_mode=mode,
                inter_master_sync_snr_db=float(sync_snr),
                intra_subarray_sync_snr_db=float(sync_snr + 5.0),
            )
            cfg_m = replace(pipeline_cfg, sync_config=sync_s)
            sync_snr_rows.append(
                _eval_single_point_mc(cfg_m, field, topology, uav_pos, num_trials=num_trials, rng=rng)
            )

    return uav_snr_rows, sync_snr_rows
