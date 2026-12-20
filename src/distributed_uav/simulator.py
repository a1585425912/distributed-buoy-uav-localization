"""End-to-end closed-loop simulator and Monte Carlo runner for Stage-1 UAV localization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimulationConfig
from .consensus import (
    ConsensusHistory,
    estimate_velocity_finite_diff,
    run_distributed_consensus,
)
from .geometry import (
    BuoyFieldModel,
    ConstantVelocityUAV,
    StaticDriftModel,
    StaticInitialCalibration,
    UAVMotionModel,
    angular_error_rad,
    build_initial_subarrays,
    unit_vector_from_theta_phi,
)
from .music import MusicGridCache, estimate_doa_2d_music
from .signal_model import generate_snapshots_for_wave_model
from .topology import NetworkTopology, build_network_topology


@dataclass(frozen=True)
class FrameResult:
    """Per-frame simulation inputs, estimates, and error metrics."""

    frame_idx: int
    time_s: float
    uav_pos_true: np.ndarray  # (3,)
    uav_vel_true: np.ndarray  # (3,)
    theta_true_rad: np.ndarray  # (K,)
    phi_true_rad: np.ndarray  # (K,)
    ranges_m: np.ndarray  # (K,)
    rayleigh_ratios: np.ndarray  # (K,)
    theta_hat_rad: np.ndarray  # (K,)
    phi_hat_rad: np.ndarray  # (K,)
    doa_errors_deg: np.ndarray  # (K,)
    pos_estimates: np.ndarray  # (K, 3)
    pos_centralized: np.ndarray  # (3,)
    pos_errors_m: np.ndarray  # (K,)
    pos_error_mean_m: float
    pos_error_centralized_m: float
    consensus_gap_m: float
    vel_estimates: np.ndarray | None  # (K, 3)
    vel_error_mean_mps: float | None
    consensus_history: ConsensusHistory | None


@dataclass(frozen=True)
class TrajectoryResult:
    """Complete multi-frame Stage-1 trajectory simulation output."""

    config: SimulationConfig
    frames: tuple[FrameResult, ...]
    summary: dict


def build_stage1_system(
    config: SimulationConfig,
) -> tuple[BuoyFieldModel, NetworkTopology, ConstantVelocityUAV]:
    """Build Stage-1 static buoy field, network topology, and constant-velocity UAV."""
    rng = np.random.default_rng(config.seed)
    subarrays = build_initial_subarrays(
        master_positions=config.master_positions_m,
        elements_per_subarray=config.elements_per_subarray,
        wavelength=config.wavelength,
        min_spacing_m=config.min_element_spacing_m,
        aperture_min_m=config.aperture_min_m,
        aperture_max_m=config.aperture_max_m,
        rng=rng,
    )
    topology = build_network_topology(subarrays, comm_radius_m=config.comm_radius_m)
    field = BuoyFieldModel(
        subarrays=subarrays,
        wavelength=config.wavelength,
        drift_model=StaticDriftModel(),
        calibration=StaticInitialCalibration(subarrays),
    )
    uav_model = ConstantVelocityUAV(
        initial_pos=config.uav_initial_pos_m,
        velocity=config.uav_velocity_mps,
    )
    return field, topology, uav_model


def run_trajectory_simulation(
    config: SimulationConfig,
    field: BuoyFieldModel | None = None,
    topology: NetworkTopology | None = None,
    uav_model: UAVMotionModel | None = None,
    rng: np.random.Generator | None = None,
    record_consensus_history: bool = True,
    wave_model: str = "plane_wave",
) -> TrajectoryResult:
    """Run all T frames of local 2D-MUSIC + distributed average-consensus localization."""
    if wave_model not in ("plane_wave", "exact_spherical"):
        raise ValueError(
            f"Unsupported wave_model: {wave_model!r}. Expected 'plane_wave' or 'exact_spherical'."
        )
    if field is None or topology is None or uav_model is None:
        default_field, default_topo, default_uav = build_stage1_system(config)
        field = default_field if field is None else field
        topology = default_topo if topology is None else topology
        uav_model = default_uav if uav_model is None else uav_model

    if rng is None:
        rng = np.random.default_rng(config.seed + 1000)

    dt = float(config.frame_interval_s)
    k_count = field.num_subarrays
    grid_cache = MusicGridCache()
    frames: list[FrameResult] = []
    prev_pos_est: np.ndarray | None = None

    for t in range(config.num_frames):
        uav_pos = uav_model.position(t, dt)
        uav_vel = uav_model.velocity(t, dt)
        ff_info = field.check_far_field(uav_pos, t, dt)

        theta_true = np.empty(k_count, dtype=float)
        phi_true = np.empty(k_count, dtype=float)
        theta_hat = np.empty(k_count, dtype=float)
        phi_hat = np.empty(k_count, dtype=float)
        doa_err_deg = np.empty(k_count, dtype=float)
        u_hats = np.empty((k_count, 3), dtype=float)
        known_masters = np.empty((k_count, 3), dtype=float)

        for k in range(k_count):
            th_k, ph_k, u_k, r_k = field.true_doa(k, uav_pos, t, dt)
            theta_true[k] = th_k
            phi_true[k] = ph_k

            true_pos = field.true_positions(k, t, dt)
            true_rel = field.true_rel_positions(k, t, dt)
            known_rel = field.known_rel_positions(k, t, dt)
            known_masters[k] = field.known_master_position(k, t, dt)

            snap = generate_snapshots_for_wave_model(
                wave_model=wave_model,
                true_positions=true_pos,
                true_rel_positions=true_rel,
                uav_pos=uav_pos,
                true_u=u_k,
                range_m=r_k,
                wavelength=field.wavelength,
                num_snapshots=config.num_snapshots,
                snr_db=config.snr_db,
                rng=rng,
                snr_mode=config.snr_mode,
                signal_power=config.signal_power,
                path_loss_ref_range_m=config.path_loss_ref_range_m,
            )
            doa_est = estimate_doa_2d_music(
                Y_k=snap["Y"],
                known_rel_positions=known_rel,
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=config.music_theta_step_deg,
                phi_step_deg=config.music_phi_step_deg,
                refine=config.music_refine,
                top_k_peaks=config.music_top_k_peaks,
            )
            theta_hat[k] = doa_est.theta_hat
            phi_hat[k] = doa_est.phi_hat
            u_hats[k] = doa_est.u_hat
            doa_err_deg[k] = float(np.rad2deg(angular_error_rad(u_k, doa_est.u_hat)))

        cons_res = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=config.consensus_iterations,
            record_history=record_consensus_history,
        )

        pos_errs = np.linalg.norm(cons_res.pos_estimates - uav_pos[None, :], axis=1)
        pos_err_cen = float(np.linalg.norm(cons_res.pos_centralized - uav_pos))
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

        frames.append(
            FrameResult(
                frame_idx=t,
                time_s=float(t * dt),
                uav_pos_true=uav_pos,
                uav_vel_true=uav_vel,
                theta_true_rad=theta_true,
                phi_true_rad=phi_true,
                ranges_m=np.asarray(ff_info["ranges_m"], dtype=float),
                rayleigh_ratios=np.asarray(ff_info["ratios"], dtype=float),
                theta_hat_rad=theta_hat,
                phi_hat_rad=phi_hat,
                doa_errors_deg=doa_err_deg,
                pos_estimates=cons_res.pos_estimates,
                pos_centralized=cons_res.pos_centralized,
                pos_errors_m=pos_errs,
                pos_error_mean_m=float(np.mean(pos_errs)),
                pos_error_centralized_m=pos_err_cen,
                consensus_gap_m=cons_gap,
                vel_estimates=vel_est,
                vel_error_mean_mps=vel_err,
                consensus_history=cons_res.history,
            )
        )

    all_pos_errs = np.concatenate([fr.pos_errors_m for fr in frames])
    all_cen_errs = np.array([fr.pos_error_centralized_m for fr in frames], dtype=float)
    all_doa_errs = np.concatenate([fr.doa_errors_deg for fr in frames])
    vel_errs = [fr.vel_error_mean_mps for fr in frames if fr.vel_error_mean_mps is not None]
    vel_sq_errs = [
        float(np.mean(np.sum((fr.vel_estimates - fr.uav_vel_true[None, :]) ** 2, axis=1)))
        for fr in frames
        if fr.vel_estimates is not None
    ]
    min_rayleigh_ratio = float(min(np.min(fr.rayleigh_ratios) for fr in frames))
    max_cons_gap = float(max(fr.consensus_gap_m for fr in frames))
    max_mat_dis = float(
        max(
            fr.consensus_history.matrix_disagreement[-1]
            for fr in frames
            if fr.consensus_history is not None
        )
    ) if record_consensus_history else float("nan")

    summary = {
        "wave_model": wave_model,
        "num_frames": config.num_frames,
        "dist_pos_rmse_m": float(np.sqrt(np.mean(all_pos_errs ** 2))),
        "dist_pos_mean_m": float(np.mean(all_pos_errs)),
        "dist_pos_max_m": float(np.max(all_pos_errs)),
        "centralized_pos_rmse_m": float(np.sqrt(np.mean(all_cen_errs ** 2))),
        "doa_rmse_deg": float(np.sqrt(np.mean(all_doa_errs ** 2))),
        "doa_mean_deg": float(np.mean(all_doa_errs)),
        "doa_max_deg": float(np.max(all_doa_errs)),
        "vel_rmse_mps": float(np.sqrt(np.mean(vel_sq_errs))) if vel_sq_errs else 0.0,
        "vel_mean_err_mps": float(np.mean(vel_errs)) if vel_errs else 0.0,
        "max_consensus_gap_m": max_cons_gap,
        "max_final_matrix_disagreement": max_mat_dis,
        "min_rayleigh_ratio": min_rayleigh_ratio,
        "all_far_field": bool(min_rayleigh_ratio >= 1.0),
    }
    return TrajectoryResult(config=config, frames=tuple(frames), summary=summary)


def _eval_mc_operating_point(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    uav_pos: np.ndarray,
    config: SimulationConfig,
    snr_db: float,
    num_snapshots: int,
    num_trials: int,
    grid_cache: MusicGridCache,
    rng: np.random.Generator,
    wave_model: str = "plane_wave",
) -> dict:
    """Evaluate Monte Carlo RMSE metrics at a single (SNR, L) point."""
    k_count = field.num_subarrays
    dt = float(config.frame_interval_s)

    true_thetas = np.empty(k_count, dtype=float)
    true_phis = np.empty(k_count, dtype=float)
    true_us = np.empty((k_count, 3), dtype=float)
    ranges = np.empty(k_count, dtype=float)
    true_pos_list = []
    true_rels = []
    known_rels = []
    known_masters = np.empty((k_count, 3), dtype=float)

    for k in range(k_count):
        th_k, ph_k, u_k, r_k = field.true_doa(k, uav_pos, 0, dt)
        true_thetas[k] = th_k
        true_phis[k] = ph_k
        true_us[k] = u_k
        ranges[k] = r_k
        true_pos_list.append(field.true_positions(k, 0, dt))
        true_rels.append(field.true_rel_positions(k, 0, dt))
        known_rels.append(field.known_rel_positions(k, 0, dt))
        known_masters[k] = field.known_master_position(k, 0, dt)

    doa_sq_errs = []
    dist_pos_sq_errs = []
    cen_pos_sq_errs = []
    cons_gaps = []

    for _ in range(num_trials):
        u_hats = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            snap = generate_snapshots_for_wave_model(
                wave_model=wave_model,
                true_positions=true_pos_list[k],
                true_rel_positions=true_rels[k],
                uav_pos=uav_pos,
                true_u=true_us[k],
                range_m=float(ranges[k]),
                wavelength=field.wavelength,
                num_snapshots=num_snapshots,
                snr_db=snr_db,
                rng=rng,
                snr_mode=config.snr_mode,
                signal_power=config.signal_power,
                path_loss_ref_range_m=config.path_loss_ref_range_m,
            )
            doa = estimate_doa_2d_music(
                Y_k=snap["Y"],
                known_rel_positions=known_rels[k],
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=config.music_theta_step_deg,
                phi_step_deg=config.music_phi_step_deg,
                refine=config.music_refine,
                top_k_peaks=config.music_top_k_peaks,
            )
            u_hats[k] = doa.u_hat
            err_deg = float(np.rad2deg(angular_error_rad(true_us[k], doa.u_hat)))
            doa_sq_errs.append(err_deg ** 2)

        cons_res = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=config.consensus_iterations,
            record_history=False,
        )
        dist_sq = np.sum((cons_res.pos_estimates - uav_pos[None, :]) ** 2, axis=1)
        dist_pos_sq_errs.extend(dist_sq.tolist())
        cen_pos_sq_errs.append(float(np.sum((cons_res.pos_centralized - uav_pos) ** 2)))
        cons_gaps.append(
            float(
                np.max(
                    np.linalg.norm(
                        cons_res.pos_estimates - cons_res.pos_centralized[None, :], axis=1
                    )
                )
            )
        )

    return {
        "snr_db": float(snr_db),
        "num_snapshots": int(num_snapshots),
        "num_trials": int(num_trials),
        "doa_rmse_deg": float(np.sqrt(np.mean(doa_sq_errs))),
        "dist_pos_rmse_m": float(np.sqrt(np.mean(dist_pos_sq_errs))),
        "centralized_pos_rmse_m": float(np.sqrt(np.mean(cen_pos_sq_errs))),
        "max_consensus_gap_m": float(np.max(cons_gaps)),
    }


def run_monte_carlo_sweep(
    config: SimulationConfig,
    snr_db_list: list[float] | tuple[float, ...],
    snapshot_list: list[int] | tuple[int, ...],
    num_trials: int = 20,
    uav_pos: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    wave_model: str = "plane_wave",
    field: BuoyFieldModel | None = None,
    topology: NetworkTopology | None = None,
    uav_model: UAVMotionModel | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run Monte Carlo sweeps over SNR (fixed L) and snapshot count (fixed SNR)."""
    if wave_model not in ("plane_wave", "exact_spherical"):
        raise ValueError(
            f"Unsupported wave_model: {wave_model!r}. Expected 'plane_wave' or 'exact_spherical'."
        )
    if field is None or topology is None or uav_model is None:
        default_field, default_topo, default_uav = build_stage1_system(config)
        field = default_field if field is None else field
        topology = default_topo if topology is None else topology
        uav_model = default_uav if uav_model is None else uav_model
    if uav_pos is None:
        mid_frame = config.num_frames // 2
        uav_pos_arr = uav_model.position(mid_frame, config.frame_interval_s)
    else:
        uav_pos_arr = np.asarray(uav_pos, dtype=float)

    if rng is None:
        rng = np.random.default_rng(config.seed + 2000)

    grid_cache = MusicGridCache()
    snr_rows = [
        _eval_mc_operating_point(
            field=field,
            topology=topology,
            uav_pos=uav_pos_arr,
            config=config,
            snr_db=float(snr),
            num_snapshots=config.num_snapshots,
            num_trials=num_trials,
            grid_cache=grid_cache,
            rng=rng,
            wave_model=wave_model,
        )
        for snr in snr_db_list
    ]
    snap_rows = [
        _eval_mc_operating_point(
            field=field,
            topology=topology,
            uav_pos=uav_pos_arr,
            config=config,
            snr_db=config.snr_db,
            num_snapshots=int(l_snap),
            num_trials=num_trials,
            grid_cache=grid_cache,
            rng=rng,
            wave_model=wave_model,
        )
        for l_snap in snapshot_list
    ]
    return snr_rows, snap_rows
