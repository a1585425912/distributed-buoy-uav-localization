"""Formal Stage-1 static-buoy distributed UAV localization experiment runner."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_uav import (  # noqa: E402
    PHYSICAL_STRATEGIES,
    BuoyFieldModel,
    LinearDriftModel,
    OracleCalibration,
    SimulationConfig,
    StaticInitialCalibration,
    build_stage1_system,
    is_connected_graph,
    re_elect_subarray_masters,
    run_monte_carlo_sweep,
    run_trajectory_simulation,
)
from distributed_uav.viz import (  # noqa: E402
    plot_2d_music_spectra,
    plot_beampattern,
    plot_consensus_convergence,
    plot_consensus_localization_error,
    plot_mc_sweeps,
    plot_nearfield_array,
    plot_topology_and_geometry,
    plot_trajectory_and_errors,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_stage2_readiness_check(
    config: SimulationConfig,
    field_stage1: BuoyFieldModel,
    topology,
    uav_model,
    wave_model: str = "plane_wave",
) -> dict:
    """Verify Stage-2 interfaces 1-3 by injecting 0.3 m/s buoy drift."""
    rng_drift = np.random.default_rng(config.seed + 9000)
    velocities = []
    for sa in field_stage1.subarrays:
        m_k = sa.initial_positions.shape[0]
        # Base current + per-buoy differential drift (~0.3 m/s magnitude)
        angles = rng_drift.uniform(0.0, 2.0 * np.pi, size=m_k)
        speeds = rng_drift.uniform(0.2, 0.4, size=m_k)
        v = np.column_stack([speeds * np.cos(angles), speeds * np.sin(angles), np.zeros(m_k)])
        velocities.append(v)

    drift_model = LinearDriftModel(velocities)

    # Uncalibrated baseline (Interfaces 2 & 3 stay at initial t=0 positions)
    field_uncal = BuoyFieldModel(
        subarrays=field_stage1.subarrays,
        wavelength=field_stage1.wavelength,
        drift_model=drift_model,
        calibration=StaticInitialCalibration(field_stage1.subarrays),
    )
    res_uncal = run_trajectory_simulation(
        config=config,
        field=field_uncal,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(config.seed + 9100),
        record_consensus_history=False,
        wave_model=wave_model,
    )

    # Oracle calibrated (Interfaces 2 & 3 track true drifting geometry)
    field_oracle = BuoyFieldModel(
        subarrays=field_stage1.subarrays,
        wavelength=field_stage1.wavelength,
        drift_model=drift_model,
        calibration=None,
    )
    field_oracle.set_calibration(OracleCalibration(field_oracle))
    res_oracle = run_trajectory_simulation(
        config=config,
        field=field_oracle,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(config.seed + 9100),
        record_consensus_history=False,
        wave_model=wave_model,
    )

    last_t = config.num_frames - 1
    dt = config.frame_interval_s
    max_intra_mismatch = float(
        max(
            np.max(np.linalg.norm(field_uncal.intra_subarray_mismatch(k, last_t, dt), axis=1))
            for k in range(field_uncal.num_subarrays)
        )
    )
    max_anchor_err = float(
        max(
            np.linalg.norm(field_uncal.master_anchor_error(k, last_t, dt))
            for k in range(field_uncal.num_subarrays)
        )
    )
    return {
        "drift_speed_range_mps": [0.2, 0.4],
        "max_intra_mismatch_final_m": max_intra_mismatch,
        "max_master_anchor_error_final_m": max_anchor_err,
        "uncalibrated_dist_pos_rmse_m": res_uncal.summary["dist_pos_rmse_m"],
        "oracle_calibrated_dist_pos_rmse_m": res_oracle.summary["dist_pos_rmse_m"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage-1 Static Buoy Distributed UAV Localization Experiment."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON file.",
    )
    parser.add_argument("--mc-trials", type=int, default=20, help="Monte Carlo trials per point.")
    parser.add_argument(
        "--wave-model",
        type=str,
        choices=["plane_wave", "exact_spherical"],
        default="plane_wave",
        help="Snapshot signal generation model ('plane_wave' or 'exact_spherical').",
    )
    parser.add_argument(
        "--master-strategy",
        type=str,
        choices=list(PHYSICAL_STRATEGIES),
        default="current_edge",
        help="Master-node election strategy within each subarray.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Optional output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    config = SimulationConfig.load_json(args.config)
    if args.seed is not None:
        cfg_dict = config.to_dict()
        cfg_dict["seed"] = int(args.seed)
        config = SimulationConfig.from_dict(cfg_dict)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_parts = ["stage1_static_buoy"]
    if args.wave_model != "plane_wave":
        dir_parts.append(args.wave_model)
    if args.master_strategy != "current_edge":
        dir_parts.append(args.master_strategy)
    dir_parts.append(timestamp)
    default_dir_name = "_".join(dir_parts)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / default_dir_name
    )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    # 1. Build Stage-1 system & optionally re-elect subarray masters
    field, topology, uav_model = build_stage1_system(config)
    field, topology, master_metrics = re_elect_subarray_masters(
        field,
        strategy=args.master_strategy,
        comm_radius_m=config.comm_radius_m,
        rng=np.random.default_rng(config.seed + 50),
    )
    print("=== Stage-1 Distributed Maritime Buoy UAV Localization ===")
    print(
        f"N={topology.num_nodes} buoys (K={topology.num_subarrays} subarrays x M={topology.elements_per_subarray}), "
        f"fc={config.carrier_freq_hz/1e6:.1f} MHz, lambda={config.wavelength:.2f} m, "
        f"wave_model={args.wave_model}, master_strategy={args.master_strategy}, mc_trials={args.mc_trials}"
    )
    print(
        f"Master election: indices={list(master_metrics['elected_original_indices'])}, "
        f"centroid_offset={master_metrics['mean_centroid_offset_m']:.2f} m, "
        f"max_star_dist={master_metrics['mean_max_star_dist_m']:.2f} m, "
        f"star_energy={master_metrics['total_star_energy_m2']:.1f} m^2, "
        f"inter_master={master_metrics['mean_inter_master_dist_m']:.2f} m"
    )
    print(
        f"G connected={is_connected_graph(topology.global_adjacency)}, "
        f"G_s connected={is_connected_graph(topology.master_adjacency)}, "
        f"MH spectral rate rho={topology.spectral_gap_rho:.4f}"
    )
    for sa in field.subarrays:
        r_ray = field.rayleigh_distance(sa.index)
        print(
            f"  Subarray {sa.index}: master={sa.initial_positions[0].tolist()}, "
            f"D_k={sa.aperture_m:.2f} m, d_min={sa.min_spacing_m:.2f} m, "
            f"aspect={sa.aspect_ratio:.2f}, R_Rayleigh={r_ray:.1f} m"
        )

    # 2. Full 31-frame dynamic UAV tracking simulation
    traj_res = run_trajectory_simulation(
        config,
        field=field,
        topology=topology,
        uav_model=uav_model,
        wave_model=args.wave_model,
    )
    print("\n--- Trajectory Simulation Summary ---")
    for key, val in traj_res.summary.items():
        print(f"  {key}: {val}")

    # Save per-frame trajectory CSV
    traj_rows = []
    for fr in traj_res.frames:
        mean_est = np.mean(fr.pos_estimates, axis=0)
        traj_rows.append(
            {
                "frame_idx": fr.frame_idx,
                "time_s": fr.time_s,
                "true_x": float(fr.uav_pos_true[0]),
                "true_y": float(fr.uav_pos_true[1]),
                "true_z": float(fr.uav_pos_true[2]),
                "est_mean_x": float(mean_est[0]),
                "est_mean_y": float(mean_est[1]),
                "est_mean_z": float(mean_est[2]),
                "cen_x": float(fr.pos_centralized[0]),
                "cen_y": float(fr.pos_centralized[1]),
                "cen_z": float(fr.pos_centralized[2]),
                "pos_error_mean_m": fr.pos_error_mean_m,
                "pos_error_centralized_m": fr.pos_error_centralized_m,
                "consensus_gap_m": fr.consensus_gap_m,
                "doa_error_mean_deg": float(np.mean(fr.doa_errors_deg)),
                "min_rayleigh_ratio": float(np.min(fr.rayleigh_ratios)),
                "vel_error_mean_mps": (
                    float(fr.vel_error_mean_mps) if fr.vel_error_mean_mps is not None else ""
                ),
            }
        )
    _write_csv(out_dir / "trajectory_frames.csv", list(traj_rows[0].keys()), traj_rows)

    # 3. Monte Carlo sweeps
    snr_list = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    snap_list = [50, 100, 150, 200]
    snr_rows, snap_rows = run_monte_carlo_sweep(
        config=config,
        snr_db_list=snr_list,
        snapshot_list=snap_list,
        num_trials=args.mc_trials,
        wave_model=args.wave_model,
        field=field,
        topology=topology,
        uav_model=uav_model,
    )
    _write_csv(out_dir / "snr_sweep.csv", list(snr_rows[0].keys()), snr_rows)
    _write_csv(out_dir / "snapshot_sweep.csv", list(snap_rows[0].keys()), snap_rows)

    print("\n--- Monte Carlo SNR Sweep (L=150) ---")
    for r in snr_rows:
        print(
            f"  SNR={r['snr_db']:4.0f} dB | DOA RMSE={r['doa_rmse_deg']:.3f} deg | "
            f"Dist RMSE={r['dist_pos_rmse_m']:.3f} m | Cen RMSE={r['centralized_pos_rmse_m']:.3f} m | "
            f"Gap={r['max_consensus_gap_m']:.2e} m"
        )

    # 4. Stage-2 interface readiness check
    stage2_check = _run_stage2_readiness_check(
        config, field, topology, uav_model, wave_model=args.wave_model
    )
    print("\n--- Stage-2 Reserved Interface Readiness Check (0.2-0.4 m/s drift) ---")
    for key, val in stage2_check.items():
        print(f"  {key}: {val}")

    # 5. Figures
    mid_frame = config.num_frames // 2
    plot_topology_and_geometry(field, topology, traj_res, fig_dir / "fig1_topology_and_geometry.png")
    plot_2d_music_spectra(
        field,
        traj_res,
        mid_frame,
        np.random.default_rng(config.seed + 3000),
        config,
        fig_dir / "fig2_2d_music_spectra.png",
        wave_model=args.wave_model,
    )
    plot_consensus_convergence(
        traj_res, topology, mid_frame, fig_dir / "fig3_consensus_convergence.png"
    )
    plot_trajectory_and_errors(field, traj_res, fig_dir / "fig4_trajectory_and_errors.png")
    plot_mc_sweeps(snr_rows, snap_rows, fig_dir / "fig5_mc_sweeps.png")
    plot_beampattern(field, traj_res, mid_frame, fig_dir / "fig_1_beampattern.png")
    plot_consensus_localization_error(
        field,
        topology,
        traj_res,
        config,
        mid_frame,
        args.mc_trials,
        fig_dir / "fig_2_consensus_localization_error.png",
        wave_model=args.wave_model,
    )
    plot_nearfield_array(field, topology, traj_res, mid_frame, fig_dir / "fig_3_nearfield_array.png")

    elapsed_s = time.perf_counter() - t_start
    summary_payload = {
        "wave_model": args.wave_model,
        "master_strategy": args.master_strategy,
        "master_selection_metrics": {
            "elected_original_indices": list(master_metrics["elected_original_indices"]),
            "mean_centroid_offset_m": master_metrics["mean_centroid_offset_m"],
            "mean_max_star_dist_m": master_metrics["mean_max_star_dist_m"],
            "total_star_energy_m2": master_metrics["total_star_energy_m2"],
            "mean_inter_master_dist_m": master_metrics["mean_inter_master_dist_m"],
            "min_connected_rc_m": master_metrics["min_connected_rc_m"],
            "spectral_gap_rho": master_metrics["spectral_gap_rho"],
        },
        "mc_trials": int(args.mc_trials),
        "stage1_trajectory_summary": traj_res.summary,
        "topology": {
            "num_nodes": topology.num_nodes,
            "num_subarrays": topology.num_subarrays,
            "elements_per_subarray": topology.elements_per_subarray,
            "master_degrees": topology.master_degrees.tolist(),
            "mh_weights": topology.mh_weights.tolist(),
            "spectral_gap_rho": topology.spectral_gap_rho,
        },
        "subarrays": [
            {
                "index": sa.index,
                "aperture_m": sa.aperture_m,
                "min_spacing_m": sa.min_spacing_m,
                "aspect_ratio": sa.aspect_ratio,
                "rayleigh_distance_m": field.rayleigh_distance(sa.index),
            }
            for sa in field.subarrays
        ],
        "snr_sweep": snr_rows,
        "snapshot_sweep": snap_rows,
        "stage2_interface_readiness": stage2_check,
        "elapsed_s": elapsed_s,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved results and 8 figures to: {out_dir} (elapsed {elapsed_s:.2f} s)")


if __name__ == "__main__":
    main()
