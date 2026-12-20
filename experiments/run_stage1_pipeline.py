"""Stage-1 closed-loop experiment: Synchronization -> 2D-MUSIC & Consensus -> Coherent UAV Jamming."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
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
    BuoyFieldModel,
    JammingConfig,
    LinearDriftModel,
    OracleCalibration,
    SimulationConfig,
    Stage1PipelineConfig,
    StaticInitialCalibration,
    SyncPipelineConfig,
    build_stage1_pipeline_system,
    run_stage1_baseline_comparison,
    run_stage1_closed_loop,
    run_stage1_snr_sweeps,
)
from distributed_uav.viz_stage1_pipeline import (  # noqa: E402
    plot_end2end_trajectory_and_jamming,
    plot_jamming_beamfocusing_maps,
    plot_pipeline_snr_sweeps,
    plot_sync_tree_and_holdover,
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_stage2_drift_couple_check(
    pipeline_cfg: Stage1PipelineConfig,
    field_stage1: BuoyFieldModel,
    topology,
    uav_model,
) -> dict:
    """Verify buoy drift couples into Sync, MUSIC, and Jamming, and Oracle restores performance."""
    rng_d = np.random.default_rng(pipeline_cfg.sim_config.seed + 9000)
    velocities = []
    for sa in field_stage1.subarrays:
        m_k = sa.initial_positions.shape[0]
        ang = rng_d.uniform(0.0, 2.0 * np.pi, size=m_k)
        spd = rng_d.uniform(0.2, 0.4, size=m_k)
        velocities.append(np.column_stack([spd * np.cos(ang), spd * np.sin(ang), np.zeros(m_k)]))

    drift_model = LinearDriftModel(velocities)
    field_uncal = BuoyFieldModel(
        subarrays=field_stage1.subarrays,
        wavelength=field_stage1.wavelength,
        drift_model=drift_model,
        calibration=StaticInitialCalibration(field_stage1.subarrays),
    )
    res_uncal = run_stage1_closed_loop(
        pipeline_cfg=pipeline_cfg,
        field=field_uncal,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(pipeline_cfg.sim_config.seed + 9100),
        record_consensus_history=False,
    )

    field_oracle = BuoyFieldModel(
        subarrays=field_stage1.subarrays,
        wavelength=field_stage1.wavelength,
        drift_model=drift_model,
        calibration=None,
    )
    field_oracle.set_calibration(OracleCalibration(field_oracle))
    res_oracle = run_stage1_closed_loop(
        pipeline_cfg=pipeline_cfg,
        field=field_oracle,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(pipeline_cfg.sim_config.seed + 9100),
        record_consensus_history=False,
    )

    return {
        "uncalibrated": res_uncal.summary,
        "oracle_calibrated": res_oracle.summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage-1 End-to-End Pipeline: Sync -> MUSIC & Consensus -> UAV Jamming."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON file.",
    )
    parser.add_argument("--mc-trials", type=int, default=15, help="MC trials per SNR sweep point.")
    parser.add_argument(
        "--wave-model",
        type=str,
        choices=["exact_spherical", "plane_wave"],
        default="exact_spherical",
        help="Forward signal propagation model.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    sim_cfg = SimulationConfig.load_json(args.config)
    if args.seed is not None:
        sim_cfg = replace(sim_cfg, seed=int(args.seed))

    pipeline_cfg = Stage1PipelineConfig(
        sim_config=sim_cfg,
        sync_config=SyncPipelineConfig(sync_mode="decentralized_consensus_ml"),
        jamming_config=JammingConfig(),
        wave_model=args.wave_model,
        master_strategy="centroid_nearest",
        use_centroid_reference=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / f"stage1_pipeline_{timestamp}"
    )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg.save_json(out_dir / "config.json")

    field, topology, uav_model, master_metrics = build_stage1_pipeline_system(pipeline_cfg)
    print("=== Stage-1 Closed-Loop: Sync -> 2D-MUSIC & Consensus -> Near-Field Jamming ===")
    print(
        f"N={topology.num_nodes} (K={topology.num_subarrays}xM={topology.elements_per_subarray}), "
        f"fc={sim_cfg.carrier_freq_hz/1e6:.1f} MHz, wave={pipeline_cfg.wave_model}, "
        f"master_strategy={pipeline_cfg.master_strategy}, centroid_ref={pipeline_cfg.use_centroid_reference}"
    )
    print(
        f"Master election: {list(master_metrics['elected_original_indices'])}, "
        f"centroid_offset={master_metrics['mean_centroid_offset_m']:.2f} m"
    )

    # 1. Trajectory baseline comparison across all 5 schemes
    comparison_map = run_stage1_baseline_comparison(
        pipeline_cfg, field=field, topology=topology, uav_model=uav_model
    )
    scheme_rows = []
    print("\n--- 31-Frame Closed-Loop Comparison ---")
    for mode, res in comparison_map.items():
        s = res.summary
        scheme_rows.append(s)
        print(
            f"  {mode:14s} | sync_eff={s['sync_mean_efficiency']:.3f} | "
            f"DOA={s['doa_rmse_deg']:.3f} deg | Pos={s['dist_pos_rmse_m']:.3f} m | "
            f"JamGain={s['mean_jamming_gain_db']:.2f} dB (Oracle {s['mean_oracle_gain_db']:.2f} dB, "
            f"eff={s['mean_jamming_efficiency']*100:.1f}%)"
        )
    _write_csv(out_dir / "scheme_comparison.csv", list(scheme_rows[0].keys()), scheme_rows)

    # 2. SNR & Sync-SNR sweeps
    uav_snr_rows, sync_snr_rows = run_stage1_snr_sweeps(
        pipeline_cfg=pipeline_cfg,
        num_trials=args.mc_trials,
    )
    _write_csv(out_dir / "uav_snr_sweep.csv", list(uav_snr_rows[0].keys()), uav_snr_rows)
    _write_csv(out_dir / "sync_snr_sweep.csv", list(sync_snr_rows[0].keys()), sync_snr_rows)

    # 3. Stage-2 drift coupling check
    stage2_check = _run_stage2_drift_couple_check(pipeline_cfg, field, topology, uav_model)
    print("\n--- Stage-2 Drift Coupling Check (0.2-0.4 m/s) ---")
    print(
        f"  Uncalibrated : Pos={stage2_check['uncalibrated']['dist_pos_rmse_m']:.2f} m, "
        f"JamGain={stage2_check['uncalibrated']['mean_jamming_gain_db']:.2f} dB"
    )
    print(
        f"  Oracle Calib.: Pos={stage2_check['oracle_calibrated']['dist_pos_rmse_m']:.3f} m, "
        f"JamGain={stage2_check['oracle_calibrated']['mean_jamming_gain_db']:.2f} dB"
    )

    # 4. Generate 4 figures
    mid_frame = sim_cfg.num_frames // 2
    plot_sync_tree_and_holdover(
        field, topology, comparison_map, mid_frame, fig_dir / "fig_p1_sync_tree_and_holdover.png"
    )
    plot_end2end_trajectory_and_jamming(
        field, comparison_map, fig_dir / "fig_p2_end2end_localization_and_jamming.png"
    )
    plot_jamming_beamfocusing_maps(
        field, comparison_map, mid_frame, fig_dir / "fig_p3_jamming_beamfocusing_map.png"
    )
    plot_pipeline_snr_sweeps(
        uav_snr_rows, sync_snr_rows, fig_dir / "fig_p4_snr_and_sync_sensitivity.png"
    )

    elapsed_s = time.perf_counter() - t_start
    payload = {
        "master_metrics": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in master_metrics.items()
        },
        "scheme_comparison": {m: res.summary for m, res in comparison_map.items()},
        "uav_snr_sweep": uav_snr_rows,
        "sync_snr_sweep": sync_snr_rows,
        "stage2_drift_couple_check": stage2_check,
        "elapsed_s": elapsed_s,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved pipeline results and 4 figures to: {out_dir} (elapsed {elapsed_s:.2f} s)")


if __name__ == "__main__":
    main()
