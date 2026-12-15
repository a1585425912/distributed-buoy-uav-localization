"""Run VHF-band, K/M/N sensitivity sweeps and buoy-drift impact experiments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from distributed_uav import (  # noqa: E402
    SimulationConfig,
    build_stage1_system,
    run_drift_impact_analysis,
    run_elements_per_subarray_sweep,
    run_fixed_total_nodes_tradeoff,
    run_subarray_count_sweep,
    run_vhf_frequency_sweep,
)
from distributed_uav.viz_sensitivity import (  # noqa: E402
    plot_drift_beampattern_change,
    plot_drift_consensus_error_change,
    plot_drift_nearfield_array_change,
    plot_node_subarray_sensitivity,
    plot_vhf_band_sensitivity,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run VHF-band, K/M/N sensitivity sweeps and buoy-drift impact analysis."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON.",
    )
    parser.add_argument("--mc-trials", type=int, default=15, help="Monte Carlo trials per sweep point.")
    parser.add_argument("--output-dir", type=str, default=None, help="Optional output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = SimulationConfig.load_json(args.config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / f"sensitivity_and_drift_{timestamp}"
    )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    base_field, _, uav_model = build_stage1_system(config)
    uav_mid = uav_model.position(config.num_frames // 2, config.frame_interval_s)

    print("=== 1. Full VHF Band Sensitivity (30-300 MHz) ===")
    vhf_rows = run_vhf_frequency_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "vhf_sweep.csv", vhf_rows)
    for r in vhf_rows:
        print(
            f"  fc={r['freq_mhz']:5.0f} MHz | D/lam={r['mean_aperture_lambda']:5.2f} | "
            f"R/R_ray={r['min_rayleigh_ratio']:5.2f} | DOA={r['doa_rmse_pw_deg']:.3f} deg | "
            f"3D RMSE(PW/Exact)={r['pos_rmse_pw_m']:.3f}/{r['pos_rmse_exact_m']:.3f} m | "
            f"HPBW={r['mean_hpbw_deg']:.1f} deg | PSL={r['mean_psl_db']:.1f} dB"
        )

    print("\n=== 2. Subarray Count K Sweep (fixed M=8) ===")
    k_rows = run_subarray_count_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "subarray_count_sweep.csv", k_rows)
    for r in k_rows:
        print(
            f"  K={r['K']} (N={r['N']:2d}) | rho={r['spectral_gap_rho']:.3f} | "
            f"iters(1e-4)={r['iters_to_1e4_m']:.1f} | DOA={r['doa_rmse_deg']:.3f} deg | "
            f"3D RMSE={r['dist_pos_rmse_m']:.3f} m"
        )

    print("\n=== 3. Elements per Subarray M Sweep (fixed K=4) ===")
    m_rows = run_elements_per_subarray_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "elements_sweep.csv", m_rows)
    for r in m_rows:
        print(
            f"  M={r['M']:2d} (N={r['N']:2d}) | DOA={r['doa_rmse_deg']:.3f} deg | "
            f"3D RMSE={r['dist_pos_rmse_m']:.3f} m | HPBW={r['mean_hpbw_deg']:.1f} deg | "
            f"PSL={r['mean_psl_db']:.1f} dB"
        )

    print("\n=== 4. Fixed Total Buoy Budget N=(K*M) Trade-off ===")
    tradeoff_rows = run_fixed_total_nodes_tradeoff(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "fixed_n_tradeoff.csv", tradeoff_rows)
    for r in tradeoff_rows:
        print(
            f"  N={r['N']:2d} ({r['K']}x{r['M']:2d}) | DOA={r['doa_rmse_deg']:.3f} deg | "
            f"3D RMSE={r['dist_pos_rmse_m']:.3f} m | PSL={r['mean_psl_db']:.1f} dB | "
            f"rho={r['spectral_gap_rho']:.3f}"
        )

    print("\n=== 5. Buoy Drift Impact & Interface 2/3 Ablation ===")
    drift_analysis = run_drift_impact_analysis(config)
    _write_csv(out_dir / "drift_speed_sweep.csv", drift_analysis["speed_rows"])
    for r in drift_analysis["speed_rows"]:
        print(
            f"  v_b={r['drift_speed_mps']:.1f} m/s | DOA RMSE={r['doa_rmse_deg']:.3f} deg | "
            f"3D RMSE={r['dist_pos_rmse_m']:.3f} m | intra_RMS={r['final_intra_rms_m']:.2f} m "
            f"({r['final_intra_rms_lambda']:.2f} lam)"
        )

    ablation_summary = {
        name: {
            "dist_pos_rmse_m": pack["traj"].summary["dist_pos_rmse_m"],
            "doa_rmse_deg": pack["traj"].summary["doa_rmse_deg"],
        }
        for name, pack in drift_analysis["ablations"].items()
    }
    print("\n--- Ablation at v_b = 0.3 m/s ---")
    for name, metrics in ablation_summary.items():
        print(
            f"  {name:16s} | 3D RMSE={metrics['dist_pos_rmse_m']:7.3f} m | "
            f"DOA RMSE={metrics['doa_rmse_deg']:.3f} deg"
        )

    # Generate all 5 figures
    plot_vhf_band_sensitivity(
        base_field, vhf_rows, uav_mid, fig_dir / "fig_s1_vhf_band_sensitivity.png"
    )
    plot_node_subarray_sensitivity(
        k_rows, m_rows, tradeoff_rows, fig_dir / "fig_s2_node_subarray_sensitivity.png"
    )
    plot_drift_beampattern_change(drift_analysis, fig_dir / "fig_d1_drift_beampattern_change.png")
    plot_drift_consensus_error_change(
        drift_analysis, fig_dir / "fig_d2_drift_consensus_error_change.png"
    )
    plot_drift_nearfield_array_change(
        drift_analysis, frame_idx=10, save_path=fig_dir / "fig_d3_drift_nearfield_array_change.png"
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "vhf_sweep": vhf_rows,
        "subarray_count_sweep": k_rows,
        "elements_per_subarray_sweep": m_rows,
        "fixed_n_tradeoff": tradeoff_rows,
        "drift_speed_sweep": drift_analysis["speed_rows"],
        "drift_ablation_0p3mps": ablation_summary,
        "elapsed_s": elapsed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all CSVs, summary.json, and 5 figures to: {out_dir} (elapsed {elapsed:.2f} s)")


if __name__ == "__main__":
    main()
