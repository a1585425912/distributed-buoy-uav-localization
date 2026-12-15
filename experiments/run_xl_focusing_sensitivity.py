"""Run global XL-MIMO near-field beamfocusing sensitivity sweeps across VHF, K, M, N, and drift."""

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
    run_xl_drift_focusing_sweep,
    run_xl_fixed_n_focusing_tradeoff,
    run_xl_k_focusing_sweep,
    run_xl_m_focusing_sweep,
    run_xl_vhf_focusing_sweep,
)
from distributed_uav.viz_xl_focusing import (  # noqa: E402
    plot_xl_drift_and_factor_ranking,
    plot_xl_km_n_focusing,
    plot_xl_vhf_focusing,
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
    parser = argparse.ArgumentParser(description="Run global XL-MIMO near-field focusing sensitivity.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON.",
    )
    parser.add_argument("--mc-trials", type=int, default=12, help="Monte Carlo trials per sweep point.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = SimulationConfig.load_json(args.config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / f"xl_focusing_sensitivity_{timestamp}"
    )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    base_field, _, uav_model = build_stage1_system(config)
    uav_offcenter = uav_model.position(22, config.frame_interval_s)

    print("=== 1. XL-MIMO Near-Field Focusing Across VHF (30-300 MHz) ===")
    vhf_rows = run_xl_vhf_focusing_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "xl_vhf_sweep.csv", vhf_rows)
    for r in vhf_rows:
        print(
            f"  fc={r['freq_mhz']:5.0f} MHz | Ideal={r['ideal_gain_db']:.2f} dB | "
            f"Eff(PW/Exact)={r['eff_gain_pw_db']:.2f}/{r['eff_gain_exact_db']:.2f} dB | "
            f"eta(PW/Exact)={r['eta_pw']:.3f}/{r['eta_exact']:.3f} | "
            f"dx={r['spot_width_x_3db_m']:.2f} m | dz={r['depth_of_focus_z_3db_m']:.2f} m"
        )

    print("\n=== 2. XL-MIMO Focusing vs Subarray Count K (fixed M=8) ===")
    k_rows = run_xl_k_focusing_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "xl_k_sweep.csv", k_rows)
    for r in k_rows:
        print(
            f"  K={r['K']} (N={r['N']:2d}) | Ideal={r['ideal_gain_db']:.2f} dB | "
            f"Eff={r['eff_gain_db']:.2f} dB (eta={r['eta_focus']:.3f}) | "
            f"MeanSL={r['nf_mean_sidelobe_db']:.2f} dB | PeakSL={r['nf_peak_sidelobe_db']:.2f} dB"
        )

    print("\n=== 3. XL-MIMO Focusing vs Elements per Subarray M (>=4, fixed K=4) ===")
    m_rows = run_xl_m_focusing_sweep(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "xl_m_sweep.csv", m_rows)
    for r in m_rows:
        print(
            f"  M={r['M']:2d} (N={r['N']:2d}) | Ideal={r['ideal_gain_db']:.2f} dB | "
            f"Eff={r['eff_gain_db']:.2f} dB (eta={r['eta_focus']:.3f}) | "
            f"MeanSL={r['nf_mean_sidelobe_db']:.2f} dB"
        )

    print("\n=== 4. Fixed Total Buoys N=(K*M) XL-MIMO Trade-off ===")
    tradeoff_rows = run_xl_fixed_n_focusing_tradeoff(config, num_trials=args.mc_trials)
    _write_csv(out_dir / "xl_fixed_n_tradeoff.csv", tradeoff_rows)
    for r in tradeoff_rows:
        print(
            f"  N={r['N']:2d} ({r['K']}x{r['M']:2d}) | Eff={r['eff_gain_db']:5.2f} / {r['ideal_gain_db']:.2f} dB | "
            f"eta={r['eta_focus']:.3f} | MeanSL={r['nf_mean_sidelobe_db']:.2f} dB"
        )

    print("\n=== 5. XL-MIMO Focusing Under Buoy Drift & Interface 2/3 Ablation ===")
    drift_xl = run_xl_drift_focusing_sweep(config)
    _write_csv(out_dir / "xl_drift_sweep.csv", drift_xl["speed_xl_rows"])
    for r in drift_xl["speed_xl_rows"]:
        print(
            f"  v_b={r['drift_speed_mps']:.1f} m/s | Mean Eff Gain={r['mean_eff_gain_db']:6.2f} dB | "
            f"Mean eta={r['mean_eta']:.3f} | Final Gain={r['final_eff_gain_db']:6.2f} dB"
        )

    abl_xl_summary = {
        name: {
            "mean_eff_gain_db": pack["mean_eff_gain_db"],
            "mean_eta": pack["mean_eta"],
            "final_eff_gain_db": pack["final_eff_gain_db"],
        }
        for name, pack in drift_xl["ablation_xl"].items()
    }
    print("\n--- Ablation at v_b = 0.3 m/s (XL-MIMO Coherent Gain) ---")
    for name, metrics in abl_xl_summary.items():
        print(
            f"  {name:16s} | Mean Eff Gain={metrics['mean_eff_gain_db']:6.2f} dB | "
            f"Mean eta={metrics['mean_eta']:.3f} | Final={metrics['final_eff_gain_db']:6.2f} dB"
        )

    plot_xl_vhf_focusing(
        base_field, vhf_rows, uav_offcenter, fig_dir / "fig_xl1_vhf_nearfield_focusing.png"
    )
    plot_xl_km_n_focusing(
        config,
        k_rows,
        m_rows,
        tradeoff_rows,
        uav_offcenter,
        fig_dir / "fig_xl2_km_n_nearfield_focusing.png",
    )
    plot_xl_drift_and_factor_ranking(
        drift_xl,
        vhf_rows,
        k_rows,
        m_rows,
        uav_offcenter,
        fig_dir / "fig_xl3_drift_and_factor_ranking.png",
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "uav_eval_pos": uav_offcenter.tolist(),
        "xl_vhf_sweep": vhf_rows,
        "xl_k_sweep": k_rows,
        "xl_m_sweep": m_rows,
        "xl_fixed_n_tradeoff": tradeoff_rows,
        "xl_drift_sweep": drift_xl["speed_xl_rows"],
        "xl_drift_ablation_0p3mps": abl_xl_summary,
        "elapsed_s": elapsed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved XL-MIMO CSVs, summary.json, and 3 figures to: {out_dir} (elapsed {elapsed:.2f} s)")


if __name__ == "__main__":
    main()
