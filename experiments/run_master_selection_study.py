"""Run subarray master-node selection strategy comparison study."""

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
    run_master_strategy_comparison,
)
from distributed_uav.viz_master_selection import (  # noqa: E402
    plot_master_strategy_comparison,
    plot_master_vhf_and_rotation,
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
    parser = argparse.ArgumentParser(description="Compare subarray master selection strategies.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON.",
    )
    parser.add_argument("--mc-trials", type=int, default=15, help="MC trials per geometry seed.")
    parser.add_argument("--geom-seeds", type=int, default=4, help="Number of subarray geometry seeds.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = SimulationConfig.load_json(args.config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / f"master_selection_{timestamp}"
    )
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    res = run_master_strategy_comparison(
        base_config=config,
        num_trials=args.mc_trials,
        num_geom_seeds=args.geom_seeds,
    )

    _write_csv(out_dir / "strategy_summary.csv", res["strategy_rows"])
    _write_csv(out_dir / "vhf_master_compare.csv", res["vhf_rows"])
    _write_csv(out_dir / "rotation_holdover.csv", res["rotation_rows"])

    print("=== 1. Master Selection Strategy Comparison (fc=150 MHz, 4x8 Buoys) ===")
    for r in res["strategy_rows"]:
        print(
            f"  {r['strategy']:18s} | PW RMSE={r['pos_rmse_pw_m']:.3f}m | "
            f"Exact RMSE={r['pos_rmse_exact_m']:.3f}m (DOA={r['doa_rmse_exact_deg']:.3f}deg) | "
            f"XL Gain(Exact)={r['xl_gain_exact_db']:5.2f}dB (eta={r['eta_exact']:.3f}) | "
            f"CenOff={r['mean_centroid_offset_m']:.2f}m | StarE={r['total_star_energy_m2']:5.1f}m^2 | "
            f"MinRc={r['min_connected_rc_m']:.1f}m"
        )

    print("\n=== 2. Exact Spherical-Wave Performance Across VHF Band ===")
    for r in res["vhf_rows"]:
        print(
            f"  fc={r['freq_mhz']:5.0f} MHz | {r['strategy']:16s} | "
            f"Exact 3D RMSE={r['pos_rmse_exact_m']:.3f} m | "
            f"XL Gain={r['xl_gain_exact_db']:5.2f} dB (eta={r['eta_exact']:.3f})"
        )

    print("\n=== 3. Eddy Rotation Holdover (0 -> 15 deg) ===")
    for r in res["rotation_rows"]:
        if r["rotation_deg"] in (0.0, 6.0, 10.0, 15.0):
            print(
                f"  rot={r['rotation_deg']:4.0f} deg | {r['strategy']:18s} | "
                f"3D RMSE={r['pos_rmse_m']:6.2f} m | XL Gain={r['xl_gain_db']:6.2f} dB"
            )

    plot_master_strategy_comparison(res, fig_dir / "fig_m1_master_strategy_comparison.png")
    plot_master_vhf_and_rotation(res, fig_dir / "fig_m2_master_vhf_and_rotation_robustness.png")

    elapsed = time.perf_counter() - t0
    summary = {
        "uav_eval_pos": res["uav_eval_pos"].tolist(),
        "default_elected_indices": {k: list(v) for k, v in res["default_elected_indices"].items()},
        "strategy_rows": res["strategy_rows"],
        "vhf_rows": res["vhf_rows"],
        "rotation_rows": res["rotation_rows"],
        "elapsed_s": elapsed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved CSVs, summary.json, and 2 figures to: {out_dir} (elapsed {elapsed:.2f} s)")


if __name__ == "__main__":
    main()
