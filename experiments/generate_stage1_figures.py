"""Generate the three requested Stage-1 figures:
1. Subarray Beampattern (fig_1_beampattern.png)
2. Consensus Iterative Localization Error (fig_2_consensus_localization_error.png)
3. Formed Distributed Near-Field Array & Beamfocusing (fig_3_nearfield_array.png)
"""

from __future__ import annotations

import argparse
from datetime import datetime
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
    run_trajectory_simulation,
)
from distributed_uav.viz import (  # noqa: E402
    plot_beampattern,
    plot_consensus_localization_error,
    plot_nearfield_array,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 3 requested Stage-1 figures.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "stage1_static.json"),
        help="Path to SimulationConfig JSON file.",
    )
    parser.add_argument("--frame-idx", type=int, default=15, help="Reference frame index.")
    parser.add_argument("--mc-trials", type=int, default=20, help="MC trials for consensus error curves.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    config = SimulationConfig.load_json(args.config)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "results" / f"stage1_figures_{timestamp}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    field, topology, uav_model = build_stage1_system(config)
    traj_res = run_trajectory_simulation(config, field=field, topology=topology, uav_model=uav_model)

    p1 = out_dir / "fig_1_beampattern.png"
    p2 = out_dir / "fig_2_consensus_localization_error.png"
    p3 = out_dir / "fig_3_nearfield_array.png"

    plot_beampattern(field, traj_res, args.frame_idx, p1)
    plot_consensus_localization_error(
        field, topology, traj_res, config, args.frame_idx, args.mc_trials, p2
    )
    plot_nearfield_array(field, topology, traj_res, args.frame_idx, p3)

    elapsed = time.perf_counter() - t0
    print(f"Generated 3 figures in {out_dir} ({elapsed:.2f} s):")
    print(f"  1) {p1}")
    print(f"  2) {p2}")
    print(f"  3) {p3}")


if __name__ == "__main__":
    main()
