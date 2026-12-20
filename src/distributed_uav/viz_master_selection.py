"""Visualizations comparing subarray master-node selection strategies."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


_SHORT_LABELS = {
    "current_edge": "Current\nEdge",
    "random": "Random",
    "centroid_nearest": "Centroid\nNearest",
    "minimax_radius": "Minimax\nRadius",
    "max_inter_baseline": "Max Inter\nBaseline",
    "min_inter_comm": "Min Inter\nComm",
    "composite_comm": "Composite\nComm",
    "virtual_centroid": "Virtual\nCentroid",
}


def plot_master_strategy_comparison(study_res: dict, save_path: str | Path) -> None:
    """Plot Subarray 0 elected buoys, PW vs Exact 3D RMSE, XL-MIMO gain, and star-link cost."""
    out = _ensure_parent(save_path)
    rows = study_res["strategy_rows"]
    field = study_res["default_field"]
    elected = study_res["default_elected_indices"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), dpi=160)

    # (a) Subarray 0 physical buoy layout & elected nodes
    ax_a = axes[0, 0]
    pos0 = field.subarrays[0].initial_positions[:, :2]
    cen0 = np.mean(pos0, axis=0)
    ax_a.scatter(pos0[:, 0], pos0[:, 1], s=75, color="#cccccc", edgecolors="black", linewidths=0.8, zorder=2, label="Buoys (Subarray 0)")
    for i, (px, py) in enumerate(pos0):
        ax_a.annotate(f"#{i}", (px, py), textcoords="offset points", xytext=(5, 4), fontsize=7.5, color="#444444")

    ax_a.scatter(cen0[0], cen0[1], s=140, marker="*", color="#ffdd00", edgecolors="black", linewidths=0.9, zorder=6, label="Virtual Centroid")

    strat_markers = {
        "current_edge": ("s", "#d62728", 130, "Current Edge (#0)"),
        "centroid_nearest": ("o", "#2ca02c", 130, "Centroid Nearest"),
        "minimax_radius": ("D", "#1f77b4", 105, "Minimax Radius"),
        "max_inter_baseline": ("^", "#9467bd", 125, "Max Inter Baseline"),
        "min_inter_comm": ("v", "#ff7f0e", 125, "Min Inter Comm"),
    }
    for strat, (mk, col, sz, lbl) in strat_markers.items():
        idx = elected[strat][0]
        ax_a.scatter(
            pos0[idx, 0],
            pos0[idx, 1],
            s=sz,
            marker=mk,
            facecolors="none",
            edgecolors=col,
            linewidths=2.0,
            zorder=5,
            label=f"{lbl} (#{idx})",
        )
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel("X (m)")
    ax_a.set_ylabel("Y (m)")
    ax_a.set_title("(a) Elected Master Buoy on Subarray 0 (seed=42)")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="best", fontsize=7.3, framealpha=0.9)

    # (b) Plane-Wave vs Exact Spherical-Wave 3D RMSE across strategies
    ax_b = axes[0, 1]
    x_idx = np.arange(len(rows))
    width = 0.36
    pw_rmses = [r["pos_rmse_pw_m"] for r in rows]
    ex_rmses = [r["pos_rmse_exact_m"] for r in rows]
    b1 = ax_b.bar(x_idx - 0.5 * width, pw_rmses, width, color="#4c78a8", edgecolor="black", linewidth=0.6, label="Plane-Wave Model")
    b2 = ax_b.bar(x_idx + 0.5 * width, ex_rmses, width, color="#e45756", edgecolor="black", linewidth=0.6, label="Exact Spherical Physics")
    for bar, val in zip(b2, ex_rmses):
        ax_b.text(bar.get_x() + 0.5 * bar.get_width(), val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([_SHORT_LABELS[r["strategy"]] for r in rows], fontsize=8)
    ax_b.set_ylabel("3D Localization RMSE (m)")
    ax_b.set_ylim(0.0, max(ex_rmses) * 1.22)
    ax_b.set_title("(b) 3D Localization RMSE: Plane-Wave vs Exact Spherical Physics")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=8)

    # (c) Exact Spherical-Wave XL-MIMO Coherent Focusing Gain (dB)
    ax_c = axes[1, 0]
    xl_gains = [r["xl_gain_exact_db"] for r in rows]
    etas = [r["eta_exact"] for r in rows]
    ideal_db = float(10.0 * np.log10(field.num_elements_total))
    cols_c = ["#d62728" if r["strategy"] in ("current_edge", "max_inter_baseline") else "#2ca02c" if r["strategy"] in ("centroid_nearest", "minimax_radius", "virtual_centroid") else "#ff7f0e" for r in rows]
    bars_c = ax_c.bar(x_idx, xl_gains, color=cols_c, edgecolor="black", linewidth=0.7)
    ax_c.axhline(ideal_db, color="black", linestyle="--", linewidth=1.5, label=f"Ideal Ceiling ({ideal_db:.2f} dB)")
    for bar, g_val, eta in zip(bars_c, xl_gains, etas):
        ax_c.text(
            bar.get_x() + 0.5 * bar.get_width(),
            max(g_val, 0.5) + 0.35,
            f"{g_val:.1f} dB\n(eta={eta:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels([_SHORT_LABELS[r["strategy"]] for r in rows], fontsize=8)
    ax_c.set_ylabel("Exact XL-MIMO Coherent Gain (dB)")
    ax_c.set_ylim(0.0, ideal_db + 3.8)
    ax_c.set_title("(c) XL-MIMO Coherent Focusing Gain Under Exact Spherical Physics")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(loc="lower right", fontsize=8)

    # (d) Intra-subarray star-link energy & max radius across physical strategies
    ax_d = axes[1, 1]
    phys_rows = [r for r in rows if r["strategy"] != "virtual_centroid"]
    xp = np.arange(len(phys_rows))
    energies = [r["total_star_energy_m2"] for r in phys_rows]
    max_rads = [r["mean_max_star_dist_m"] for r in phys_rows]
    bars_d = ax_d.bar(xp, energies, color="#72b7b2", edgecolor="black", linewidth=0.7, label="Total Star Energy sum||Delta p||^2 (m^2)")
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([_SHORT_LABELS[r["strategy"]] for r in phys_rows], fontsize=8)
    ax_d.set_ylabel("Total Intra-Subarray Star Energy (m^2)", color="#2b7a78")
    ax_d.tick_params(axis="y", labelcolor="#2b7a78")
    ax_d.set_ylim(0.0, max(energies) * 1.22)
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax_d2 = ax_d.twinx()
    ln_rad = ax_d2.plot(xp, max_rads, "o-", color="#d62728", linewidth=1.8, label="Mean Max Slave-Master Dist (m)")
    ax_d2.set_ylabel("Mean Max Star Radius (m)", color="#d62728")
    ax_d2.tick_params(axis="y", labelcolor="#d62728")
    ax_d2.set_ylim(0.0, max(max_rads) * 1.25)
    ax_d.legend([bars_d, ln_rad[0]], ["Star Energy sum||Delta p||^2 (m^2)", "Mean Max Star Radius (m)"], loc="upper left", fontsize=7.8)
    ax_d.set_title("(d) Intra-Subarray Star-Link Energy & Max Communication Radius")

    fig.suptitle(
        "Comparison of Master-Node Selection Strategies (4x8 Buoys, fc=150 MHz, UAV at [56, 42, 180])",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_master_vhf_and_rotation(study_res: dict, save_path: str | Path) -> None:
    """Plot VHF exact spherical comparison, eddy rotation robustness, and Rc/centroid metrics."""
    out = _ensure_parent(save_path)
    vhf_rows = study_res["vhf_rows"]
    rot_rows = study_res["rotation_rows"]
    rows = study_res["strategy_rows"]
    ideal_db = float(10.0 * np.log10(study_res["default_field"].num_elements_total))

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.0), dpi=160)

    strat_styles = {
        "current_edge": ("o-", "#d62728", "Current Edge"),
        "centroid_nearest": ("s-", "#2ca02c", "Centroid Nearest"),
        "minimax_radius": ("D--", "#1f77b4", "Minimax Radius"),
        "virtual_centroid": ("*:", "#17becf", "Virtual Centroid"),
        "max_inter_baseline": ("^-.", "#9467bd", "Max Inter Baseline"),
    }

    # (a) Exact Spherical-Wave 3D RMSE vs VHF
    ax_a = axes[0, 0]
    for strat in ("current_edge", "centroid_nearest", "minimax_radius", "virtual_centroid"):
        sub = [r for r in vhf_rows if r["strategy"] == strat]
        fmt, col, lbl = strat_styles[strat]
        ax_a.plot([r["freq_mhz"] for r in sub], [r["pos_rmse_exact_m"] for r in sub], fmt, color=col, linewidth=1.8, label=lbl)
    ax_a.set_xlabel("Carrier Frequency fc (MHz)")
    ax_a.set_ylabel("Exact Spherical 3D RMSE (m)")
    ax_a.set_title("(a) Spherical-Wave Bias Reduction Across VHF Band")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper right", fontsize=8)

    # (b) Exact Spherical-Wave XL-MIMO Coherent Gain vs VHF
    ax_b = axes[0, 1]
    ax_b.axhline(ideal_db, color="black", linestyle=":", linewidth=1.5, label=f"Ideal Ceiling ({ideal_db:.2f} dB)")
    for strat in ("current_edge", "centroid_nearest", "minimax_radius", "virtual_centroid"):
        sub = [r for r in vhf_rows if r["strategy"] == strat]
        fmt, col, lbl = strat_styles[strat]
        ax_b.plot([r["freq_mhz"] for r in sub], [r["xl_gain_exact_db"] for r in sub], fmt, color=col, linewidth=1.8, label=lbl)
    ax_b.set_xlabel("Carrier Frequency fc (MHz)")
    ax_b.set_ylabel("Exact XL-MIMO Coherent Gain (dB)")
    ax_b.set_ylim(0.0, ideal_db + 1.8)
    ax_b.set_title("(b) XL-MIMO Focusing Gain Recovery Across VHF Band")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower left", fontsize=8)

    # (c) Eddy Rigid-Rotation Holdover: 3D Error vs Rotation Angle
    ax_c = axes[1, 0]
    for strat in ("current_edge", "centroid_nearest", "minimax_radius", "max_inter_baseline"):
        sub = [r for r in rot_rows if r["strategy"] == strat]
        fmt, col, lbl = strat_styles[strat]
        ax_c.semilogy([r["rotation_deg"] for r in sub], [r["pos_rmse_m"] for r in sub], fmt, color=col, linewidth=1.8, label=lbl)
    ax_c.set_xlabel("Rigid Subarray Eddy Rotation Angle (deg)")
    ax_c.set_ylabel("3D Localization RMSE (m, log scale)")
    ax_c.set_title("(c) Robustness to Uncalibrated Eddy Rotation Around Centroid")
    ax_c.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_c.legend(loc="lower right", fontsize=8)

    # (d) Min Connected Rc & Mean Centroid Offset across physical strategies
    ax_d = axes[1, 1]
    phys = [r for r in rows if r["strategy"] != "virtual_centroid"]
    xp = np.arange(len(phys))
    rcs = [r["min_connected_rc_m"] for r in phys]
    offs = [r["mean_centroid_offset_m"] for r in phys]
    bars_rc = ax_d.bar(xp, rcs, color="#4c78a8", edgecolor="black", linewidth=0.7, label="Min Connected Rc (m)")
    ax_d.set_xticks(xp)
    ax_d.set_xticklabels([_SHORT_LABELS[r["strategy"]] for r in phys], fontsize=8)
    ax_d.set_ylabel("Min Connected Rc (m)", color="#4c78a8")
    ax_d.tick_params(axis="y", labelcolor="#4c78a8")
    ax_d.set_ylim(min(rcs) - 10.0, max(rcs) + 8.0)
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax_d2 = ax_d.twinx()
    ln_off = ax_d2.plot(xp, offs, "s-", color="#d62728", linewidth=1.8, label="Mean Centroid Offset (m)")
    ax_d2.set_ylabel("Mean Master-to-Centroid Offset (m)", color="#d62728")
    ax_d2.tick_params(axis="y", labelcolor="#d62728")
    ax_d2.set_ylim(0.0, max(offs) * 1.25)
    ax_d.legend([bars_rc, ln_off[0]], ["Min Connected Rc (m)", "Mean Centroid Offset (m)"], loc="upper left", fontsize=8)
    ax_d.set_title("(d) Inter-Master Bottleneck Rc & Centroid Offset")

    fig.suptitle(
        "Master Selection Impact on VHF Spherical Bias, Eddy Rotation Holdover & Connectivity",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
