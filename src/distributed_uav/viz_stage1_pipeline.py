"""Visualization utilities for the Stage-1 Sync -> MUSIC/Consensus -> Jamming pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .geometry import BuoyFieldModel
from .jamming import compute_jamming_field_slice_xy, compute_jamming_field_slice_xz
from .stage1_pipeline import Stage1PipelineResult
from .topology import NetworkTopology


SCHEME_META = {
    "ideal": ("Oracle (Ideal Sync + Exact)", "#111111", "--", "none"),
    "decentralized_consensus_ml": ("Decentralized Consensus Sync (Proposed)", "#0072b2", "-", "o"),
    "two_tier_ml": ("Centralized Tree Sync (Benchmark)", "#9467bd", "--", "D"),
    "intra_only_ml": ("Intra-Subarray ML Sync Only", "#2ca02c", "-.", "s"),
    "phase_only": ("Phase-Only Sync (No CFO)", "#ff7f0e", ":", "^"),
    "unsynced": ("Unsynced Free-Running LOs", "#d62728", ":", "v"),
}


def _ensure_parent(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _pick_primary_key(comparison_map: dict[str, Stage1PipelineResult]) -> str:
    if "decentralized_consensus_ml" in comparison_map:
        return "decentralized_consensus_ml"
    if "two_tier_ml" in comparison_map:
        return "two_tier_ml"
    return next(iter(comparison_map.keys()))


def plot_sync_tree_and_holdover(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    comparison_map: dict[str, Stage1PipelineResult],
    frame_idx: int,
    save_path: str | Path,
) -> None:
    """Plot decentralized consensus topology & joint (Localization + CFO + Phase) convergence."""
    out = _ensure_parent(save_path)
    primary_key = _pick_primary_key(comparison_map)
    ref_res = comparison_map[primary_key]
    fr = ref_res.frames[frame_idx]
    k_count = field.num_subarrays
    dt = float(ref_res.config.sim_config.frame_interval_s)

    fig, (ax_topo, ax_conv) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=160)

    # Left: Rootless peer-to-peer decentralized consensus graph G_s + MH weights
    masters = np.vstack([field.true_master_position(k, frame_idx, dt) for k in range(k_count)])
    for i in range(k_count):
        for j in range(i + 1, k_count):
            if topology.master_adjacency[i, j]:
                ax_topo.annotate(
                    "",
                    xy=(masters[j, 0], masters[j, 1]),
                    xytext=(masters[i, 0], masters[i, 1]),
                    arrowprops={"arrowstyle": "<->", "color": "#0072b2", "lw": 2.0, "shrinkA": 9, "shrinkB": 9},
                    zorder=2,
                )
                mx = 0.5 * (masters[i, 0] + masters[j, 0])
                my = 0.5 * (masters[i, 1] + masters[j, 1])
                ax_topo.text(
                    mx,
                    my,
                    f"W={topology.mh_weights[i, j]:.2f}",
                    fontsize=8.2,
                    ha="center",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
                    zorder=3,
                )

    sub_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for k in range(k_count):
        pos_k = field.true_positions(k, frame_idx, dt)
        c = sub_colors[k % len(sub_colors)]
        for m in range(1, pos_k.shape[0]):
            ax_topo.plot([pos_k[0, 0], pos_k[m, 0]], [pos_k[0, 1], pos_k[m, 1]], color=c, lw=0.8, alpha=0.55)
        ax_topo.scatter(pos_k[1:, 0], pos_k[1:, 1], s=22, color=c, alpha=0.85, zorder=4)
        ax_topo.scatter(
            pos_k[0, 0],
            pos_k[0, 1],
            s=120,
            marker="^",
            color=c,
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
            label=f"Peer Master {k} (d={topology.master_degrees[k]})",
        )

    ax_topo.set_xlim(-250.0, 250.0)
    ax_topo.set_ylim(-250.0, 250.0)
    ax_topo.set_aspect("equal", adjustable="box")
    ax_topo.set_xlabel("X (m)")
    ax_topo.set_ylabel("Y (m)")
    ax_topo.set_title("(a) Rootless Decentralized Consensus Graph G_s (Loc + CFO + Phase)")
    ax_topo.grid(True, linestyle=":", alpha=0.5)
    ax_topo.legend(loc="center", fontsize=8, framealpha=0.92)

    # Right: Joint decentralized consensus convergence vs iteration tau
    sync_hist = fr.sync_result.sync_consensus_history
    loc_hist = fr.consensus_history
    if sync_hist is not None and loc_hist is not None:
        taus = sync_hist.iterations
        # Average across frames for smooth representative curves
        cfo_mean = np.mean([f_i.sync_result.sync_consensus_history.cfo_spread_hz for f_i in ref_res.frames], axis=0)
        phi_coh_mean = np.mean(
            [f_i.sync_result.sync_consensus_history.phase_coherence_efficiency for f_i in ref_res.frames], axis=0
        )
        pos_gaps = loc_hist.pos_gap_to_central
        valid_pos = np.isfinite(pos_gaps)

        l1 = ax_conv.semilogy(
            taus, np.maximum(cfo_mean, 1e-4), "o-", color="#0072b2", linewidth=1.8, markersize=4.5,
            label="CFO Consensus Spread (Hz)"
        )
        l2 = ax_conv.semilogy(
            loc_hist.iterations[valid_pos],
            np.maximum(pos_gaps[valid_pos], 1e-10),
            "s--",
            color="#2ca02c",
            linewidth=1.8,
            markersize=4.5,
            label="3D Localization Consensus Gap (m)",
        )
        ax_conv.set_xlabel("Decentralized MH Consensus Iteration tau")
        ax_conv.set_ylabel("CFO Spread (Hz) / 3D Gap (m)", color="#111111")
        ax_conv.grid(True, which="both", linestyle=":", alpha=0.5)

        ax_right = ax_conv.twinx()
        l3 = ax_right.plot(
            taus, phi_coh_mean, "^-", color="#d62728", linewidth=2.0, markersize=5,
            label="Phase Coherence Efficiency (right)"
        )
        ax_right.set_ylabel("Inter-Master Phase Coherence Efficiency", color="#d62728")
        ax_right.set_ylim(-0.02, 1.06)

        lines = l1 + l2 + l3
        labels = [ln.get_label() for ln in lines]
        ax_conv.legend(lines, labels, loc="center right", fontsize=7.8, framealpha=0.92)
        ax_conv.set_title("(b) Joint Decentralized Convergence on Shared MH Matrix W")

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_end2end_trajectory_and_jamming(
    field: BuoyFieldModel,
    comparison_map: dict[str, Stage1PipelineResult],
    save_path: str | Path,
) -> None:
    """Plot DOA error, 3D localization error, and UAV jamming gain along the 31-frame trajectory."""
    out = _ensure_parent(save_path)
    _ = field
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4), dpi=160)
    ax_doa, ax_pos, ax_jam, ax_bar = axes.ravel()

    times = np.array([fr.time_s for fr in next(iter(comparison_map.values())).frames], dtype=float)

    for mode, res in comparison_map.items():
        label, color, ls, marker = SCHEME_META.get(mode, (mode, "#555555", "-", "none"))
        doa_curve = np.array([float(np.sqrt(np.mean(fr.doa_errors_deg ** 2))) for fr in res.frames])
        pos_curve = np.array([float(np.sqrt(np.mean(fr.pos_errors_m ** 2))) for fr in res.frames])
        jam_curve = np.array([fr.jamming_result.jamming_gain_db for fr in res.frames])

        ax_doa.semilogy(times, np.maximum(doa_curve, 1e-3), color=color, linestyle=ls, linewidth=1.7, label=label)
        ax_pos.semilogy(times, np.maximum(pos_curve, 1e-2), color=color, linestyle=ls, linewidth=1.7, label=label)
        ax_jam.plot(
            times, jam_curve, color=color, linestyle=ls, marker=marker, markersize=3.5, linewidth=1.7, label=label
        )

    ax_doa.set_xlabel("Time (s)")
    ax_doa.set_ylabel("DOA RMSE (deg)")
    ax_doa.set_title("(a) Slot-2a Local 2D-MUSIC DOA Error Along Trajectory")
    ax_doa.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_doa.legend(loc="best", fontsize=7.2)

    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("3D Localization RMSE (m)")
    ax_pos.set_title("(b) Slot-2b Consensus 3D Localization Error Along Trajectory")
    ax_pos.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_pos.legend(loc="best", fontsize=7.2)

    ax_jam.axhline(0.0, color="#666666", linestyle=":", linewidth=1.2, label="Non-Coherent Single-Buoy Ref (0 dB)")
    ax_jam.set_xlabel("Time (s)")
    ax_jam.set_ylabel("Coherent Jamming Gain (dB)")
    ax_jam.set_title("(c) Slot-3 Near-Field UAV Jamming Gain Along Trajectory")
    ax_jam.grid(True, linestyle=":", alpha=0.5)
    ax_jam.legend(loc="lower right", fontsize=7.0)

    modes = list(comparison_map.keys())
    gains = [comparison_map[m].summary["mean_jamming_gain_db"] for m in modes]
    effs = [comparison_map[m].summary["mean_jamming_efficiency"] * 100.0 for m in modes]
    bar_colors = [SCHEME_META[m][1] for m in modes]
    name_map = {
        "ideal": "Oracle",
        "decentralized_consensus_ml": "Decentralized\nConsensus\n(Proposed)",
        "two_tier_ml": "Centralized\nTree\nBenchmark",
        "intra_only_ml": "Intra-Only\nML Sync",
        "phase_only": "Phase-Only\nSync",
        "unsynced": "Unsynced",
    }
    short_names = [name_map.get(m, m) for m in modes]
    x_idx = np.arange(len(modes))
    bars = ax_bar.bar(x_idx, gains, color=bar_colors, alpha=0.88, edgecolor="black", linewidth=0.7)
    ax_bar.axhline(0.0, color="black", linewidth=0.9)
    for bar, g_val, e_val in zip(bars, gains, effs):
        y_pos = g_val + 0.4 if g_val >= 0 else 0.4
        ax_bar.text(
            bar.get_x() + 0.5 * bar.get_width(),
            y_pos,
            f"{g_val:.2f} dB\n({e_val:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(short_names, fontsize=8.0)
    ax_bar.set_ylabel("Mean Coherent Jamming Gain (dB)")
    ax_bar.set_ylim(min(-3.0, min(gains) - 2.0), max(gains) + 3.4)
    ax_bar.set_title("(d) Mean UAV Jamming Gain & Coherent Efficiency")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "Stage-1 Closed-Loop: Intra-Subarray Sync -> 2D-MUSIC -> Joint Decentralized Consensus (Loc + Sync) -> Jamming",
        fontsize=12.0,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_jamming_beamfocusing_maps(
    field: BuoyFieldModel,
    comparison_map: dict[str, Stage1PipelineResult],
    frame_idx: int,
    save_path: str | Path,
) -> None:
    """Plot 3D spatial jamming power field around UAV for decentralized consensus vs baselines."""
    out = _ensure_parent(save_path)
    k_count = field.num_subarrays
    primary_key = _pick_primary_key(comparison_map)
    dt = float(comparison_map[primary_key].config.sim_config.frame_interval_s)
    true_all = np.stack([field.true_positions(k, frame_idx, dt) for k in range(k_count)], axis=0)

    fr_full = comparison_map[primary_key].frames[frame_idx]
    fr_intra = comparison_map["intra_only_ml"].frames[frame_idx]
    fr_phase = comparison_map["phase_only"].frames[frame_idx]
    uav_true = fr_full.uav_pos_true
    lam = field.wavelength
    p_tot = comparison_map[primary_key].config.jamming_config.total_tx_power_w
    vmax = fr_full.jamming_result.oracle_gain_db
    vmin = vmax - 22.0

    xs, ys, g_full_xy = compute_jamming_field_slice_xy(
        true_all, uav_true, fr_full.jamming_result.weights, fr_full.sync_result.jam_phase_err_rad, lam, p_tot
    )
    xs_z, zs, g_full_xz = compute_jamming_field_slice_xz(
        true_all, uav_true, fr_full.jamming_result.weights, fr_full.sync_result.jam_phase_err_rad, lam, p_tot
    )
    _, _, g_intra_xy = compute_jamming_field_slice_xy(
        true_all, uav_true, fr_intra.jamming_result.weights, fr_intra.sync_result.jam_phase_err_rad, lam, p_tot
    )
    _, _, g_phase_xy = compute_jamming_field_slice_xy(
        true_all, uav_true, fr_phase.jamming_result.weights, fr_phase.sync_result.jam_phase_err_rad, lam, p_tot
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=160)
    panels = [
        (axes[0, 0], xs, ys, g_full_xy, "X (m)", "Y (m)",
         f"(a) Decentralized Consensus XY Slice (Gain={fr_full.jamming_result.jamming_gain_db:.2f} dB)",
         uav_true[0], uav_true[1], np.mean(fr_full.pos_estimates, axis=0)[0], np.mean(fr_full.pos_estimates, axis=0)[1]),
        (axes[0, 1], xs_z, zs, g_full_xz, "X (m)", "Z / Altitude (m)",
         f"(b) Decentralized Consensus XZ Slice (eff={fr_full.jamming_result.coherent_efficiency*100:.1f}%)",
         uav_true[0], uav_true[2], np.mean(fr_full.pos_estimates, axis=0)[0], np.mean(fr_full.pos_estimates, axis=0)[2]),
        (axes[1, 0], xs, ys, g_intra_xy, "X (m)", "Y (m)",
         f"(c) Intra-Only Sync XY Slice (Gain={fr_intra.jamming_result.jamming_gain_db:.2f} dB)",
         uav_true[0], uav_true[1], np.mean(fr_intra.pos_estimates, axis=0)[0], np.mean(fr_intra.pos_estimates, axis=0)[1]),
        (axes[1, 1], xs, ys, g_phase_xy, "X (m)", "Y (m)",
         f"(d) Phase-Only Sync XY Slice (Gain={fr_phase.jamming_result.jamming_gain_db:.2f} dB)",
         uav_true[0], uav_true[1], None, None),
    ]

    im = None
    for ax, gx, gy, grid_db, xl, yl, title, tx, ty, ex, ey in panels:
        im = ax.pcolormesh(gx, gy, grid_db, shading="auto", cmap="inferno", vmin=vmin, vmax=vmax)
        ax.scatter(tx, ty, s=140, marker="*", color="white", edgecolors="black", linewidths=0.8, label="True UAV")
        if ex is not None and ey is not None:
            ax.scatter(ex, ey, s=85, facecolors="none", edgecolors="#00f5d4", linewidths=2.0, label="Consensus Est.")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.88)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
        cbar.set_label("Jamming Array Gain Relative to Single Buoy (dB)")

    fig.suptitle(
        f"Physical 3D Near-Field Jamming Beamfocusing at Frame {frame_idx} (N={true_all.shape[0]*true_all.shape[1]}, Oracle={vmax:.2f} dB)",
        fontsize=12,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_snr_sweeps(
    uav_snr_rows: list[dict],
    sync_snr_rows: list[dict],
    save_path: str | Path,
) -> None:
    """Plot end-to-end localization RMSE and jamming gain vs UAV SNR and sync SNR."""
    out = _ensure_parent(save_path)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=160)

    uav_modes = list(dict.fromkeys(r["sync_mode"] for r in uav_snr_rows))
    for mode in uav_modes:
        rows = sorted([r for r in uav_snr_rows if r["sync_mode"] == mode], key=lambda r: r["uav_snr_db"])
        xs = [r["uav_snr_db"] for r in rows]
        pos_y = [r["pos_rmse_m"] for r in rows]
        jam_y = [r["jamming_gain_db"] for r in rows]
        label, color, ls, marker = SCHEME_META.get(mode, (mode, "#555555", "-", "o"))
        axes[0, 0].semilogy(xs, pos_y, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.7, label=label)
        axes[0, 1].plot(xs, jam_y, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.7, label=label)

    sync_modes = list(dict.fromkeys(r["sync_mode"] for r in sync_snr_rows))
    for mode in sync_modes:
        rows = sorted([r for r in sync_snr_rows if r["sync_mode"] == mode], key=lambda r: r["inter_sync_snr_db"])
        xs = [r["inter_sync_snr_db"] for r in rows]
        pos_y = [r["pos_rmse_m"] for r in rows]
        jam_y = [r["jamming_gain_db"] for r in rows]
        label, color, ls, marker = SCHEME_META.get(mode, (mode, "#555555", "-", "o"))
        axes[1, 0].semilogy(xs, pos_y, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.7, label=label)
        axes[1, 1].plot(xs, jam_y, color=color, linestyle=ls, marker=marker, markersize=5, linewidth=1.7, label=label)

    axes[0, 0].set_xlabel("UAV Listening SNR (dB)")
    axes[0, 0].set_ylabel("3D Localization RMSE (m)")
    axes[0, 0].set_title("(a) Localization RMSE vs UAV Listening SNR")
    axes[0, 0].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0, 0].legend(fontsize=7.2)

    axes[0, 1].set_xlabel("UAV Listening SNR (dB)")
    axes[0, 1].set_ylabel("Coherent Jamming Gain (dB)")
    axes[0, 1].set_title("(b) Jamming Gain vs UAV Listening SNR")
    axes[0, 1].grid(True, linestyle=":", alpha=0.5)
    axes[0, 1].legend(fontsize=7.2)

    axes[1, 0].set_xlabel("Inter-Master Sync SNR (dB) [Intra = +5 dB]")
    axes[1, 0].set_ylabel("3D Localization RMSE (m)")
    axes[1, 0].set_title("(c) Localization RMSE vs Buoy Sync SNR")
    axes[1, 0].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[1, 0].legend(fontsize=7.2)

    axes[1, 1].set_xlabel("Inter-Master Sync SNR (dB) [Intra = +5 dB]")
    axes[1, 1].set_ylabel("Coherent Jamming Gain (dB)")
    axes[1, 1].set_title("(d) Jamming Gain vs Buoy Sync SNR")
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)
    axes[1, 1].legend(fontsize=7.2)

    fig.suptitle("Closed-Loop Sensitivity to UAV Listening SNR and Buoy Synchronization SNR", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
