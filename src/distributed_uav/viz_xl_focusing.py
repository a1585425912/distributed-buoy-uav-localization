"""Visualizations for global XL-MIMO near-field beamfocusing sensitivity."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import SPEED_OF_LIGHT, SimulationConfig
from .geometry import BuoyFieldModel, StaticDriftModel, StaticInitialCalibration
from .sensitivity import build_custom_system
from .xl_focusing import compute_xl_focus_slice_xz, compute_xl_focus_slice_xy


def _ensure_parent(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_xl_vhf_focusing(
    base_field: BuoyFieldModel,
    vhf_rows: list[dict],
    uav_pos: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot XL-MIMO near-field gain, resolution, and XY slices across 30-300 MHz."""
    out = _ensure_parent(save_path)
    freqs = np.array([r["freq_mhz"] for r in vhf_rows], dtype=float)
    ideal_gain = vhf_rows[0]["ideal_gain_db"]
    eff_pw = np.array([r["eff_gain_pw_db"] for r in vhf_rows], dtype=float)
    eff_ex = np.array([r["eff_gain_exact_db"] for r in vhf_rows], dtype=float)
    eta_ex = np.array([r["eta_exact"] for r in vhf_rows], dtype=float)
    spot_x = np.array([r["spot_width_x_3db_m"] for r in vhf_rows], dtype=float)
    dof_z = np.array([r["depth_of_focus_z_3db_m"] for r in vhf_rows], dtype=float)

    fig = plt.figure(figsize=(15.0, 9.0), dpi=160)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.42)

    # Top-Left (a): Effective XL-MIMO coherent gain vs VHF frequency
    ax_a = fig.add_subplot(gs[0, :3])
    ax_a.axhline(ideal_gain, color="black", linestyle=":", linewidth=1.6, label=f"Ideal Ceiling 10log10(N) = {ideal_gain:.2f} dB")
    ax_a.plot(freqs, eff_pw, "o-", linewidth=1.8, color="#1f77b4", label="Plane-Wave Localization -> XL Focus")
    ax_a.plot(freqs, eff_ex, "s--", linewidth=1.8, color="#d62728", label="Exact Spherical Physics -> XL Focus")
    for f_v, g_v, et in zip(freqs, eff_ex, eta_ex):
        if f_v in (30.0, 100.0, 150.0, 300.0):
            ax_a.annotate(
                f"eta={et:.2f}",
                (f_v, g_v),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=7.5,
                color="#d62728",
            )
    ax_a.set_xlabel("Carrier Frequency fc (MHz)")
    ax_a.set_ylabel("Effective XL-MIMO Coherent Gain (dB)")
    ax_a.set_ylim(-5.0, ideal_gain + 2.0)
    ax_a.set_title("(a) Global XL-MIMO Coherent Focusing Gain Across VHF Band")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="lower left", fontsize=8)

    # Top-Right (b): 3D Spatial Resolution (spot width & depth of focus)
    ax_b = fig.add_subplot(gs[0, 3:])
    ax_b.semilogy(freqs, spot_x, "o-", linewidth=1.8, color="#2ca02c", label="Transverse Spot Width (Delta x_3dB, m)")
    ax_b.semilogy(freqs, dof_z, "s--", linewidth=1.8, color="#9467bd", label="Range/Altitude Depth-of-Focus (Delta z_3dB, m)")
    ax_b.set_xlabel("Carrier Frequency fc (MHz)")
    ax_b.set_ylabel("3-dB Focal Width (m, log scale)")
    ax_b.set_title("(b) XL-MIMO 3D Near-Field Spatial Resolution vs Frequency")
    ax_b.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=8.5)

    # Bottom row (c, d, e): XY near-field focusing slices at 30, 150, 300 MHz
    slice_freqs = [30.0, 150.0, 300.0]
    axes_slices = [fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    im = None
    for idx, (fc_mhz, ax_s) in enumerate(zip(slice_freqs, axes_slices)):
        lam = SPEED_OF_LIGHT / (fc_mhz * 1.0e6)
        fld_f = BuoyFieldModel(
            subarrays=base_field.subarrays,
            wavelength=lam,
            drift_model=StaticDriftModel(),
            calibration=StaticInitialCalibration(base_field.subarrays),
        )
        xs, ys, g_db = compute_xl_focus_slice_xy(fld_f, uav_pos, uav_pos, span_m=12.0, step_m=0.2)
        im = ax_s.pcolormesh(xs, ys, g_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
        ax_s.scatter(uav_pos[0], uav_pos[1], s=110, marker="*", color="white", edgecolors="black", linewidths=0.7)
        ax_s.set_aspect("equal", adjustable="box")
        ax_s.set_xlabel("X (m)")
        if idx == 0:
            ax_s.set_ylabel("Y (m)")
        row_match = [r for r in vhf_rows if abs(r["freq_mhz"] - fc_mhz) < 1e-6][0]
        ax_s.set_title(
            f"({chr(ord('c') + idx)}) fc={fc_mhz:.0f} MHz (lam={lam:.1f} m, dx={row_match['spot_width_x_3db_m']:.2f} m)",
            fontsize=9.5,
        )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_slices, shrink=0.92, pad=0.02)
        cbar.set_label("Normalized XL-MIMO Gain (dB)")

    fig.suptitle(
        f"XL-MIMO Global Near-Field Beamfocusing Sensitivity Across VHF (UAV at {uav_pos.tolist()})",
        fontsize=12.5,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_xl_km_n_focusing(
    base_config: SimulationConfig,
    k_rows: list[dict],
    m_rows: list[dict],
    tradeoff_rows: list[dict],
    uav_pos: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot how K, M, total N, and fixed-N (K, M) splits shape the formed XL-MIMO near-field array."""
    out = _ensure_parent(save_path)
    fig = plt.figure(figsize=(15.4, 9.2), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.35)

    # (a) Effective XL-MIMO Coherent Gain vs Total N (Grow K vs Grow M)
    ax_a = fig.add_subplot(gs[0, 0])
    n_grid = np.array(sorted({r["N"] for r in k_rows + m_rows}), dtype=float)
    ax_a.plot(n_grid, 10.0 * np.log10(n_grid), "k:", linewidth=1.6, label="Ideal 10log10(N) Ceiling")
    ax_a.plot([r["N"] for r in k_rows], [r["eff_gain_db"] for r in k_rows], "o-", linewidth=1.8, color="#2ca02c", label="Grow K (fixed M=8)")
    ax_a.plot([r["N"] for r in m_rows], [r["eff_gain_db"] for r in m_rows], "s--", linewidth=1.8, color="#ff7f0e", label="Grow M (fixed K=4)")
    m4_row = [r for r in m_rows if r["M"] == 4][0]
    ax_a.annotate(
        f"M=4 DoF limit\n({m4_row['eff_gain_db']:.1f} dB)",
        (m4_row["N"], m4_row["eff_gain_db"]),
        textcoords="offset points",
        xytext=(14, 14),
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.2},
        fontsize=8,
        color="#d62728",
    )
    ax_a.set_xlabel("Total Buoy Count N = K * M")
    ax_a.set_ylabel("Effective XL-MIMO Gain (dB)")
    ax_a.set_title("(a) XL-MIMO Coherent Gain vs Total Nodes N")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="lower right", fontsize=8)

    # (b) Near-Field Mean Sidelobe Floor & Peak Sidelobe vs Subarray Count K
    ax_b = fig.add_subplot(gs[0, 1])
    ks = [r["K"] for r in k_rows]
    mean_sl_k = [r["nf_mean_sidelobe_db"] for r in k_rows]
    peak_sl_k = [r["nf_peak_sidelobe_db"] for r in k_rows]
    ax_b.plot(ks, mean_sl_k, "o-", linewidth=1.8, color="#1f77b4", label="Mean XY Sidelobe Floor (dB)")
    ax_b.plot(ks, peak_sl_k, "s--", linewidth=1.6, color="#d62728", label="Peak XY Grating/Sidelobe (dB)")
    ax_b.set_xticks(ks)
    ax_b.set_xlabel("Number of Subarrays K (fixed M=8)")
    ax_b.set_ylabel("Near-Field Sidelobe Level (dB)")
    ax_b.set_title("(b) Near-Field Sidelobes vs Subarray Count K")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=8)

    # (c) Fixed-N (N=24, 32) (K x M) trade-off on Effective XL-MIMO Gain
    ax_c = fig.add_subplot(gs[0, 2])
    rows_24 = [r for r in tradeoff_rows if r["N"] == 24]
    rows_32 = [r for r in tradeoff_rows if r["N"] == 32]
    labels = [f"{r['K']}x{r['M']}\n(N={r['N']})" for r in rows_24 + rows_32]
    vals = [r["eff_gain_db"] for r in rows_24 + rows_32]
    ceils = [r["ideal_gain_db"] for r in rows_24 + rows_32]
    sls = [r["nf_mean_sidelobe_db"] for r in rows_24 + rows_32]
    bar_cols = ["#4c78a8"] * len(rows_24) + ["#f58518"] * len(rows_32)
    x_idx = np.arange(len(labels))
    bars = ax_c.bar(x_idx, vals, color=bar_cols, edgecolor="black", linewidth=0.7, label="Effective Gain")
    ax_c.plot(x_idx, ceils, "k^", markersize=6, label="Ideal 10log10(N)")
    for bar, v, ceil_v, sl in zip(bars, vals, ceils, sls):
        y_text = max(v, ceil_v) + 0.55
        ax_c.text(
            bar.get_x() + 0.5 * bar.get_width(),
            y_text,
            f"{v:.1f}dB\n(SL {sl:.1f})",
            ha="center",
            va="bottom",
            fontsize=6.8,
        )
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(labels, fontsize=7.8)
    ax_c.set_ylabel("XL-MIMO Coherent Gain (dB)")
    ax_c.set_ylim(min(min(vals) - 2.0, -2.0), max(ceils) + 5.2)
    ax_c.set_title("(c) Fixed-N Split: XL Gain & Sidelobe")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(loc="lower left", fontsize=7.5)

    # Bottom row (d, e, f): XY near-field slices for K=2 (2x8), K=4 (4x8), K=8 (8x8)
    axes_bot = [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    im = None
    for idx, (k_val, ax_s) in enumerate(zip([2, 4, 8], axes_bot)):
        fld_k, _, _ = build_custom_system(base_config, num_subarrays=k_val, elements_per_subarray=8)
        xs, ys, g_db = compute_xl_focus_slice_xy(fld_k, uav_pos, uav_pos, span_m=12.0, step_m=0.2)
        im = ax_s.pcolormesh(xs, ys, g_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
        ax_s.scatter(uav_pos[0], uav_pos[1], s=110, marker="*", color="white", edgecolors="black", linewidths=0.7)
        ax_s.set_aspect("equal", adjustable="box")
        ax_s.set_xlabel("X (m)")
        if idx == 0:
            ax_s.set_ylabel("Y (m)")
        rm = [r for r in k_rows if r["K"] == k_val][0]
        ax_s.set_title(
            f"({chr(ord('d') + idx)}) K={k_val}x8 (N={k_val*8}, Mean SL={rm['nf_mean_sidelobe_db']:.1f} dB)",
            fontsize=9.5,
        )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_bot, shrink=0.92, pad=0.02)
        cbar.set_label("Normalized XL-MIMO Gain (dB)")

    fig.suptitle(
        "Impact of Subarray Count K, Elements per Subarray M (>=4), and Total Buoys N on Formed XL-MIMO Array",
        fontsize=12.5,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_xl_drift_and_factor_ranking(
    drift_xl: dict,
    vhf_rows: list[dict],
    k_rows: list[dict],
    m_rows: list[dict],
    uav_pos_offcenter: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot XL-MIMO gain degradation under drift, Interface 2/3 ablation, XZ focus, and factor ranking."""
    out = _ensure_parent(save_path)
    drift_analysis = drift_xl["drift_analysis"]
    config = drift_analysis["config"]
    dt = float(config.frame_interval_s)
    ref_v = drift_analysis["ref_speed_mps"]
    ideal_db = float(10.0 * np.log10(config.total_buoys))

    traj_stat = drift_analysis["ablations"]["static"]["traj"]
    times = np.array([fr.time_s for fr in traj_stat.frames], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=160)

    # (a) Effective XL-MIMO gain vs time across drift speeds
    ax_a = axes[0, 0]
    speed_cols = {0.0: "black", 0.1: "#1f77b4", 0.2: "#2ca02c", 0.3: "#ff7f0e", 0.5: "#d62728"}
    for v_b, series in drift_xl["speed_xl"].items():
        ax_a.plot(
            times,
            series["eff_gain_db_series"],
            color=speed_cols.get(v_b, "#333333"),
            linestyle="--" if v_b == 0.0 else "-",
            linewidth=1.7,
            label=f"Uncalibrated v_b={v_b:.1f} m/s (mean={series['mean_eff_gain_db']:.1f} dB)",
        )
    or_series = drift_xl["ablation_xl"]["oracle"]
    ax_a.plot(
        times,
        or_series["eff_gain_db_series"],
        color="#17becf",
        linestyle=":",
        linewidth=2.0,
        label=f"Oracle Calibrated v_b={ref_v:.1f} (mean={or_series['mean_eff_gain_db']:.1f} dB)",
    )
    ax_a.axhline(ideal_db, color="#666666", linestyle=":", linewidth=1.1, label=f"Ideal Ceiling ({ideal_db:.2f} dB)")
    ax_a.set_xlabel("Trajectory Time (s)")
    ax_a.set_ylabel("Effective XL-MIMO Coherent Gain (dB)")
    ax_a.set_title("(a) XL-MIMO Coherent Focusing Gain Collapse Under Drift")
    ax_a.set_ylim(-25.0, ideal_db + 2.0)
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="lower left", fontsize=7.3)

    # (b) Interface 2 vs Interface 3 ablation on XL-MIMO focusing gain
    ax_b = axes[0, 1]
    abl_xl = drift_xl["ablation_xl"]
    for key, col, ls, lbl in [
        ("static", "black", "--", f"Static Baseline ({abl_xl['static']['mean_eff_gain_db']:.2f} dB)"),
        ("oracle", "#17becf", ":", f"Oracle Interfaces 2&3 ({abl_xl['oracle']['mean_eff_gain_db']:.2f} dB)"),
        ("interface3_only", "#2ca02c", "-.", f"Interface 3 Only: Anchor Drift ({abl_xl['interface3_only']['mean_eff_gain_db']:.2f} dB)"),
        ("interface2_only", "#ff7f0e", "-", f"Interface 2 Only: Intra-Array ({abl_xl['interface2_only']['mean_eff_gain_db']:.2f} dB)"),
        ("uncalibrated", "#d62728", "-", f"Full Uncalibrated Drift ({abl_xl['uncalibrated']['mean_eff_gain_db']:.2f} dB)"),
    ]:
        ax_b.plot(times, abl_xl[key]["eff_gain_db_series"], color=col, linestyle=ls, linewidth=1.7, label=lbl)
    ax_b.set_xlabel("Trajectory Time (s)")
    ax_b.set_ylabel("Effective XL-MIMO Coherent Gain (dB)")
    ax_b.set_title(f"(b) Interface 2 vs Interface 3 Impact on XL-MIMO Focusing (v_b={ref_v:.1f} m/s)")
    ax_b.set_ylim(-25.0, ideal_db + 2.0)
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower left", fontsize=7.3)

    # (c) Off-center XZ Depth-of-Focus slice at frame 22 (static vs drift defocusing along Z)
    ax_c = axes[1, 0]
    field_stat = drift_analysis["ablations"]["static"]["field"]
    field_dr = drift_analysis["ablations"]["uncalibrated"]["field"]
    traj_dr = drift_analysis["ablations"]["uncalibrated"]["traj"]
    f_cmp = 22
    fr_stat = traj_stat.frames[f_cmp]
    fr_dr = traj_dr.frames[f_cmp]
    p_stat_hat = np.mean(fr_stat.pos_estimates, axis=0)
    p_dr_hat = np.mean(fr_dr.pos_estimates, axis=0)

    # 1D Z-depth cuts at (x_true, y_true) for Static vs Drifted t=2s (frame 4) and t=11s (frame 22)
    span_z = 24.0
    dz = np.arange(-span_z, span_z + 1e-9, 0.2)
    for lbl, fld, f_i, p_est, col, ls in [
        ("Static (frame 22, z_est=180m)", field_stat, f_cmp, p_stat_hat, "black", "--"),
        ("Drifted v_b=0.3 at t=2.0 s", field_dr, 4, np.mean(traj_dr.frames[4].pos_estimates, axis=0), "#ff7f0e", "-"),
        ("Drifted v_b=0.3 at t=11.0 s", field_dr, f_cmp, p_dr_hat, "#d62728", "-"),
    ]:
        p_t = traj_stat.frames[f_i].uav_pos_true
        _, zs_xz, g_xz = compute_xl_focus_slice_xz(
            fld, p_t, p_est, frame_idx=f_i, dt=dt, span_x_m=0.2, span_z_m=span_z, step_m=0.2
        )
        mid_col = g_xz.shape[1] // 2
        ax_c.plot(zs_xz - p_t[2], g_xz[:, mid_col], color=col, linestyle=ls, linewidth=1.7, label=lbl)
    ax_c.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1)
    ax_c.set_xlabel("Altitude Offset Delta z = z - z_true (m)")
    ax_c.set_ylabel("Normalized XL-MIMO Gain (dB)")
    ax_c.set_title("(c) Off-Center Near-Field Z Depth-of-Focus Collapse Under Drift")
    ax_c.set_ylim(-28.0, 1.0)
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="lower right", fontsize=8)

    # (d) Factor Impact Ranking on Effective XL-MIMO Coherent Gain (dB swing)
    ax_d = axes[1, 1]
    drift_swing = abs(
        drift_xl["speed_xl_rows"][0]["mean_eff_gain_db"] - drift_xl["speed_xl_rows"][-1]["mean_eff_gain_db"]
    )
    m_vals = [r["eff_gain_db"] for r in m_rows]
    m4_cliff = abs(max(m_vals) - min(m_vals))
    m6_to_16 = abs(max([r["eff_gain_db"] for r in m_rows if r["M"] >= 6]) - min([r["eff_gain_db"] for r in m_rows if r["M"] >= 6]))
    n_k_vals = [r["eff_gain_db"] for r in k_rows]
    k_swing = abs(max(n_k_vals) - min(n_k_vals))
    vhf_ex_vals = [r["eff_gain_exact_db"] for r in vhf_rows]
    vhf_loss_max = abs(vhf_rows[0]["ideal_gain_db"] - min(vhf_ex_vals))

    factor_names = [
        "Buoy Drift (0 -> 0.5 m/s)",
        "Subarray M=4 DoF Cliff (4 -> 16)",
        "VHF Spherical Curvature Loss (max)",
        "Subarray Count K (2 -> 8, N=16->64)",
        "Elements M >= 6 Scaling (6 -> 16)",
    ]
    factor_swings = [drift_swing, m4_cliff, vhf_loss_max, k_swing, m6_to_16]
    order = np.argsort(factor_swings)
    y_pos = np.arange(len(factor_names))
    bar_colors = ["#2ca02c", "#1f77b4", "#9467bd", "#ff7f0e", "#d62728"]
    bars = ax_d.barh(
        y_pos,
        [factor_swings[i] for i in order],
        color=[bar_colors[i] for i in range(len(order))],
        edgecolor="black",
        linewidth=0.7,
    )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([factor_names[i] for i in order], fontsize=8.5)
    for bar, val in zip(bars, [factor_swings[i] for i in order]):
        ax_d.text(val + 0.4, bar.get_y() + 0.5 * bar.get_height(), f"{val:.2f} dB", va="center", fontsize=8.5)
    ax_d.set_xlabel("Effective XL-MIMO Coherent Gain Impact / Swing (dB)")
    ax_d.set_xlim(0.0, max(factor_swings) * 1.22)
    ax_d.set_title("(d) Ranking of Factor Impact on Formed XL-MIMO Array")
    ax_d.grid(True, axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "XL-MIMO Global Near-Field Focusing Degradation Under Drift & Factor Sensitivity Ranking",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
