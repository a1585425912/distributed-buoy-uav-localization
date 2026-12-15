"""Visualizations for VHF/K/M/N sensitivity analyses and buoy-drift degradation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import SPEED_OF_LIGHT
from .geometry import BuoyFieldModel, unit_vector_from_theta_phi
from .signal_model import farfield_steering_vector


def _ensure_parent(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_vhf_band_sensitivity(
    base_field: BuoyFieldModel,
    vhf_rows: list[dict],
    uav_pos: np.ndarray,
    save_path: str | Path,
) -> None:
    """Plot sensitivity across the full VHF band (30-300 MHz)."""
    out = _ensure_parent(save_path)
    freqs = np.array([r["freq_mhz"] for r in vhf_rows], dtype=float)
    pos_pw = np.array([r["pos_rmse_pw_m"] for r in vhf_rows], dtype=float)
    pos_ex = np.array([r["pos_rmse_exact_m"] for r in vhf_rows], dtype=float)
    doa_pw = np.array([r["doa_rmse_pw_deg"] for r in vhf_rows], dtype=float)
    ap_lam = np.array([r["mean_aperture_lambda"] for r in vhf_rows], dtype=float)
    ray_rat = np.array([r["min_rayleigh_ratio"] for r in vhf_rows], dtype=float)
    hpbw = np.array([r["mean_hpbw_deg"] for r in vhf_rows], dtype=float)
    psl = np.array([r["mean_psl_db"] for r in vhf_rows], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)

    # (a) 3D RMSE (plane-wave vs exact spherical) & DOA RMSE
    ax_a = axes[0, 0]
    l1 = ax_a.semilogy(freqs, pos_pw, "o-", linewidth=1.8, color="#1f77b4", label="3D RMSE (Plane-Wave)")
    l2 = ax_a.semilogy(freqs, pos_ex, "s--", linewidth=1.6, color="#2ca02c", label="3D RMSE (Exact Spherical)")
    ax_a.set_xlabel("Carrier Frequency fc (MHz)")
    ax_a.set_ylabel("3D Localization RMSE (m)", color="#1f77b4")
    ax_a.tick_params(axis="y", labelcolor="#1f77b4")
    ax_a.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_a2 = ax_a.twinx()
    l3 = ax_a2.semilogy(freqs, doa_pw, "^:", linewidth=1.6, color="#d62728", label="DOA RMSE (deg)")
    ax_a2.set_ylabel("2D-MUSIC DOA RMSE (deg)", color="#d62728")
    ax_a2.tick_params(axis="y", labelcolor="#d62728")
    lines = l1 + l2 + l3
    ax_a.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8)
    ax_a.set_title("(a) Localization & DOA Accuracy Across VHF (30-300 MHz)")

    # (b) Electrical aperture D/lambda & Rayleigh far-field ratio
    ax_b = axes[0, 1]
    lb1 = ax_b.plot(freqs, ap_lam, "o-", linewidth=1.8, color="#9467bd", label="Mean Aperture D_k / lambda")
    ax_b.set_xlabel("Carrier Frequency fc (MHz)")
    ax_b.set_ylabel("Electrical Aperture (D_k / lambda)", color="#9467bd")
    ax_b.tick_params(axis="y", labelcolor="#9467bd")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b2 = ax_b.twinx()
    lb2 = ax_b2.semilogy(freqs, ray_rat, "s--", linewidth=1.6, color="#ff7f0e", label="Min R_k / R_Rayleigh")
    lb3 = ax_b2.axhline(1.0, color="black", linestyle=":", linewidth=1.3, label="Far-Field Boundary (1.0)")
    ax_b2.set_ylabel("Far-Field Margin R_k / R_Rayleigh", color="#ff7f0e")
    ax_b2.tick_params(axis="y", labelcolor="#ff7f0e")
    lines_b = lb1 + lb2 + [lb3]
    ax_b.legend(lines_b, [ln.get_label() for ln in lines_b], loc="center right", fontsize=8)
    ax_b.set_title("(b) Electrical Aperture & Far-Field Rayleigh Margin")

    # (c) HPBW & PSL vs frequency
    ax_c = axes[1, 0]
    lc1 = ax_c.plot(freqs, hpbw, "o-", linewidth=1.8, color="#1f77b4", label="Mean Azimuth HPBW (deg)")
    ax_c.set_xlabel("Carrier Frequency fc (MHz)")
    ax_c.set_ylabel("3-dB Beamwidth HPBW (deg)", color="#1f77b4")
    ax_c.tick_params(axis="y", labelcolor="#1f77b4")
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c2 = ax_c.twinx()
    lc2 = ax_c2.plot(freqs, psl, "d--", linewidth=1.6, color="#d62728", label="Mean Peak Sidelobe PSL (dB)")
    ax_c2.set_ylabel("Peak Sidelobe Level (dB)", color="#d62728")
    ax_c2.tick_params(axis="y", labelcolor="#d62728")
    ax_c2.set_ylim(-14.0, 0.5)
    lines_c = lc1 + lc2
    ax_c.legend(lines_c, [ln.get_label() for ln in lines_c], loc="center right", fontsize=8)
    ax_c.set_title("(c) Subarray Beamwidth & Sidelobe Level vs Frequency")

    # (d) Overlaid 1D azimuth beampattern cuts of Subarray 0 at selected VHF frequencies
    ax_d = axes[1, 1]
    dphi_deg = np.arange(-120.0, 120.0 + 1e-9, 0.5)
    th0, ph0, u0, _ = base_field.true_doa(0, uav_pos, 0, 0.0)
    rel0 = base_field.subarrays[0].initial_rel_positions
    m0 = rel0.shape[0]
    phi_scan = ph0 + np.deg2rad(dphi_deg)
    u_scan = unit_vector_from_theta_phi(np.full_like(phi_scan, th0), phi_scan)

    for fc_mhz, col, ls in [
        (30.0, "#9467bd", "-."),
        (100.0, "#2ca02c", "--"),
        (150.0, "#1f77b4", "-"),
        (300.0, "#d62728", "-"),
    ]:
        lam = SPEED_OF_LIGHT / (fc_mhz * 1.0e6)
        w0 = farfield_steering_vector(rel0, u0, lam)
        a_scan = farfield_steering_vector(rel0, u_scan, lam)
        pat_db = 10.0 * np.log10(np.maximum(np.abs((w0.conj() @ a_scan) / m0) ** 2, 1e-4))
        ax_d.plot(dphi_deg, np.clip(pat_db, -30.0, 0.0), linestyle=ls, color=col, linewidth=1.4, label=f"{fc_mhz:.0f} MHz (lam={lam:.1f} m)")
    ax_d.axvline(0.0, color="black", linestyle=":", linewidth=1.1)
    ax_d.set_xlim(-120.0, 120.0)
    ax_d.set_ylim(-30.5, 1.5)
    ax_d.set_xlabel("Relative Azimuth Delta phi (deg)")
    ax_d.set_ylabel("Normalized Array Power (dB)")
    ax_d.set_title("(d) Subarray 0 Azimuth Beampattern Evolution Across VHF")
    ax_d.grid(True, linestyle=":", alpha=0.5)
    ax_d.legend(loc="lower right", fontsize=8)

    fig.suptitle("Full VHF Band Sensitivity Analysis (30-300 MHz, Fixed Physical 4x8 Buoy Layout)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_node_subarray_sensitivity(
    k_rows: list[dict],
    m_rows: list[dict],
    tradeoff_rows: list[dict],
    save_path: str | Path,
) -> None:
    """Plot sensitivity to K, M, total buoy count N, and fixed-N (K, M) allocation."""
    out = _ensure_parent(save_path)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)

    # (a) Varying K (fixed M=8)
    ax_a = axes[0, 0]
    ks = [r["K"] for r in k_rows]
    pos_k = [r["dist_pos_rmse_m"] for r in k_rows]
    doa_k = [r["doa_rmse_deg"] for r in k_rows]
    rhos = [r["spectral_gap_rho"] for r in k_rows]
    la1 = ax_a.plot(ks, pos_k, "o-", linewidth=1.8, color="#1f77b4", label="3D Localization RMSE (m)")
    for k_val, y_val, rho in zip(ks, pos_k, rhos):
        ax_a.annotate(f"rho={rho:.2f}", (k_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax_a.set_xlabel("Number of Subarrays K (fixed M=8)")
    ax_a.set_ylabel("3D Localization RMSE (m)", color="#1f77b4")
    ax_a.tick_params(axis="y", labelcolor="#1f77b4")
    ax_a.set_xticks(ks)
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a2 = ax_a.twinx()
    la2 = ax_a2.plot(ks, doa_k, "s--", linewidth=1.5, color="#d62728", label="DOA RMSE (deg)")
    ax_a2.set_ylabel("DOA RMSE (deg)", color="#d62728")
    ax_a2.tick_params(axis="y", labelcolor="#d62728")
    ax_a.legend(la1 + la2, [ln.get_label() for ln in (la1 + la2)], loc="upper right", fontsize=8)
    ax_a.set_title("(a) Sensitivity to Subarray Count K (M=8)")

    # (b) Varying M (fixed K=4)
    ax_b = axes[0, 1]
    ms = [r["M"] for r in m_rows]
    pos_m = [r["dist_pos_rmse_m"] for r in m_rows]
    doa_m = [r["doa_rmse_deg"] for r in m_rows]
    psl_m = [r["mean_psl_db"] for r in m_rows]
    lb1 = ax_b.plot(ms, pos_m, "o-", linewidth=1.8, color="#1f77b4", label="3D Localization RMSE (m)")
    for m_val, y_val, psl_v in zip(ms, pos_m, psl_m):
        ax_b.annotate(f"{psl_v:.1f}dB", (m_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5)
    ax_b.set_xlabel("Buoys per Subarray M (fixed K=4)")
    ax_b.set_ylabel("3D Localization RMSE (m)", color="#1f77b4")
    ax_b.tick_params(axis="y", labelcolor="#1f77b4")
    ax_b.set_xticks(ms)
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b2 = ax_b.twinx()
    lb2 = ax_b2.plot(ms, doa_m, "s--", linewidth=1.5, color="#d62728", label="DOA RMSE (deg)")
    ax_b2.set_ylabel("DOA RMSE (deg)", color="#d62728")
    ax_b2.tick_params(axis="y", labelcolor="#d62728")
    ax_b.legend(lb1 + lb2, [ln.get_label() for ln in (lb1 + lb2)], loc="upper right", fontsize=8)
    ax_b.set_title("(b) Sensitivity to Elements per Subarray M (K=4, PSL annotated)")

    # (c) Total buoy count N: growing K vs growing M
    ax_c = axes[1, 0]
    n_by_k = [r["N"] for r in k_rows]
    n_by_m = [r["N"] for r in m_rows]
    ax_c.plot(n_by_k, pos_k, "o-", linewidth=1.8, color="#2ca02c", label="Grow K (fixed M=8)")
    ax_c.plot(n_by_m, pos_m, "s--", linewidth=1.8, color="#ff7f0e", label="Grow M (fixed K=4)")
    ax_c.set_xlabel("Total Buoy Count N = K * M")
    ax_c.set_ylabel("3D Localization RMSE (m)")
    ax_c.set_title("(c) Total Node Scaling N: Adding Subarrays vs Adding Elements")
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper right", fontsize=8.5)

    # (d) Fixed total buoy budget N=24 & N=32 (K, M) allocation trade-off
    ax_d = axes[1, 1]
    rows_24 = [r for r in tradeoff_rows if r["N"] == 24]
    rows_32 = [r for r in tradeoff_rows if r["N"] == 32]
    all_labels = [f"{r['K']}x{r['M']}\n(N={r['N']})" for r in rows_24 + rows_32]
    all_vals = [r["dist_pos_rmse_m"] for r in rows_24 + rows_32]
    all_psls = [r["mean_psl_db"] for r in rows_24 + rows_32]
    bar_colors = ["#4c78a8"] * len(rows_24) + ["#f58518"] * len(rows_32)
    x_idx = np.arange(len(all_labels))
    bars = ax_d.bar(x_idx, all_vals, color=bar_colors, edgecolor="black", linewidth=0.7)
    for bar, val, psl_v in zip(bars, all_vals, all_psls):
        ax_d.text(
            bar.get_x() + 0.5 * bar.get_width(),
            val + 0.008,
            f"{val:.3f}m\n({psl_v:.1f}dB)",
            ha="center",
            va="bottom",
            fontsize=7.3,
        )
    ax_d.set_xticks(x_idx)
    ax_d.set_xticklabels(all_labels, fontsize=8)
    ax_d.set_ylabel("3D Localization RMSE (m)")
    ax_d.set_ylim(0.0, max(all_vals) * 1.25)
    ax_d.set_title("(d) Fixed-N (K x M) Split Trade-Off (RMSE & PSL)")
    ax_d.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("Sensitivity to Total Buoy Count N, Subarray Count K, and Elements per Subarray M", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_drift_beampattern_change(drift_analysis: dict, save_path: str | Path) -> None:
    """Compare static vs drifted effective subarray beampatterns under buoy drift."""
    out = _ensure_parent(save_path)
    config = drift_analysis["config"]
    dt = float(config.frame_interval_s)
    ref_v = drift_analysis["ref_speed_mps"]
    static_pack = drift_analysis["ablations"]["static"]
    drift_pack = drift_analysis["ablations"]["uncalibrated"]
    field_stat: BuoyFieldModel = static_pack["field"]
    traj_stat = static_pack["traj"]
    field_dr: BuoyFieldModel = drift_pack["field"]
    traj_dr = drift_pack["traj"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)

    # (a) 1D Azimuth effective beampattern cut of Subarray 0 at t = 0(static), 2s, 5s, 10s
    ax_a = axes[0, 0]
    dphi_deg = np.arange(-180.0, 180.0 + 1e-9, 0.5)
    for t_idx, col, ls, lbl in [
        (0, "black", "--", "Static (t=0 s)"),
        (4, "#1f77b4", "-", f"Drifted v_b={ref_v:.1f} m/s, t=2.0 s"),
        (10, "#ff7f0e", "-", f"Drifted v_b={ref_v:.1f} m/s, t=5.0 s"),
        (20, "#d62728", "-", f"Drifted v_b={ref_v:.1f} m/s, t=10.0 s"),
    ]:
        fr = traj_dr.frames[t_idx] if t_idx > 0 else traj_stat.frames[0]
        fld = field_dr if t_idx > 0 else field_stat
        rel_true = fld.true_rel_positions(0, t_idx, dt)
        rel_known = fld.known_rel_positions(0, t_idx, dt)
        m0 = rel_true.shape[0]
        w_stale = farfield_steering_vector(
            rel_known, unit_vector_from_theta_phi(fr.theta_hat_rad[0], fr.phi_hat_rad[0]), fld.wavelength
        )
        phi_scan = fr.phi_true_rad[0] + np.deg2rad(dphi_deg)
        u_scan = unit_vector_from_theta_phi(np.full_like(phi_scan, fr.theta_true_rad[0]), phi_scan)
        a_true_scan = farfield_steering_vector(rel_true, u_scan, fld.wavelength)
        pat_eff = 10.0 * np.log10(np.maximum(np.abs((w_stale.conj() @ a_true_scan) / m0) ** 2, 1e-4))
        ax_a.plot(dphi_deg, np.clip(pat_eff, -35.0, 0.5), color=col, linestyle=ls, linewidth=1.4, label=lbl)

    ax_a.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1)
    ax_a.set_xlim(-180.0, 180.0)
    ax_a.set_ylim(-35.5, 1.5)
    ax_a.set_xlabel("Relative Azimuth Delta phi (deg)")
    ax_a.set_ylabel("Effective Array Gain (dB)")
    ax_a.set_title("(a) Subarray 0 Effective Beampattern Collapse Under Drift")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="lower right", fontsize=8)

    # (b) True-DOA array gain loss vs time across drift speeds
    ax_b = axes[0, 1]
    times = np.array([fr.time_s for fr in traj_stat.frames], dtype=float)
    speed_cols = {0.0: "black", 0.1: "#1f77b4", 0.2: "#2ca02c", 0.3: "#ff7f0e", 0.5: "#d62728"}
    for v_b, pack in drift_analysis["speed_results"].items():
        fld = pack["field"]
        tr = pack["traj"]
        gains_db = []
        for fr in tr.frames:
            t_i = fr.frame_idx
            g_k = []
            for k in range(fld.num_subarrays):
                u_t = unit_vector_from_theta_phi(fr.theta_true_rad[k], fr.phi_true_rad[k])
                w_nom = farfield_steering_vector(fld.known_rel_positions(k, t_i, dt), u_t, fld.wavelength)
                a_phys = farfield_steering_vector(fld.true_rel_positions(k, t_i, dt), u_t, fld.wavelength)
                g_k.append(abs(np.vdot(w_nom, a_phys) / fld.subarrays[k].initial_positions.shape[0]) ** 2)
            gains_db.append(10.0 * np.log10(max(float(np.mean(g_k)), 1e-4)))
        ax_b.plot(
            times,
            gains_db,
            color=speed_cols.get(v_b, "#333333"),
            linewidth=1.7,
            linestyle="--" if v_b == 0.0 else "-",
            label=f"v_b = {v_b:.1f} m/s",
        )
    ax_b.axhline(-3.0, color="#666666", linestyle=":", linewidth=1.2, label="-3 dB Mainlobe Loss")
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Mean True-DOA Array Gain (dB)")
    ax_b.set_title("(b) Mainlobe Gain Degradation vs Drift Speed & Time")
    ax_b.set_ylim(-20.0, 1.0)
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower left", fontsize=8)

    # (c) & (d) 2D Effective Beampattern at t=5.0 s (frame 10): Static vs Drifted
    f_cmp = 10
    theta_2d = np.deg2rad(np.arange(2.0, 88.0 + 1e-9, 1.5))
    phi_2d = np.deg2rad(np.arange(0.0, 360.0 + 1e-9, 2.0))
    th_m, ph_m = np.meshgrid(theta_2d, phi_2d, indexing="ij")
    u_2d = unit_vector_from_theta_phi(th_m.ravel(), ph_m.ravel())
    phi_2d_deg = np.rad2deg(phi_2d)
    theta_2d_deg = np.rad2deg(theta_2d)

    for ax2d, fld, fr, title_txt in [
        (axes[1, 0], field_stat, traj_stat.frames[f_cmp], f"(c) 2D Beampattern - Static (t={f_cmp*dt:.1f} s)"),
        (
            axes[1, 1],
            field_dr,
            traj_dr.frames[f_cmp],
            f"(d) 2D Effective Beampattern - Drifted v_b={ref_v:.1f} m/s (t={f_cmp*dt:.1f} s)",
        ),
    ]:
        rel_true = fld.true_rel_positions(0, f_cmp, dt)
        rel_known = fld.known_rel_positions(0, f_cmp, dt)
        m0 = rel_true.shape[0]
        w_stale = farfield_steering_vector(
            rel_known, unit_vector_from_theta_phi(fr.theta_hat_rad[0], fr.phi_hat_rad[0]), fld.wavelength
        )
        a_2d = farfield_steering_vector(rel_true, u_2d, fld.wavelength)
        pat_2d = 10.0 * np.log10(np.maximum(np.abs((w_stale.conj() @ a_2d) / m0) ** 2, 1e-4))
        pat_2d = np.clip(pat_2d, -25.0, 0.0).reshape(len(theta_2d), len(phi_2d))

        im = ax2d.pcolormesh(phi_2d_deg, theta_2d_deg, pat_2d, shading="auto", cmap="viridis", vmin=-25.0, vmax=0.0)
        ax2d.scatter(
            np.rad2deg(fr.phi_true_rad[0]),
            np.rad2deg(fr.theta_true_rad[0]),
            s=105,
            marker="o",
            facecolors="none",
            edgecolors="white",
            linewidths=1.8,
            label="True DOA",
        )
        ax2d.scatter(
            np.rad2deg(fr.phi_hat_rad[0]),
            np.rad2deg(fr.theta_hat_rad[0]),
            s=85,
            marker="x",
            color="#ff3b30",
            linewidths=1.8,
            label=f"MUSIC Est (err={fr.doa_errors_deg[0]:.1f} deg)",
        )
        ax2d.set_xlabel("Azimuth phi (deg)")
        ax2d.set_ylabel("Polar theta (deg)")
        ax2d.set_title(title_txt)
        ax2d.legend(loc="upper right", fontsize=8, framealpha=0.88)
        cbar = fig.colorbar(im, ax=ax2d, shrink=0.9)
        cbar.set_label("Effective Gain (dB)")

    fig.suptitle("Impact of Uncalibrated Buoy Drift on Subarray Beampattern (Subarray 0)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_drift_consensus_error_change(drift_analysis: dict, save_path: str | Path) -> None:
    """Compare static vs drifted consensus localization errors and Interface 2/3 ablations."""
    out = _ensure_parent(save_path)
    abl = drift_analysis["ablations"]
    ref_v = drift_analysis["ref_speed_mps"]
    traj_stat = abl["static"]["traj"]
    traj_uncal = abl["uncalibrated"]["traj"]
    traj_oracle = abl["oracle"]["traj"]
    traj_if2 = abl["interface2_only"]["traj"]
    traj_if3 = abl["interface3_only"]["traj"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)

    # (a) Per-iteration error tau=1..20: Static vs Drifted at t=3.0s (frame 6) & t=7.5s (frame 15)
    ax_a = axes[0, 0]
    for tr, f_idx, col, ls, lbl in [
        (traj_stat, 15, "black", "--", "Static (t=7.5 s)"),
        (traj_uncal, 6, "#ff7f0e", "-", f"Drifted v_b={ref_v:.1f} (t=3.0 s)"),
        (traj_uncal, 15, "#d62728", "-", f"Drifted v_b={ref_v:.1f} (t=7.5 s)"),
    ]:
        fr = tr.frames[f_idx]
        taus = fr.consensus_history.iterations[1:]
        p_hist = fr.consensus_history.pos_estimates_history[1:]
        err_mean = np.mean(np.linalg.norm(p_hist - fr.uav_pos_true[None, None, :], axis=-1), axis=1)
        ax_a.semilogy(taus, np.maximum(err_mean, 1e-3), linestyle=ls, marker="o", markersize=3.5, color=col, linewidth=1.6, label=lbl)
    ax_a.set_xlabel("Consensus Iteration tau")
    ax_a.set_ylabel("Mean-Node 3D Localization Error (m)")
    ax_a.set_title("(a) Consensus Convergence Onto Biased Solution Under Drift")
    ax_a.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_a.legend(loc="center right", fontsize=8)

    # (b) Post-consensus error vs trajectory time across drift speeds
    ax_b = axes[0, 1]
    times = np.array([fr.time_s for fr in traj_stat.frames], dtype=float)
    speed_cols = {0.0: "black", 0.1: "#1f77b4", 0.2: "#2ca02c", 0.3: "#ff7f0e", 0.5: "#d62728"}
    for v_b, pack in drift_analysis["speed_results"].items():
        errs = np.array([fr.pos_error_mean_m for fr in pack["traj"].frames], dtype=float)
        ax_b.semilogy(
            times,
            np.maximum(errs, 1e-3),
            color=speed_cols.get(v_b, "#333333"),
            linestyle="--" if v_b == 0.0 else "-",
            linewidth=1.6,
            label=f"Uncalibrated v_b={v_b:.1f} (RMSE={pack['traj'].summary['dist_pos_rmse_m']:.2f}m)",
        )
    errs_or = np.array([fr.pos_error_mean_m for fr in traj_oracle.frames], dtype=float)
    ax_b.semilogy(
        times,
        np.maximum(errs_or, 1e-3),
        color="#17becf",
        linestyle=":",
        linewidth=2.0,
        label=f"Oracle Calibrated v_b={ref_v:.1f} (RMSE={traj_oracle.summary['dist_pos_rmse_m']:.2f}m)",
    )
    ax_b.set_xlabel("Trajectory Time (s)")
    ax_b.set_ylabel("Post-Consensus 3D Error (m)")
    ax_b.set_title("(b) Post-Consensus Error Growth Across Drift Speeds")
    ax_b.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower right", fontsize=7.5)

    # (c) Interface 2 vs Interface 3 ablation at v_b = ref_v
    ax_c = axes[1, 0]
    for tr, col, ls, lbl in [
        (traj_stat, "black", "--", f"Static Baseline ({traj_stat.summary['dist_pos_rmse_m']:.2f} m)"),
        (traj_oracle, "#17becf", ":", f"Oracle Interfaces 2&3 ({traj_oracle.summary['dist_pos_rmse_m']:.2f} m)"),
        (traj_if3, "#2ca02c", "-.", f"Interface 3 Only: Anchor Drift ({traj_if3.summary['dist_pos_rmse_m']:.2f} m)"),
        (traj_if2, "#ff7f0e", "-", f"Interface 2 Only: Intra-Array ({traj_if2.summary['dist_pos_rmse_m']:.2f} m)"),
        (traj_uncal, "#d62728", "-", f"Full Uncalibrated Drift ({traj_uncal.summary['dist_pos_rmse_m']:.2f} m)"),
    ]:
        errs = np.array([fr.pos_error_mean_m for fr in tr.frames], dtype=float)
        ax_c.semilogy(times, np.maximum(errs, 1e-3), color=col, linestyle=ls, linewidth=1.7, label=lbl)
    ax_c.set_xlabel("Trajectory Time (s)")
    ax_c.set_ylabel("Post-Consensus 3D Error (m)")
    ax_c.set_title(f"(c) Interface 2 vs Interface 3 Drift Ablation (v_b={ref_v:.1f} m/s)")
    ax_c.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_c.legend(loc="lower right", fontsize=7.5)

    # (d) Overall RMSE vs drift speed v_b
    ax_d = axes[1, 1]
    rows = drift_analysis["speed_rows"]
    vs = [r["drift_speed_mps"] for r in rows]
    pos_rmses = [r["dist_pos_rmse_m"] for r in rows]
    doa_rmses = [r["doa_rmse_deg"] for r in rows]
    ld1 = ax_d.plot(vs, pos_rmses, "o-", linewidth=1.8, color="#1f77b4", label="3D Position RMSE (m)")
    ax_d.set_xlabel("Buoy Drift Speed v_b (m/s)")
    ax_d.set_ylabel("Trajectory 3D RMSE (m)", color="#1f77b4")
    ax_d.tick_params(axis="y", labelcolor="#1f77b4")
    ax_d.grid(True, linestyle=":", alpha=0.5)
    ax_d2 = ax_d.twinx()
    ld2 = ax_d2.plot(vs, doa_rmses, "s--", linewidth=1.6, color="#d62728", label="2D-MUSIC DOA RMSE (deg)")
    ax_d2.set_ylabel("DOA RMSE (deg)", color="#d62728")
    ax_d2.tick_params(axis="y", labelcolor="#d62728")
    ax_d.legend(ld1 + ld2, [ln.get_label() for ln in (ld1 + ld2)], loc="upper left", fontsize=8.5)
    ax_d.set_title("(d) Overall Trajectory Error vs Drift Speed")

    fig.suptitle("Consensus Localization Error Changes Under Uncalibrated Ocean-Current Drift", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_drift_nearfield_array_change(
    drift_analysis: dict, frame_idx: int = 10, save_path: str | Path = "fig_d3.png"
) -> None:
    """Compare static vs drifted formed near-field array geometry and XY beamfocusing."""
    out = _ensure_parent(save_path)
    config = drift_analysis["config"]
    topology = drift_analysis["topology"]
    dt = float(config.frame_interval_s)
    ref_v = drift_analysis["ref_speed_mps"]
    k_count = config.num_subarrays

    field_stat: BuoyFieldModel = drift_analysis["ablations"]["static"]["field"]
    traj_stat = drift_analysis["ablations"]["static"]["traj"]
    field_dr: BuoyFieldModel = drift_analysis["ablations"]["uncalibrated"]["field"]
    traj_dr = drift_analysis["ablations"]["uncalibrated"]["traj"]

    fr_stat = traj_stat.frames[frame_idx]
    fr_dr = traj_dr.frames[frame_idx]
    uav_true = fr_stat.uav_pos_true
    uav_stat_hat = np.mean(fr_stat.pos_estimates, axis=0)
    uav_dr_hat = np.mean(fr_dr.pos_estimates, axis=0)

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    fig = plt.figure(figsize=(14.2, 9.6), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.24)

    # (a) 3D Array & DOA rays under drift
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    masters_dr = np.vstack([field_dr.true_master_position(k, frame_idx, dt) for k in range(k_count)])
    for i in range(k_count):
        for j in range(i + 1, k_count):
            if topology.master_adjacency[i, j]:
                ax3d.plot(
                    [masters_dr[i, 0], masters_dr[j, 0]],
                    [masters_dr[i, 1], masters_dr[j, 1]],
                    [0.0, 0.0],
                    color="#888888",
                    linestyle="--",
                    linewidth=1.2,
                )
    for k in range(k_count):
        pos_k = field_dr.true_positions(k, frame_idx, dt)
        c = colors[k % len(colors)]
        ax3d.scatter(pos_k[1:, 0], pos_k[1:, 1], pos_k[1:, 2], s=14, color=c, alpha=0.8)
        ax3d.scatter(masters_dr[k, 0], masters_dr[k, 1], 0.0, s=65, marker="^", color=c, edgecolors="black")
        u_dr_k = unit_vector_from_theta_phi(fr_dr.theta_hat_rad[k], fr_dr.phi_hat_rad[k])
        ray_len = float(np.linalg.norm(uav_true - masters_dr[k])) * 1.1
        ray_end = field_dr.known_master_position(k, frame_idx, dt) + ray_len * u_dr_k
        mk_known = field_dr.known_master_position(k, frame_idx, dt)
        ax3d.plot([mk_known[0], ray_end[0]], [mk_known[1], ray_end[1]], [0.0, ray_end[2]], color=c, linewidth=1.4, alpha=0.85)

    ax3d.scatter(uav_true[0], uav_true[1], uav_true[2], s=135, marker="*", color="#ffdd00", edgecolors="black", label="True UAV", zorder=10)
    ax3d.scatter(uav_stat_hat[0], uav_stat_hat[1], uav_stat_hat[2], s=75, facecolors="none", edgecolors="#17becf", linewidths=2.0, label="Static Est.", zorder=11)
    ax3d.scatter(uav_dr_hat[0], uav_dr_hat[1], uav_dr_hat[2], s=85, marker="X", color="#d62728", label=f"Drifted Est. (err={fr_dr.pos_error_mean_m:.1f} m)", zorder=12)
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(f"(a) 3D Array & DOA Ray Miss Under Drift (t={frame_idx*dt:.1f} s, v_b={ref_v:.1f} m/s)")
    ax3d.legend(loc="upper left", fontsize=7.5)

    # (b) Zoomed Subarray 0 physical deformation overlay
    ax_sub = fig.add_subplot(gs[0, 1])
    p0_nom = field_dr.subarrays[0].initial_positions[:, :2]
    p0_dr = field_dr.true_positions(0, frame_idx, dt)[:, :2]
    e0_rms = float(np.sqrt(np.mean(np.sum(field_dr.intra_subarray_mismatch(0, frame_idx, dt)[:, :2] ** 2, axis=1))))
    ax_sub.scatter(p0_nom[1:, 0], p0_nom[1:, 1], s=55, facecolors="none", edgecolors="#1f77b4", linewidths=1.5, label="Nominal Slave (t=0)")
    ax_sub.scatter(p0_nom[0, 0], p0_nom[0, 1], s=110, marker="^", facecolors="none", edgecolors="#1f77b4", linewidths=1.6, label="Nominal Master (t=0)")
    ax_sub.scatter(p0_dr[1:, 0], p0_dr[1:, 1], s=50, color="#d62728", edgecolors="black", linewidths=0.5, label=f"Drifted Slave (t={frame_idx*dt:.1f} s)")
    ax_sub.scatter(p0_dr[0, 0], p0_dr[0, 1], s=110, marker="^", color="#d62728", edgecolors="black", linewidths=0.8, label=f"Drifted Master (t={frame_idx*dt:.1f} s)")
    for m in range(p0_nom.shape[0]):
        ax_sub.annotate(
            "",
            xy=(p0_dr[m, 0], p0_dr[m, 1]),
            xytext=(p0_nom[m, 0], p0_nom[m, 1]),
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.1},
        )
    ax_sub.set_aspect("equal", adjustable="box")
    ax_sub.set_xlabel("X (m)")
    ax_sub.set_ylabel("Y (m)")
    ax_sub.set_title(
        f"(b) Subarray 0 Drift Deformation (intra RMS={e0_rms:.2f} m = {e0_rms/field_dr.wavelength:.2f} lambda)"
    )
    ax_sub.grid(True, linestyle=":", alpha=0.5)
    ax_sub.legend(loc="best", fontsize=7.5)

    # (c) & (d) Near-field XY beamfocusing slice at z = uav_true[2]: Static vs Drifted
    all_stat = np.vstack([field_stat.true_positions(k, frame_idx, dt) for k in range(k_count)])
    all_nom = np.vstack([field_dr.subarrays[k].initial_positions for k in range(k_count)])
    all_dr = np.vstack([field_dr.true_positions(k, frame_idx, dt) for k in range(k_count)])
    k0 = 2.0 * np.pi / field_dr.wavelength
    n_tot = all_stat.shape[0]

    span = 12.0
    step = 0.15
    xs = np.arange(uav_true[0] - span, uav_true[0] + span + 1e-9, step)
    ys = np.arange(uav_true[1] - span, uav_true[1] + span + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, uav_true[2])])

    # Static focusing: physical=all_stat, steered to uav_stat_hat with nominal positions
    r_ref_stat = np.linalg.norm(all_stat - uav_stat_hat[None, :], axis=1)
    d_stat = np.linalg.norm(pts[:, None, :] - all_stat[None, :, :], axis=-1)
    foc_stat = np.abs(np.sum(np.exp(1j * k0 * (d_stat - r_ref_stat[None, :])), axis=1) / n_tot) ** 2
    foc_stat_db = np.clip(10.0 * np.log10(np.maximum(foc_stat, 1e-4)), -25.0, 0.0).reshape(gx.shape)

    # Drifted uncalibrated focusing: physical=all_dr, algorithm weights use all_nom -> uav_dr_hat
    r_ref_dr = np.linalg.norm(all_nom - uav_dr_hat[None, :], axis=1)
    d_dr = np.linalg.norm(pts[:, None, :] - all_dr[None, :, :], axis=-1)
    foc_dr = np.abs(np.sum(np.exp(1j * k0 * (d_dr - r_ref_dr[None, :])), axis=1) / n_tot) ** 2
    foc_dr_db = np.clip(10.0 * np.log10(np.maximum(foc_dr, 1e-4)), -25.0, 0.0).reshape(gx.shape)

    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.pcolormesh(xs, ys, foc_stat_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
    ax_c.scatter(uav_true[0], uav_true[1], s=135, marker="*", color="white", edgecolors="black", label="True UAV")
    ax_c.scatter(uav_stat_hat[0], uav_stat_hat[1], s=80, facecolors="none", edgecolors="#00f5d4", linewidths=2.0, label="Static Est.")
    ax_c.set_aspect("equal", adjustable="box")
    ax_c.set_xlabel("X (m)")
    ax_c.set_ylabel("Y (m)")
    ax_c.set_title(f"(c) Near-Field XY Focusing - Static (Peak={np.max(foc_stat_db):.2f} dB)")
    ax_c.legend(loc="upper right", fontsize=8, framealpha=0.88)
    fig.colorbar(im_c, ax=ax_c, shrink=0.9).set_label("Focusing Gain (dB)")

    ax_d = fig.add_subplot(gs[1, 1])
    im_d = ax_d.pcolormesh(xs, ys, foc_dr_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
    ax_d.scatter(uav_true[0], uav_true[1], s=135, marker="*", color="white", edgecolors="black", label="True UAV")
    if abs(uav_dr_hat[0] - uav_true[0]) <= span and abs(uav_dr_hat[1] - uav_true[1]) <= span:
        ax_d.scatter(uav_dr_hat[0], uav_dr_hat[1], s=85, marker="X", color="#00f5d4", label="Drifted Est.")
    ax_d.set_aspect("equal", adjustable="box")
    ax_d.set_xlabel("X (m)")
    ax_d.set_ylabel("Y (m)")
    ax_d.set_title(
        f"(d) Near-Field XY Focusing - Drifted Uncalibrated (Peak={np.max(foc_dr_db):.2f} dB)"
    )
    ax_d.legend(loc="upper right", fontsize=8, framealpha=0.88)
    fig.colorbar(im_d, ax=ax_d, shrink=0.9).set_label("Focusing Gain (dB)")

    fig.suptitle(
        f"Formed Near-Field Array & Focusing Degradation Under Drift (t={frame_idx*dt:.1f} s, v_b={ref_v:.1f} m/s)",
        fontsize=12.5,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
