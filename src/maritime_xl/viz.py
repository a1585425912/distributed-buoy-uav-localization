"""Publication-quality visualization helpers for maritime XL buoy-array experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from .geometry import MaritimeArrayGeometry


PALETTE = {
    "two_step_ls": "#55A868",
    "two_step_gn": "#4C72B0",
    "nc_dpd": "#DD8452",
    "coherent_nf": "#C44E52",
    "crlb_nc": "#2F4B7C",
    "crlb_coh": "#111111",
    "local_svd": "#8C564B",
    "global_svd": "#9467BD",
    "param_ff": "#55A868",
    "param_nf": "#DD8452",
    "hybrid_blind": "#C44E52",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_geometry_and_subarrays(
    geom: MaritimeArrayGeometry,
    uav_pos: np.ndarray,
    pos_nc: np.ndarray,
    pos_coh: np.ndarray,
    u_hats: np.ndarray,
    regime: dict,
    out_path: str | Path,
) -> None:
    """Fig 1: 3D maritime scenario + 2D top-down layout with zoomed 3x3 subarray inset."""
    _apply_style()
    fig = plt.figure(figsize=(13.5, 5.8))

    # Left: 3D view
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for k, sa in enumerate(geom.subarrays):
        ax3d.scatter(
            sa.positions[:, 0],
            sa.positions[:, 1],
            sa.positions[:, 2],
            s=22,
            color="#1F77B4",
            label="Buoy Subarrays (4x9)" if k == 0 else None,
        )
        ray_end = sa.center + 175.0 * u_hats[k]
        ax3d.plot(
            [sa.center[0], ray_end[0]],
            [sa.center[1], ray_end[1]],
            [sa.center[2], ray_end[2]],
            linestyle="--",
            linewidth=1.1,
            color="#4C72B0",
            alpha=0.75,
            label="2D-DOA Bearing Rays" if k == 0 else None,
        )
        ax3d.text(sa.center[0], sa.center[1], 6.0, f"SA{k}", fontsize=8.5, ha="center")

    ax3d.scatter(
        [uav_pos[0]], [uav_pos[1]], [uav_pos[2]],
        marker="*", s=220, color="#D62728", zorder=10, label="True UAV",
    )
    ax3d.scatter(
        [pos_nc[0]], [pos_nc[1]], [pos_nc[2]],
        marker="^", s=75, color="#DD8452", zorder=9, label="NC-DPD Est.",
    )
    ax3d.scatter(
        [pos_coh[0]], [pos_coh[1]], [pos_coh[2]],
        marker="o", s=55, facecolors="none", edgecolors="#111111", linewidths=1.5,
        zorder=9, label="Coherent NF-MUSIC",
    )
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z / Altitude (m)")
    ax3d.set_xlim(-110, 110)
    ax3d.set_ylim(-110, 110)
    ax3d.set_zlim(0, 140)
    ax3d.set_title("3D Maritime Cooperative Buoy-UAV Scenario")
    ax3d.legend(loc="upper left", framealpha=0.9)

    # Right: Top-down XY view + inset of Subarray 0
    ax2d = fig.add_subplot(1, 2, 2)
    for k, sa in enumerate(geom.subarrays):
        ax2d.scatter(
            sa.positions[:, 0], sa.positions[:, 1], s=25, color="#1F77B4",
            label="Buoys (d = lambda/2 = 1.0 m)" if k == 0 else None,
        )
        ax2d.plot(
            [sa.center[0], uav_pos[0]],
            [sa.center[1], uav_pos[1]],
            linestyle=":",
            color="#7F7F7F",
            linewidth=1.0,
        )
        ax2d.text(sa.center[0] + 5.0, sa.center[1] + 5.0, f"SA{k}", fontsize=9, fontweight="bold")

    ax2d.scatter([uav_pos[0]], [uav_pos[1]], marker="*", s=220, color="#D62728", zorder=10, label="True UAV")
    ax2d.scatter([pos_nc[0]], [pos_nc[1]], marker="^", s=80, color="#DD8452", zorder=9, label="NC-DPD Est.")
    ax2d.scatter(
        [pos_coh[0]], [pos_coh[1]], marker="o", s=65, facecolors="none",
        edgecolors="#111111", linewidths=1.6, zorder=9, label="Coherent NF-MUSIC",
    )

    info_txt = (
        f"fc = {regime['carrier_freq_hz']/1e6:.0f} MHz, lambda = {regime['wavelength_m']:.1f} m\n"
        f"R_sub = {regime['r_rayleigh_sub_m']:.1f} m << r_k ({regime['min_slant_range_m']:.0f}-{regime['max_slant_range_m']:.0f} m)\n"
        f"R_global = {regime['r_rayleigh_global_m']/1e3:.1f} km >> r_k (XL Near-Field)\n"
        f"Max intra-SA planar phase err: {regime['max_intra_subarray_phase_err_deg']:.2f} deg"
    )
    ax2d.text(
        0.02, 0.98, info_txt, transform=ax2d.transAxes, va="top", ha="left",
        fontsize=8.2, bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="#CCCCCC"),
    )
    ax2d.set_xlabel("X (m)")
    ax2d.set_ylabel("Y (m)")
    ax2d.set_xlim(-115, 115)
    ax2d.set_ylim(-115, 115)
    ax2d.set_aspect("equal")
    ax2d.set_title("Top-Down Sea-Surface Topology & Subarray Zoom")
    ax2d.legend(loc="lower right", framealpha=0.9)

    ax_ins = inset_axes(ax2d, width="30%", height="30%", loc="upper right", borderpad=1.2)
    sa0 = geom.subarrays[0]
    ax_ins.scatter(sa0.positions[:, 0], sa0.positions[:, 1], s=40, color="#1F77B4")
    ax_ins.set_title("SA0 (3x3 URA, d=1m)", fontsize=8)
    ax_ins.set_xlim(sa0.center[0] - 2.0, sa0.center[0] + 2.0)
    ax_ins.set_ylim(sa0.center[1] - 2.0, sa0.center[1] + 2.0)
    ax_ins.tick_params(labelsize=7)
    ax_ins.set_aspect("equal")

    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.10, top=0.90, wspace=0.18)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_irregular_topologies_and_spectra(
    topo_keys: list[str],
    topo_titles: dict[str, str],
    geoms_dict: dict[str, MaritimeArrayGeometry],
    regimes_dict: dict[str, dict],
    spectra_dict: dict[str, dict],
    true_az_deg: dict[str, float],
    true_el_deg: dict[str, float],
    est_az_deg: dict[str, float],
    est_el_deg: dict[str, float],
    out_path: str | Path,
) -> None:
    """Fig 1 (Irregular): 2x3 comparison of SA0 buoy geometries and 2D-MUSIC DOA spectra."""
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6))

    for col, key in enumerate(topo_keys):
        geom = geoms_dict[key]
        reg = regimes_dict[key]
        sa0 = geom.subarrays[0]

        ax_top = axes[0, col]
        ax_top.scatter(sa0.offsets[:, 0], sa0.offsets[:, 1], s=55, color="#1F77B4", zorder=5)
        for m in range(sa0.offsets.shape[0]):
            ax_top.text(sa0.offsets[m, 0] + 0.12, sa0.offsets[m, 1] + 0.12, f"{m}", fontsize=7.5, color="#333333")
        lim = max(4.6, float(np.max(np.abs(sa0.offsets[:, :2]))) + 0.8)
        ax_top.set_xlim(-lim, lim)
        ax_top.set_ylim(-lim, lim)
        ax_top.set_aspect("equal")
        ax_top.set_xlabel("Local X (m)")
        ax_top.set_ylabel("Local Y (m)")
        ax_top.set_title(
            f"{topo_titles[key]}\n"
            f"D_sub={reg['d_sub_m']:.2f}m, R_sub={reg['r_rayleigh_sub_m']:.1f}m, "
            f"min_d={reg['min_inter_buoy_spacing_m']:.2f}m"
        )

        ax_bot = axes[1, col]
        sp = spectra_dict[key]
        im = ax_bot.pcolormesh(
            sp["az_deg"], sp["el_deg"], sp["music_db"].T,
            shading="auto", cmap="viridis", vmin=-25.0, vmax=0.0,
        )
        ax_bot.scatter(
            [true_az_deg[key]], [true_el_deg[key]],
            marker="+", s=130, color="#FFFFFF", linewidths=2.0, label="True DOA",
        )
        ax_bot.scatter(
            [est_az_deg[key]], [est_el_deg[key]],
            marker="o", s=70, facecolors="none", edgecolors="#FF3333", linewidths=1.8, label="2D-MUSIC Est.",
        )
        ax_bot.set_xlabel("Azimuth (deg)")
        ax_bot.set_ylabel("Elevation (deg)")
        ax_bot.set_title(
            f"SA0 2D-MUSIC Spectrum (SNR=20 dB, LoS)\n"
            f"True=({true_az_deg[key]:.1f}°, {true_el_deg[key]:.1f}°), "
            f"Est=({est_az_deg[key]:.1f}°, {est_el_deg[key]:.1f}°)"
        )
        ax_bot.legend(loc="upper right", framealpha=0.88)
        fig.colorbar(im, ax=ax_bot, label="Norm. Spectrum (dB)")

    fig.suptitle("Scrambled Buoy Spacings: Subarray Geometry & Local 2D-MUSIC Beampatterns", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_irregular_rmse_vs_snr(
    snr_vals: np.ndarray,
    topo_keys: list[str],
    topo_titles: dict[str, str],
    results_los_by_topo: dict[str, dict],
    results_ric_by_topo: dict[str, dict],
    rician_k_db: float,
    out_path: str | Path,
) -> None:
    """Fig 2 (Irregular): 3D RMSE vs SNR across regular and scrambled buoy topologies."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True)
    colors = {
        "regular_ura": "#4C72B0",
        "scrambled_compact": "#DD8452",
        "scrambled_sparse": "#C44E52",
    }

    panels = [
        (axes[0], results_los_by_topo, "Pure LoS Channel (Known Scrambled Coordinates)"),
        (axes[1], results_ric_by_topo, f"Maritime Rician Channel (K = {rician_k_db:.0f} dB)"),
    ]

    for ax, res_map, title in panels:
        for key in topo_keys:
            res = res_map[key]
            c = colors[key]
            lbl = topo_titles[key]
            ax.semilogy(snr_vals, res["rmse_nc_dpd"], "^--", color=c, alpha=0.75, label=f"{lbl} — NC-DPD")
            ax.semilogy(snr_vals, res["rmse_coherent_nf_hybrid"], "o:", color=c, alpha=0.85, label=f"{lbl} — Coh. NF (Hybrid)")
            ax.semilogy(snr_vals, res["rmse_coherent_nf_exact"], "D-", color=c, linewidth=2.0, label=f"{lbl} — Coh. NF (Exact)")

        ax.semilogy(snr_vals, res_map[topo_keys[0]]["crlb_coh_3d"], "-.", color="#111111", linewidth=1.4, label="Coherent CRLB (Regular)")
        ax.semilogy(snr_vals, res_map[topo_keys[-1]]["crlb_nc_3d"], ":", color="#555555", linewidth=1.5, label="Non-Coherent CRLB (Sparse)")

        ax.set_xlabel("Per-Element SNR (dB)")
        ax.set_title(title)
        ax.set_ylim(2e-3, 1.5e1)

    axes[0].set_ylabel("3D Position RMSE (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("High-SNR Localization with Scrambled Buoy Spacings (Regular vs. Irregular Subarrays)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0.14, 1, 0.94])
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=8.0,
        framealpha=0.95,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_mismatch(
    sigma_lambda_vals: np.ndarray,
    res_snr20: dict,
    res_snr30: dict,
    out_path: str | Path,
) -> None:
    """Fig 3 (Irregular): Impact of unknown buoy spacing/position perturbations vs SNR."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    ax.semilogy(sigma_lambda_vals, res_snr20["rmse_two_step_gn"], "o--", color="#4C72B0", label="Two-Step GN (SNR=20 dB)")
    ax.semilogy(sigma_lambda_vals, res_snr30["rmse_two_step_gn"], "o-", color="#1F4E8C", linewidth=1.9, label="Two-Step GN (SNR=30 dB)")
    ax.semilogy(sigma_lambda_vals, res_snr20["rmse_nc_dpd"], "^--", color="#DD8452", label="NC-DPD (SNR=20 dB)")
    ax.semilogy(sigma_lambda_vals, res_snr30["rmse_nc_dpd"], "^-", color="#B85A1A", linewidth=1.9, label="NC-DPD (SNR=30 dB)")
    ax.semilogy(sigma_lambda_vals, res_snr20["rmse_coherent_nf_exact"], "D--", color="#E06C75", label="Coherent NF-MUSIC (SNR=20 dB)")
    ax.semilogy(sigma_lambda_vals, res_snr30["rmse_coherent_nf_exact"], "D-", color="#A61C24", linewidth=2.2, label="Coherent NF-MUSIC (SNR=30 dB)")

    ax.set_xlabel(r"Unknown Buoy Position Perturbation $\sigma_{\mathrm{pos}} / \lambda$")
    ax.set_ylabel("3D Position RMSE (m)")
    ax.set_title("Effect of Unknown Scrambled Buoy Spacings (Uncalibrated Array Mismatch, Pure LoS)")
    ax.set_ylim(3e-3, 3e2)
    ax.legend(loc="lower right", ncol=2, fontsize=8.3, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_local_farfield_doa(
    spectra_list: list[dict],
    true_az_deg: list[float],
    true_el_deg: list[float],
    est_az_deg: list[float],
    est_el_deg: list[float],
    snr_db: float,
    rician_k_db: float,
    out_path: str | Path,
) -> None:
    """Fig 2: Per-subarray 2D-MUSIC azimuth-elevation spectra + CBF/Capon/MUSIC azimuth cut."""
    _apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    panel_coords = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for k, (r, c) in enumerate(panel_coords):
        ax = axes[r, c]
        sp = spectra_list[k]
        az_vec = sp["az_deg"]
        el_vec = sp["el_deg"]
        z_db = sp["music_db"].T  # (n_el, n_az)
        im = ax.pcolormesh(
            az_vec, el_vec, z_db, shading="auto", cmap="viridis", vmin=-25.0, vmax=0.0
        )
        ax.scatter(
            [true_az_deg[k]], [true_el_deg[k]], marker="+", s=130,
            color="#FFFFFF", linewidths=2.0, label="True DOA",
        )
        ax.scatter(
            [est_az_deg[k]], [est_el_deg[k]], marker="o", s=70,
            facecolors="none", edgecolors="#FF3333", linewidths=1.8, label="2D-MUSIC Est.",
        )
        ax.set_title(
            f"Subarray {k} 2D-MUSIC (True: {true_az_deg[k]:.1f}°, {true_el_deg[k]:.1f}°)"
        )
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.legend(loc="upper right", framealpha=0.85)
        fig.colorbar(im, ax=ax, label="Norm. Spectrum (dB)")

    # Right column: 1D azimuth & elevation cuts for Subarray 0 comparing CBF, Capon, MUSIC
    sp0 = spectra_list[0]
    el_idx = int(np.argmin(np.abs(sp0["el_deg"] - true_el_deg[0])))
    ax_az = axes[0, 2]
    ax_az.plot(sp0["az_deg"], sp0["cbf_db"][:, el_idx], label="CBF (Bartlett)", linestyle=":", linewidth=1.6)
    ax_az.plot(sp0["az_deg"], sp0["capon_db"][:, el_idx], label="Capon (MVDR)", linestyle="--", linewidth=1.6)
    ax_az.plot(sp0["az_deg"], sp0["music_db"][:, el_idx], label="2D-MUSIC", linewidth=2.0, color="#C44E52")
    ax_az.axvline(true_az_deg[0], color="#111111", linestyle="-.", linewidth=1.1, label="True Azimuth")
    ax_az.set_xlim(-180, 180)
    ax_az.set_ylim(-30, 2)
    ax_az.set_xlabel("Azimuth (deg)")
    ax_az.set_ylabel("Normalized Spectrum (dB)")
    ax_az.set_title(f"SA0 Azimuth Cut @ El={sp0['el_deg'][el_idx]:.1f}°")
    ax_az.legend(loc="lower left", framealpha=0.9)

    az_idx = int(np.argmin(np.abs(sp0["az_deg"] - true_az_deg[0])))
    ax_el = axes[1, 2]
    ax_el.plot(sp0["el_deg"], sp0["cbf_db"][az_idx, :], label="CBF (Bartlett)", linestyle=":", linewidth=1.6)
    ax_el.plot(sp0["el_deg"], sp0["capon_db"][az_idx, :], label="Capon (MVDR)", linestyle="--", linewidth=1.6)
    ax_el.plot(sp0["el_deg"], sp0["music_db"][az_idx, :], label="2D-MUSIC", linewidth=2.0, color="#C44E52")
    ax_el.axvline(true_el_deg[0], color="#111111", linestyle="-.", linewidth=1.1, label="True Elevation")
    ax_el.set_ylim(-30, 2)
    ax_el.set_xlabel("Elevation (deg)")
    ax_el.set_ylabel("Normalized Spectrum (dB)")
    ax_el.set_title(f"SA0 Elevation Cut @ Az={sp0['az_deg'][az_idx]:.1f}°")
    ax_el.legend(loc="lower left", framealpha=0.9)

    k_str = "LoS" if np.isinf(rician_k_db) else f"Rician K={rician_k_db:.0f} dB"
    fig.suptitle(f"Local Far-Field Subarray 2D-DOA Estimation (SNR = {snr_db:.0f} dB, {k_str})", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_global_nearfield_spectrum(
    x_wide: np.ndarray,
    y_wide: np.ndarray,
    nc_xy_db: np.ndarray,
    x_zoom: np.ndarray,
    y_zoom: np.ndarray,
    coh_xy_db: np.ndarray,
    z_zoom: np.ndarray,
    coh_xz_db: np.ndarray,
    uav_pos: np.ndarray,
    pos_nc: np.ndarray,
    pos_coh: np.ndarray,
    snr_db: float,
    rician_k_db: float,
    out_path: str | Path,
) -> None:
    """Fig 3: Global NC-DPD vs Coherent XL Near-Field 3D-MUSIC spatial focusing slices."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel 1: NC-DPD wide XY slice
    ax0 = axes[0]
    im0 = ax0.pcolormesh(x_wide, y_wide, nc_xy_db.T, shading="auto", cmap="plasma")
    ax0.scatter([uav_pos[0]], [uav_pos[1]], marker="*", s=160, color="#FFFFFF", edgecolors="#111111", label="True UAV")
    ax0.scatter([pos_nc[0]], [pos_nc[1]], marker="^", s=70, color="#00E5FF", edgecolors="#111111", label="NC-DPD")
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_aspect("equal")
    ax0.set_title("NC-DPD XY Slice (z = 100 m)\nAmbiguity-Free Coarse Basin")
    ax0.legend(loc="upper right", framealpha=0.85)
    fig.colorbar(im0, ax=ax0, label="Pseudo-Spectrum (dB)")

    # Panel 2: Coherent NF-MUSIC zoomed XY slice (shows sharp main lobe + grating lobes)
    ax1 = axes[1]
    im1 = ax1.pcolormesh(x_zoom, y_zoom, coh_xy_db.T, shading="auto", cmap="inferno")
    ax1.scatter([uav_pos[0]], [uav_pos[1]], marker="*", s=170, color="#FFFFFF", edgecolors="#111111", label="True UAV")
    ax1.scatter([pos_coh[0]], [pos_coh[1]], marker="o", s=70, facecolors="none", edgecolors="#00FF88", linewidths=1.8, label="Coh. NF-MUSIC")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_aspect("equal")
    ax1.set_title("Coherent XL NF-MUSIC XY Zoom\nWavelength-Scale Main Lobe + Grating Lobes")
    ax1.legend(loc="upper right", framealpha=0.85)
    fig.colorbar(im1, ax=ax1, label="Pseudo-Spectrum (dB)")

    # Panel 3: Coherent NF-MUSIC zoomed XZ slice (3D range/altitude focusing)
    ax2 = axes[2]
    im2 = ax2.pcolormesh(x_zoom, z_zoom, coh_xz_db.T, shading="auto", cmap="inferno")
    ax2.scatter([uav_pos[0]], [uav_pos[2]], marker="*", s=170, color="#FFFFFF", edgecolors="#111111", label="True UAV")
    ax2.scatter([pos_coh[0]], [pos_coh[2]], marker="o", s=70, facecolors="none", edgecolors="#00FF88", linewidths=1.8, label="Coh. NF-MUSIC")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z / Altitude (m)")
    ax2.set_title("Coherent XL NF-MUSIC XZ Zoom\n3D Near-Field Altitude Focusing")
    ax2.legend(loc="upper right", framealpha=0.85)
    fig.colorbar(im2, ax=ax2, label="Pseudo-Spectrum (dB)")

    k_str = "Pure LoS" if np.isinf(rician_k_db) else f"Rician K={rician_k_db:.0f} dB"
    fig.suptitle(f"Cooperative XL Near-Field Spatial Spectrum Focusing (SNR = {snr_db:.0f} dB, {k_str})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_rmse_vs_snr(
    snr_vals: np.ndarray,
    results_los: dict,
    results_rician: dict,
    rician_k_db: float,
    out_path: str | Path,
) -> None:
    """Fig 4: 3D Localization RMSE vs SNR for Pure LoS and Maritime Rician against CRLBs."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)

    panels = [
        (axes[0], results_los, "Pure LoS Channel (Exact Spherical Wave)"),
        (axes[1], results_rician, f"Maritime Rician Channel (K = {rician_k_db:.0f} dB)"),
    ]

    for ax, res, title in panels:
        ax.semilogy(snr_vals, res["rmse_two_step_ls"], "s--", color=PALETTE["two_step_ls"], label="Two-Step (2D-MUSIC + LS)")
        ax.semilogy(snr_vals, res["rmse_two_step_gn"], "o-", color=PALETTE["two_step_gn"], label="Two-Step (2D-MUSIC + GN)")
        ax.semilogy(snr_vals, res["rmse_nc_dpd"], "^-", color=PALETTE["nc_dpd"], label="Non-Coherent DPD (NC-DPD)")
        ax.semilogy(snr_vals, res["rmse_coherent_nf"], "D-", color=PALETTE["coherent_nf"], linewidth=2.0, label="Coherent XL NF-MUSIC")
        ax.semilogy(snr_vals, res["crlb_nc_3d"], ":", color=PALETTE["crlb_nc"], linewidth=1.8, label="Non-Coherent CRLB (Bearing-Only)")
        ax.semilogy(snr_vals, res["crlb_coh_3d"], "-.", color=PALETTE["crlb_coh"], linewidth=1.8, label="Coherent XL NF CRLB")

        ax.set_xlabel("Per-Element SNR (dB)")
        ax.set_title(title)
        ax.set_ylim(1e-3, 1e2)
        ax.legend(loc="upper right", framealpha=0.92)

    axes[0].set_ylabel("3D Position RMSE (m)")
    fig.suptitle("3D UAV Localization RMSE vs. SNR: Far-Field Subarrays vs. Cooperative XL Near-Field", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_blind_channel_nmse(
    snr_vals: np.ndarray,
    results_los: dict,
    results_rician: dict,
    rician_k_db: float,
    out_path: str | Path,
) -> None:
    """Fig 5: Blind Channel Estimation Phase-Invariant NMSE (dB) vs SNR."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)

    panels = [
        (axes[0], results_los, "Pure LoS Channel"),
        (axes[1], results_rician, f"Maritime Rician Channel (K = {rician_k_db:.0f} dB)"),
    ]

    for ax, res, title in panels:
        ax.plot(snr_vals, res["nmse_db_local_svd"], "v--", color=PALETTE["local_svd"], label="Local Blind SVD (Per-SA)")
        ax.plot(snr_vals, res["nmse_db_global_svd"], "o-", color=PALETTE["global_svd"], label="Global XL Blind SVD (Unstructured)")
        ax.plot(snr_vals, res["nmse_db_param_ff"], "s--", color=PALETTE["param_ff"], label="Parametric Local FF (DOA)")
        ax.plot(snr_vals, res["nmse_db_param_nf"], "^-", color=PALETTE["param_nf"], label="Parametric Global XL NF (LoS)")
        ax.plot(snr_vals, res["nmse_db_hybrid"], "D-", color=PALETTE["hybrid_blind"], linewidth=2.0, label="Hybrid Shrinkage Blind Est.")

        ax.set_xlabel("Per-Element SNR (dB)")
        ax.set_title(title)
        ax.set_ylim(-42, 2)
        ax.legend(loc="upper right", framealpha=0.92)

    axes[0].set_ylabel("Phase-Invariant Channel NMSE (dB)")
    fig.suptitle("Blind Channel Estimation NMSE vs. SNR (No Pilot / Unknown Signal)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_sweeps(
    snap_res: dict,
    rician_res: dict,
    out_path: str | Path,
) -> None:
    """Fig 6: Sensitivity to Snapshot Count T (left) and Rician K-Factor (right)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: RMSE vs Snapshots T
    ax0 = axes[0]
    t_vals = snap_res["snapshots"]
    ax0.loglog(t_vals, snap_res["rmse_two_step_gn"], "o-", color=PALETTE["two_step_gn"], label="Two-Step (2D-MUSIC + GN)")
    ax0.loglog(t_vals, snap_res["rmse_nc_dpd"], "^-", color=PALETTE["nc_dpd"], label="Non-Coherent DPD")
    ax0.loglog(t_vals, snap_res["rmse_coherent_nf"], "D-", color=PALETTE["coherent_nf"], linewidth=2.0, label="Coherent XL NF-MUSIC")
    ax0.loglog(t_vals, snap_res["crlb_nc_3d"], ":", color=PALETTE["crlb_nc"], linewidth=1.7, label="Non-Coherent CRLB")
    ax0.loglog(t_vals, snap_res["crlb_coh_3d"], "-.", color=PALETTE["crlb_coh"], linewidth=1.7, label="Coherent XL NF CRLB")
    ax0.set_xlabel("Number of Snapshots T")
    ax0.set_ylabel("3D Position RMSE (m)")
    k_str = (
        "Pure LoS"
        if np.isinf(snap_res["rician_k_db"])
        else f"Rician K = {snap_res['rician_k_db']:.0f} dB"
    )
    ax0.set_title(f"3D Localization RMSE vs. Snapshots T\n(SNR = {snap_res['snr_db']:.0f} dB, {k_str})")
    ax0.legend(loc="lower left", framealpha=0.92)

    # Right: RMSE & Channel NMSE vs Rician K-factor
    ax1 = axes[1]
    k_labels = rician_res["k_labels"]
    x_idx = np.arange(len(k_labels))
    l1 = ax1.semilogy(x_idx, rician_res["rmse_two_step_gn"], "o-", color=PALETTE["two_step_gn"], label="Two-Step GN RMSE (m)")
    l2 = ax1.semilogy(x_idx, rician_res["rmse_nc_dpd"], "^-", color=PALETTE["nc_dpd"], label="NC-DPD RMSE (m)")
    l3 = ax1.semilogy(x_idx, rician_res["rmse_coherent_nf"], "D-", color=PALETTE["coherent_nf"], linewidth=2.0, label="Coherent NF-MUSIC RMSE (m)")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(k_labels)
    ax1.set_xlabel("Rician K-Factor")
    ax1.set_ylabel("3D Position RMSE (m)")
    ax1.set_title(f"Multipath Sensitivity vs. Rician K-Factor\n(SNR = {rician_res['snr_db']:.0f} dB, T = {rician_res['num_snapshots']})")

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    l4 = ax1_r.plot(x_idx, rician_res["nmse_db_param_nf"], "s--", color="#2CA02C", label="Parametric NF Ch. NMSE (dB)")
    l5 = ax1_r.plot(x_idx, rician_res["nmse_db_hybrid"], "P--", color="#9467BD", linewidth=1.8, label="Hybrid Shrinkage Ch. NMSE (dB)")
    ax1_r.set_ylabel("Blind Channel NMSE (dB)")
    ax1_r.set_ylim(-44, 0)

    lines = l1 + l2 + l3 + l4 + l5
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.10, top=0.90, wspace=0.18)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sync_topology_and_holdover(
    offsets: np.ndarray,
    tree_2hop: dict,
    times_ms: np.ndarray,
    eff_curves: dict[str, np.ndarray],
    out_path: str | Path,
) -> None:
    """Fig 1 (Sync): Master-Slave neighbor broadcast tree + coherent combining efficiency holdover."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Master-Slave broadcast graph on 3x3 subarray
    ax0 = axes[0]
    master_idx = tree_2hop["master_index"]
    parents = tree_2hop["tree_parents"]
    hops = tree_2hop["hop_depths"]

    # Draw 1-hop vs 2-hop relay links
    labeled_1hop = False
    labeled_2hop = False
    for m in range(offsets.shape[0]):
        p = int(parents[m])
        if p < 0:
            continue
        x0, y0 = offsets[p, 0], offsets[p, 1]
        x1, y1 = offsets[m, 0], offsets[m, 1]
        d_pm = float(np.linalg.norm(offsets[m] - offsets[p]))
        if hops[m] == 1:
            ax0.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#4C72B0", lw=1.8, shrinkA=9, shrinkB=9),
            )
            if not labeled_1hop:
                ax0.plot([], [], color="#4C72B0", lw=1.8, label="1-Hop Master Broadcast")
                labeled_1hop = True
        else:
            ax0.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1.6, ls="--", shrinkA=9, shrinkB=9),
            )
            if not labeled_2hop:
                ax0.plot([], [], color="#DD8452", lw=1.6, ls="--", label="2-Hop Neighbor Relay")
                labeled_2hop = True
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ax0.text(xm + 0.04, ym + 0.04, f"{d_pm:.2f}m", fontsize=7.5, color="#333333")

    hop1_idx = [i for i in range(offsets.shape[0]) if hops[i] == 1]
    hop2_idx = [i for i in range(offsets.shape[0]) if hops[i] == 2]
    ax0.scatter(
        [offsets[master_idx, 0]],
        [offsets[master_idx, 1]],
        marker="*",
        s=260,
        color="#D62728",
        zorder=10,
        label=f"Master Buoy (#{master_idx})",
    )
    if hop1_idx:
        ax0.scatter(
            offsets[hop1_idx, 0],
            offsets[hop1_idx, 1],
            s=95,
            color="#4C72B0",
            zorder=8,
            label="1-Hop Slave Buoys",
        )
    if hop2_idx:
        ax0.scatter(
            offsets[hop2_idx, 0],
            offsets[hop2_idx, 1],
            s=95,
            marker="s",
            color="#DD8452",
            zorder=8,
            label="2-Hop Slave Buoys",
        )
    for m in range(offsets.shape[0]):
        ax0.text(offsets[m, 0] - 0.16, offsets[m, 1] + 0.14, f"B{m}", fontsize=8.5, fontweight="bold")

    lim = max(1.6, float(np.max(np.abs(offsets[:, :2]))) + 0.55)
    ax0.set_xlim(-lim, lim)
    ax0.set_ylim(-lim, lim)
    ax0.set_aspect("equal")
    ax0.set_xlabel("Local X (m)")
    ax0.set_ylabel("Local Y (m)")
    ax0.set_title("Single-Antenna Subarray Master-Slave Broadcast Tree\n(Known Neighbor Distances d_ij)")
    ax0.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Right: Coherent combining efficiency holdover over listening window
    ax1 = axes[1]
    styles = [
        ("ideal", "Ideal Sync (eta = 1)", "-.", "#111111", 1.6),
        ("ml_1hop", "ML CFO+Phase (1-Hop Star)", "-", "#C44E52", 2.2),
        ("ml_2hop", "ML CFO+Phase (2-Hop Relay)", "-", "#DD8452", 1.9),
        ("lr_1hop", "L&R CFO+Phase (1-Hop Star)", "--", "#4C72B0", 1.8),
        ("phase_only", "Phase-Only (No CFO Est.)", ":", "#9467BD", 2.0),
        ("unsynced", "Unsynced (Free-Running LOs)", ":", "#7F7F7F", 1.6),
    ]
    for key, label, ls, color, lw in styles:
        if key in eff_curves:
            ax1.plot(times_ms, eff_curves[key], linestyle=ls, color=color, linewidth=lw, label=label)

    ax1.set_xlabel("Time Since Sync Start (ms)")
    ax1.set_ylabel(r"Coherent Combining Efficiency $\eta(t)$")
    ax1.set_ylim(-0.03, 1.06)
    ax1.set_title("Subarray Coherent Holdover Over Listening Window\n(Sync SNR = 15 dB, CFO std = 150 Hz)")
    ax1.legend(loc="center right", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sync_accuracy_vs_snr(
    snr_vals: np.ndarray,
    results_by_mode: dict[str, dict],
    crlb_1hop: dict,
    out_path: str | Path,
) -> None:
    """Fig 2 (Sync): CFO RMSE (Hz) and Listening-Midpoint Residual Phase RMSE (deg) vs Sync SNR."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: CFO RMSE (Hz)
    ax0 = axes[0]
    mode_styles = [
        ("lr_1hop", "L&R (1-Hop Star)", "o--", "#4C72B0"),
        ("ml_1hop", "ML (1-Hop Star)", "D-", "#C44E52"),
        ("ml_2hop", "ML (2-Hop Relay)", "^-", "#DD8452"),
        ("ml_irregular", "ML (Irregular SA, R=2.2m)", "s:", "#2CA02C"),
    ]
    for key, lbl, fmt, col in mode_styles:
        ax0.semilogy(snr_vals, results_by_mode[key]["cfo_rmse_hz"], fmt, color=col, linewidth=1.9, label=lbl)
    ax0.semilogy(snr_vals, crlb_1hop["cfo_rmse_hz"], "-.", color="#111111", linewidth=1.7, label="Rife-Boorstyn CFO CRLB (1-Hop)")
    ax0.set_xlabel("Sync Broadcast Link SNR (dB)")
    ax0.set_ylabel("Residual CFO RMSE (Hz)")
    ax0.set_title("Relative CFO Estimation Accuracy vs. Sync SNR")
    ax0.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    # Right: Listening-Midpoint Phase RMSE (deg)
    ax1 = axes[1]
    ax1.semilogy(snr_vals, results_by_mode["phase_only"]["phase_mid_rmse_deg"], "v:", color="#9467BD", linewidth=1.8, label="Phase-Only (No CFO Est.)")
    for key, lbl, fmt, col in mode_styles:
        ax1.semilogy(snr_vals, results_by_mode[key]["phase_mid_rmse_deg"], fmt, color=col, linewidth=1.9, label=lbl)
    ax1.semilogy(snr_vals, crlb_1hop["phase_mid_rmse_deg"], "-.", color="#111111", linewidth=1.7, label="Extrapolated Phase CRLB (1-Hop)")
    ax1.set_xlabel("Sync Broadcast Link SNR (dB)")
    ax1.set_ylabel("Listening-Midpoint Residual Phase RMSE (deg)")
    ax1.set_title("Residual Phase Error at UAV Listening Midpoint")
    ax1.legend(loc="upper right", fontsize=8.2, framealpha=0.92)

    fig.suptitle("Intra-Subarray Master-Slave Sync Accuracy vs. Broadcast SNR (L = 128 samples, T_s = 50 us)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sync_downstream_localization(
    snr_vals: np.ndarray,
    loc_by_mode: dict[str, dict],
    ideal_doa_deg: float,
    crlb_doa_deg: float,
    ideal_gn_m: float,
    ideal_nc_m: float,
    crlb_nc_m: float,
    uav_snr_db: float,
    out_path: str | Path,
) -> None:
    """Fig 3 (Sync): Closed-loop UAV 2D-DOA RMSE and 4-subarray 3D localization RMSE vs Sync SNR."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    mode_specs = [
        ("unsynced", "Unsynced (Free-Running)", "x:", "#7F7F7F"),
        ("phase_only", "Phase-Only Sync", "v:", "#9467BD"),
        ("lr_1hop", "L&R Sync (1-Hop)", "o--", "#4C72B0"),
        ("ml_1hop", "ML Sync (1-Hop)", "D-", "#C44E52"),
        ("ml_2hop", "ML Sync (2-Hop Relay)", "^-", "#DD8452"),
    ]

    # Left: Subarray 2D-MUSIC DOA RMSE (deg)
    ax0 = axes[0]
    for key, lbl, fmt, col in mode_specs:
        ax0.semilogy(snr_vals, loc_by_mode[key]["doa_rmse_deg"], fmt, color=col, linewidth=1.9, label=lbl)
    ax0.axhline(ideal_doa_deg, color="#111111", linestyle="-.", linewidth=1.6, label=f"Ideal Sync ({ideal_doa_deg:.2f}°)")
    ax0.axhline(crlb_doa_deg, color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Local DOA CRLB ({crlb_doa_deg:.2f}°)")
    ax0.set_xlabel("Sync Broadcast Link SNR (dB)")
    ax0.set_ylabel("Subarray 2D-MUSIC DOA RMSE (deg)")
    ax0.set_title(f"Subarray Far-Field 2D-DOA Accuracy\n(UAV SNR = {uav_snr_db:.0f} dB, T = 200)")
    ax0.set_ylim(1e-1, 1e2)
    ax0.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Right: Cooperative 4-subarray 3D Localization RMSE (m)
    ax1 = axes[1]
    for key, lbl, fmt, col in mode_specs:
        ax1.semilogy(snr_vals, loc_by_mode[key]["rmse_nc_dpd_m"], fmt, color=col, linewidth=1.9, label=f"{lbl} (NC-DPD)")
    ax1.semilogy(snr_vals, loc_by_mode["ml_1hop"]["rmse_two_step_gn_m"], "s--", color="#A61C24", linewidth=1.6, label="ML Sync (1-Hop, Two-Step GN)")
    ax1.axhline(ideal_nc_m, color="#111111", linestyle="-.", linewidth=1.6, label=f"Ideal Sync NC-DPD ({ideal_nc_m:.2f}m)")
    ax1.axhline(crlb_nc_m, color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Non-Coherent 3D CRLB ({crlb_nc_m:.2f}m)")
    ax1.set_xlabel("Sync Broadcast Link SNR (dB)")
    ax1.set_ylabel("Cooperative 3D Position RMSE (m)")
    ax1.set_title(f"Closed-Loop 4-Subarray UAV 3D Localization\n(UAV SNR = {uav_snr_db:.0f} dB, Pure LoS)")
    ax1.set_ylim(2e-1, 1.5e2)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    fig.suptitle("End-to-End Impact of Master-Slave Sync on Blind UAV DOA & 3D Localization", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sync_impairments(
    dist_lambda_vals: np.ndarray,
    dist_res: dict,
    k_labels: list[str],
    rician_pn0: dict,
    rician_pn_active: dict,
    out_path: str | Path,
) -> None:
    """Fig 4 (Sync): Sensitivity to neighbor distance error, sync-link Rician multipath, and phase noise."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Neighbor distance error sigma_d / lambda
    ax0 = axes[0]
    l1 = ax0.plot(
        dist_lambda_vals,
        dist_res["phase_mid_rmse_deg"],
        "D-",
        color="#C44E52",
        linewidth=2.0,
        label="Residual Sync Phase RMSE (deg)",
    )
    ax0.set_xlabel(r"Neighbor Distance Error $\sigma_d / \lambda$")
    ax0.set_ylabel("Listening-Midpoint Phase RMSE (deg)", color="#C44E52")
    ax0.set_title("Sensitivity to Known-Distance Error\n(Sync SNR = 20 dB, UAV SNR = 10 dB)")

    ax0_r = ax0.twinx()
    ax0_r.grid(False)
    l2 = ax0_r.plot(
        dist_lambda_vals,
        dist_res["doa_rmse_deg"],
        "o--",
        color="#4C72B0",
        linewidth=1.9,
        label="Downstream 2D-MUSIC DOA RMSE (deg)",
    )
    ax0_r.set_ylabel("Subarray 2D-MUSIC DOA RMSE (deg)", color="#4C72B0")
    lines = l1 + l2
    ax0.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8.2, framealpha=0.92)

    # Right: Sync-link Rician K-factor & Wiener phase noise
    ax1 = axes[1]
    x_idx = np.arange(len(k_labels))
    ax1.semilogy(
        x_idx,
        rician_pn0["phase_mid_rmse_deg"],
        "D-",
        color="#C44E52",
        linewidth=2.0,
        label="ML Sync (Zero Phase Noise)",
    )
    ax1.semilogy(
        x_idx,
        rician_pn_active["phase_mid_rmse_deg"],
        "o--",
        color="#DD8452",
        linewidth=2.0,
        label=r"ML Sync (Wiener PN $\sigma_w=0.5\ \mathrm{rad/\sqrt{s}}$)",
    )
    ax1.semilogy(
        x_idx,
        rician_pn0["phase_mid_rmse_2hop_deg"],
        "^:",
        color="#4C72B0",
        linewidth=1.8,
        label="ML Sync 2-Hop Relay (Zero Phase Noise)",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(k_labels)
    ax1.set_xlabel("Sync-Link Rician K-Factor")
    ax1.set_ylabel("Listening-Midpoint Phase RMSE (deg)")
    ax1.set_title("Impact of Sea-Surface Sync-Link Multipath & LO Phase Noise\n(Sync SNR = 20 dB)")
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
