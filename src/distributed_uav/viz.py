"""Visualization utilities for Stage-1 distributed maritime buoy UAV localization."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Circle
import matplotlib.pyplot as plt
import numpy as np

from .config import SimulationConfig
from .consensus import run_distributed_consensus
from .geometry import BuoyFieldModel, unit_vector_from_theta_phi
from .music import (
    MusicGridCache,
    compute_sample_covariance,
    decompose_subspaces,
    estimate_doa_2d_music,
    evaluate_2d_music_spectrum,
)
from .signal_model import (
    farfield_steering_vector,
    generate_snapshots_for_wave_model,
    generate_subarray_snapshots,
)
from .simulator import TrajectoryResult
from .topology import NetworkTopology


def _ensure_parent(save_path: str | Path) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_topology_and_geometry(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    traj_res: TrajectoryResult,
    save_path: str | Path,
) -> None:
    """Plot sea-surface master graph G_s, UAV trajectory, and zoomed sparse subarray layouts."""
    out = _ensure_parent(save_path)
    fig = plt.figure(figsize=(13.5, 6.2), dpi=160)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.55, 1.0, 1.0], wspace=0.32, hspace=0.35)

    ax_map = fig.add_subplot(gs[:, 0])
    k_count = field.num_subarrays
    masters = np.vstack([field.true_master_position(k, 0, 0.0) for k in range(k_count)])

    # Draw master consensus edges E_s and MH weights
    for i in range(k_count):
        for j in range(i + 1, k_count):
            if topology.master_adjacency[i, j]:
                ax_map.plot(
                    [masters[i, 0], masters[j, 0]],
                    [masters[i, 1], masters[j, 1]],
                    color="#4c78a8",
                    linewidth=1.8,
                    linestyle="--",
                    alpha=0.75,
                    zorder=1,
                )
                mx = 0.5 * (masters[i, 0] + masters[j, 0])
                my = 0.5 * (masters[i, 1] + masters[j, 1])
                ax_map.text(
                    mx,
                    my,
                    f"W={topology.mh_weights[i, j]:.2f}",
                    fontsize=8,
                    ha="center",
                    va="center",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
                )

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for k in range(k_count):
        pos_k = field.true_positions(k, 0, 0.0)
        c = colors[k % len(colors)]
        ax_map.scatter(pos_k[1:, 0], pos_k[1:, 1], s=22, color=c, alpha=0.8, zorder=3)
        ax_map.scatter(
            pos_k[0, 0],
            pos_k[0, 1],
            s=110,
            marker="^",
            color=c,
            edgecolors="black",
            linewidths=0.9,
            zorder=4,
            label=f"Subarray {k} (D={field.subarrays[k].aperture_m:.1f} m)",
        )

    uav_true = np.vstack([fr.uav_pos_true for fr in traj_res.frames])
    uav_est = np.vstack([np.mean(fr.pos_estimates, axis=0) for fr in traj_res.frames])
    ax_map.plot(uav_true[:, 0], uav_true[:, 1], color="#d62728", linewidth=2.2, label="UAV Ground-Truth (XY)")
    ax_map.scatter(
        uav_est[:, 0],
        uav_est[:, 1],
        s=28,
        facecolors="none",
        edgecolors="#17becf",
        linewidths=1.2,
        label="Distributed Estimate (XY)",
        zorder=5,
    )

    half_box = 0.5 * traj_res.config.sea_area_size_m
    ax_map.set_xlim(-half_box, half_box)
    ax_map.set_ylim(-half_box, half_box)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_title(
        f"Sea-Surface Topology & Trajectory (Rc={topology.comm_radius_m:.0f} m, rho={topology.spectral_gap_rho:.3f})"
    )
    ax_map.grid(True, linestyle=":", alpha=0.5)
    ax_map.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    # Zoomed insets for up to 4 subarrays
    inset_positions = [(0, 1), (0, 2), (1, 1), (1, 2)]
    for k in range(min(k_count, 4)):
        r_idx, c_idx = inset_positions[k]
        ax_sub = fig.add_subplot(gs[r_idx, c_idx])
        rel = field.subarrays[k].initial_rel_positions
        c = colors[k % len(colors)]
        for m in range(1, rel.shape[0]):
            ax_sub.plot([0.0, rel[m, 0]], [0.0, rel[m, 1]], color="#bbbbbb", linewidth=0.9, zorder=1)
        ax_sub.scatter(rel[1:, 0], rel[1:, 1], s=45, color=c, edgecolors="black", linewidths=0.5, zorder=3, label="Slave")
        ax_sub.scatter(0.0, 0.0, s=110, marker="^", color=c, edgecolors="black", linewidths=0.9, zorder=4, label="Master")
        ax_sub.set_aspect("equal", adjustable="box")
        ax_sub.set_title(
            f"Subarray {k}: D={field.subarrays[k].aperture_m:.2f} m, dmin={field.subarrays[k].min_spacing_m:.2f} m",
            fontsize=9,
        )
        ax_sub.set_xlabel("Delta x (m)", fontsize=8)
        ax_sub.set_ylabel("Delta y (m)", fontsize=8)
        ax_sub.grid(True, linestyle=":", alpha=0.5)
        if k == 0:
            ax_sub.legend(loc="best", fontsize=7)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_2d_music_spectra(
    field: BuoyFieldModel,
    traj_res: TrajectoryResult,
    frame_idx: int,
    rng: np.random.Generator,
    config: SimulationConfig,
    save_path: str | Path,
    wave_model: str = "plane_wave",
) -> None:
    """Plot 2D-MUSIC pseudospectrum (dB) over (phi, theta) for all K subarrays at one frame."""
    out = _ensure_parent(save_path)
    fr = traj_res.frames[frame_idx]
    k_count = field.num_subarrays
    dt = float(config.frame_interval_s)

    theta_vec = np.deg2rad(np.arange(2.0, 88.0 + 1e-9, 1.5))
    phi_vec = np.deg2rad(np.arange(0.0, 360.0 + 1e-9, 2.0))
    phi_deg = np.rad2deg(phi_vec)
    theta_deg = np.rad2deg(theta_vec)

    ncols = 2
    nrows = int(np.ceil(k_count / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.0, 4.4 * nrows), dpi=160, sharex=True, sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    im = None
    for k in range(k_count):
        ax = axes_flat[k]
        _, _, u_k, r_k = field.true_doa(k, fr.uav_pos_true, frame_idx, dt)
        snap = generate_snapshots_for_wave_model(
            wave_model=wave_model,
            true_positions=field.true_positions(k, frame_idx, dt),
            true_rel_positions=field.true_rel_positions(k, frame_idx, dt),
            uav_pos=fr.uav_pos_true,
            true_u=u_k,
            range_m=r_k,
            wavelength=field.wavelength,
            num_snapshots=config.num_snapshots,
            snr_db=config.snr_db,
            rng=rng,
            snr_mode=config.snr_mode,
            signal_power=config.signal_power,
            path_loss_ref_range_m=config.path_loss_ref_range_m,
        )
        R_hat = compute_sample_covariance(snap["Y"])
        _, U_N, _ = decompose_subspaces(R_hat, num_sources=1)
        spec = evaluate_2d_music_spectrum(
            U_N=U_N,
            known_rel_positions=field.known_rel_positions(k, frame_idx, dt),
            wavelength=field.wavelength,
            theta_vec=theta_vec,
            phi_vec=phi_vec,
        )
        spec_db = 10.0 * np.log10(np.maximum(spec / np.max(spec), 1e-6))

        im = ax.pcolormesh(phi_deg, theta_deg, spec_db, shading="auto", cmap="viridis", vmin=-30.0, vmax=0.0)
        ax.scatter(
            np.rad2deg(fr.phi_true_rad[k]),
            np.rad2deg(fr.theta_true_rad[k]),
            s=110,
            marker="o",
            facecolors="none",
            edgecolors="white",
            linewidths=1.8,
            label="True DOA",
        )
        ax.scatter(
            np.rad2deg(fr.phi_hat_rad[k]),
            np.rad2deg(fr.theta_hat_rad[k]),
            s=90,
            marker="x",
            color="#ff3b30",
            linewidths=1.8,
            label="MUSIC Est.",
        )
        ax.set_title(
            f"Subarray {k} (err={fr.doa_errors_deg[k]:.2f} deg, R/R_ray={fr.rayleigh_ratios[k]:.2f})",
            fontsize=10,
        )
        if k // ncols == nrows - 1:
            ax.set_xlabel("Azimuth phi (deg)")
        if k % ncols == 0:
            ax.set_ylabel("Polar angle theta (deg)")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    for idx in range(k_count, len(axes_flat)):
        axes_flat[idx].axis("off")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_flat.tolist(), shrink=0.9, pad=0.02)
        cbar.set_label("Normalized 2D-MUSIC Pseudospectrum (dB)")

    wave_tag = " [Exact Spherical]" if wave_model == "exact_spherical" else ""
    fig.suptitle(
        f"Local 2D-MUSIC Pseudospectra{wave_tag} at Frame {frame_idx} (t={fr.time_s:.1f} s, SNR={config.snr_db:.0f} dB, L={config.num_snapshots})",
        fontsize=12,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_consensus_convergence(
    traj_res: TrajectoryResult,
    topology: NetworkTopology,
    frame_idx: int,
    save_path: str | Path,
) -> None:
    """Plot Metropolis-Hastings consensus disagreement and position gap vs iteration tau."""
    out = _ensure_parent(save_path)
    fr = traj_res.frames[frame_idx]
    hist = fr.consensus_history
    if hist is None:
        raise ValueError("Consensus history was not recorded.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)
    taus = hist.iterations

    ax1.semilogy(taus, np.maximum(hist.matrix_disagreement, 1e-16), "o-", label="Max ||A_k^(tau) - A_bar||_F")
    ax1.semilogy(taus, np.maximum(hist.vector_disagreement, 1e-16), "s--", label="Max ||b_k^(tau) - b_bar||_2")
    rho = topology.spectral_gap_rho
    if rho > 0.0 and hist.matrix_disagreement[0] > 0.0:
        ref_curve = hist.matrix_disagreement[0] * (rho ** taus)
        ax1.semilogy(taus, np.maximum(ref_curve, 1e-16), "k:", linewidth=1.4, label=f"Spectral rate rho^tau (rho={rho:.3f})")
    ax1.set_xlabel("Consensus Iteration tau")
    ax1.set_ylabel("Disagreement Norm (log scale)")
    ax1.set_title("State Consensus Convergence (A_k, b_k)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    valid = np.isfinite(hist.pos_gap_to_central)
    ax2.semilogy(
        taus[valid],
        np.maximum(hist.pos_gap_to_central[valid], 1e-16),
        "o-",
        color="#2ca02c",
        label="Max ||p_hat_k^(tau) - p_central||_2 (m)",
    )
    valid_sp = np.isfinite(hist.pos_spread_across_nodes)
    ax2.semilogy(
        taus[valid_sp],
        np.maximum(hist.pos_spread_across_nodes[valid_sp], 1e-16),
        "d--",
        color="#ff7f0e",
        label="Max inter-node spread (m)",
    )
    ax2.set_xlabel("Consensus Iteration tau")
    ax2.set_ylabel("3D Position Gap (m, log scale)")
    ax2.set_title(f"Local 3D Estimate Convergence (Frame {frame_idx})")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory_and_errors(
    field: BuoyFieldModel,
    traj_res: TrajectoryResult,
    save_path: str | Path,
) -> None:
    """Plot 3D trajectory, per-frame 3D position errors, DOA errors, and velocity errors."""
    out = _ensure_parent(save_path)
    frames = traj_res.frames
    times = np.array([fr.time_s for fr in frames], dtype=float)
    uav_true = np.vstack([fr.uav_pos_true for fr in frames])
    uav_dist = np.vstack([np.mean(fr.pos_estimates, axis=0) for fr in frames])
    uav_cen = np.vstack([fr.pos_centralized for fr in frames])

    fig = plt.figure(figsize=(13.5, 9.0), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.25)

    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    masters = np.vstack([field.true_master_position(k, 0, 0.0) for k in range(field.num_subarrays)])
    ax3d.scatter(masters[:, 0], masters[:, 1], masters[:, 2], s=70, marker="^", color="#1f77b4", label="Buoy Masters")
    ax3d.plot(uav_true[:, 0], uav_true[:, 1], uav_true[:, 2], color="#d62728", linewidth=2.2, label="UAV True")
    ax3d.plot(uav_dist[:, 0], uav_dist[:, 1], uav_dist[:, 2], "--", color="#17becf", linewidth=1.8, label="Distributed Consensus")
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title("3D Dynamic UAV Tracking")
    ax3d.legend(fontsize=8)

    ax_pos = fig.add_subplot(gs[0, 1])
    pos_err_mean = np.array([fr.pos_error_mean_m for fr in frames])
    pos_err_cen = np.array([fr.pos_error_centralized_m for fr in frames])
    cons_gap = np.array([fr.consensus_gap_m for fr in frames])
    ax_pos.plot(times, pos_err_mean, "o-", markersize=4, label="Distributed 3D Error (m)")
    ax_pos.plot(times, pos_err_cen, "--", linewidth=1.6, label="Centralized LS Error (m)")
    ax_pos.plot(times, cons_gap, ":", linewidth=1.6, label="Max Consensus Gap (m)")
    ax_pos.set_xlabel("Time (s)")
    ax_pos.set_ylabel("Error (m)")
    ax_pos.set_title(f"3D Localization Error (RMSE={traj_res.summary['dist_pos_rmse_m']:.3f} m)")
    ax_pos.grid(True, linestyle=":", alpha=0.5)
    ax_pos.legend(fontsize=8.5)

    ax_doa = fig.add_subplot(gs[1, 0])
    doa_mat = np.vstack([fr.doa_errors_deg for fr in frames])
    for k in range(field.num_subarrays):
        ax_doa.plot(times, doa_mat[:, k], linewidth=1.3, label=f"Subarray {k}")
    ax_doa.set_xlabel("Time (s)")
    ax_doa.set_ylabel("DOA Angular Error (deg)")
    ax_doa.set_title(f"Local 2D-MUSIC DOA Error (RMSE={traj_res.summary['doa_rmse_deg']:.3f} deg)")
    ax_doa.grid(True, linestyle=":", alpha=0.5)
    ax_doa.legend(fontsize=8)

    ax_vel = fig.add_subplot(gs[1, 1])
    vel_times = np.array([fr.time_s for fr in frames if fr.vel_error_mean_mps is not None])
    vel_errs = np.array([fr.vel_error_mean_mps for fr in frames if fr.vel_error_mean_mps is not None])
    ax_vel.plot(vel_times, vel_errs, "s-", markersize=4, color="#9467bd", label="Finite-Diff Velocity Error")
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Velocity Error (m/s)")
    ax_vel.set_title(f"Velocity Estimate Error (RMSE={traj_res.summary['vel_rmse_mps']:.2f} m/s)")
    ax_vel.grid(True, linestyle=":", alpha=0.5)
    ax_vel.legend(fontsize=8.5)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_mc_sweeps(
    snr_sweep_rows: list[dict],
    snap_sweep_rows: list[dict],
    save_path: str | Path,
) -> None:
    """Plot Monte Carlo 3D localization RMSE and DOA RMSE vs SNR and vs snapshot count L."""
    out = _ensure_parent(save_path)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=160)

    snrs = [r["snr_db"] for r in snr_sweep_rows]
    snr_dist = [r["dist_pos_rmse_m"] for r in snr_sweep_rows]
    snr_cen = [r["centralized_pos_rmse_m"] for r in snr_sweep_rows]
    snr_doa = [r["doa_rmse_deg"] for r in snr_sweep_rows]

    snaps = [r["num_snapshots"] for r in snap_sweep_rows]
    snap_dist = [r["dist_pos_rmse_m"] for r in snap_sweep_rows]
    snap_cen = [r["centralized_pos_rmse_m"] for r in snap_sweep_rows]
    snap_doa = [r["doa_rmse_deg"] for r in snap_sweep_rows]

    axes[0, 0].semilogy(snrs, snr_dist, "o-", label="Distributed Consensus")
    axes[0, 0].semilogy(snrs, snr_cen, "s--", label="Centralized LS")
    axes[0, 0].set_xlabel("SNR (dB)")
    axes[0, 0].set_ylabel("3D Position RMSE (m)")
    axes[0, 0].set_title("3D Localization RMSE vs SNR")
    axes[0, 0].grid(True, which="both", linestyle=":", alpha=0.5)
    axes[0, 0].legend(fontsize=8.5)

    axes[0, 1].semilogy(snrs, snr_doa, "o-", color="#d62728")
    axes[0, 1].set_xlabel("SNR (dB)")
    axes[0, 1].set_ylabel("DOA RMSE (deg)")
    axes[0, 1].set_title("2D-MUSIC DOA RMSE vs SNR")
    axes[0, 1].grid(True, which="both", linestyle=":", alpha=0.5)

    axes[1, 0].plot(snaps, snap_dist, "o-", label="Distributed Consensus")
    axes[1, 0].plot(snaps, snap_cen, "s--", label="Centralized LS")
    axes[1, 0].set_xlabel("Snapshots per Frame L")
    axes[1, 0].set_ylabel("3D Position RMSE (m)")
    axes[1, 0].set_title("3D Localization RMSE vs Snapshot Count L")
    axes[1, 0].grid(True, linestyle=":", alpha=0.5)
    axes[1, 0].legend(fontsize=8.5)

    axes[1, 1].plot(snaps, snap_doa, "o-", color="#d62728")
    axes[1, 1].set_xlabel("Snapshots per Frame L")
    axes[1, 1].set_ylabel("DOA RMSE (deg)")
    axes[1, 1].set_title("2D-MUSIC DOA RMSE vs Snapshot Count L")
    axes[1, 1].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _compute_psl_and_hpbw(rel_angles_deg: np.ndarray, pattern_db: np.ndarray) -> tuple[float, float]:
    """Compute peak sidelobe level (dB) outside mainlobe and 3-dB half-power beamwidth (deg)."""
    peak_idx = int(np.argmax(pattern_db))
    peak_val = float(pattern_db[peak_idx])
    above_3db = pattern_db >= (peak_val - 3.0)
    # Contiguous mainlobe region around peak_idx
    left = peak_idx
    while left > 0 and above_3db[left - 1]:
        left -= 1
    right = peak_idx
    while right < len(pattern_db) - 1 and above_3db[right + 1]:
        right += 1
    hpbw = float(rel_angles_deg[right] - rel_angles_deg[left])

    # Find local minima flanking mainlobe for PSL calculation
    null_left = peak_idx
    while null_left > 0 and pattern_db[null_left - 1] <= pattern_db[null_left]:
        null_left -= 1
    null_right = peak_idx
    while null_right < len(pattern_db) - 1 and pattern_db[null_right + 1] <= pattern_db[null_right]:
        null_right += 1

    sidelobe_vals = np.concatenate([pattern_db[: max(0, null_left)], pattern_db[min(len(pattern_db), null_right + 1) :]])
    psl_db = float(np.max(sidelobe_vals) - peak_val) if len(sidelobe_vals) > 0 else -35.0
    return psl_db, hpbw


def plot_beampattern(
    field: BuoyFieldModel,
    traj_res: TrajectoryResult,
    frame_idx: int,
    save_path: str | Path,
) -> None:
    """Plot 1D azimuth/polar beampattern cuts and 2D beampatterns of the K sparse subarrays."""
    out = _ensure_parent(save_path)
    fr = traj_res.frames[frame_idx]
    dt = float(traj_res.config.frame_interval_s)
    k_count = field.num_subarrays
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    fig = plt.figure(figsize=(15.0, 8.6), dpi=160)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    ax_az = fig.add_subplot(gs[0, :2])
    ax_th = fig.add_subplot(gs[0, 2:])

    dphi_deg = np.arange(-180.0, 180.0 + 1e-9, 0.5)
    dtheta_deg = np.arange(-45.0, 45.0 + 1e-9, 0.25)

    for k in range(k_count):
        rel = field.known_rel_positions(k, frame_idx, dt)
        m_k = rel.shape[0]
        th_true = float(fr.theta_true_rad[k])
        ph_true = float(fr.phi_true_rad[k])
        th_hat = float(fr.theta_hat_rad[k])
        ph_hat = float(fr.phi_hat_rad[k])

        w_hat = farfield_steering_vector(
            rel, unit_vector_from_theta_phi(th_hat, ph_hat), field.wavelength
        )
        # Azimuth cut at theta = theta_true
        phi_scan = ph_true + np.deg2rad(dphi_deg)
        u_az = unit_vector_from_theta_phi(np.full_like(phi_scan, th_true), phi_scan)
        a_az = farfield_steering_vector(rel, u_az, field.wavelength)
        pat_az_db = 10.0 * np.log10(np.maximum(np.abs((w_hat.conj() @ a_az) / m_k) ** 2, 1e-4))
        pat_az_db = np.clip(pat_az_db, -35.0, 0.0)
        ax_az.plot(dphi_deg, pat_az_db, color=colors[k % len(colors)], linewidth=1.4, label=f"Subarray {k} (MUSIC)")

        # Polar angle cut at phi = phi_true
        th_scan = np.clip(th_true + np.deg2rad(dtheta_deg), 1e-3, 0.5 * np.pi - 1e-3)
        u_th = unit_vector_from_theta_phi(th_scan, np.full_like(th_scan, ph_true))
        a_th = farfield_steering_vector(rel, u_th, field.wavelength)
        pat_th_db = 10.0 * np.log10(np.maximum(np.abs((w_hat.conj() @ a_th) / m_k) ** 2, 1e-4))
        pat_th_db = np.clip(pat_th_db, -35.0, 0.0)
        ax_th.plot(dtheta_deg, pat_th_db, color=colors[k % len(colors)], linewidth=1.4, label=f"Subarray {k} (MUSIC)")

        if k == 0:
            w_ideal = farfield_steering_vector(
                rel, unit_vector_from_theta_phi(th_true, ph_true), field.wavelength
            )
            pat_az_ideal = 10.0 * np.log10(np.maximum(np.abs((w_ideal.conj() @ a_az) / m_k) ** 2, 1e-4))
            pat_th_ideal = 10.0 * np.log10(np.maximum(np.abs((w_ideal.conj() @ a_th) / m_k) ** 2, 1e-4))
            ax_az.plot(dphi_deg, np.clip(pat_az_ideal, -35.0, 0.0), "k--", linewidth=1.3, label="Subarray 0 (Ideal True DOA)")
            ax_th.plot(dtheta_deg, np.clip(pat_th_ideal, -35.0, 0.0), "k--", linewidth=1.3, label="Subarray 0 (Ideal True DOA)")
            psl_az, hpbw_az = _compute_psl_and_hpbw(dphi_deg, pat_az_db)
            psl_th, hpbw_th = _compute_psl_and_hpbw(dtheta_deg, pat_th_db)
            ax_az.text(
                0.02,
                0.06,
                f"Subarray 0: HPBW={hpbw_az:.1f} deg, PSL={psl_az:.1f} dB",
                transform=ax_az.transAxes,
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
            )
            ax_th.text(
                0.02,
                0.06,
                f"Subarray 0: HPBW={hpbw_th:.1f} deg, PSL={psl_th:.1f} dB",
                transform=ax_th.transAxes,
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
            )

    ax_az.axvline(0.0, color="#d62728", linestyle=":", linewidth=1.2)
    ax_az.set_xlim(-180.0, 180.0)
    ax_az.set_ylim(-35.5, 1.5)
    ax_az.set_xlabel("Relative Azimuth Delta phi = phi - phi_true (deg)")
    ax_az.set_ylabel("Normalized Array Power (dB)")
    ax_az.set_title("1D Azimuth Beampattern Cut (theta = theta_true)")
    ax_az.grid(True, linestyle=":", alpha=0.5)
    ax_az.legend(loc="upper right", fontsize=8)

    ax_th.axvline(0.0, color="#d62728", linestyle=":", linewidth=1.2)
    ax_th.set_xlim(-45.0, 45.0)
    ax_th.set_ylim(-35.5, 1.5)
    ax_th.set_xlabel("Relative Polar Angle Delta theta = theta - theta_true (deg)")
    ax_th.set_ylabel("Normalized Array Power (dB)")
    ax_th.set_title("1D Polar Beampattern Cut (phi = phi_true)")
    ax_th.grid(True, linestyle=":", alpha=0.5)
    ax_th.legend(loc="upper right", fontsize=8)

    # Bottom row: 2D beampatterns for each subarray
    theta_2d = np.deg2rad(np.arange(2.0, 88.0 + 1e-9, 1.5))
    phi_2d = np.deg2rad(np.arange(0.0, 360.0 + 1e-9, 2.0))
    th_m, ph_m = np.meshgrid(theta_2d, phi_2d, indexing="ij")
    u_2d = unit_vector_from_theta_phi(th_m.ravel(), ph_m.ravel())
    phi_2d_deg = np.rad2deg(phi_2d)
    theta_2d_deg = np.rad2deg(theta_2d)

    axes_2d = [fig.add_subplot(gs[1, k]) for k in range(min(k_count, 4))]
    im = None
    for k, ax2 in enumerate(axes_2d):
        rel = field.known_rel_positions(k, frame_idx, dt)
        m_k = rel.shape[0]
        w_hat = farfield_steering_vector(
            rel, unit_vector_from_theta_phi(fr.theta_hat_rad[k], fr.phi_hat_rad[k]), field.wavelength
        )
        a_2d = farfield_steering_vector(rel, u_2d, field.wavelength)
        pat_2d = 10.0 * np.log10(np.maximum(np.abs((w_hat.conj() @ a_2d) / m_k) ** 2, 1e-4))
        pat_2d = np.clip(pat_2d, -25.0, 0.0).reshape(len(theta_2d), len(phi_2d))

        im = ax2.pcolormesh(phi_2d_deg, theta_2d_deg, pat_2d, shading="auto", cmap="viridis", vmin=-25.0, vmax=0.0)
        ax2.scatter(
            np.rad2deg(fr.phi_true_rad[k]),
            np.rad2deg(fr.theta_true_rad[k]),
            s=95,
            marker="o",
            facecolors="none",
            edgecolors="white",
            linewidths=1.7,
            label="True DOA",
        )
        ax2.scatter(
            np.rad2deg(fr.phi_hat_rad[k]),
            np.rad2deg(fr.theta_hat_rad[k]),
            s=75,
            marker="x",
            color="#ff3b30",
            linewidths=1.7,
            label="Steered DOA",
        )
        ax2.set_title(f"Subarray {k} (D={field.subarrays[k].aperture_m:.1f} m)", fontsize=9.5)
        ax2.set_xlabel("Azimuth phi (deg)", fontsize=8.5)
        if k == 0:
            ax2.set_ylabel("Polar theta (deg)", fontsize=8.5)
            ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.85)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_2d, shrink=0.92, pad=0.015)
        cbar.set_label("2D Array Beampattern (dB)", fontsize=9)

    fig.suptitle(
        f"Non-Uniform Sparse Subarray Beampatterns (Frame {frame_idx}, M={field.subarrays[0].initial_positions.shape[0]}, lambda={field.wavelength:.1f} m)",
        fontsize=12.5,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_consensus_localization_error(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    traj_res: TrajectoryResult,
    config: SimulationConfig,
    frame_idx: int,
    mc_trials: int,
    save_path: str | Path,
    wave_model: str = "plane_wave",
) -> None:
    """Plot per-iteration consensus localization error and post-consensus accuracy."""
    out = _ensure_parent(save_path)
    fr = traj_res.frames[frame_idx]
    hist = fr.consensus_history
    if hist is None:
        raise ValueError("Consensus history is required for plot_consensus_localization_error.")

    k_count = field.num_subarrays
    dt = float(config.frame_interval_s)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=160)

    # Panel (a): Single-frame per-node 3D localization error vs consensus iteration tau
    ax_a = axes[0, 0]
    taus = hist.iterations[1:]  # tau >= 1 (tau=0 is rank-2 singular)
    pos_hist = hist.pos_estimates_history[1:]  # (T_c, K, 3)
    for k in range(k_count):
        err_k = np.linalg.norm(pos_hist[:, k, :] - fr.uav_pos_true[None, :], axis=1)
        ax_a.semilogy(taus, np.maximum(err_k, 1e-6), "o-", markersize=4, color=colors[k % len(colors)], label=f"Master Node {k}")
    ax_a.axhline(fr.pos_error_centralized_m, color="black", linestyle="--", linewidth=1.6, label=f"Centralized LS ({fr.pos_error_centralized_m:.3f} m)")
    ax_a.set_xlabel("Consensus Iteration tau (tau=0 rank-2 singular)")
    ax_a.set_ylabel("3D Localization Error (m)")
    ax_a.set_title(f"(a) Single-Frame Per-Node Error vs Iteration (Frame {frame_idx}, SNR={config.snr_db:.0f} dB)")
    ax_a.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper right", fontsize=8)

    # Panel (b): Monte Carlo RMSE vs consensus iteration tau
    ax_b = axes[0, 1]
    rng = np.random.default_rng(config.seed + 5100)
    grid_cache = MusicGridCache()
    uav_pos = fr.uav_pos_true
    tc = config.consensus_iterations
    sq_errs_tau = np.zeros((mc_trials, tc, k_count), dtype=float)
    cen_sq_errs = np.zeros(mc_trials, dtype=float)

    true_pos_list = [field.true_positions(k, frame_idx, dt) for k in range(k_count)]
    true_rels = [field.true_rel_positions(k, frame_idx, dt) for k in range(k_count)]
    known_rels = [field.known_rel_positions(k, frame_idx, dt) for k in range(k_count)]
    known_masters = np.vstack([field.known_master_position(k, frame_idx, dt) for k in range(k_count)])
    doas_true = [field.true_doa(k, uav_pos, frame_idx, dt) for k in range(k_count)]

    for trial in range(mc_trials):
        u_hats = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            _, _, u_k, r_k = doas_true[k]
            snap = generate_snapshots_for_wave_model(
                wave_model=wave_model,
                true_positions=true_pos_list[k],
                true_rel_positions=true_rels[k],
                uav_pos=uav_pos,
                true_u=u_k,
                range_m=r_k,
                wavelength=field.wavelength,
                num_snapshots=config.num_snapshots,
                snr_db=config.snr_db,
                rng=rng,
                snr_mode=config.snr_mode,
                signal_power=config.signal_power,
                path_loss_ref_range_m=config.path_loss_ref_range_m,
            )
            est = estimate_doa_2d_music(
                Y_k=snap["Y"],
                known_rel_positions=known_rels[k],
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=config.music_theta_step_deg,
                phi_step_deg=config.music_phi_step_deg,
                refine=config.music_refine,
                top_k_peaks=config.music_top_k_peaks,
            )
            u_hats[k] = est.u_hat
        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=tc,
            record_history=True,
        )
        p_h = cons.history.pos_estimates_history[1:]  # (tc, K, 3)
        sq_errs_tau[trial] = np.sum((p_h - uav_pos[None, None, :]) ** 2, axis=-1)
        cen_sq_errs[trial] = float(np.sum((cons.pos_centralized - uav_pos) ** 2))

    # Ignore rare singular points at tau=1 via nanmean
    rmse_mean_nodes = np.sqrt(np.nanmean(sq_errs_tau, axis=(0, 2)))
    rmse_per_node = np.sqrt(np.nanmean(sq_errs_tau, axis=0))  # (tc, K)
    rmse_worst_node = np.nanmax(rmse_per_node, axis=1)
    rmse_cen = float(np.sqrt(np.mean(cen_sq_errs)))

    taus_mc = np.arange(1, tc + 1)
    ax_b.semilogy(taus_mc, rmse_mean_nodes, "o-", linewidth=1.8, label="Mean Across Nodes RMSE")
    ax_b.semilogy(taus_mc, rmse_worst_node, "s--", linewidth=1.5, color="#d62728", label="Worst-Node RMSE")
    ax_b.axhline(rmse_cen, color="black", linestyle=":", linewidth=1.8, label=f"Centralized LS RMSE ({rmse_cen:.3f} m)")
    ax_b.set_xlabel("Consensus Iteration tau")
    ax_b.set_ylabel("3D Localization RMSE (m)")
    ax_b.set_title(f"(b) Monte Carlo RMSE vs Iteration ({mc_trials} trials, SNR={config.snr_db:.0f} dB)")
    ax_b.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=8.5)

    # Panel (c): Post-consensus (T_c) error along the 31-frame trajectory
    ax_c = axes[1, 0]
    times = np.array([f.time_s for f in traj_res.frames], dtype=float)
    pos_err_mat = np.vstack([f.pos_errors_m for f in traj_res.frames])
    cen_errs_t = np.array([f.pos_error_centralized_m for f in traj_res.frames], dtype=float)
    for k in range(k_count):
        ax_c.plot(times, pos_err_mat[:, k], linewidth=1.3, alpha=0.85, color=colors[k % len(colors)], label=f"Master {k}")
    ax_c.plot(times, cen_errs_t, "k--", linewidth=1.6, label="Centralized LS")
    ax_c.set_xlabel("Trajectory Time (s)")
    ax_c.set_ylabel("Post-Consensus 3D Error (m)")
    ax_c.set_title(
        f"(c) Post-Consensus Error Along Trajectory (RMSE={traj_res.summary['dist_pos_rmse_m']:.3f} m, Gap={traj_res.summary['max_consensus_gap_m']:.2e} m)"
    )
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper right", fontsize=8, ncol=2)

    # Panel (d): Post-consensus RMSE vs SNR for different iteration budgets T_c
    ax_d = axes[1, 1]
    snr_list = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    tc_budgets = [1, 2, 5, tc]
    rmse_by_tc = {b: [] for b in tc_budgets}
    rmse_cen_snr = []
    rng_snr = np.random.default_rng(config.seed + 5200)

    for snr_val in snr_list:
        sq_tc = {b: [] for b in tc_budgets}
        sq_cen = []
        for _ in range(mc_trials):
            u_hats = np.empty((k_count, 3), dtype=float)
            for k in range(k_count):
                _, _, u_k, r_k = doas_true[k]
                snap = generate_snapshots_for_wave_model(
                    wave_model=wave_model,
                    true_positions=true_pos_list[k],
                    true_rel_positions=true_rels[k],
                    uav_pos=uav_pos,
                    true_u=u_k,
                    range_m=r_k,
                    wavelength=field.wavelength,
                    num_snapshots=config.num_snapshots,
                    snr_db=snr_val,
                    rng=rng_snr,
                    snr_mode=config.snr_mode,
                    signal_power=config.signal_power,
                    path_loss_ref_range_m=config.path_loss_ref_range_m,
                )
                est = estimate_doa_2d_music(
                    Y_k=snap["Y"],
                    known_rel_positions=known_rels[k],
                    wavelength=field.wavelength,
                    grid_cache=grid_cache,
                    theta_step_deg=config.music_theta_step_deg,
                    phi_step_deg=config.music_phi_step_deg,
                    refine=config.music_refine,
                    top_k_peaks=config.music_top_k_peaks,
                )
                u_hats[k] = est.u_hat
            cons = run_distributed_consensus(
                u_hats=u_hats,
                known_master_positions=known_masters,
                mh_weights=topology.mh_weights,
                num_iterations=tc,
                record_history=True,
            )
            sq_cen.append(float(np.sum((cons.pos_centralized - uav_pos) ** 2)))
            for b in tc_budgets:
                p_b = cons.history.pos_estimates_history[b]  # (K, 3)
                sq_tc[b].extend(np.sum((p_b - uav_pos[None, :]) ** 2, axis=-1).tolist())

        rmse_cen_snr.append(float(np.sqrt(np.mean(sq_cen))))
        for b in tc_budgets:
            rmse_by_tc[b].append(float(np.sqrt(np.nanmean(sq_tc[b]))))

    budget_styles = {1: ("^:", "#d62728"), 2: ("s-.", "#ff7f0e"), 5: ("d--", "#2ca02c"), tc: ("o-", "#1f77b4")}
    for b in tc_budgets:
        fmt, col = budget_styles[b]
        ax_d.semilogy(snr_list, rmse_by_tc[b], fmt, color=col, linewidth=1.6, label=f"Consensus Tc={b}")
    ax_d.semilogy(snr_list, rmse_cen_snr, "k--", linewidth=1.8, label="Centralized LS")
    ax_d.set_xlabel("SNR (dB)")
    ax_d.set_ylabel("3D Localization RMSE (m)")
    ax_d.set_title("(d) Post-Consensus RMSE vs SNR & Iteration Budget Tc")
    ax_d.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_d.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_nearfield_array(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    traj_res: TrajectoryResult,
    frame_idx: int,
    save_path: str | Path,
) -> None:
    """Plot the final formed 32-buoy global XL near-field array and its 3D spherical-wave beamfocusing."""
    out = _ensure_parent(save_path)
    fr = traj_res.frames[frame_idx]
    dt = float(traj_res.config.frame_interval_s)
    k_count = field.num_subarrays
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

    all_pos = np.vstack([field.true_positions(k, frame_idx, dt) for k in range(k_count)])
    diff_all = all_pos[:, None, :] - all_pos[None, :, :]
    d_global = float(np.max(np.linalg.norm(diff_all, axis=-1)))
    r_ray_global = 2.0 * (d_global ** 2) / field.wavelength

    masters = np.vstack([field.true_master_position(k, frame_idx, dt) for k in range(k_count)])
    uav_true = fr.uav_pos_true
    uav_hat = np.mean(fr.pos_estimates, axis=0)
    uav_traj = np.vstack([f.uav_pos_true for f in traj_res.frames])

    fig = plt.figure(figsize=(14.4, 9.8), dpi=160)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.24)

    # Panel (a): 3D view of formed near-field array + DOA rays intersecting at consensus estimate
    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    for i in range(k_count):
        for j in range(i + 1, k_count):
            if topology.master_adjacency[i, j]:
                ax3d.plot(
                    [masters[i, 0], masters[j, 0]],
                    [masters[i, 1], masters[j, 1]],
                    [0.0, 0.0],
                    color="#7f7f7f",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.75,
                )
    for k in range(k_count):
        pos_k = field.true_positions(k, frame_idx, dt)
        c = colors[k % len(colors)]
        ax3d.scatter(pos_k[1:, 0], pos_k[1:, 1], pos_k[1:, 2], s=14, color=c, alpha=0.8)
        ax3d.scatter(masters[k, 0], masters[k, 1], masters[k, 2], s=70, marker="^", color=c, edgecolors="black", linewidths=0.7)
        u_hat_k = unit_vector_from_theta_phi(fr.theta_hat_rad[k], fr.phi_hat_rad[k])
        ray_len = float(np.linalg.norm(uav_hat - masters[k])) * 1.05
        ray_end = masters[k] + ray_len * u_hat_k
        ax3d.plot(
            [masters[k, 0], ray_end[0]],
            [masters[k, 1], ray_end[1]],
            [masters[k, 2], ray_end[2]],
            color=c,
            linewidth=1.4,
            alpha=0.85,
        )

    ax3d.plot(uav_traj[:, 0], uav_traj[:, 1], uav_traj[:, 2], color="#d62728", linewidth=1.6, alpha=0.7, label="UAV Trajectory")
    ax3d.scatter(uav_true[0], uav_true[1], uav_true[2], s=130, marker="*", color="#ffdd00", edgecolors="black", linewidths=0.9, label="True UAV", zorder=10)
    ax3d.scatter(uav_hat[0], uav_hat[1], uav_hat[2], s=75, facecolors="none", edgecolors="#17becf", linewidths=2.0, label="Consensus Est.", zorder=11)
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title(
        f"(a) 3D Distributed Near-Field Array (N={all_pos.shape[0]}, D_global={d_global:.1f} m)"
    )
    ax3d.legend(loc="upper left", fontsize=7.5)

    # Panel (b): Top-down sea-surface footprint with local Rayleigh circles vs global near-field regime
    ax_top = fig.add_subplot(gs[0, 1])
    for i in range(k_count):
        for j in range(i + 1, k_count):
            if topology.master_adjacency[i, j]:
                ax_top.plot(
                    [masters[i, 0], masters[j, 0]],
                    [masters[i, 1], masters[j, 1]],
                    color="#6c8ebf",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.75,
                )
    for k in range(k_count):
        pos_k = field.true_positions(k, frame_idx, dt)
        c = colors[k % len(colors)]
        r_ray_k = field.rayleigh_distance(k)
        ax_top.add_patch(
            Circle(
                (masters[k, 0], masters[k, 1]),
                radius=r_ray_k,
                fill=False,
                linestyle=":",
                linewidth=1.2,
                edgecolor=c,
                alpha=0.85,
            )
        )
        ax_top.scatter(pos_k[1:, 0], pos_k[1:, 1], s=20, color=c, alpha=0.8)
        ax_top.scatter(
            masters[k, 0],
            masters[k, 1],
            s=95,
            marker="^",
            color=c,
            edgecolors="black",
            linewidths=0.8,
            label=f"Subarray {k} (R_ray={r_ray_k:.0f} m)",
        )
    ax_top.plot(uav_traj[:, 0], uav_traj[:, 1], color="#d62728", linewidth=1.8, label="UAV Trajectory (XY)")
    ax_top.scatter(uav_true[0], uav_true[1], s=130, marker="*", color="#ffdd00", edgecolors="black", linewidths=0.8, zorder=6)
    ax_top.scatter(uav_hat[0], uav_hat[1], s=75, facecolors="none", edgecolors="#17becf", linewidths=2.0, zorder=7)
    ax_top.set_xlim(-280.0, 280.0)
    ax_top.set_ylim(-280.0, 280.0)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlabel("X (m)")
    ax_top.set_ylabel("Y (m)")
    ax_top.set_title(
        f"(b) Sea-Surface Footprint (R_Ray,global={r_ray_global/1e3:.1f} km >> R={np.mean(fr.ranges_m):.0f} m)"
    )
    ax_top.grid(True, linestyle=":", alpha=0.5)
    ax_top.legend(loc="upper right", fontsize=7.2, framealpha=0.9)

    # Precompute reference ranges from all N=32 buoys to consensus-estimated UAV focus point
    k0 = 2.0 * np.pi / field.wavelength
    r_focus = np.linalg.norm(all_pos - uav_hat[None, :], axis=1)  # (N,)

    # Panel (c): Near-field XY beamfocusing slice at z = uav_hat[2]
    ax_xy = fig.add_subplot(gs[1, 0])
    span_xy = 12.0
    step_nf = 0.15
    xs_nf = np.arange(uav_hat[0] - span_xy, uav_hat[0] + span_xy + 1e-9, step_nf)
    ys_nf = np.arange(uav_hat[1] - span_xy, uav_hat[1] + span_xy + 1e-9, step_nf)
    gx_xy, gy_xy = np.meshgrid(xs_nf, ys_nf, indexing="xy")
    pts_xy = np.column_stack([gx_xy.ravel(), gy_xy.ravel(), np.full(gx_xy.size, uav_hat[2])])  # (G, 3)
    dists_xy = np.linalg.norm(pts_xy[:, None, :] - all_pos[None, :, :], axis=-1)  # (G, N)
    focus_xy = np.abs(np.mean(np.exp(1j * k0 * (dists_xy - r_focus[None, :])), axis=1)) ** 2
    focus_xy_db = np.clip(10.0 * np.log10(np.maximum(focus_xy, 1e-4)), -25.0, 0.0).reshape(gx_xy.shape)

    im_xy = ax_xy.pcolormesh(xs_nf, ys_nf, focus_xy_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
    ax_xy.scatter(uav_true[0], uav_true[1], s=140, marker="*", color="white", edgecolors="black", linewidths=0.8, label="True UAV")
    ax_xy.scatter(uav_hat[0], uav_hat[1], s=85, facecolors="none", edgecolors="#00f5d4", linewidths=2.0, label="Consensus Focus")
    ax_xy.set_aspect("equal", adjustable="box")
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title(f"(c) Near-Field XY Beamfocusing (z = {uav_hat[2]:.2f} m)")
    ax_xy.legend(loc="upper right", fontsize=8, framealpha=0.88)
    cbar_xy = fig.colorbar(im_xy, ax=ax_xy, shrink=0.9)
    cbar_xy.set_label("Normalized Focusing Gain (dB)")

    # Panel (d): Near-field XZ range/altitude focusing slice at y = uav_hat[1]
    ax_xz = fig.add_subplot(gs[1, 1])
    span_z = 15.0
    zs_nf = np.arange(uav_hat[2] - span_z, uav_hat[2] + span_z + 1e-9, step_nf)
    gx_xz, gz_xz = np.meshgrid(xs_nf, zs_nf, indexing="xy")
    pts_xz = np.column_stack([gx_xz.ravel(), np.full(gx_xz.size, uav_hat[1]), gz_xz.ravel()])
    dists_xz = np.linalg.norm(pts_xz[:, None, :] - all_pos[None, :, :], axis=-1)
    focus_xz = np.abs(np.mean(np.exp(1j * k0 * (dists_xz - r_focus[None, :])), axis=1)) ** 2
    focus_xz_db = np.clip(10.0 * np.log10(np.maximum(focus_xz, 1e-4)), -25.0, 0.0).reshape(gx_xz.shape)

    im_xz = ax_xz.pcolormesh(xs_nf, zs_nf, focus_xz_db, shading="auto", cmap="inferno", vmin=-25.0, vmax=0.0)
    ax_xz.scatter(uav_true[0], uav_true[2], s=140, marker="*", color="white", edgecolors="black", linewidths=0.8, label="True UAV")
    ax_xz.scatter(uav_hat[0], uav_hat[2], s=85, facecolors="none", edgecolors="#00f5d4", linewidths=2.0, label="Consensus Focus")
    ax_xz.set_xlabel("X (m)")
    ax_xz.set_ylabel("Z / Altitude (m)")
    ax_xz.set_title(f"(d) Near-Field XZ Range/Altitude Focusing (y = {uav_hat[1]:.2f} m)")
    ax_xz.legend(loc="upper right", fontsize=8, framealpha=0.88)
    cbar_xz = fig.colorbar(im_xz, ax=ax_xz, shrink=0.9)
    cbar_xz.set_label("Normalized Focusing Gain (dB)")

    fig.suptitle(
        f"Formed Cooperative Distributed XL Near-Field Array & 3D Beamfocusing (Frame {frame_idx}, Error={np.linalg.norm(uav_hat - uav_true):.3f} m)",
        fontsize=12.5,
    )
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
