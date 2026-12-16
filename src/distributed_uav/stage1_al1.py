"""Stage-1 Algorithm 1 (AL1): Weighted centroid consensus & expected-power subarray beamfocusing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .consensus import _solve_3x3_safe
from .music import MusicGridCache, estimate_doa_2d_music


@dataclass(frozen=True)
class LocalMusicResult:
    """Per-subarray 2D-MUSIC direction and purely local variance estimate."""

    u_hat: np.ndarray  # (3,)
    P_perp: np.ndarray  # (3, 3)
    snr_hat: float
    sigma_doa2: float


@dataclass(frozen=True)
class AL1FrameOutput:
    """Outputs of Algorithm 1 at one fast-timescale frame."""

    p_hat: np.ndarray  # (3,)
    Sigma_p: np.ndarray  # (3, 3)
    subarray_amplitudes: np.ndarray  # (M,)
    subarray_powers: np.ndarray  # (M,)
    weights_list: tuple[np.ndarray, ...]  # M arrays of shape (N_m,)
    mm_iters: int


def nearfield_channel_vector(
    buoy_positions: np.ndarray,
    uav_pos: np.ndarray,
    wavelength: float,
    ref_range_m: float = 250.0,
) -> np.ndarray:
    """Exact near-field spherical-wave channel h_m(p) normalized to ref_range_m."""
    dists = np.linalg.norm(uav_pos[None, :] - buoy_positions, axis=1)
    k0 = 2.0 * np.pi / float(wavelength)
    return (float(ref_range_m) / dists) * np.exp(-1j * k0 * dists)


def evaluate_jamming_power(
    subarray_positions: list[np.ndarray] | tuple[np.ndarray, ...],
    weights_list: list[np.ndarray] | tuple[np.ndarray, ...],
    uav_pos_true: np.ndarray,
    wavelength: float,
    ref_range_m: float = 250.0,
) -> float:
    """Compute actual received jamming power P_J = |sum_m h_m(p_u)^H w_m|^2."""
    total_amp = 0.0 + 0.0j
    for pos_m, w_m in zip(subarray_positions, weights_list):
        h_m = nearfield_channel_vector(pos_m, uav_pos_true, wavelength, ref_range_m)
        total_amp += np.vdot(h_m, w_m)
    return float(np.abs(total_amp) ** 2)


def local_music_and_variance(
    Y_m: np.ndarray,
    centroid_rel_positions: np.ndarray,
    wavelength: float,
    grid_cache: MusicGridCache,
    theta_step_deg: float = 1.0,
    phi_step_deg: float = 1.0,
    top_k_peaks: int = 5,
) -> LocalMusicResult:
    """AL1 Phase 1: local 2D-MUSIC DOA and purely local eigenvalue SNR/DOA variance."""
    n_m, l_snap = Y_m.shape
    R_hat = (Y_m @ Y_m.conj().T) / float(l_snap)
    eigvals = np.sort(np.linalg.eigvalsh(R_hat).real)[::-1]

    est = estimate_doa_2d_music(
        Y_k=Y_m,
        known_rel_positions=centroid_rel_positions,
        wavelength=wavelength,
        grid_cache=grid_cache,
        theta_step_deg=theta_step_deg,
        phi_step_deg=phi_step_deg,
        refine=True,
        top_k_peaks=top_k_peaks,
    )
    u_hat = est.u_hat
    P_perp = np.eye(3, dtype=float) - np.outer(u_hat, u_hat)

    sigma_n2 = float(np.mean(eigvals[1:]))
    snr_hat = float(max(eigvals[0] - sigma_n2, 1e-6) / max(n_m * sigma_n2, 1e-12))

    proj_rel = centroid_rel_positions @ P_perp.T
    s_perp = float(np.sum(np.sum(proj_rel ** 2, axis=1)))
    k0 = 2.0 * np.pi / float(wavelength)
    sigma_doa2 = 1.0 / max(2.0 * l_snap * snr_hat * (k0 ** 2) * s_perp, 1e-12)

    return LocalMusicResult(
        u_hat=u_hat,
        P_perp=P_perp,
        snr_hat=snr_hat,
        sigma_doa2=sigma_doa2,
    )


def run_weighted_consensus(
    P_perps: np.ndarray,
    ref_positions: np.ndarray,
    weights: np.ndarray,
    mh_weights: np.ndarray,
    num_iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """AL1 Phase 2: inverse-variance weighted MH average consensus -> (p_hat, Sigma_p)."""
    m_count = P_perps.shape[0]
    A_curr = weights[:, None, None] * P_perps
    b_curr = np.einsum("mij,mj->mi", A_curr, ref_positions)

    for _ in range(num_iterations):
        A_curr = np.einsum("mj,jkl->mkl", mh_weights, A_curr)
        b_curr = mh_weights @ b_curr

    p_hat, _ = _solve_3x3_safe(A_curr[0], b_curr[0], rcond_thresh=1e-12)
    J_tot = m_count * A_curr[0]
    J_tot = 0.5 * (J_tot + J_tot.T)
    eigvals, eigvecs = np.linalg.eigh(J_tot)
    eigvals = np.maximum(eigvals, 1e-9)
    Sigma_p = (eigvecs / eigvals[None, :]) @ eigvecs.T
    return p_hat, Sigma_p


def compute_coherent_gain_matrix(
    centroids: np.ndarray,
    n_per_sub: np.ndarray,
    p_hat: np.ndarray,
    Sigma_p: np.ndarray,
    wavelength: float,
    ref_range_m: float = 250.0,
) -> np.ndarray:
    """Construct M x M symmetric PSD subarray coherent gain matrix Q."""
    diff = p_hat[None, :] - centroids
    ranges = np.linalg.norm(diff, axis=1)
    u_tx = diff / ranges[:, None]
    g_tilde = np.sqrt(n_per_sub) * (float(ref_range_m) / ranges)

    k0 = 2.0 * np.pi / float(wavelength)
    m_count = centroids.shape[0]
    Q = np.empty((m_count, m_count), dtype=float)
    for i in range(m_count):
        for j in range(m_count):
            du = u_tx[i] - u_tx[j]
            quad = float(du @ Sigma_p @ du)
            rho = float(np.exp(-0.5 * (k0 ** 2) * max(quad, 0.0)))
            Q[i, j] = g_tilde[i] * g_tilde[j] * rho
    return 0.5 * (Q + Q.T)


def project_power_constraints(
    z: np.ndarray,
    p_max_sub: np.ndarray,
    p_tot: float,
) -> np.ndarray:
    """Exact Euclidean projection onto {0 <= a_m <= sqrt(P_m^max), sum a_m^2 <= P_tot}."""
    u_bound = np.sqrt(p_max_sub)
    z_pos = np.maximum(z, 0.0)
    a0 = np.minimum(u_bound, z_pos)
    if float(np.sum(a0 ** 2)) <= p_tot + 1e-12:
        return a0

    lo = 0.0
    hi = max(float(np.linalg.norm(z_pos) / np.sqrt(max(p_tot, 1e-12))), 1.0)
    while float(np.sum(np.minimum(u_bound, z_pos / (1.0 + hi)) ** 2)) > p_tot:
        hi *= 2.0

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        a_mid = np.minimum(u_bound, z_pos / (1.0 + mid))
        if float(np.sum(a_mid ** 2)) > p_tot:
            lo = mid
        else:
            hi = mid
    return np.minimum(u_bound, z_pos / (1.0 + hi))


def solve_subarray_power_allocation(
    Q: np.ndarray,
    p_max_sub: np.ndarray,
    p_tot: float,
    max_iters: int = 100,
    tol: float = 1e-7,
) -> tuple[np.ndarray, int]:
    """AL1 Phase 3: Projected Power Iteration (MM) for max_{a in C} a^T Q a."""
    m_count = Q.shape[0]
    a = np.sqrt(np.minimum(p_max_sub, p_tot / float(m_count)))
    iters = 0
    for it in range(1, max_iters + 1):
        z = Q @ a
        a_next = project_power_constraints(z, p_max_sub, p_tot)
        iters = it
        if np.linalg.norm(a_next - a) / max(np.linalg.norm(a), 1e-12) <= tol:
            a = a_next
            break
        a = a_next
    return a, iters


def build_subarray_weights(
    subarray_positions: list[np.ndarray] | tuple[np.ndarray, ...],
    target_pos: np.ndarray,
    amplitudes: np.ndarray,
    wavelength: float,
    ref_range_m: float = 250.0,
) -> tuple[np.ndarray, ...]:
    """Reconstruct local near-field MRT weights w_m = a_m * h_m(target) / ||h_m(target)||."""
    w_list = []
    for pos_m, a_m in zip(subarray_positions, amplitudes):
        h_m = nearfield_channel_vector(pos_m, target_pos, wavelength, ref_range_m)
        w_list.append(float(a_m) * (h_m / max(float(np.linalg.norm(h_m)), 1e-15)))
    return tuple(w_list)


def run_al1_frame(
    snapshots: list[np.ndarray] | tuple[np.ndarray, ...],
    subarray_positions: list[np.ndarray] | tuple[np.ndarray, ...],
    mh_weights: np.ndarray,
    wavelength: float,
    p_max_sub: np.ndarray,
    p_tot: float,
    consensus_iters: int,
    grid_cache: MusicGridCache,
    prev_p_hat: np.ndarray | None = None,
    ref_range_m: float = 250.0,
) -> AL1FrameOutput:
    """Execute one complete frame of Stage-1 Algorithm 1 (AL1)."""
    m_count = len(subarray_positions)
    n_per_sub = np.array([pos.shape[0] for pos in subarray_positions], dtype=float)
    centroids = np.vstack([np.mean(pos, axis=0) for pos in subarray_positions])
    centroid_rels = [pos - centroids[m][None, :] for m, pos in enumerate(subarray_positions)]

    P_perps = np.empty((m_count, 3, 3), dtype=float)
    sigma_doa2 = np.empty(m_count, dtype=float)
    for m in range(m_count):
        res_m = local_music_and_variance(snapshots[m], centroid_rels[m], wavelength, grid_cache)
        P_perps[m] = res_m.P_perp
        sigma_doa2[m] = res_m.sigma_doa2

    if prev_p_hat is None:
        w_init = 1.0 / np.maximum(sigma_doa2, 1e-12)
        p_init, _ = run_weighted_consensus(P_perps, centroids, w_init, mh_weights, consensus_iters)
        r_hat = np.linalg.norm(p_init[None, :] - centroids, axis=1)
    else:
        r_hat = np.linalg.norm(prev_p_hat[None, :] - centroids, axis=1)

    w_iv = 1.0 / np.maximum((r_hat ** 2) * sigma_doa2, 1e-12)
    p_hat, Sigma_p = run_weighted_consensus(P_perps, centroids, w_iv, mh_weights, consensus_iters)

    Q = compute_coherent_gain_matrix(centroids, n_per_sub, p_hat, Sigma_p, wavelength, ref_range_m)
    a_opt, mm_iters = solve_subarray_power_allocation(Q, p_max_sub, p_tot)
    w_list = build_subarray_weights(subarray_positions, p_hat, a_opt, wavelength, ref_range_m)

    return AL1FrameOutput(
        p_hat=p_hat,
        Sigma_p=Sigma_p,
        subarray_amplitudes=a_opt,
        subarray_powers=a_opt ** 2,
        weights_list=w_list,
        mm_iters=mm_iters,
    )
