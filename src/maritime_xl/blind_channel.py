"""Blind channel estimation and phase-invariant NMSE evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .geometry import MaritimeArrayGeometry, global_nearfield_steering, local_farfield_steering


def phase_invariant_nmse(
    h_est: np.ndarray, h_true: np.ndarray
) -> tuple[float, float]:
    """Compute blind phase- & scale-invariant NMSE: 1 - |h_true^H h_est|^2 / (||h_true||^2 ||h_est||^2)."""
    n_true = float(np.real(np.vdot(h_true, h_true)))
    n_est = float(np.real(np.vdot(h_est, h_est)))
    if n_true <= 1e-30 or n_est <= 1e-30:
        return 1.0, 0.0
    corr_sq = float(np.abs(np.vdot(h_true, h_est)) ** 2) / (n_true * n_est)
    nmse_lin = float(np.clip(1.0 - corr_sq, 1e-15, 1.0))
    nmse_db = float(10.0 * np.log10(nmse_lin))
    return nmse_lin, nmse_db


def _principal_eigenvector_and_stats(Y: np.ndarray) -> tuple[np.ndarray, float, float]:
    num_elem, num_snap = Y.shape
    R = (Y @ Y.conj().T) / float(num_snap)
    R = 0.5 * (R + R.conj().T)
    eigvals, eigvecs = np.linalg.eigh(R)
    lambda1 = float(np.real(eigvals[-1]))
    u1 = eigvecs[:, -1]
    sigma_n2_hat = float(max(np.mean(np.real(eigvals[:-1])), 1e-12)) if num_elem > 1 else 1e-12
    return u1, lambda1, sigma_n2_hat


def estimate_channel_local_svd(Y_subarrays: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Per-subarray nonparametric blind channel estimate (principal left singular vector)."""
    ests = []
    for Y_k in Y_subarrays:
        u1, _, _ = _principal_eigenvector_and_stats(Y_k)
        ests.append(u1)
    return ests


def estimate_channel_global_svd(Y_full: np.ndarray) -> np.ndarray:
    """Global XL nonparametric blind channel estimate (principal eigenvector of global covariance)."""
    u1, _, _ = _principal_eigenvector_and_stats(Y_full)
    return u1


def estimate_channel_parametric_local_ff(
    geom: MaritimeArrayGeometry, u_hats: np.ndarray
) -> list[np.ndarray]:
    """Per-subarray parametric far-field channel estimate from estimated 2D-DOA u_hat_k."""
    ests = []
    for sa, u_k in zip(geom.subarrays, u_hats):
        a_k = local_farfield_steering(sa.offsets, u_k, geom.wavelength)
        ests.append(a_k / np.linalg.norm(a_k))
    return ests


def estimate_channel_parametric_global_nf(
    geom: MaritimeArrayGeometry,
    pos_hat: np.ndarray,
    steering_mode: str = "hybrid",
) -> np.ndarray:
    """Global XL parametric near-field LoS channel estimate from localized 3D UAV position."""
    b = global_nearfield_steering(geom, pos_hat, mode=steering_mode)
    return b / np.linalg.norm(b)


def estimate_channel_hybrid_shrinkage(
    Y_full: np.ndarray,
    geom: MaritimeArrayGeometry,
    pos_hat: np.ndarray,
    steering_mode: str = "hybrid",
) -> np.ndarray:
    """Physics-assisted blind channel estimator combining global LoS steering and SVD residual shrinkage.

    Decomposes u_1 = c * b_norm + u_perp, then applies perturbation-theory shrinkage
    to u_perp so that noise in the (N - 1)-D orthogonal complement is suppressed at low SNR
    or pure LoS while genuine Rician NLoS multipath is preserved at high SNR.
    """
    num_elem, num_snap = Y_full.shape
    u1, lambda1, sigma_n2_hat = _principal_eigenvector_and_stats(Y_full)
    b = global_nearfield_steering(geom, pos_hat, mode=steering_mode)
    b_norm = b / np.linalg.norm(b)

    c = np.vdot(b_norm, u1)
    u_perp = u1 - c * b_norm
    perp_energy = float(np.real(np.vdot(u_perp, u_perp)))

    p_sig_hat = max(lambda1 - sigma_n2_hat, 1e-12)
    # Expected noise energy inside u_perp (N-2 orthogonal nuisance dimensions excluding LoS & signal)
    noise_perp_var = (sigma_n2_hat / (float(num_snap) * p_sig_hat)) * max(num_elem - 2, 1)
    w_perp = max(0.0, 1.0 - noise_perp_var / (perp_energy + 1e-12))

    h_hat = c * b_norm + w_perp * u_perp
    norm_h = float(np.linalg.norm(h_hat))
    return h_hat / max(norm_h, 1e-12)
