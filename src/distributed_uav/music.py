"""Local 2D-MUSIC DOA estimation for non-uniform sparse buoy subarrays (MD Section IV Step 1)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.optimize import minimize

from .geometry import unit_vector_from_theta_phi
from .signal_model import farfield_steering_vector


@dataclass(frozen=True)
class DOAEstimate:
    """2D-MUSIC DOA output for one subarray at one frame."""

    theta_hat: float
    phi_hat: float
    u_hat: np.ndarray  # (3,)
    U_S: np.ndarray  # (M, 1)
    U_N: np.ndarray  # (M, M-1)
    eigvals_desc: np.ndarray  # (M,)
    peak_value: float


class MusicGridCache:
    """Cache precomputed 2D (theta, phi) steering grids keyed by known geometry & wavelength."""

    def __init__(self) -> None:
        self._cache: dict[tuple[bytes, float, float, float], dict] = {}

    def get_grid(
        self,
        known_rel_positions: np.ndarray,
        wavelength: float,
        theta_step_deg: float = 1.0,
        phi_step_deg: float = 1.0,
    ) -> dict:
        pos = np.asarray(known_rel_positions, dtype=np.float64)
        pos_hash = hashlib.sha1(np.ascontiguousarray(pos).tobytes()).digest()
        key = (pos_hash, float(wavelength), float(theta_step_deg), float(phi_step_deg))
        if key not in self._cache:
            theta_vec = np.deg2rad(np.arange(1.0, 89.0 + 1e-9, float(theta_step_deg)))
            phi_vec = np.deg2rad(np.arange(0.0, 360.0 - 1e-9, float(phi_step_deg)))
            th_mesh, ph_mesh = np.meshgrid(theta_vec, phi_vec, indexing="ij")
            th_flat = th_mesh.ravel()
            ph_flat = ph_mesh.ravel()
            u_flat = unit_vector_from_theta_phi(th_flat, ph_flat)  # (G, 3)
            A_grid = farfield_steering_vector(pos, u_flat, wavelength)  # (M, G)
            self._cache[key] = {
                "theta_vec": theta_vec,
                "phi_vec": phi_vec,
                "th_flat": th_flat,
                "ph_flat": ph_flat,
                "A_grid": A_grid,
                "n_theta": len(theta_vec),
                "n_phi": len(phi_vec),
            }
        return self._cache[key]


def compute_sample_covariance(Y_k: np.ndarray) -> np.ndarray:
    """Compute sample covariance R_hat = (1/L) Y_k Y_k^H."""
    num_snap = Y_k.shape[1]
    R = (Y_k @ Y_k.conj().T) / float(num_snap)
    return 0.5 * (R + R.conj().T)


def decompose_subspaces(
    R_hat: np.ndarray, num_sources: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform EVD of R_hat and extract signal U_S and noise U_N subspaces."""
    eigvals, eigvecs = np.linalg.eigh(R_hat)  # ascending order
    U_S = eigvecs[:, -num_sources:]
    U_N = eigvecs[:, :-num_sources]
    eigvals_desc = np.real(eigvals[::-1]).copy()
    return U_S, U_N, eigvals_desc


def evaluate_2d_music_spectrum(
    U_N: np.ndarray,
    known_rel_positions: np.ndarray,
    wavelength: float,
    theta_vec: np.ndarray,
    phi_vec: np.ndarray,
) -> np.ndarray:
    """Compute 2D MUSIC pseudospectrum P_MUSIC(theta, phi) on a given (theta_vec, phi_vec) mesh."""
    th_mesh, ph_mesh = np.meshgrid(theta_vec, phi_vec, indexing="ij")
    u_flat = unit_vector_from_theta_phi(th_mesh.ravel(), ph_mesh.ravel())
    A = farfield_steering_vector(known_rel_positions, u_flat, wavelength)
    proj = np.sum(np.abs(U_N.conj().T @ A) ** 2, axis=0)
    spec = 1.0 / np.maximum(np.real(proj), 1e-15)
    return spec.reshape(len(theta_vec), len(phi_vec))


def _select_top_separated_peaks(
    spec_2d: np.ndarray,
    theta_vec: np.ndarray,
    phi_vec: np.ndarray,
    top_k: int,
    min_sep_deg: float = 5.0,
) -> list[tuple[float, float]]:
    """Select up to top_k highest peaks separated by at least min_sep_deg on the sphere."""
    flat_order = np.argsort(spec_2d.ravel())[::-1]
    n_phi = len(phi_vec)
    selected: list[tuple[float, float, np.ndarray]] = []
    min_sep_rad = np.deg2rad(min_sep_deg)
    cos_thresh = float(np.cos(min_sep_rad))

    for flat_idx in flat_order:
        i_th = int(flat_idx // n_phi)
        i_ph = int(flat_idx % n_phi)
        th = float(theta_vec[i_th])
        ph = float(phi_vec[i_ph])
        u_cand = unit_vector_from_theta_phi(th, ph)
        if all(float(np.dot(u_cand, u_prev)) < cos_thresh for _, _, u_prev in selected):
            selected.append((th, ph, u_cand))
            if len(selected) >= top_k:
                break
    return [(th, ph) for th, ph, _ in selected]


def estimate_doa_2d_music(
    Y_k: np.ndarray,
    known_rel_positions: np.ndarray,
    wavelength: float,
    grid_cache: MusicGridCache | None = None,
    theta_step_deg: float = 1.0,
    phi_step_deg: float = 1.0,
    refine: bool = True,
    top_k_peaks: int = 3,
) -> DOAEstimate:
    """Estimate (theta_hat, phi_hat) and unit vector u_hat via 2D-MUSIC + continuous refinement."""
    if grid_cache is None:
        grid_cache = MusicGridCache()

    R_hat = compute_sample_covariance(Y_k)
    U_S, U_N, eigvals_desc = decompose_subspaces(R_hat, num_sources=1)
    grid = grid_cache.get_grid(
        known_rel_positions=known_rel_positions,
        wavelength=wavelength,
        theta_step_deg=theta_step_deg,
        phi_step_deg=phi_step_deg,
    )

    proj_flat = np.sum(np.abs(U_N.conj().T @ grid["A_grid"]) ** 2, axis=0)
    spec_flat = 1.0 / np.maximum(np.real(proj_flat), 1e-15)
    spec_2d = spec_flat.reshape(grid["n_theta"], grid["n_phi"])

    candidates = _select_top_separated_peaks(
        spec_2d, grid["theta_vec"], grid["phi_vec"], top_k=max(1, int(top_k_peaks))
    )

    if not refine:
        best_th, best_ph = candidates[0]
        u_hat = unit_vector_from_theta_phi(best_th, best_ph)
        a_best = farfield_steering_vector(known_rel_positions, u_hat, wavelength)
        denom = float(np.sum(np.abs(U_N.conj().T @ a_best) ** 2))
        peak_val = 1.0 / max(denom, 1e-15)
        return DOAEstimate(
            theta_hat=best_th,
            phi_hat=best_ph % (2.0 * np.pi),
            u_hat=u_hat,
            U_S=U_S,
            U_N=U_N,
            eigvals_desc=eigvals_desc,
            peak_value=peak_val,
        )

    k0 = 2.0 * np.pi / float(wavelength)
    pos = np.asarray(known_rel_positions, dtype=float)
    theta_min = 0.005
    theta_max = 0.5 * np.pi - 0.005
    U_N_H = U_N.conj().T

    def objective(params: np.ndarray) -> float:
        th = float(params[0])
        ph = float(params[1])
        pen = 0.0
        if th < theta_min:
            pen = 100.0 * (theta_min - th) ** 2
            th = theta_min
        elif th > theta_max:
            pen = 100.0 * (th - theta_max) ** 2
            th = theta_max
        u = unit_vector_from_theta_phi(th, ph)
        a = np.exp(1j * k0 * (pos @ u))
        val = float(np.sum(np.abs(U_N_H @ a) ** 2))
        return val + pen

    best_obj = np.inf
    best_th = candidates[0][0]
    best_ph = candidates[0][1]
    step_th = np.deg2rad(max(0.5 * theta_step_deg, 0.3))
    step_ph = np.deg2rad(max(0.5 * phi_step_deg, 0.3))

    for th0, ph0 in candidates:
        init_simplex = np.array(
            [
                [th0, ph0],
                [min(theta_max, th0 + step_th), ph0],
                [th0, ph0 + step_ph],
            ],
            dtype=float,
        )
        res = minimize(
            objective,
            x0=np.array([th0, ph0], dtype=float),
            method="Nelder-Mead",
            options={
                "initial_simplex": init_simplex,
                "xatol": 1e-7,
                "fatol": 1e-12,
                "maxiter": 200,
            },
        )
        th_c = float(np.clip(res.x[0], theta_min, theta_max))
        ph_c = float(res.x[1] % (2.0 * np.pi))
        val_c = float(res.fun)
        if val_c < best_obj:
            best_obj = val_c
            best_th = th_c
            best_ph = ph_c

    u_hat = unit_vector_from_theta_phi(best_th, best_ph)
    a_best = farfield_steering_vector(pos, u_hat, wavelength)
    denom = float(np.sum(np.abs(U_N_H @ a_best) ** 2))
    peak_val = 1.0 / max(denom, 1e-15)
    return DOAEstimate(
        theta_hat=best_th,
        phi_hat=best_ph,
        u_hat=u_hat,
        U_S=U_S,
        U_N=U_N,
        eigvals_desc=eigvals_desc,
        peak_value=peak_val,
    )
