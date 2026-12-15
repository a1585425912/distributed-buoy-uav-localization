"""Analytical Slepian-Bangs Cramer-Rao Lower Bounds (CRLB) for 3D localization and DOA."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .geometry import MaritimeArrayGeometry


def _exact_los_and_grad(
    positions: np.ndarray, uav_pos: np.ndarray, wavelength: float, r_ref: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact spherical-wave channel h(p) (N,) and Jacobian dh/dp (N, 3)."""
    k0 = 2.0 * np.pi / wavelength
    diff = uav_pos[None, :] - positions  # (N, 3)
    r = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (N,)
    u = diff / r[:, None]  # (N, 3)
    h = (r_ref / r) * np.exp(-1j * k0 * r)  # (N,)
    # d/dp [ (r_ref/r) * exp(-j k0 r) ] = h * (-1/r - j k0) * u
    factor = h * (-1.0 / r - 1j * k0)  # (N,)
    dh_dp = factor[:, None] * u  # (N, 3)
    return h, dh_dp


def _local_farfield_steering_and_grad_pos(
    offsets: np.ndarray, center: np.ndarray, uav_pos: np.ndarray, wavelength: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-norm local far-field steering a(p) (M,) and da/dp (M, 3)."""
    k0 = 2.0 * np.pi / wavelength
    m_k = offsets.shape[0]
    d = uav_pos - center
    r = max(float(np.linalg.norm(d)), 1e-6)
    u = d / r
    # du/dp = (I - u u^T) / r
    du_dp = (np.eye(3, dtype=float) - np.outer(u, u)) / r  # (3, 3)
    a = np.exp(1j * k0 * (offsets @ u)) / np.sqrt(m_k)  # (M,)
    # da/dp = (j k0 * a[:, None]) * (offsets @ du_dp)
    da_dp = (1j * k0 * a)[:, None] * (offsets @ du_dp)  # (M, 3)
    return a, da_dp


def _slepian_bangs_fim_rank1(
    h: np.ndarray,
    dh_dparams: list[np.ndarray],
    p_s: float,
    sigma_n2: float,
    num_snapshots: int,
    include_ps_nuisance: bool = True,
) -> np.ndarray:
    """Compute Slepian-Bangs FIM for R = P_s h h^H + sigma_n^2 I."""
    n_elem = h.shape[0]
    eye_n = np.eye(n_elem, dtype=complex)
    R = p_s * np.outer(h, h.conj()) + sigma_n2 * eye_n
    R_inv = np.linalg.inv(R)

    M_list = []
    for dh in dh_dparams:
        dR = p_s * (np.outer(dh, h.conj()) + np.outer(h, dh.conj()))
        M_list.append(R_inv @ dR)

    if include_ps_nuisance:
        dR_ps = np.outer(h, h.conj())
        M_list.append(R_inv @ dR_ps)

    dim = len(M_list)
    fim = np.zeros((dim, dim), dtype=float)
    for i in range(dim):
        for j in range(i, dim):
            val = float(num_snapshots) * float(np.real(np.trace(M_list[i] @ M_list[j])))
            fim[i, j] = val
            fim[j, i] = val
    return fim


def compute_crlb_coherent_nf_3d(
    geom: MaritimeArrayGeometry,
    uav_pos: Iterable[float],
    snr_db: float,
    num_snapshots: int,
    r_ref: float | None = None,
) -> dict:
    """Compute Coherent XL Near-Field 3D localization CRLB (exact spherical-wave model)."""
    uav = np.asarray(list(uav_pos), dtype=float)
    diff_all = uav[None, :] - geom.all_positions
    r_all = np.maximum(np.linalg.norm(diff_all, axis=-1), 1e-6)
    if r_ref is None:
        r_ref = float(1.0 / np.sqrt(np.mean(1.0 / (r_all ** 2))))

    sigma_n2 = 10.0 ** (-float(snr_db) / 10.0)
    h, dh_dp = _exact_los_and_grad(geom.all_positions, uav, geom.wavelength, r_ref)
    fim_full = _slepian_bangs_fim_rank1(
        h,
        [dh_dp[:, 0], dh_dp[:, 1], dh_dp[:, 2]],
        p_s=1.0,
        sigma_n2=sigma_n2,
        num_snapshots=num_snapshots,
        include_ps_nuisance=True,
    )
    cov_full = np.linalg.inv(fim_full)
    cov_3d = cov_full[:3, :3]
    rmse_3d = float(np.sqrt(np.trace(cov_3d)))
    return {
        "rmse_3d_m": rmse_3d,
        "cov_3d": cov_3d,
        "fim_full": fim_full,
        "r_ref": r_ref,
    }


def compute_crlb_noncoherent_3d(
    geom: MaritimeArrayGeometry,
    uav_pos: Iterable[float],
    snr_db: float,
    num_snapshots: int,
    r_ref: float | None = None,
) -> dict:
    """Compute Non-Coherent cooperative 3D localization CRLB (bearing-only local far-field)."""
    uav = np.asarray(list(uav_pos), dtype=float)
    diff_all = uav[None, :] - geom.all_positions
    r_all = np.maximum(np.linalg.norm(diff_all, axis=-1), 1e-6)
    if r_ref is None:
        r_ref = float(1.0 / np.sqrt(np.mean(1.0 / (r_all ** 2))))

    sigma_n2 = 10.0 ** (-float(snr_db) / 10.0)
    fim_total = np.zeros((3, 3), dtype=float)
    for sa in geom.subarrays:
        r_k = max(float(np.linalg.norm(uav - sa.center)), 1e-6)
        m_k = sa.offsets.shape[0]
        p_sk = float(m_k) * (r_ref / r_k) ** 2
        a_k, da_dp = _local_farfield_steering_and_grad_pos(
            sa.offsets, sa.center, uav, geom.wavelength
        )
        fim_k = _slepian_bangs_fim_rank1(
            a_k,
            [da_dp[:, 0], da_dp[:, 1], da_dp[:, 2]],
            p_s=p_sk,
            sigma_n2=sigma_n2,
            num_snapshots=num_snapshots,
            include_ps_nuisance=False,
        )
        fim_total += fim_k

    cov_3d = np.linalg.inv(fim_total)
    rmse_3d = float(np.sqrt(np.trace(cov_3d)))
    return {
        "rmse_3d_m": rmse_3d,
        "cov_3d": cov_3d,
        "fim_3d": fim_total,
        "r_ref": r_ref,
    }


def compute_crlb_local_doa(
    geom: MaritimeArrayGeometry,
    uav_pos: Iterable[float],
    snr_db: float,
    num_snapshots: int,
    r_ref: float | None = None,
) -> dict:
    """Compute per-subarray 2D-DOA (azimuth, elevation) CRLB in degrees."""
    uav = np.asarray(list(uav_pos), dtype=float)
    diff_all = uav[None, :] - geom.all_positions
    r_all = np.maximum(np.linalg.norm(diff_all, axis=-1), 1e-6)
    if r_ref is None:
        r_ref = float(1.0 / np.sqrt(np.mean(1.0 / (r_all ** 2))))

    sigma_n2 = 10.0 ** (-float(snr_db) / 10.0)
    k0 = 2.0 * np.pi / geom.wavelength
    az_rmse_deg = []
    el_rmse_deg = []
    total_ang_rmse_deg = []

    for sa in geom.subarrays:
        d = uav - sa.center
        r_k = max(float(np.linalg.norm(d)), 1e-6)
        u_k = d / r_k
        az = float(np.arctan2(u_k[1], u_k[0]))
        el = float(np.arcsin(np.clip(u_k[2], -1.0, 1.0)))

        du_daz = np.array([-np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), 0.0], dtype=float)
        du_del = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)], dtype=float)

        m_k = sa.offsets.shape[0]
        p_sk = float(m_k) * (r_ref / r_k) ** 2
        a_k = np.exp(1j * k0 * (sa.offsets @ u_k)) / np.sqrt(m_k)
        da_daz = (1j * k0 * a_k) * (sa.offsets @ du_daz)
        da_del = (1j * k0 * a_k) * (sa.offsets @ du_del)

        fim_ang = _slepian_bangs_fim_rank1(
            a_k,
            [da_daz, da_del],
            p_s=p_sk,
            sigma_n2=sigma_n2,
            num_snapshots=num_snapshots,
            include_ps_nuisance=False,
        )
        cov_ang = np.linalg.inv(fim_ang)
        az_deg = float(np.rad2deg(np.sqrt(cov_ang[0, 0])))
        el_deg = float(np.rad2deg(np.sqrt(cov_ang[1, 1])))
        tot_deg = float(np.rad2deg(np.sqrt((np.cos(el) ** 2) * cov_ang[0, 0] + cov_ang[1, 1])))
        az_rmse_deg.append(az_deg)
        el_rmse_deg.append(el_deg)
        total_ang_rmse_deg.append(tot_deg)

    return {
        "az_rmse_deg": az_rmse_deg,
        "el_rmse_deg": el_rmse_deg,
        "total_ang_rmse_deg": total_ang_rmse_deg,
    }
