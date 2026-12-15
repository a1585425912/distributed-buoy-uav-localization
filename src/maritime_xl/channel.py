"""Maritime LoS / Rician channel and unknown-signal snapshot generation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .geometry import MaritimeArrayGeometry


def generate_channel(
    geom: MaritimeArrayGeometry,
    uav_pos: Iterable[float],
    rician_k_db: float = 15.0,
    rng: np.random.Generator | None = None,
) -> dict:
    """Generate exact 3D spherical-wave LoS and Rician maritime UAV-to-buoy channel.

    Uses exact buoy-by-buoy distances for the LoS component (no planar-wave inverse crime).
    """
    if rng is None:
        rng = np.random.default_rng()

    uav = np.asarray(list(uav_pos), dtype=float)
    k0 = 2.0 * np.pi / geom.wavelength

    diff_all = uav[None, :] - geom.all_positions  # (N, 3)
    r_all = np.maximum(np.linalg.norm(diff_all, axis=-1), 1e-6)  # (N,)
    r_ref = float(1.0 / np.sqrt(np.mean(1.0 / (r_all ** 2))))

    h_los = (r_ref / r_all) * np.exp(-1j * k0 * r_all)

    r_centers = np.linalg.norm(uav[None, :] - geom.subarray_centers, axis=-1)
    if np.isinf(rician_k_db):
        h_total = h_los.copy()
    else:
        k_lin = 10.0 ** (float(rician_k_db) / 10.0)
        los_w = np.sqrt(k_lin / (k_lin + 1.0))
        nlos_w = np.sqrt(1.0 / (k_lin + 1.0))

        # Path-loss scaling per subarray center for the scattered sea-surface component
        r_elem_center = np.empty(geom.num_elements, dtype=float)
        for idx, sl in enumerate(geom.subarray_slices):
            r_elem_center[sl] = r_centers[idx]

        g = (
            rng.standard_normal(geom.num_elements)
            + 1j * rng.standard_normal(geom.num_elements)
        ) / np.sqrt(2.0)
        h_nlos = (r_ref / r_elem_center) * g
        h_total = los_w * h_los + nlos_w * h_nlos

    h_subarrays = [h_total[sl] for sl in geom.subarray_slices]
    h_los_subarrays = [h_los[sl] for sl in geom.subarray_slices]

    return {
        "h_los": h_los,
        "h_total": h_total,
        "r_ref": r_ref,
        "r_all": r_all,
        "r_centers": r_centers,
        "h_subarrays": h_subarrays,
        "h_los_subarrays": h_los_subarrays,
    }


def generate_snapshots(
    h_total: np.ndarray,
    subarray_slices: Sequence[slice],
    snr_db: float,
    num_snapshots: int = 200,
    rng: np.random.Generator | None = None,
    modulation: str = "qpsk",
    inter_subarray_phase_offsets: np.ndarray | None = None,
) -> dict:
    """Generate noisy received snapshots Y = diag(exp(j*psi)) h s^T + N.

    Args:
        h_total: (N,) complex channel vector.
        subarray_slices: slice per subarray into h_total.
        snr_db: average per-element SNR in dB (since average |h|^2 = 1 and E[|s|^2] = 1).
        num_snapshots: number of time snapshots T.
        rng: NumPy random generator.
        modulation: "qpsk" (unit-modulus unknown symbols) or "gaussian" (CN(0,1)).
        inter_subarray_phase_offsets: optional (K,) phase offsets in radians. If None,
            defaults to zeros (coherent); pass random offsets for non-coherent test.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_elem = int(h_total.shape[0])
    num_subarrays = len(subarray_slices)
    if inter_subarray_phase_offsets is None:
        phase_offsets = np.zeros(num_subarrays, dtype=float)
    else:
        phase_offsets = np.asarray(inter_subarray_phase_offsets, dtype=float)

    if modulation == "qpsk":
        bits_re = rng.choice([-1.0, 1.0], size=num_snapshots)
        bits_im = rng.choice([-1.0, 1.0], size=num_snapshots)
        s = (bits_re + 1j * bits_im) / np.sqrt(2.0)
    elif modulation == "gaussian":
        s = (
            rng.standard_normal(num_snapshots)
            + 1j * rng.standard_normal(num_snapshots)
        ) / np.sqrt(2.0)
    else:
        raise ValueError(f"Unsupported modulation: {modulation!r}")

    h_eff = h_total.copy()
    for k, sl in enumerate(subarray_slices):
        if phase_offsets[k] != 0.0:
            h_eff[sl] = h_eff[sl] * np.exp(1j * phase_offsets[k])

    sigma_n2 = 10.0 ** (-float(snr_db) / 10.0)
    noise_std = np.sqrt(sigma_n2 / 2.0)
    noise = noise_std * (
        rng.standard_normal((n_elem, num_snapshots))
        + 1j * rng.standard_normal((n_elem, num_snapshots))
    )

    Y_full = np.outer(h_eff, s) + noise
    Y_subarrays = [Y_full[sl, :] for sl in subarray_slices]

    return {
        "Y_full": Y_full,
        "Y_subarrays": Y_subarrays,
        "s": s,
        "sigma_n2": float(sigma_n2),
        "phase_offsets": phase_offsets,
    }
