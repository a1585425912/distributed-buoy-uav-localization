"""Far-field plane-wave steering vectors and non-cooperative baseband snapshot model."""

from __future__ import annotations

import numpy as np


def farfield_steering_vector(
    rel_positions: np.ndarray, u_vec: np.ndarray, wavelength: float
) -> np.ndarray:
    """Compute far-field steering vector(s) per MD Section III.1.

    [a_k(theta_k, phi_k; t)]_m = exp(j * (2*pi/lambda) * Delta p_{k,m}^T(t) u_k).

    Args:
        rel_positions: (M, 3) subarray relative positions Delta p_{k,m}(t).
        u_vec: (3,) single unit direction vector or (G, 3) batch of unit vectors.
        wavelength: carrier wavelength lambda in meters.

    Returns:
        Complex steering vector of shape (M,) if u_vec is (3,), or (M, G) if u_vec is (G, 3).
    """
    pos = np.asarray(rel_positions, dtype=float)
    u = np.asarray(u_vec, dtype=float)
    k0 = 2.0 * np.pi / float(wavelength)
    if u.ndim == 1:
        phases = k0 * (pos @ u)
        return np.exp(1j * phases)
    if u.ndim == 2:
        phases = k0 * (pos @ u.T)  # (M, G)
        return np.exp(1j * phases)
    raise ValueError("u_vec must have shape (3,) or (G, 3).")


def exact_spherical_steering_vector(
    true_positions: np.ndarray, uav_pos: np.ndarray, wavelength: float
) -> np.ndarray:
    """Compute exact spherical-wave relative steering vector exp(-j * k0 * (r_m - r_master))."""
    pos = np.asarray(true_positions, dtype=float)
    uav = np.asarray(uav_pos, dtype=float)
    ranges_elem = np.linalg.norm(uav[None, :] - pos, axis=1)
    r_master = float(ranges_elem[0])
    k0 = 2.0 * np.pi / float(wavelength)
    return np.exp(-1j * k0 * (ranges_elem - r_master))


def _complex_circular_normal(
    rng: np.random.Generator, variance: float, size: tuple[int, ...] | int
) -> np.ndarray:
    std = np.sqrt(float(variance) / 2.0)
    re = rng.normal(0.0, std, size=size)
    im = rng.normal(0.0, std, size=size)
    return re + 1j * im


def generate_subarray_snapshots(
    true_rel_positions: np.ndarray,
    true_u: np.ndarray,
    range_m: float,
    wavelength: float,
    num_snapshots: int,
    snr_db: float,
    rng: np.random.Generator,
    snr_mode: str = "fixed_snr",
    signal_power: float = 1.0,
    path_loss_ref_range_m: float = 250.0,
    source_signal: np.ndarray | None = None,
) -> dict:
    """Generate L baseband snapshots at subarray k per MD Section III.2:

    y_k(t, l) = alpha_k(t) * a_k(theta_k(t), phi_k(t); t) * s(t, l) + n_k(t, l), l=1..L.
    """
    m_k = true_rel_positions.shape[0]
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    sigma_s2 = float(signal_power)

    phase_k = float(rng.uniform(0.0, 2.0 * np.pi))
    if snr_mode == "fixed_snr":
        alpha_mag = 1.0
    elif snr_mode == "path_loss":
        alpha_mag = float(path_loss_ref_range_m) / max(float(range_m), 1e-3)
    else:
        raise ValueError(f"Unsupported snr_mode: {snr_mode}")

    alpha_k = alpha_mag * np.exp(1j * phase_k)
    sigma_n2 = sigma_s2 / snr_linear

    a_true = farfield_steering_vector(true_rel_positions, true_u, wavelength)  # (M,)
    if source_signal is None:
        s = _complex_circular_normal(rng, sigma_s2, size=(num_snapshots,))
    else:
        s = np.asarray(source_signal, dtype=complex)
        if s.shape != (num_snapshots,):
            raise ValueError("source_signal shape must match (num_snapshots,).")

    noise = _complex_circular_normal(rng, sigma_n2, size=(m_k, num_snapshots))
    Y = alpha_k * np.outer(a_true, s) + noise

    effective_snr_linear = (abs(alpha_k) ** 2) * sigma_s2 / sigma_n2
    effective_snr_db = float(10.0 * np.log10(max(effective_snr_linear, 1e-15)))

    return {
        "Y": Y,
        "alpha": complex(alpha_k),
        "sigma_s2": sigma_s2,
        "sigma_n2": sigma_n2,
        "effective_snr_db": effective_snr_db,
        "steering_true": a_true,
        "source_signal": s,
    }


def generate_exact_spherical_snapshots(
    true_positions: np.ndarray,
    uav_pos: np.ndarray,
    wavelength: float,
    num_snapshots: int,
    snr_db: float,
    rng: np.random.Generator,
    snr_mode: str = "fixed_snr",
    signal_power: float = 1.0,
    path_loss_ref_range_m: float = 250.0,
    source_signal: np.ndarray | None = None,
) -> dict:
    """Generate snapshots using exact spherical-wave ranges ||p_u - p_{k,m}||_2."""
    pos = np.asarray(true_positions, dtype=float)
    uav = np.asarray(uav_pos, dtype=float)
    m_k = pos.shape[0]
    r_master = float(np.linalg.norm(uav - pos[0]))
    a_exact = exact_spherical_steering_vector(pos, uav, wavelength)

    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    sigma_s2 = float(signal_power)
    phase_k = float(rng.uniform(0.0, 2.0 * np.pi))
    if snr_mode == "fixed_snr":
        alpha_mag = 1.0
    elif snr_mode == "path_loss":
        alpha_mag = float(path_loss_ref_range_m) / max(r_master, 1e-3)
    else:
        raise ValueError(f"Unsupported snr_mode: {snr_mode}")

    alpha_k = alpha_mag * np.exp(1j * phase_k)
    sigma_n2 = sigma_s2 / snr_linear

    if source_signal is None:
        s = _complex_circular_normal(rng, sigma_s2, size=(num_snapshots,))
    else:
        s = np.asarray(source_signal, dtype=complex)
        if s.shape != (num_snapshots,):
            raise ValueError("source_signal shape must match (num_snapshots,).")

    noise = _complex_circular_normal(rng, sigma_n2, size=(m_k, num_snapshots))
    Y = alpha_k * np.outer(a_exact, s) + noise

    effective_snr_linear = (abs(alpha_k) ** 2) * sigma_s2 / sigma_n2
    effective_snr_db = float(10.0 * np.log10(max(effective_snr_linear, 1e-15)))

    return {
        "Y": Y,
        "alpha": complex(alpha_k),
        "sigma_s2": sigma_s2,
        "sigma_n2": sigma_n2,
        "effective_snr_db": effective_snr_db,
        "steering_exact": a_exact,
        "source_signal": s,
    }


def generate_snapshots_for_wave_model(
    wave_model: str,
    true_positions: np.ndarray,
    true_rel_positions: np.ndarray,
    uav_pos: np.ndarray,
    true_u: np.ndarray,
    range_m: float,
    wavelength: float,
    num_snapshots: int,
    snr_db: float,
    rng: np.random.Generator,
    snr_mode: str = "fixed_snr",
    signal_power: float = 1.0,
    path_loss_ref_range_m: float = 250.0,
    source_signal: np.ndarray | None = None,
) -> dict:
    """Dispatch snapshot generation between 'plane_wave' and 'exact_spherical' models."""
    if wave_model == "plane_wave":
        return generate_subarray_snapshots(
            true_rel_positions=true_rel_positions,
            true_u=true_u,
            range_m=range_m,
            wavelength=wavelength,
            num_snapshots=num_snapshots,
            snr_db=snr_db,
            rng=rng,
            snr_mode=snr_mode,
            signal_power=signal_power,
            path_loss_ref_range_m=path_loss_ref_range_m,
            source_signal=source_signal,
        )
    if wave_model == "exact_spherical":
        return generate_exact_spherical_snapshots(
            true_positions=true_positions,
            uav_pos=uav_pos,
            wavelength=wavelength,
            num_snapshots=num_snapshots,
            snr_db=snr_db,
            rng=rng,
            snr_mode=snr_mode,
            signal_power=signal_power,
            path_loss_ref_range_m=path_loss_ref_range_m,
            source_signal=source_signal,
        )
    raise ValueError(f"Unsupported wave_model: {wave_model!r}. Expected 'plane_wave' or 'exact_spherical'.")
