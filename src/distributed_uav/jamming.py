"""Distributed near-field coherent MRT jamming and 3D spatial field evaluation (Slot 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JammingConfig:
    """Configuration for distributed coherent UAV jamming."""

    total_tx_power_w: float = 1.0
    weight_mode: str = "mrt_equal_power"

    def __post_init__(self) -> None:
        if self.total_tx_power_w <= 0.0:
            raise ValueError("total_tx_power_w must be positive.")
        if self.weight_mode not in ("mrt_equal_power", "mrt_pathloss_opt"):
            raise ValueError("weight_mode must be 'mrt_equal_power' or 'mrt_pathloss_opt'.")


@dataclass(frozen=True)
class JammingResult:
    """Coherent jamming metrics at the true UAV location."""

    weights: np.ndarray  # (K, M) complex
    jamming_gain_db: float
    oracle_gain_db: float
    coherent_efficiency: float
    gain_loss_db: float
    received_power_linear: float
    oracle_power_linear: float
    single_buoy_ref_power: float


def compute_nearfield_mrt_weights(
    known_positions_all: np.ndarray,
    consensus_uav_pos_per_subarray: np.ndarray,
    wavelength: float,
    total_tx_power_w: float = 1.0,
    weight_mode: str = "mrt_equal_power",
) -> np.ndarray:
    """Compute distributed near-field MRT jamming weights w_{k,m} of shape (K, M).

    Each subarray k uses its own consensus UAV estimate p_hat_u^(k) and known buoy
    coordinates p_hat_{k,m} to set conjugate spherical-wave phase exp(+j * k0 * r_hat_{k,m}).
    """
    pos_known = np.asarray(known_positions_all, dtype=float)  # (K, M, 3)
    p_uav = np.asarray(consensus_uav_pos_per_subarray, dtype=float)  # (K, 3)
    k_count, m_per, _ = pos_known.shape
    if p_uav.shape != (k_count, 3):
        raise ValueError("consensus_uav_pos_per_subarray must have shape (K, 3).")

    k0 = 2.0 * np.pi / float(wavelength)
    r_hat = np.linalg.norm(p_uav[:, None, :] - pos_known, axis=-1)  # (K, M)
    r_hat = np.maximum(r_hat, 1e-3)

    if weight_mode == "mrt_equal_power":
        amp = np.full((k_count, m_per), np.sqrt(float(total_tx_power_w) / float(k_count * m_per)))
    elif weight_mode == "mrt_pathloss_opt":
        inv_r = 1.0 / r_hat
        amp = np.sqrt(float(total_tx_power_w)) * inv_r / float(np.linalg.norm(inv_r))
    else:
        raise ValueError(f"Unsupported weight_mode: {weight_mode!r}")

    return amp * np.exp(1j * k0 * r_hat)


def evaluate_uav_jamming(
    true_positions_all: np.ndarray,
    uav_pos_true: np.ndarray,
    weights: np.ndarray,
    jam_phase_err_rad: np.ndarray,
    wavelength: float,
    total_tx_power_w: float = 1.0,
    weight_mode: str = "mrt_equal_power",
) -> JammingResult:
    """Evaluate achieved coherent jamming power, array gain (dB), and efficiency at true UAV."""
    pos_true = np.asarray(true_positions_all, dtype=float)  # (K, M, 3)
    uav_t = np.asarray(uav_pos_true, dtype=float)  # (3,)
    w = np.asarray(weights, dtype=complex)  # (K, M)
    eps_jam = np.asarray(jam_phase_err_rad, dtype=float)  # (K, M)

    n_tot = int(pos_true.shape[0] * pos_true.shape[1])
    k0 = 2.0 * np.pi / float(wavelength)
    r_true = np.maximum(np.linalg.norm(uav_t[None, None, :] - pos_true, axis=-1), 1e-3)
    h_true = (1.0 / r_true) * np.exp(-1j * k0 * r_true)  # (K, M)

    # Received field at UAV under residual TX LO phase errors
    y_jam = np.sum(h_true * np.exp(1j * eps_jam) * w)
    p_rx = float(np.abs(y_jam) ** 2)

    # Reference single-buoy average path gain * total_tx_power_w (non-coherent benchmark = 0 dB)
    p_ref = float(total_tx_power_w) * float(np.mean(np.abs(h_true) ** 2))
    jamming_gain_db = float(10.0 * np.log10(max(p_rx / max(p_ref, 1e-30), 1e-12)))

    # Matching oracle coherent ceiling for the chosen amplitude allocation
    h_mag = np.abs(h_true)
    if weight_mode == "mrt_pathloss_opt":
        p_oracle = float(total_tx_power_w) * float(np.sum(h_mag ** 2))
    else:
        p_oracle = float(total_tx_power_w) * (float(np.sum(h_mag)) ** 2) / float(n_tot)

    oracle_gain_db = float(10.0 * np.log10(max(p_oracle / max(p_ref, 1e-30), 1e-12)))
    coherent_eff = float(np.clip(p_rx / max(p_oracle, 1e-30), 0.0, 1.0))
    gain_loss_db = jamming_gain_db - oracle_gain_db

    return JammingResult(
        weights=w,
        jamming_gain_db=jamming_gain_db,
        oracle_gain_db=oracle_gain_db,
        coherent_efficiency=coherent_eff,
        gain_loss_db=gain_loss_db,
        received_power_linear=p_rx,
        oracle_power_linear=p_oracle,
        single_buoy_ref_power=p_ref,
    )


def _eval_jamming_field_grid(
    true_positions_all: np.ndarray,
    uav_pos_true: np.ndarray,
    weights: np.ndarray,
    jam_phase_err_rad: np.ndarray,
    wavelength: float,
    pts: np.ndarray,
    total_tx_power_w: float,
) -> np.ndarray:
    """Evaluate normalized jamming array gain (dB relative to single-buoy average) on 3D grid pts."""
    pos_flat = np.asarray(true_positions_all, dtype=float).reshape(-1, 3)  # (N, 3)
    w_eff = (np.asarray(weights, dtype=complex) * np.exp(1j * np.asarray(jam_phase_err_rad, dtype=float))).ravel()
    k0 = 2.0 * np.pi / float(wavelength)

    # Single-buoy reference at true UAV
    r_uav = np.maximum(np.linalg.norm(uav_pos_true[None, :] - pos_flat, axis=1), 1e-3)
    p_ref = float(total_tx_power_w) * float(np.mean(1.0 / (r_uav ** 2)))

    dists = np.maximum(np.linalg.norm(pts[:, None, :] - pos_flat[None, :, :], axis=-1), 1e-3)  # (G, N)
    h_grid = (1.0 / dists) * np.exp(-1j * k0 * dists)
    p_grid = np.abs(h_grid @ w_eff) ** 2
    return 10.0 * np.log10(np.maximum(p_grid / max(p_ref, 1e-30), 1e-12))


def compute_jamming_field_slice_xy(
    true_positions_all: np.ndarray,
    uav_pos_true: np.ndarray,
    weights: np.ndarray,
    jam_phase_err_rad: np.ndarray,
    wavelength: float,
    total_tx_power_w: float = 1.0,
    span_m: float = 10.0,
    step_m: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate XY jamming gain slice (dB) at z = uav_pos_true[2]."""
    xs = np.arange(uav_pos_true[0] - span_m, uav_pos_true[0] + span_m + 1e-9, step_m)
    ys = np.arange(uav_pos_true[1] - span_m, uav_pos_true[1] + span_m + 1e-9, step_m)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, uav_pos_true[2])])
    g_db = _eval_jamming_field_grid(
        true_positions_all, uav_pos_true, weights, jam_phase_err_rad, wavelength, pts, total_tx_power_w
    )
    return xs, ys, g_db.reshape(gx.shape)


def compute_jamming_field_slice_xz(
    true_positions_all: np.ndarray,
    uav_pos_true: np.ndarray,
    weights: np.ndarray,
    jam_phase_err_rad: np.ndarray,
    wavelength: float,
    total_tx_power_w: float = 1.0,
    span_x_m: float = 10.0,
    span_z_m: float = 15.0,
    step_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate XZ range/altitude jamming gain slice (dB) at y = uav_pos_true[1]."""
    xs = np.arange(uav_pos_true[0] - span_x_m, uav_pos_true[0] + span_x_m + 1e-9, step_m)
    zs = np.arange(max(10.0, uav_pos_true[2] - span_z_m), uav_pos_true[2] + span_z_m + 1e-9, step_m)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    pts = np.column_stack([gx.ravel(), np.full(gx.size, uav_pos_true[1]), gz.ravel()])
    g_db = _eval_jamming_field_grid(
        true_positions_all, uav_pos_true, weights, jam_phase_err_rad, wavelength, pts, total_tx_power_w
    )
    return xs, zs, g_db.reshape(gx.shape)
