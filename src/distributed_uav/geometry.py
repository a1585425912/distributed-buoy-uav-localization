"""Spatial geometry, coordinate conventions, UAV motion, and Stage-2 reserved drift/calibration interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def unit_vector_from_theta_phi(
    theta: float | np.ndarray, phi: float | np.ndarray
) -> np.ndarray:
    """Convert spherical (theta, phi) in radians to 3D unit vector(s) per MD Section II.4.

    theta in (0, pi/2) is polar angle from +z axis.
    phi in [0, 2*pi) is azimuth angle from +x toward +y.
    u = [sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)]^T.
    """
    theta_arr = np.asarray(theta, dtype=float)
    phi_arr = np.asarray(phi, dtype=float)
    sin_th = np.sin(theta_arr)
    ux = sin_th * np.cos(phi_arr)
    uy = sin_th * np.sin(phi_arr)
    uz = np.cos(theta_arr)
    return np.stack([ux, uy, uz], axis=-1)


def theta_phi_from_vector(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray] | tuple[float, float]:
    """Convert 3D vector(s) of shape (3,) or (G, 3) into (theta, phi) in radians.

    theta in [0, pi], phi in [0, 2*pi).
    """
    arr = np.asarray(vec, dtype=float)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    norms = np.maximum(np.linalg.norm(arr, axis=-1), 1e-15)
    cos_th = np.clip(arr[:, 2] / norms, -1.0, 1.0)
    theta = np.arccos(cos_th)
    phi = np.arctan2(arr[:, 1], arr[:, 0]) % (2.0 * np.pi)
    if single:
        return float(theta[0]), float(phi[0])
    return theta, phi


def angular_error_rad(u_true: np.ndarray, u_hat: np.ndarray) -> float:
    """Great-circle angular error in radians between two 3D unit vectors."""
    u1 = np.asarray(u_true, dtype=float)
    u2 = np.asarray(u_hat, dtype=float)
    n1 = max(float(np.linalg.norm(u1)), 1e-15)
    n2 = max(float(np.linalg.norm(u2)), 1e-15)
    dot = float(np.clip(np.dot(u1 / n1, u2 / n2), -1.0, 1.0))
    return float(np.arccos(dot))


@dataclass(frozen=True)
class SubarrayInitialSpec:
    """Initial t=0 geometry of one buoy subarray on the sea surface (z=0)."""

    index: int
    master_global_idx: int
    global_indices: tuple[int, ...]
    initial_positions: np.ndarray  # (M, 3), m=0 is master r_k
    initial_rel_positions: np.ndarray  # (M, 3), m=0 is [0, 0, 0]
    aperture_m: float
    min_spacing_m: float
    aspect_ratio: float


def _pairwise_distances(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _aperture_and_min_spacing(pts: np.ndarray) -> tuple[float, float]:
    dists = _pairwise_distances(pts)
    aperture = float(np.max(dists))
    np.fill_diagonal(dists, np.inf)
    min_spacing = float(np.min(dists))
    return aperture, min_spacing


def _aspect_ratio_2d(pts: np.ndarray) -> float:
    xy = pts[:, :2] - np.mean(pts[:, :2], axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(xy, full_matrices=False)
    if svals[0] <= 1e-12:
        return 0.0
    return float(svals[1] / svals[0])


def generate_sparse_subarray_offsets(
    num_elements: int,
    wavelength: float,
    min_spacing_m: float,
    aperture_min_m: float,
    aperture_max_m: float,
    rng: np.random.Generator,
    min_aspect_ratio: float = 0.35,
) -> tuple[np.ndarray, float, float, float]:
    """Generate 2D non-uniform sparse subarray relative offsets (M, 3) on z=0.

    Local index m=0 is the master buoy at [0, 0, 0].
    Enforces:
      - min pairwise spacing >= max(min_spacing_m, 0.5 * wavelength + 1e-6)
      - exact aperture D_k in [aperture_min_m, aperture_max_m]
      - 2D non-collinearity (SVD aspect ratio >= min_aspect_ratio)
    """
    required_min_spacing = max(float(min_spacing_m), 0.5 * float(wavelength) + 1e-3)
    for _attempt in range(2000):
        target_ap = float(rng.uniform(aperture_min_m + 0.15, aperture_max_m - 0.15))
        radius = 0.5 * target_ap
        # Place master at (0, 0, 0), and place an anchor antipodal/far slave to help span aperture
        pts = [np.zeros(3, dtype=float)]
        # Sample M-1 slave buoys non-uniformly inside disk centered near (-0.15*radius, 0) or (0,0)
        # Keep master inside the disk so max pairwise distance is controlled
        sub_attempts = 0
        while len(pts) < num_elements and sub_attempts < 400:
            sub_attempts += 1
            if len(pts) == 1:
                # Place first slave near boundary to avoid tiny apertures
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                r = float(rng.uniform(0.75 * target_ap, 0.98 * target_ap))
            else:
                # Sample around midpoint between pts[0] and pts[1]
                center_xy = 0.5 * pts[1][:2]
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                r = radius * float(np.sqrt(rng.uniform(0.0, 1.0)))
                cand = np.array(
                    [center_xy[0] + r * np.cos(ang), center_xy[1] + r * np.sin(ang), 0.0],
                    dtype=float,
                )
                if all(np.linalg.norm(cand - p) >= required_min_spacing for p in pts):
                    pts.append(cand)
                continue

            cand = np.array([r * np.cos(ang), r * np.sin(ang), 0.0], dtype=float)
            if all(np.linalg.norm(cand - p) >= required_min_spacing for p in pts):
                pts.append(cand)

        if len(pts) < num_elements:
            continue

        arr = np.vstack(pts)
        aperture, min_sp = _aperture_and_min_spacing(arr)
        if aperture < 1e-6:
            continue
        # If aperture slightly out of bounds, scale uniformly only if min_spacing stays valid
        if not (aperture_min_m <= aperture <= aperture_max_m):
            scale = target_ap / aperture
            scaled = arr * scale
            aperture, min_sp = _aperture_and_min_spacing(scaled)
            arr = scaled

        aspect = _aspect_ratio_2d(arr)
        if (
            aperture_min_m <= aperture <= aperture_max_m
            and min_sp >= required_min_spacing
            and min_sp > 0.5 * wavelength
            and aspect >= min_aspect_ratio
        ):
            # Ensure master exact zero
            arr[0, :] = 0.0
            return arr, aperture, min_sp, aspect

    raise RuntimeError(
        f"Failed to generate sparse subarray with M={num_elements}, "
        f"min_spacing>={required_min_spacing}, aperture in [{aperture_min_m}, {aperture_max_m}]."
    )


def build_initial_subarrays(
    master_positions: Sequence[Sequence[float]],
    elements_per_subarray: int,
    wavelength: float,
    min_spacing_m: float,
    aperture_min_m: float,
    aperture_max_m: float,
    rng: np.random.Generator,
) -> tuple[SubarrayInitialSpec, ...]:
    """Create K disjoint non-uniform sparse buoy subarrays at t=0."""
    specs: list[SubarrayInitialSpec] = []
    cursor = 0
    for k, master_pos in enumerate(master_positions):
        master_arr = np.asarray(master_pos, dtype=float).copy()
        if master_arr.shape != (3,):
            raise ValueError(f"Master position {k} must be 3D.")
        master_arr[2] = 0.0  # sea surface z=0
        rel_offsets, aperture, min_sp, aspect = generate_sparse_subarray_offsets(
            num_elements=elements_per_subarray,
            wavelength=wavelength,
            min_spacing_m=min_spacing_m,
            aperture_min_m=aperture_min_m,
            aperture_max_m=aperture_max_m,
            rng=rng,
        )
        positions = master_arr[None, :] + rel_offsets
        positions[:, 2] = 0.0
        global_ids = tuple(range(cursor, cursor + elements_per_subarray))
        specs.append(
            SubarrayInitialSpec(
                index=k,
                master_global_idx=global_ids[0],
                global_indices=global_ids,
                initial_positions=positions,
                initial_rel_positions=rel_offsets,
                aperture_m=aperture,
                min_spacing_m=min_sp,
                aspect_ratio=aspect,
            )
        )
        cursor += elements_per_subarray
    return tuple(specs)


class UAVMotionModel(ABC):
    """Abstract fast-timescale UAV motion model p_u(t)."""

    @abstractmethod
    def position(self, frame_idx: int, dt: float) -> np.ndarray:
        """Return 3D UAV position (3,) at frame index t."""

    @abstractmethod
    def velocity(self, frame_idx: int, dt: float) -> np.ndarray:
        """Return 3D UAV velocity (3,) at frame index t."""


class ConstantVelocityUAV(UAVMotionModel):
    """Constant-velocity 3D UAV trajectory: p_u(t) = p_u(0) + v_u * (t * dt)."""

    def __init__(self, initial_pos: Sequence[float], velocity: Sequence[float]) -> None:
        self._p0 = np.asarray(initial_pos, dtype=float).copy()
        self._v = np.asarray(velocity, dtype=float).copy()
        if self._p0.shape != (3,) or self._v.shape != (3,):
            raise ValueError("initial_pos and velocity must be 3D vectors.")
        if self._p0[2] <= 0.0:
            raise ValueError("UAV initial altitude z_u(0) must be > 0.")

    def position(self, frame_idx: int, dt: float) -> np.ndarray:
        pos = self._p0 + self._v * (float(frame_idx) * float(dt))
        if pos[2] <= 0.0:
            raise ValueError(f"UAV altitude became non-positive at frame {frame_idx}: z={pos[2]}")
        return pos

    def velocity(self, frame_idx: int, dt: float) -> np.ndarray:
        return self._v.copy()


class DriftModel(ABC):
    """Reserved Stage-2 Interface 1: Physical buoy drift displacement delta_{k,m}(t)."""

    @abstractmethod
    def displacement(
        self, subarray_idx: int, frame_idx: int, dt: float, num_elements: int
    ) -> np.ndarray:
        """Return (M, 3) drift displacement with z=0 at frame t."""


class StaticDriftModel(DriftModel):
    """Stage-1 default: zero drift delta_{k,m}(t) === 0."""

    def displacement(
        self, subarray_idx: int, frame_idx: int, dt: float, num_elements: int
    ) -> np.ndarray:
        return np.zeros((num_elements, 3), dtype=float)


class LinearDriftModel(DriftModel):
    """Stage-2 ready linear current drift: delta_{k,m}(t) = v_{b,k,m} * (t * dt)."""

    def __init__(self, velocities_per_subarray: Sequence[np.ndarray]) -> None:
        self._velocities = tuple(np.asarray(v, dtype=float).copy() for v in velocities_per_subarray)
        for v in self._velocities:
            if v.ndim != 2 or v.shape[1] != 3:
                raise ValueError("Each subarray velocity array must have shape (M, 3).")
            v[:, 2] = 0.0

    def displacement(
        self, subarray_idx: int, frame_idx: int, dt: float, num_elements: int
    ) -> np.ndarray:
        vel = self._velocities[subarray_idx]
        if vel.shape[0] != num_elements:
            raise ValueError("Velocity element count mismatch.")
        disp = vel * (float(frame_idx) * float(dt))
        disp[:, 2] = 0.0
        return disp


class BuoyCalibrationInterface(ABC):
    """Reserved Stage-2 Interfaces 2 & 3: Algorithm-known array geometry."""

    @abstractmethod
    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        """Interface 2: Algorithm-known Delta p_hat_{k,m}(t) of shape (M, 3)."""

    @abstractmethod
    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        """Interface 3: Algorithm-known master anchor p_hat_{r_k}(t) of shape (3,)."""


class StaticInitialCalibration(BuoyCalibrationInterface):
    """Uses initial t=0 buoy positions (exact in Stage 1; uncalibrated baseline in Stage 2)."""

    def __init__(self, subarrays: Sequence[SubarrayInitialSpec]) -> None:
        self._rel0 = tuple(sa.initial_rel_positions.copy() for sa in subarrays)
        self._master0 = tuple(sa.initial_positions[0].copy() for sa in subarrays)

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._rel0[subarray_idx].copy()

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._master0[subarray_idx].copy()


class OracleCalibration(BuoyCalibrationInterface):
    """Uses exact physical buoy coordinates at frame t (Stage-2 perfect-calibration benchmark)."""

    def __init__(self, field: BuoyFieldModel) -> None:
        self._field = field

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._field.true_rel_positions(subarray_idx, frame_idx, dt)

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._field.true_master_position(subarray_idx, frame_idx, dt)


class BuoyFieldModel:
    """Unified physical + algorithm-known geometry container supporting Stage 1 & Stage 2."""

    def __init__(
        self,
        subarrays: Sequence[SubarrayInitialSpec],
        wavelength: float,
        drift_model: DriftModel | None = None,
        calibration: BuoyCalibrationInterface | None = None,
    ) -> None:
        self.subarrays = tuple(subarrays)
        self.wavelength = float(wavelength)
        self.drift_model: DriftModel = drift_model if drift_model is not None else StaticDriftModel()
        self.calibration: BuoyCalibrationInterface = (
            calibration if calibration is not None else StaticInitialCalibration(self.subarrays)
        )

    @property
    def num_subarrays(self) -> int:
        return len(self.subarrays)

    @property
    def num_elements_total(self) -> int:
        return sum(sa.initial_positions.shape[0] for sa in self.subarrays)

    def set_calibration(self, calibration: BuoyCalibrationInterface) -> None:
        self.calibration = calibration

    def true_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        sa = self.subarrays[subarray_idx]
        m_k = sa.initial_positions.shape[0]
        delta = self.drift_model.displacement(subarray_idx, frame_idx, dt, m_k)
        pos = sa.initial_positions + delta
        pos[:, 2] = 0.0
        return pos

    def true_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self.true_positions(subarray_idx, frame_idx, dt)[0].copy()

    def true_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        pos = self.true_positions(subarray_idx, frame_idx, dt)
        return pos - pos[0:1, :]

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self.calibration.known_rel_positions(subarray_idx, frame_idx, dt)

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self.calibration.known_master_position(subarray_idx, frame_idx, dt)

    def intra_subarray_mismatch(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        """e_{k,m}(t) = Delta p_{k,m}(t) - Delta p_hat_{k,m}(t)."""
        return self.true_rel_positions(subarray_idx, frame_idx, dt) - self.known_rel_positions(
            subarray_idx, frame_idx, dt
        )

    def master_anchor_error(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        """p_{r_k}(t) - p_hat_{r_k}(t)."""
        return self.true_master_position(subarray_idx, frame_idx, dt) - self.known_master_position(
            subarray_idx, frame_idx, dt
        )

    def all_initial_positions(self) -> np.ndarray:
        return np.vstack([sa.initial_positions for sa in self.subarrays])

    def true_doa(
        self, subarray_idx: int, uav_pos: np.ndarray, frame_idx: int, dt: float
    ) -> tuple[float, float, np.ndarray, float]:
        """Return (theta_k, phi_k, u_k, R_k) from master r_k to UAV at frame t."""
        master = self.true_master_position(subarray_idx, frame_idx, dt)
        diff = np.asarray(uav_pos, dtype=float) - master
        range_m = float(np.linalg.norm(diff))
        u_vec = diff / max(range_m, 1e-15)
        theta, phi = theta_phi_from_vector(u_vec)
        return float(theta), float(phi), u_vec, range_m

    def rayleigh_distance(self, subarray_idx: int) -> float:
        d_k = self.subarrays[subarray_idx].aperture_m
        return 2.0 * (d_k ** 2) / self.wavelength

    def check_far_field(self, uav_pos: np.ndarray, frame_idx: int, dt: float) -> dict:
        """Verify R_k(t) >= 2 * D_k^2 / lambda across all K subarrays."""
        ranges = []
        rayleighs = []
        ratios = []
        for k in range(self.num_subarrays):
            _, _, _, r_k = self.true_doa(k, uav_pos, frame_idx, dt)
            r_ray = self.rayleigh_distance(k)
            ranges.append(r_k)
            rayleighs.append(r_ray)
            ratios.append(r_k / r_ray)
        return {
            "ranges_m": ranges,
            "rayleigh_distances_m": rayleighs,
            "ratios": ratios,
            "min_ratio": float(min(ratios)),
            "all_far_field": bool(all(r >= r_ray for r, r_ray in zip(ranges, rayleighs))),
        }
