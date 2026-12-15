"""Array geometry, coordinate conventions, and steering vectors for maritime XL arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


SPEED_OF_LIGHT = 3.0e8


@dataclass(frozen=True)
class SubarraySpec:
    """Single fixed buoy subarray placed on the sea surface."""

    index: int
    center: np.ndarray  # (3,)
    offsets: np.ndarray  # (M, 3) relative to center
    positions: np.ndarray  # (M, 3) global coordinates


@dataclass(frozen=True)
class MaritimeArrayGeometry:
    """Collection of fixed buoy subarrays cooperating across the sea surface."""

    carrier_freq_hz: float
    wavelength: float
    speed_of_light: float
    spacing_m: float
    subarrays: tuple[SubarraySpec, ...]
    all_positions: np.ndarray  # (N, 3)
    subarray_centers: np.ndarray  # (K, 3)
    subarray_slices: tuple[slice, ...]

    @property
    def num_subarrays(self) -> int:
        return len(self.subarrays)

    @property
    def num_elements(self) -> int:
        return int(self.all_positions.shape[0])

    @property
    def subarray_sizes(self) -> tuple[int, ...]:
        return tuple(int(sa.positions.shape[0]) for sa in self.subarrays)


def wrap_angle(rad: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into [-pi, pi)."""
    return (np.asarray(rad) + np.pi) % (2.0 * np.pi) - np.pi


def unit_vector_from_az_el(
    az: float | np.ndarray, el: float | np.ndarray
) -> np.ndarray:
    """Convert azimuth/elevation (radians) to 3D unit vector(s).

    az in [-pi, pi) measured from +x toward +y;
    el in [-pi/2, pi/2] measured from the xy-plane toward +z.
    """
    az_arr = np.asarray(az, dtype=float)
    el_arr = np.asarray(el, dtype=float)
    cos_el = np.cos(el_arr)
    ux = cos_el * np.cos(az_arr)
    uy = cos_el * np.sin(az_arr)
    uz = np.sin(el_arr)
    return np.stack([ux, uy, uz], axis=-1)


def az_el_from_vector(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray] | tuple[float, float]:
    """Convert 3D vector(s) (3,) or (G, 3) into (azimuth, elevation) in radians."""
    arr = np.asarray(vec, dtype=float)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=-1)
    norms = np.maximum(norms, 1e-15)
    horiz = np.hypot(arr[:, 0], arr[:, 1])
    az = np.arctan2(arr[:, 1], arr[:, 0])
    el = np.arctan2(arr[:, 2], horiz)
    if single:
        return float(az[0]), float(el[0])
    return az, el


def _build_ura_offsets(shape: tuple[int, int], spacing_m: float) -> np.ndarray:
    """Build centered 2D URA offsets on the sea surface (z = 0)."""
    nx, ny = shape
    xs = (np.arange(nx, dtype=float) - 0.5 * (nx - 1)) * spacing_m
    ys = (np.arange(ny, dtype=float) - 0.5 * (ny - 1)) * spacing_m
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = np.zeros_like(gx)
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def build_default_maritime_array(
    carrier_freq_hz: float = 150.0e6,
    subarray_shape: tuple[int, int] = (3, 3),
    spacing_lambda: float = 0.5,
    centers: Sequence[Sequence[float]] | None = None,
) -> MaritimeArrayGeometry:
    """Construct the default 4-subarray (3x3 URA each) maritime fixed buoy array."""
    wavelength = SPEED_OF_LIGHT / float(carrier_freq_hz)
    spacing_m = float(spacing_lambda) * wavelength
    if centers is None:
        centers_arr = np.array(
            [
                [-80.0, -70.0, 0.0],
                [85.0, -75.0, 0.0],
                [75.0, 80.0, 0.0],
                [-75.0, 85.0, 0.0],
            ],
            dtype=float,
        )
    else:
        centers_arr = np.asarray(centers, dtype=float)

    base_offsets = _build_ura_offsets(subarray_shape, spacing_m)
    subarrays: list[SubarraySpec] = []
    slices: list[slice] = []
    pos_list: list[np.ndarray] = []
    cursor = 0
    for idx, center in enumerate(centers_arr):
        positions = center[None, :] + base_offsets
        m_k = positions.shape[0]
        subarrays.append(
            SubarraySpec(
                index=idx,
                center=center.copy(),
                offsets=base_offsets.copy(),
                positions=positions,
            )
        )
        slices.append(slice(cursor, cursor + m_k))
        pos_list.append(positions)
        cursor += m_k

    all_positions = np.vstack(pos_list)
    return MaritimeArrayGeometry(
        carrier_freq_hz=float(carrier_freq_hz),
        wavelength=float(wavelength),
        speed_of_light=SPEED_OF_LIGHT,
        spacing_m=float(spacing_m),
        subarrays=tuple(subarrays),
        all_positions=all_positions,
        subarray_centers=centers_arr.copy(),
        subarray_slices=tuple(slices),
    )


def _nearest_neighbor_distances(pts: np.ndarray) -> np.ndarray:
    """Return nearest-neighbor Euclidean distance for each point in pts (M, 3)."""
    if pts.shape[0] <= 1:
        return np.zeros(pts.shape[0], dtype=float)
    diff = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dists, np.inf)
    return np.min(dists, axis=1)


def build_irregular_maritime_array(
    carrier_freq_hz: float = 150.0e6,
    num_elements_per_subarray: int = 9,
    subarray_radius_m: float = 2.2,
    min_spacing_m: float = 0.6,
    centers: Sequence[Sequence[float]] | None = None,
    center_jitter_std_m: float = 0.0,
    seed: int = 101,
) -> MaritimeArrayGeometry:
    """Construct a 4-subarray maritime array with scrambled per-subarray buoy spacings."""
    wavelength = SPEED_OF_LIGHT / float(carrier_freq_hz)
    rng = np.random.default_rng(seed)

    if centers is None:
        centers_arr = np.array(
            [
                [-80.0, -70.0, 0.0],
                [85.0, -75.0, 0.0],
                [75.0, 80.0, 0.0],
                [-75.0, 85.0, 0.0],
            ],
            dtype=float,
        )
    else:
        centers_arr = np.asarray(centers, dtype=float).copy()

    if center_jitter_std_m > 0.0:
        centers_arr[:, :2] += rng.normal(
            0.0, float(center_jitter_std_m), size=(centers_arr.shape[0], 2)
        )

    subarrays: list[SubarraySpec] = []
    slices: list[slice] = []
    pos_list: list[np.ndarray] = []
    nn_list: list[np.ndarray] = []
    cursor = 0

    for idx, center in enumerate(centers_arr):
        pts_local: list[np.ndarray] = []
        attempts = 0
        while len(pts_local) < num_elements_per_subarray:
            attempts += 1
            if attempts > 20000:
                raise RuntimeError(
                    f"Failed to pack {num_elements_per_subarray} buoys with min_spacing={min_spacing_m} "
                    f"inside radius={subarray_radius_m}"
                )
            u = rng.uniform(0.0, 1.0)
            theta = rng.uniform(0.0, 2.0 * np.pi)
            r = float(subarray_radius_m) * np.sqrt(u)
            cand = np.array([r * np.cos(theta), r * np.sin(theta), 0.0], dtype=float)
            if all(np.linalg.norm(cand - prev) >= min_spacing_m for prev in pts_local):
                pts_local.append(cand)

        offsets = np.vstack(pts_local)
        offsets[:, :2] -= np.mean(offsets[:, :2], axis=0, keepdims=True)
        positions = center[None, :] + offsets
        nn_list.append(_nearest_neighbor_distances(offsets))

        m_k = positions.shape[0]
        subarrays.append(
            SubarraySpec(
                index=idx,
                center=center.copy(),
                offsets=offsets,
                positions=positions,
            )
        )
        slices.append(slice(cursor, cursor + m_k))
        pos_list.append(positions)
        cursor += m_k

    all_positions = np.vstack(pos_list)
    mean_nn = float(np.mean(np.concatenate(nn_list)))
    return MaritimeArrayGeometry(
        carrier_freq_hz=float(carrier_freq_hz),
        wavelength=float(wavelength),
        speed_of_light=SPEED_OF_LIGHT,
        spacing_m=mean_nn,
        subarrays=tuple(subarrays),
        all_positions=all_positions,
        subarray_centers=centers_arr,
        subarray_slices=tuple(slices),
    )


def perturb_maritime_array(
    geom: MaritimeArrayGeometry,
    pos_err_std_m: float,
    rng: np.random.Generator,
) -> MaritimeArrayGeometry:
    """Return a copy of geom with unknown buoy (x, y) perturbations around nominal coordinates."""
    if pos_err_std_m <= 0.0:
        return geom

    subarrays: list[SubarraySpec] = []
    pos_list: list[np.ndarray] = []
    nn_list: list[np.ndarray] = []
    for sa in geom.subarrays:
        delta = np.zeros_like(sa.positions)
        delta[:, :2] = rng.normal(0.0, float(pos_err_std_m), size=(sa.positions.shape[0], 2))
        positions = sa.positions + delta
        offsets = positions - sa.center[None, :]
        nn_list.append(_nearest_neighbor_distances(offsets))
        subarrays.append(
            SubarraySpec(
                index=sa.index,
                center=sa.center.copy(),
                offsets=offsets,
                positions=positions,
            )
        )
        pos_list.append(positions)

    all_positions = np.vstack(pos_list)
    mean_nn = float(np.mean(np.concatenate(nn_list)))
    return MaritimeArrayGeometry(
        carrier_freq_hz=geom.carrier_freq_hz,
        wavelength=geom.wavelength,
        speed_of_light=geom.speed_of_light,
        spacing_m=mean_nn,
        subarrays=tuple(subarrays),
        all_positions=all_positions,
        subarray_centers=geom.subarray_centers.copy(),
        subarray_slices=geom.subarray_slices,
    )


def local_farfield_steering(
    offsets: np.ndarray, u: np.ndarray, wavelength: float
) -> np.ndarray:
    """Local planar-wave far-field steering vector(s) exp(+j * 2*pi/lambda * delta^T u).

    Args:
        offsets: (M, 3) buoy offsets relative to subarray center.
        u: (3,) or (G, 3) unit direction vector(s) pointing from subarray toward UAV.
        wavelength: carrier wavelength in meters.

    Returns:
        (M,) if u is (3,) else (M, G) complex array.
    """
    u_arr = np.asarray(u, dtype=float)
    k0 = 2.0 * np.pi / float(wavelength)
    if u_arr.ndim == 1:
        return np.exp(1j * k0 * (offsets @ u_arr))
    return np.exp(1j * k0 * (offsets @ u_arr.T))


def global_nearfield_steering(
    geom: MaritimeArrayGeometry,
    points: np.ndarray,
    mode: str = "hybrid",
) -> np.ndarray:
    """Global 3D near-field steering vector(s) across all cooperating subarrays.

    Args:
        geom: MaritimeArrayGeometry instance.
        points: (3,) or (G, 3) candidate UAV 3D position(s).
        mode: "hybrid" (subarray spherical center + local far-field planar wave)
              or "exact" (element-wise exact 3D spherical wave).

    Returns:
        (N,) if points is (3,) else (N, G) complex steering matrix.
    """
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    k0 = 2.0 * np.pi / geom.wavelength

    if mode == "exact":
        diff = pts[:, None, :] - geom.all_positions[None, :, :]  # (G, N, 3)
        r = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (G, N)
        mat = (1.0 / r.T) * np.exp(-1j * k0 * r.T)
        return mat[:, 0] if single else mat

    if mode != "hybrid":
        raise ValueError(f"Unsupported steering mode: {mode!r}")

    blocks: list[np.ndarray] = []
    for sa in geom.subarrays:
        diff_c = pts - sa.center[None, :]  # (G, 3)
        r_k = np.maximum(np.linalg.norm(diff_c, axis=-1), 1e-6)  # (G,)
        u_k = diff_c / r_k[:, None]  # (G, 3)
        a_k = np.exp(1j * k0 * (sa.offsets @ u_k.T))  # (M_k, G)
        center_factor = (1.0 / r_k[None, :]) * np.exp(-1j * k0 * r_k[None, :])
        blocks.append(center_factor * a_k)

    mat = np.vstack(blocks)
    return mat[:, 0] if single else mat


def _max_pairwise_distance(pts: np.ndarray) -> float:
    diff = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    return float(np.max(dists))


def compute_regime_metrics(
    geom: MaritimeArrayGeometry, uav_pos: Iterable[float]
) -> dict:
    """Compute physical far-field / near-field regime diagnostics for the scenario."""
    uav = np.asarray(list(uav_pos), dtype=float)
    k0 = 2.0 * np.pi / geom.wavelength

    d_sub_list = [_max_pairwise_distance(sa.offsets) for sa in geom.subarrays]
    d_sub = float(max(d_sub_list))
    r_rayleigh_sub = 2.0 * (d_sub ** 2) / geom.wavelength
    d_global = _max_pairwise_distance(geom.all_positions)
    r_rayleigh_global = 2.0 * (d_global ** 2) / geom.wavelength

    all_nn = np.concatenate([_nearest_neighbor_distances(sa.offsets) for sa in geom.subarrays])
    min_nn_spacing = float(np.min(all_nn))
    max_nn_spacing = float(np.max(all_nn))

    r_centers = []
    az_deg_list = []
    el_deg_list = []
    max_phase_err_rad = 0.0

    for sa in geom.subarrays:
        vec_c = uav - sa.center
        r_k = float(np.linalg.norm(vec_c))
        u_k = vec_c / r_k
        az_k, el_k = az_el_from_vector(u_k)
        r_centers.append(r_k)
        az_deg_list.append(float(np.rad2deg(az_k)))
        el_deg_list.append(float(np.rad2deg(el_k)))

        r_exact = np.linalg.norm(uav[None, :] - sa.positions, axis=-1)
        r_planar = r_k - (sa.offsets @ u_k)
        phase_err = float(np.max(k0 * np.abs(r_exact - r_planar)))
        if phase_err > max_phase_err_rad:
            max_phase_err_rad = phase_err

    b_hybrid = global_nearfield_steering(geom, uav, mode="hybrid")
    b_exact = global_nearfield_steering(geom, uav, mode="exact")
    inner = np.vdot(b_hybrid, b_exact)
    corr_sq = float(
        (np.abs(inner) ** 2)
        / (np.vdot(b_hybrid, b_hybrid).real * np.vdot(b_exact, b_exact).real)
    )

    return {
        "carrier_freq_hz": geom.carrier_freq_hz,
        "wavelength_m": geom.wavelength,
        "spacing_m": geom.spacing_m,
        "num_subarrays": geom.num_subarrays,
        "elements_per_subarray": geom.subarray_sizes[0],
        "total_elements": geom.num_elements,
        "d_sub_m": d_sub,
        "d_sub_per_subarray_m": d_sub_list,
        "min_inter_buoy_spacing_m": min_nn_spacing,
        "max_nearest_neighbor_m": max_nn_spacing,
        "r_rayleigh_sub_m": r_rayleigh_sub,
        "d_global_m": d_global,
        "r_rayleigh_global_m": r_rayleigh_global,
        "slant_ranges_m": r_centers,
        "min_slant_range_m": float(min(r_centers)),
        "max_slant_range_m": float(max(r_centers)),
        "true_az_deg": az_deg_list,
        "true_el_deg": el_deg_list,
        "max_intra_subarray_phase_err_rad": max_phase_err_rad,
        "max_intra_subarray_phase_err_deg": float(np.rad2deg(max_phase_err_rad)),
        "hybrid_vs_exact_corr_sq": corr_sq,
    }
