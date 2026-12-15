"""2D-DOA, non-coherent DPD, and coherent XL near-field localization algorithms."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from .geometry import (
    MaritimeArrayGeometry,
    az_el_from_vector,
    global_nearfield_steering,
    local_farfield_steering,
    unit_vector_from_az_el,
    wrap_angle,
)


def _principal_subspace(Y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Compute sample covariance and extract rank-1 principal eigenvector & noise floor."""
    num_elem, num_snap = Y.shape
    R = (Y @ Y.conj().T) / float(num_snap)
    R = 0.5 * (R + R.conj().T)
    eigvals, eigvecs = np.linalg.eigh(R)
    lambda1 = float(np.real(eigvals[-1]))
    u1 = eigvecs[:, -1]
    if num_elem > 1:
        sigma_n2_hat = float(max(np.mean(np.real(eigvals[:-1])), 1e-12))
    else:
        sigma_n2_hat = 1e-12
    return u1, lambda1, sigma_n2_hat


def precompute_2d_doa_grid(
    offsets: np.ndarray,
    wavelength: float,
    az_step_deg: float = 3.0,
    el_min_deg: float = 5.0,
    el_max_deg: float = 85.0,
    el_step_deg: float = 2.0,
) -> dict:
    """Precompute 2D (azimuth, elevation) unit-norm far-field steering matrix."""
    az_vec = np.deg2rad(np.arange(-180.0, 180.0, az_step_deg))
    el_vec = np.deg2rad(np.arange(el_min_deg, el_max_deg + 1e-9, el_step_deg))
    az_mesh, el_mesh = np.meshgrid(az_vec, el_vec, indexing="ij")
    az_flat = az_mesh.ravel()
    el_flat = el_mesh.ravel()
    u_flat = unit_vector_from_az_el(az_flat, el_flat)  # (G, 3)
    A = local_farfield_steering(offsets, u_flat, wavelength)
    A_norm = A / np.sqrt(offsets.shape[0])
    return {
        "az_vec": az_vec,
        "el_vec": el_vec,
        "az_flat": az_flat,
        "el_flat": el_flat,
        "A_norm": A_norm,
    }


def estimate_subarray_doa_music(
    Y_k: np.ndarray,
    offsets: np.ndarray,
    wavelength: float,
    grid_2d: dict | None = None,
    refine: bool = True,
) -> dict:
    """Estimate local 2D (azimuth, elevation) using rank-1 MUSIC + continuous refinement."""
    if grid_2d is None:
        grid_2d = precompute_2d_doa_grid(offsets, wavelength)

    m_k = offsets.shape[0]
    u1, lambda1, sigma_n2_hat = _principal_subspace(Y_k)
    proj = np.abs(u1.conj() @ grid_2d["A_norm"]) ** 2
    best_idx = int(np.argmax(proj))
    az_init = float(grid_2d["az_flat"][best_idx])
    el_init = float(grid_2d["el_flat"][best_idx])

    if refine:
        k0 = 2.0 * np.pi / float(wavelength)
        el_min = np.deg2rad(0.5)
        el_max = np.deg2rad(89.5)

        def obj(params: np.ndarray) -> float:
            az_p = float(params[0])
            el_p = float(np.clip(params[1], el_min, el_max))
            u_p = unit_vector_from_az_el(az_p, el_p)
            a_p = np.exp(1j * k0 * (offsets @ u_p)) / np.sqrt(m_k)
            val = float(np.abs(np.vdot(u1, a_p)) ** 2)
            # Soft penalty outside valid elevation range
            pen = 0.0
            if params[1] < el_min:
                pen = 10.0 * (el_min - params[1]) ** 2
            elif params[1] > el_max:
                pen = 10.0 * (params[1] - el_max) ** 2
            return (1.0 - val) + pen

        init_simplex = np.array(
            [
                [az_init, el_init],
                [az_init + np.deg2rad(2.0), el_init],
                [az_init, min(el_max, el_init + np.deg2rad(1.5))],
            ],
            dtype=float,
        )
        res = minimize(
            obj,
            x0=np.array([az_init, el_init], dtype=float),
            method="Nelder-Mead",
            options={"initial_simplex": init_simplex, "xatol": 1e-6, "fatol": 1e-10, "maxiter": 150},
        )
        az_hat = float(wrap_angle(res.x[0]))
        el_hat = float(np.clip(res.x[1], el_min, el_max))
    else:
        az_hat = float(wrap_angle(az_init))
        el_hat = el_init

    u_hat = unit_vector_from_az_el(az_hat, el_hat)
    weight = float(max(lambda1 - sigma_n2_hat, 1e-12))
    return {
        "az": az_hat,
        "el": el_hat,
        "u_hat": u_hat,
        "u1": u1,
        "lambda1": lambda1,
        "sigma_n2_hat": sigma_n2_hat,
        "weight": weight,
    }


def compute_subarray_2d_spectra(
    Y_k: np.ndarray,
    offsets: np.ndarray,
    wavelength: float,
    az_deg_vec: np.ndarray,
    el_deg_vec: np.ndarray,
) -> dict:
    """Compute 2D CBF, Capon (MVDR), and MUSIC pseudo-spectra (in dB) for visualization."""
    m_k, num_snap = Y_k.shape
    R = (Y_k @ Y_k.conj().T) / float(num_snap)
    R = 0.5 * (R + R.conj().T)
    eigvals, eigvecs = np.linalg.eigh(R)
    u1 = eigvecs[:, -1]

    # Small diagonal loading for Capon stability at low snapshots / high SNR
    tr_scale = float(np.real(np.trace(R))) / float(m_k)
    R_load = R + (1e-4 * tr_scale) * np.eye(m_k, dtype=complex)
    R_inv = np.linalg.inv(R_load)

    az_grid_rad = np.deg2rad(az_deg_vec)
    el_grid_rad = np.deg2rad(el_deg_vec)
    az_mesh, el_mesh = np.meshgrid(az_grid_rad, el_grid_rad, indexing="ij")
    u_flat = unit_vector_from_az_el(az_mesh.ravel(), el_mesh.ravel())
    A_norm = local_farfield_steering(offsets, u_flat, wavelength) / np.sqrt(m_k)

    # CBF: a^H R a
    Ra = R @ A_norm
    cbf = np.real(np.sum(A_norm.conj() * Ra, axis=0))
    cbf_db = 10.0 * np.log10(np.maximum(cbf / np.max(cbf), 1e-12))

    # Capon: 1 / (a^H R^{-1} a)
    Rinv_a = R_inv @ A_norm
    denom_capon = np.real(np.sum(A_norm.conj() * Rinv_a, axis=0))
    capon = 1.0 / np.maximum(denom_capon, 1e-12)
    capon_db = 10.0 * np.log10(np.maximum(capon / np.max(capon), 1e-12))

    # MUSIC: 1 / (1 - |u1^H a|^2)
    proj = np.abs(u1.conj() @ A_norm) ** 2
    music = 1.0 / np.maximum(1.0 - proj, 1e-6)
    music_db = 10.0 * np.log10(np.maximum(music / np.max(music), 1e-12))

    shape = (len(az_deg_vec), len(el_deg_vec))
    return {
        "az_deg": az_deg_vec,
        "el_deg": el_deg_vec,
        "cbf_db": cbf_db.reshape(shape),
        "capon_db": capon_db.reshape(shape),
        "music_db": music_db.reshape(shape),
    }


def triangulate_ls_3d(centers: np.ndarray, u_hats: np.ndarray) -> np.ndarray:
    """Closed-form 3D bearing-ray intersection minimizing sum of squared orthogonal distances."""
    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    eye3 = np.eye(3, dtype=float)
    for c_k, u_k in zip(centers, u_hats):
        P_perp = eye3 - np.outer(u_k, u_k)
        A += P_perp
        b += P_perp @ c_k
    p_ls = np.linalg.solve(A + 1e-9 * eye3, b)
    p_ls[2] = max(float(p_ls[2]), 1.0)
    return p_ls


def triangulate_gn_mle_3d(
    centers: np.ndarray,
    az_hats: np.ndarray,
    el_hats: np.ndarray,
    weights: np.ndarray | None = None,
    init_pos: np.ndarray | None = None,
    max_iter: int = 25,
) -> np.ndarray:
    """Weighted Gauss-Newton / Levenberg-Marquardt 3D triangulation in spherical angle space."""
    num_k = centers.shape[0]
    if weights is None:
        w = np.ones(num_k, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        w = w / np.maximum(np.mean(w), 1e-12)

    if init_pos is None:
        u_hats = unit_vector_from_az_el(az_hats, el_hats)
        p = triangulate_ls_3d(centers, u_hats)
    else:
        p = np.array(init_pos, dtype=float, copy=True)
    p[2] = max(float(p[2]), 1.0)

    sqrt_w = np.sqrt(w)
    cos_el_hat = np.cos(el_hats)
    damp = 1e-3

    def residual_and_jac(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        res = np.zeros(2 * num_k, dtype=float)
        jac = np.zeros((2 * num_k, 3), dtype=float)
        for k in range(num_k):
            d = pos - centers[k]
            dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
            rho_sq = max(dx * dx + dy * dy, 1e-8)
            rho = np.sqrt(rho_sq)
            r_sq = max(rho_sq + dz * dz, 1e-8)

            az_k = np.arctan2(dy, dx)
            el_k = np.arctan2(dz, rho)

            sw = sqrt_w[k]
            ce = cos_el_hat[k]
            res[2 * k] = sw * ce * float(wrap_angle(az_k - az_hats[k]))
            res[2 * k + 1] = sw * (el_k - el_hats[k])

            jac[2 * k, 0] = sw * ce * (-dy / rho_sq)
            jac[2 * k, 1] = sw * ce * (dx / rho_sq)
            jac[2 * k, 2] = 0.0

            jac[2 * k + 1, 0] = sw * (-dx * dz / (r_sq * rho))
            jac[2 * k + 1, 1] = sw * (-dy * dz / (r_sq * rho))
            jac[2 * k + 1, 2] = sw * (rho / r_sq)
        cost = 0.5 * float(np.dot(res, res))
        return res, jac, cost

    res, jac, cost = residual_and_jac(p)
    eye3 = np.eye(3, dtype=float)
    for _ in range(max_iter):
        jtj = jac.T @ jac
        g = jac.T @ res
        step = -np.linalg.solve(jtj + damp * (np.diag(np.diag(jtj)) + 1e-6 * eye3), g)
        if np.linalg.norm(step) < 1e-6:
            break
        p_cand = p + step
        p_cand[2] = max(float(p_cand[2]), 1.0)
        res_c, jac_c, cost_c = residual_and_jac(p_cand)
        if cost_c < cost:
            p, res, jac, cost = p_cand, res_c, jac_c, cost_c
            damp = max(damp * 0.3, 1e-8)
        else:
            damp = min(damp * 5.0, 1e6)
    return p


def precompute_2d_doa_grids(
    geom: MaritimeArrayGeometry,
    az_step_deg: float = 2.0,
    el_min_deg: float = 5.0,
    el_max_deg: float = 85.0,
    el_step_deg: float = 1.5,
) -> list[dict]:
    """Precompute per-subarray 2D-DOA grids (reuses grid when subarray offsets match)."""
    offsets0 = geom.subarrays[0].offsets
    grid0 = precompute_2d_doa_grid(
        offsets0,
        geom.wavelength,
        az_step_deg=az_step_deg,
        el_min_deg=el_min_deg,
        el_max_deg=el_max_deg,
        el_step_deg=el_step_deg,
    )
    grids: list[dict] = [grid0]
    for sa in geom.subarrays[1:]:
        if sa.offsets.shape == offsets0.shape and np.allclose(sa.offsets, offsets0):
            grids.append(grid0)
        else:
            grids.append(
                precompute_2d_doa_grid(
                    sa.offsets,
                    geom.wavelength,
                    az_step_deg=az_step_deg,
                    el_min_deg=el_min_deg,
                    el_max_deg=el_max_deg,
                    el_step_deg=el_step_deg,
                )
            )
    return grids


def localize_two_step(
    Y_subarrays: Sequence[np.ndarray],
    geom: MaritimeArrayGeometry,
    grid_2d: dict | Sequence[dict] | None = None,
) -> dict:
    """Two-step far-field localization: per-subarray 2D-MUSIC followed by 3D triangulation."""
    if grid_2d is None:
        grids = precompute_2d_doa_grids(geom)
    elif isinstance(grid_2d, dict):
        grids = [grid_2d] * geom.num_subarrays
    else:
        grids = list(grid_2d)

    sub_results = []
    az_hats = []
    el_hats = []
    u_hats = []
    weights = []
    for sa, Y_k, g_k in zip(geom.subarrays, Y_subarrays, grids):
        res_k = estimate_subarray_doa_music(Y_k, sa.offsets, geom.wavelength, grid_2d=g_k, refine=True)
        sub_results.append(res_k)
        az_hats.append(res_k["az"])
        el_hats.append(res_k["el"])
        u_hats.append(res_k["u_hat"])
        weights.append(res_k["weight"])

    az_arr = np.asarray(az_hats, dtype=float)
    el_arr = np.asarray(el_hats, dtype=float)
    u_arr = np.vstack(u_hats)
    w_arr = np.asarray(weights, dtype=float)

    pos_ls = triangulate_ls_3d(geom.subarray_centers, u_arr)
    pos_gn = triangulate_gn_mle_3d(geom.subarray_centers, az_arr, el_arr, weights=w_arr, init_pos=pos_ls)

    return {
        "pos_ls": pos_ls,
        "pos_gn": pos_gn,
        "az_hats": az_arr,
        "el_hats": el_arr,
        "u_hats": u_arr,
        "weights": w_arr,
        "subarray_results": sub_results,
    }


def precompute_nc_dpd_grid(
    geom: MaritimeArrayGeometry,
    x_bounds: tuple[float, float] = (-100.0, 100.0),
    y_bounds: tuple[float, float] = (-100.0, 100.0),
    z_bounds: tuple[float, float] = (20.0, 180.0),
    shape: tuple[int, int, int] = (29, 29, 17),
) -> dict:
    """Precompute 3D grid points and per-subarray far-field steering matrices for NC-DPD."""
    xs = np.linspace(x_bounds[0], x_bounds[1], shape[0])
    ys = np.linspace(y_bounds[0], y_bounds[1], shape[1])
    zs = np.linspace(z_bounds[0], z_bounds[1], shape[2])
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (G, 3)

    A_k_list = []
    for sa in geom.subarrays:
        diff = points - sa.center[None, :]
        r_k = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)
        u_k = diff / r_k[:, None]
        A_k = local_farfield_steering(sa.offsets, u_k, geom.wavelength) / np.sqrt(sa.offsets.shape[0])
        A_k_list.append(A_k)

    return {
        "points": points,
        "A_k_list": A_k_list,
    }


def _nc_dpd_point_score(
    pos: np.ndarray,
    geom: MaritimeArrayGeometry,
    u1_list: list[np.ndarray],
    weights: np.ndarray,
) -> float:
    """Evaluate weighted non-coherent subspace projection score at a single 3D point."""
    k0 = 2.0 * np.pi / geom.wavelength
    num = 0.0
    for k, sa in enumerate(geom.subarrays):
        d = pos - sa.center
        r_k = max(float(np.linalg.norm(d)), 1e-6)
        u_k = d / r_k
        a_k = np.exp(1j * k0 * (sa.offsets @ u_k)) / np.sqrt(sa.offsets.shape[0])
        num += weights[k] * float(np.abs(np.vdot(u1_list[k], a_k)) ** 2)
    return num / float(np.sum(weights))


def localize_nc_dpd(
    Y_subarrays: Sequence[np.ndarray],
    geom: MaritimeArrayGeometry,
    grid_3d: dict | None = None,
    refine: bool = True,
) -> dict:
    """Non-coherent Direct Position Determination (NC-DPD) across cooperative subarrays."""
    if grid_3d is None:
        grid_3d = precompute_nc_dpd_grid(geom)

    u1_list = []
    weights = []
    for Y_k in Y_subarrays:
        u1, lambda1, sigma_n2_hat = _principal_subspace(Y_k)
        u1_list.append(u1)
        weights.append(max(lambda1 - sigma_n2_hat, 1e-12))
    w_arr = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w_arr))

    scores = np.zeros(grid_3d["points"].shape[0], dtype=float)
    for k, A_k in enumerate(grid_3d["A_k_list"]):
        proj = np.abs(u1_list[k].conj() @ A_k) ** 2
        scores += w_arr[k] * proj
    scores /= w_sum

    order = np.argsort(scores)[::-1]
    peaks: list[np.ndarray] = []
    for idx in order:
        cand = grid_3d["points"][idx]
        if all(np.linalg.norm(cand - prev) >= 10.0 for prev in peaks):
            peaks.append(cand.copy())
            if len(peaks) >= 3:
                break
    pos_init = peaks[0]

    if refine:
        def obj(p: np.ndarray) -> float:
            p_clip = np.array([p[0], p[1], max(float(p[2]), 1.0)], dtype=float)
            pen = 10.0 * (1.0 - p[2]) ** 2 if p[2] < 1.0 else 0.0
            return (1.0 - _nc_dpd_point_score(p_clip, geom, u1_list, w_arr)) + pen

        pos_hat = pos_init
        best_score = -1.0
        for cand in peaks:
            init_simplex = np.array(
                [
                    cand,
                    cand + np.array([3.0, 0.0, 0.0]),
                    cand + np.array([0.0, 3.0, 0.0]),
                    cand + np.array([0.0, 0.0, 4.0]),
                ],
                dtype=float,
            )
            res = minimize(
                obj,
                x0=cand,
                method="Nelder-Mead",
                options={"initial_simplex": init_simplex, "xatol": 1e-3, "fatol": 1e-10, "maxiter": 120},
            )
            p_res = res.x.copy()
            p_res[2] = max(float(p_res[2]), 1.0)
            sc = _nc_dpd_point_score(p_res, geom, u1_list, w_arr)
            if sc > best_score:
                best_score = sc
                pos_hat = p_res
    else:
        pos_hat = pos_init
        best_score = _nc_dpd_point_score(pos_hat, geom, u1_list, w_arr)

    return {
        "pos_hat": pos_hat,
        "pos_coarse": pos_init,
        "max_score": best_score,
        "weights": w_arr,
    }


def localize_coherent_nf_music(
    Y_full: np.ndarray,
    geom: MaritimeArrayGeometry,
    coarse_pos: np.ndarray,
    steering_mode: str = "hybrid",
    refine: bool = True,
) -> dict:
    """Coherent global XL near-field 3D-MUSIC initialized around a coarse non-coherent estimate."""
    u1, lambda1, sigma_n2_hat = _principal_subspace(Y_full)
    u1_conj = u1.conj()
    k0 = 2.0 * np.pi / geom.wavelength
    cx, cy, cz = [float(v) for v in coarse_pos]

    all_same_size = len({sa.offsets.shape[0] for sa in geom.subarrays}) == 1
    use_fast_hybrid = (steering_mode == "hybrid") and all_same_size
    use_fast_exact = steering_mode == "exact"
    centers = geom.subarray_centers
    if use_fast_hybrid:
        offsets_all = np.stack([sa.offsets for sa in geom.subarrays], axis=0)  # (K, M, 3)
    if use_fast_exact:
        all_pos = geom.all_positions  # (N, 3)

    def batch_scores(pts: np.ndarray) -> np.ndarray:
        if use_fast_hybrid:
            diff = pts[:, None, :] - centers[None, :, :]  # (G, K, 3)
            r_k = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (G, K)
            u_k = diff / r_k[:, :, None]  # (G, K, 3)
            local_proj = np.einsum("kmc,gkc->gkm", offsets_all, u_k)  # (G, K, M)
            center_term = np.exp(-1j * k0 * r_k) / r_k  # (G, K)
            B_g = (center_term[:, :, None] * np.exp(1j * k0 * local_proj)).reshape(pts.shape[0], -1)
            B_norms_sq = np.sum(np.abs(B_g) ** 2, axis=1)
            return (np.abs(B_g @ u1_conj) ** 2) / np.maximum(B_norms_sq, 1e-24)

        if use_fast_exact:
            diff = pts[:, None, :] - all_pos[None, :, :]  # (G, N, 3)
            r = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (G, N)
            B_g = np.exp(-1j * k0 * r) / r  # (G, N)
            B_norms_sq = np.sum(1.0 / (r * r), axis=1)
            return (np.abs(B_g @ u1_conj) ** 2) / np.maximum(B_norms_sq, 1e-24)

        B = global_nearfield_steering(geom, pts, mode=steering_mode)
        B_norms = np.linalg.norm(B, axis=0)
        B_norm = B / np.maximum(B_norms[None, :], 1e-12)
        return np.abs(u1_conj @ B_norm) ** 2

    def eval_score(p: np.ndarray) -> float:
        p_c = np.array([p[0], p[1], max(float(p[2]), 1.0)], dtype=float)
        if use_fast_hybrid:
            diff = p_c[None, :] - centers  # (K, 3)
            r_k = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (K,)
            u_k = diff / r_k[:, None]  # (K, 3)
            local_proj = np.einsum("kmc,kc->km", offsets_all, u_k)  # (K, M)
            center_term = np.exp(-1j * k0 * r_k) / r_k  # (K,)
            b = (center_term[:, None] * np.exp(1j * k0 * local_proj)).ravel()
            b_norm_sq = float(np.real(np.vdot(b, b)))
            return float(np.abs(np.vdot(u1, b)) ** 2) / max(b_norm_sq, 1e-24)

        if use_fast_exact:
            diff = p_c[None, :] - all_pos  # (N, 3)
            r = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)  # (N,)
            b = np.exp(-1j * k0 * r) / r
            b_norm_sq = float(np.sum(1.0 / (r * r)))
            return float(np.abs(np.vdot(u1, b)) ** 2) / max(b_norm_sq, 1e-24)

        b = global_nearfield_steering(geom, p_c, mode=steering_mode)
        b_norm = b / max(float(np.linalg.norm(b)), 1e-12)
        return float(np.abs(np.vdot(u1, b_norm)) ** 2)

    def _make_grid_pts(
        half_w: tuple[float, float, float], steps: tuple[float, float, float]
    ) -> np.ndarray:
        hx, hy, hz = half_w
        sx, sy, sz = steps
        xs = np.arange(cx - hx, cx + hx + 1e-9, sx)
        ys = np.arange(cy - hy, cy + hy + 1e-9, sy)
        zs = np.arange(max(1.0, cz - hz), cz + hz + 1e-9, sz)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def _top_separated_peaks(
        pts: np.ndarray, scores: np.ndarray, k_max: int, min_sep: float
    ) -> list[np.ndarray]:
        order = np.argsort(scores)[::-1]
        peaks: list[np.ndarray] = []
        for idx in order:
            cand = pts[idx]
            if all(np.linalg.norm(cand - prev) >= min_sep for prev in peaks):
                peaks.append(cand.copy())
                if len(peaks) >= k_max:
                    break
        return peaks

    # Zone A: Dense local patch around coarse_pos (avoids narrow main-lobe grid straddling)
    pts_a = _make_grid_pts((2.0, 2.0, 2.8), (0.25, 0.25, 0.40))
    scores_a = batch_scores(pts_a)
    peaks_a = _top_separated_peaks(pts_a, scores_a, k_max=2, min_sep=0.7)

    # Zone B: Wider coarse safety box around coarse_pos (captures larger Stage-1 errors at low SNR)
    pts_b = _make_grid_pts((5.0, 5.0, 6.0), (0.625, 0.625, 0.75))
    scores_b = batch_scores(pts_b)
    peaks_b = _top_separated_peaks(pts_b, scores_b, k_max=2, min_sep=1.0)

    coarse_seed = np.array([cx, cy, max(cz, 1.0)], dtype=float)
    candidates: list[np.ndarray] = [coarse_seed]
    for cand in peaks_a + peaks_b:
        if all(np.linalg.norm(cand - prev) >= 0.35 for prev in candidates):
            candidates.append(cand)
            if len(candidates) >= 4:
                break

    if refine:
        def obj(p: np.ndarray) -> float:
            pen = 10.0 * (1.0 - p[2]) ** 2 if p[2] < 1.0 else 0.0
            return (1.0 - eval_score(p)) + pen

        # Pass 1: Basin selection across up to 4 candidates
        best_pos = candidates[0]
        best_score = -1.0
        for cand in candidates:
            init_simplex = np.array(
                [
                    cand,
                    cand + np.array([0.20, 0.0, 0.0]),
                    cand + np.array([0.0, 0.20, 0.0]),
                    cand + np.array([0.0, 0.0, 0.30]),
                ],
                dtype=float,
            )
            res = minimize(
                obj,
                x0=cand,
                method="Nelder-Mead",
                options={"initial_simplex": init_simplex, "xatol": 5e-3, "fatol": 1e-9, "maxiter": 45},
            )
            p_res = res.x.copy()
            p_res[2] = max(float(p_res[2]), 1.0)
            sc = eval_score(p_res)
            if sc > best_score:
                best_score = sc
                best_pos = p_res

        # Pass 2: High-precision polish on the winning basin
        polish_simplex = np.array(
            [
                best_pos,
                best_pos + np.array([0.05, 0.0, 0.0]),
                best_pos + np.array([0.0, 0.05, 0.0]),
                best_pos + np.array([0.0, 0.0, 0.08]),
            ],
            dtype=float,
        )
        res_p = minimize(
            obj,
            x0=best_pos,
            method="Nelder-Mead",
            options={"initial_simplex": polish_simplex, "xatol": 1e-5, "fatol": 1e-13, "maxiter": 120},
        )
        p_polish = res_p.x.copy()
        p_polish[2] = max(float(p_polish[2]), 1.0)
        sc_polish = eval_score(p_polish)
        if sc_polish >= best_score:
            best_score = sc_polish
            best_pos = p_polish
    else:
        best_pos = peaks_a[0] if float(np.max(scores_a)) >= float(np.max(scores_b)) else peaks_b[0]
        best_score = eval_score(best_pos)

    return {
        "pos_hat": best_pos,
        "pos_coarse": peaks_a[0],
        "max_score": best_score,
        "u1": u1,
        "lambda1": lambda1,
        "sigma_n2_hat": sigma_n2_hat,
    }


def evaluate_nc_dpd_slice(
    Y_subarrays: Sequence[np.ndarray],
    geom: MaritimeArrayGeometry,
    axis1: np.ndarray,
    axis2: np.ndarray,
    fixed_axis: str = "z",
    fixed_val: float = 100.0,
) -> np.ndarray:
    """Evaluate 2D NC-DPD MUSIC pseudo-spectrum slice in dB."""
    u1_list = []
    weights = []
    for Y_k in Y_subarrays:
        u1, lambda1, sigma_n2_hat = _principal_subspace(Y_k)
        u1_list.append(u1)
        weights.append(max(lambda1 - sigma_n2_hat, 1e-12))
    w_arr = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w_arr))

    g1, g2 = np.meshgrid(axis1, axis2, indexing="ij")
    if fixed_axis == "z":
        pts = np.column_stack([g1.ravel(), g2.ravel(), np.full(g1.size, fixed_val)])
    elif fixed_axis == "y":
        pts = np.column_stack([g1.ravel(), np.full(g1.size, fixed_val), g2.ravel()])
    else:
        raise ValueError(f"Unsupported fixed_axis={fixed_axis!r}")

    scores = np.zeros(pts.shape[0], dtype=float)
    for k, sa in enumerate(geom.subarrays):
        diff = pts - sa.center[None, :]
        r_k = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)
        u_k = diff / r_k[:, None]
        A_k = local_farfield_steering(sa.offsets, u_k, geom.wavelength) / np.sqrt(sa.offsets.shape[0])
        scores += w_arr[k] * (np.abs(u1_list[k].conj() @ A_k) ** 2)
    scores /= w_sum
    spec = 1.0 / np.maximum(1.0 - scores, 1e-6)
    return (10.0 * np.log10(spec)).reshape(g1.shape)


def evaluate_coherent_nf_slice(
    Y_full: np.ndarray,
    geom: MaritimeArrayGeometry,
    axis1: np.ndarray,
    axis2: np.ndarray,
    fixed_axis: str = "z",
    fixed_val: float = 100.0,
    steering_mode: str = "hybrid",
) -> np.ndarray:
    """Evaluate 2D Coherent XL Near-Field MUSIC pseudo-spectrum slice in dB."""
    u1, _, _ = _principal_subspace(Y_full)
    g1, g2 = np.meshgrid(axis1, axis2, indexing="ij")
    if fixed_axis == "z":
        pts = np.column_stack([g1.ravel(), g2.ravel(), np.full(g1.size, fixed_val)])
    elif fixed_axis == "y":
        pts = np.column_stack([g1.ravel(), np.full(g1.size, fixed_val), g2.ravel()])
    else:
        raise ValueError(f"Unsupported fixed_axis={fixed_axis!r}")

    B = global_nearfield_steering(geom, pts, mode=steering_mode)
    B_norm = B / np.maximum(np.linalg.norm(B, axis=0)[None, :], 1e-12)
    scores = np.abs(u1.conj() @ B_norm) ** 2
    spec = 1.0 / np.maximum(1.0 - scores, 1e-6)
    return (10.0 * np.log10(spec)).reshape(g1.shape)
