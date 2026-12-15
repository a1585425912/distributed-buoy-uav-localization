"""Distributed average-consensus 3D triangulation and velocity estimation (MD Section IV Step 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConsensusHistory:
    """Per-iteration consensus convergence diagnostics for tau = 0..T_c."""

    iterations: np.ndarray  # (T_c + 1,)
    matrix_disagreement: np.ndarray  # (T_c + 1,) max_k ||A_k^(tau) - A_bar||_F
    vector_disagreement: np.ndarray  # (T_c + 1,) max_k ||b_k^(tau) - b_bar||_2
    pos_gap_to_central: np.ndarray  # (T_c + 1,) max_k ||p_hat_k^(tau) - p_central||_2 (nan if singular)
    pos_spread_across_nodes: np.ndarray  # (T_c + 1,) max_{k,j} ||p_hat_k - p_hat_j||_2 (nan if singular)
    pos_estimates_history: np.ndarray  # (T_c + 1, K, 3) per-node 3D position estimate (nan if singular)


@dataclass(frozen=True)
class ConsensusResult:
    """Output of distributed average consensus localization at one frame."""

    pos_estimates: np.ndarray  # (K, 3) per-master position estimate p_hat_u^(k)
    pos_centralized: np.ndarray  # (3,) global centralized LS reference
    A_final: np.ndarray  # (K, 3, 3)
    b_final: np.ndarray  # (K, 3)
    history: ConsensusHistory | None


def build_local_projection_system(
    u_hats: np.ndarray, known_master_positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Construct P_k^perp, A_k^(0) = P_k^perp, and b_k^(0) = P_k^perp p_hat_{r_k}."""
    u_arr = np.asarray(u_hats, dtype=float)
    p_arr = np.asarray(known_master_positions, dtype=float)
    k_count = u_arr.shape[0]
    if u_arr.shape != (k_count, 3) or p_arr.shape != (k_count, 3):
        raise ValueError("u_hats and known_master_positions must have shape (K, 3).")

    eye3 = np.eye(3, dtype=float)
    A0 = np.empty((k_count, 3, 3), dtype=float)
    b0 = np.empty((k_count, 3), dtype=float)
    for k in range(k_count):
        uk = u_arr[k] / max(float(np.linalg.norm(u_arr[k])), 1e-15)
        pk_perp = eye3 - np.outer(uk, uk)
        A0[k] = pk_perp
        b0[k] = pk_perp @ p_arr[k]
    return A0, b0


def _solve_3x3_safe(A: np.ndarray, b: np.ndarray, rcond_thresh: float = 1e-8) -> tuple[np.ndarray, bool]:
    """Solve 3x3 linear system; return (x, is_well_conditioned)."""
    svals = np.linalg.svd(A, compute_uv=False)
    if svals[-1] < rcond_thresh:
        x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return x, False
    return np.linalg.solve(A, b), True


def solve_centralized_triangulation(A0: np.ndarray, b0: np.ndarray) -> np.ndarray:
    """Solve centralized least-squares intersection: (mean_k A_k^(0)) p = mean_k b_k^(0)."""
    A_bar = np.mean(A0, axis=0)
    b_bar = np.mean(b0, axis=0)
    p_central, _ = _solve_3x3_safe(A_bar, b_bar, rcond_thresh=1e-12)
    return p_central


def run_distributed_consensus(
    u_hats: np.ndarray,
    known_master_positions: np.ndarray,
    mh_weights: np.ndarray,
    num_iterations: int,
    record_history: bool = True,
) -> ConsensusResult:
    """Execute T_c Metropolis-Hastings consensus iterations and local 3x3 closed-form solves."""
    W = np.asarray(mh_weights, dtype=float)
    A_curr, b_curr = build_local_projection_system(u_hats, known_master_positions)
    k_count = A_curr.shape[0]
    if W.shape != (k_count, k_count):
        raise ValueError("mh_weights shape mismatch.")

    A_bar = np.mean(A_curr, axis=0)
    b_bar = np.mean(b_curr, axis=0)
    pos_centralized = solve_centralized_triangulation(A_curr, b_curr)

    if record_history:
        iters = np.arange(num_iterations + 1, dtype=int)
        mat_dis = np.empty(num_iterations + 1, dtype=float)
        vec_dis = np.empty(num_iterations + 1, dtype=float)
        gap_cen = np.full(num_iterations + 1, np.nan, dtype=float)
        spread = np.full(num_iterations + 1, np.nan, dtype=float)
        pos_hist = np.full((num_iterations + 1, k_count, 3), np.nan, dtype=float)

        def _record(tau: int, A_state: np.ndarray, b_state: np.ndarray) -> None:
            mat_dis[tau] = float(
                max(np.linalg.norm(A_state[k] - A_bar, ord="fro") for k in range(k_count))
            )
            vec_dis[tau] = float(
                max(np.linalg.norm(b_state[k] - b_bar, ord=2) for k in range(k_count))
            )
            local_sols = np.empty((k_count, 3), dtype=float)
            all_ok = True
            for k in range(k_count):
                sol_k, ok_k = _solve_3x3_safe(A_state[k], b_state[k])
                local_sols[k] = sol_k
                if ok_k:
                    pos_hist[tau, k] = sol_k
                else:
                    all_ok = False
            if all_ok:
                gap_cen[tau] = float(
                    max(np.linalg.norm(local_sols[k] - pos_centralized) for k in range(k_count))
                )
                diff = local_sols[:, None, :] - local_sols[None, :, :]
                spread[tau] = float(np.max(np.linalg.norm(diff, axis=-1)))

        _record(0, A_curr, b_curr)

    for tau in range(num_iterations):
        A_curr = np.einsum("kj,jmn->kmn", W, A_curr)
        b_curr = W @ b_curr
        if record_history:
            _record(tau + 1, A_curr, b_curr)

    pos_estimates = np.empty((k_count, 3), dtype=float)
    for k in range(k_count):
        pos_estimates[k], _ = _solve_3x3_safe(A_curr[k], b_curr[k], rcond_thresh=1e-12)

    history = (
        ConsensusHistory(
            iterations=iters,
            matrix_disagreement=mat_dis,
            vector_disagreement=vec_dis,
            pos_gap_to_central=gap_cen,
            pos_spread_across_nodes=spread,
            pos_estimates_history=pos_hist,
        )
        if record_history
        else None
    )

    return ConsensusResult(
        pos_estimates=pos_estimates,
        pos_centralized=pos_centralized,
        A_final=A_curr,
        b_final=b_curr,
        history=history,
    )


def estimate_velocity_finite_diff(
    pos_curr: np.ndarray, pos_prev: np.ndarray, dt: float
) -> np.ndarray:
    """First-order backward finite difference velocity estimate (pos_curr - pos_prev) / dt."""
    return (np.asarray(pos_curr, dtype=float) - np.asarray(pos_prev, dtype=float)) / float(dt)
