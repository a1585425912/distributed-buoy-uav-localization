"""Reproducible Stage-1 AL1 benchmark: Trajectory, SNR sweep, and Power Budget Ratio sweep."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from distributed_uav.config import SimulationConfig
from distributed_uav.music import MusicGridCache, estimate_doa_2d_music
from distributed_uav.sensitivity import generate_exact_spherical_snapshots
from distributed_uav.simulator import build_stage1_system
from distributed_uav.stage1_al1 import (
    build_subarray_weights,
    compute_coherent_gain_matrix,
    evaluate_jamming_power,
    run_al1_frame,
    run_weighted_consensus,
    solve_subarray_power_allocation,
)


def _compare_frame(
    subarray_positions: list[np.ndarray],
    edge_rels: list[np.ndarray],
    edge_masters: np.ndarray,
    centroids: np.ndarray,
    n_per_sub: np.ndarray,
    mh_weights: np.ndarray,
    uav_pos_true: np.ndarray,
    wavelength: float,
    num_snapshots: int,
    snr_db: float,
    p_max_sub: np.ndarray,
    p_tot: float,
    consensus_iters: int,
    grid_cache: MusicGridCache,
    rng: np.random.Generator,
    prev_p_hat: np.ndarray | None = None,
    ref_range_m: float = 250.0,
) -> dict:
    m_count = len(subarray_positions)
    snapshots = [
        generate_exact_spherical_snapshots(
            true_positions=subarray_positions[m],
            uav_pos=uav_pos_true,
            wavelength=wavelength,
            num_snapshots=num_snapshots,
            snr_db=snr_db,
            rng=rng,
            snr_mode="path_loss",
            signal_power=1.0,
            path_loss_ref_range_m=ref_range_m,
        )["Y"]
        for m in range(m_count)
    ]

    # Oracle
    Q_or = compute_coherent_gain_matrix(centroids, n_per_sub, uav_pos_true, np.zeros((3, 3)), wavelength, ref_range_m)
    a_or, _ = solve_subarray_power_allocation(Q_or, p_max_sub, p_tot)
    w_or = build_subarray_weights(subarray_positions, uav_pos_true, a_or, wavelength, ref_range_m)
    pj_or = evaluate_jamming_power(subarray_positions, w_or, uav_pos_true, wavelength, ref_range_m)

    a_eq = np.sqrt(np.minimum(p_max_sub, p_tot / float(m_count)))

    # Baseline: edge master + equal-weight consensus + equal power
    P_base = np.empty((m_count, 3, 3), dtype=float)
    for m in range(m_count):
        est_b = estimate_doa_2d_music(snapshots[m], edge_rels[m], wavelength, grid_cache, refine=True, top_k_peaks=5)
        P_base[m] = np.eye(3) - np.outer(est_b.u_hat, est_b.u_hat)
    p_base, _ = run_weighted_consensus(P_base, edge_masters, np.ones(m_count), mh_weights, consensus_iters)
    w_base = build_subarray_weights(subarray_positions, p_base, a_eq, wavelength, ref_range_m)
    pj_base = evaluate_jamming_power(subarray_positions, w_base, uav_pos_true, wavelength, ref_range_m)

    # AL1 & Ablation
    al1_out = run_al1_frame(
        snapshots=snapshots,
        subarray_positions=subarray_positions,
        mh_weights=mh_weights,
        wavelength=wavelength,
        p_max_sub=p_max_sub,
        p_tot=p_tot,
        consensus_iters=consensus_iters,
        grid_cache=grid_cache,
        prev_p_hat=prev_p_hat,
        ref_range_m=ref_range_m,
    )
    pj_al1 = evaluate_jamming_power(subarray_positions, al1_out.weights_list, uav_pos_true, wavelength, ref_range_m)

    w_abl = build_subarray_weights(subarray_positions, al1_out.p_hat, a_eq, wavelength, ref_range_m)
    pj_abl = evaluate_jamming_power(subarray_positions, w_abl, uav_pos_true, wavelength, ref_range_m)

    return {
        "p_hat_al1": al1_out.p_hat,
        "err_base_m": float(np.linalg.norm(p_base - uav_pos_true)),
        "err_al1_m": float(np.linalg.norm(al1_out.p_hat - uav_pos_true)),
        "pj_oracle": pj_or,
        "pj_base": pj_base,
        "pj_ablation": pj_abl,
        "pj_al1": pj_al1,
        "power_al1": al1_out.subarray_powers.tolist(),
        "mm_iters": al1_out.mm_iters,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage-1 AL1 comparison benchmark.")
    parser.add_argument("--mc-trials", type=int, default=25, help="MC trials per SNR point.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Default power budget ratio P_tot / sum(P_m^max).")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cfg = SimulationConfig()
    field, topo, uav = build_stage1_system(cfg)
    subarray_positions = [sa.initial_positions.copy() for sa in field.subarrays]
    edge_rels = [sa.initial_rel_positions.copy() for sa in field.subarrays]
    edge_masters = np.vstack([sa.initial_positions[0] for sa in field.subarrays])
    centroids = np.vstack([np.mean(pos, axis=0) for pos in subarray_positions])
    n_per_sub = np.array([pos.shape[0] for pos in subarray_positions], dtype=float)
    p_max_sub = n_per_sub * 1.0
    p_tot = args.alpha * float(np.sum(p_max_sub))

    grid_cache = MusicGridCache()
    rng = np.random.default_rng(args.seed)

    # 1. Trajectory
    traj_rows = []
    prev_p = None
    for t in range(cfg.num_frames):
        res = _compare_frame(
            subarray_positions, edge_rels, edge_masters, centroids, n_per_sub, topo.mh_weights,
            uav.position(t, cfg.frame_interval_s), cfg.wavelength, cfg.num_snapshots, 15.0,
            p_max_sub, p_tot, cfg.consensus_iterations, grid_cache, rng, prev_p, cfg.path_loss_ref_range_m,
        )
        prev_p = res["p_hat_al1"]
        traj_rows.append({"frame": t, "time_s": t * cfg.frame_interval_s, **{k: v for k, v in res.items() if k != "p_hat_al1"}})

    # 2. SNR sweep
    uav_eval = uav.position(22, cfg.frame_interval_s)
    snr_rows = []
    for snr_db in (0.0, 5.0, 10.0, 15.0, 20.0):
        eb, ea, po, pb, pab, pal = [], [], [], [], [], []
        for _ in range(args.mc_trials):
            r = _compare_frame(
                subarray_positions, edge_rels, edge_masters, centroids, n_per_sub, topo.mh_weights,
                uav_eval, cfg.wavelength, cfg.num_snapshots, snr_db,
                p_max_sub, p_tot, cfg.consensus_iterations, grid_cache, rng, None, cfg.path_loss_ref_range_m,
            )
            eb.append(r["err_base_m"] ** 2)
            ea.append(r["err_al1_m"] ** 2)
            po.append(r["pj_oracle"])
            pb.append(r["pj_base"])
            pab.append(r["pj_ablation"])
            pal.append(r["pj_al1"])
        snr_rows.append({
            "snr_db": snr_db,
            "rmse_base_m": float(np.sqrt(np.mean(eb))),
            "rmse_al1_m": float(np.sqrt(np.mean(ea))),
            "mean_oracle_db": float(10.0 * np.log10(np.mean(po))),
            "mean_base_db": float(10.0 * np.log10(np.mean(pb))),
            "mean_ablation_db": float(10.0 * np.log10(np.mean(pab))),
            "mean_al1_db": float(10.0 * np.log10(np.mean(pal))),
            "p05_base_db": float(10.0 * np.log10(max(np.percentile(pb, 5), 1e-6))),
            "p05_al1_db": float(10.0 * np.log10(max(np.percentile(pal, 5), 1e-6))),
        })

    # 3. Alpha sweep
    alpha_rows = []
    for alpha in (0.25, 0.40, 0.50, 0.65, 0.80, 1.00):
        pt_a = alpha * float(np.sum(p_max_sub))
        po, pb, pab, pal, allocs = [], [], [], [], []
        for _ in range(max(5, args.mc_trials // 2)):
            r = _compare_frame(
                subarray_positions, edge_rels, edge_masters, centroids, n_per_sub, topo.mh_weights,
                uav_eval, cfg.wavelength, cfg.num_snapshots, 10.0,
                p_max_sub, pt_a, cfg.consensus_iterations, grid_cache, rng, None, cfg.path_loss_ref_range_m,
            )
            po.append(r["pj_oracle"])
            pb.append(r["pj_base"])
            pab.append(r["pj_ablation"])
            pal.append(r["pj_al1"])
            allocs.append(r["power_al1"])
        alpha_rows.append({
            "alpha": alpha,
            "p_tot": pt_a,
            "mean_oracle_db": float(10.0 * np.log10(np.mean(po))),
            "mean_base_db": float(10.0 * np.log10(np.mean(pb))),
            "mean_ablation_db": float(10.0 * np.log10(np.mean(pab))),
            "mean_al1_db": float(10.0 * np.log10(np.mean(pal))),
            "mean_alloc": np.round(np.mean(allocs, axis=0), 2).tolist(),
        })

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"stage1_al1_{ts_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "trajectory_summary": {
            "rmse_base_m": float(np.sqrt(np.mean([r["err_base_m"] ** 2 for r in traj_rows]))),
            "rmse_al1_m": float(np.sqrt(np.mean([r["err_al1_m"] ** 2 for r in traj_rows]))),
            "mean_pj_oracle_db": float(10.0 * np.log10(np.mean([r["pj_oracle"] for r in traj_rows]))),
            "mean_pj_base_db": float(10.0 * np.log10(np.mean([r["pj_base"] for r in traj_rows]))),
            "mean_pj_ablation_db": float(10.0 * np.log10(np.mean([r["pj_ablation"] for r in traj_rows]))),
            "mean_pj_al1_db": float(10.0 * np.log10(np.mean([r["pj_al1"] for r in traj_rows]))),
            "p05_pj_base_db": float(10.0 * np.log10(max(np.percentile([r["pj_base"] for r in traj_rows], 5), 1e-6))),
            "p05_pj_al1_db": float(10.0 * np.log10(max(np.percentile([r["pj_al1"] for r in traj_rows], 5), 1e-6))),
            "mean_mm_iters": float(np.mean([r["mm_iters"] for r in traj_rows])),
        },
        "snr_sweep": snr_rows,
        "alpha_sweep": alpha_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)
    ts = [r["time_s"] for r in traj_rows]
    axes[0].plot(ts, [10 * np.log10(max(r["pj_oracle"], 1e-6)) for r in traj_rows], "k--", lw=1.8, label="Oracle")
    axes[0].plot(ts, [10 * np.log10(max(r["pj_al1"], 1e-6)) for r in traj_rows], "C0-o", ms=3.5, lw=2.0, label="AL1")
    axes[0].plot(ts, [10 * np.log10(max(r["pj_ablation"], 1e-6)) for r in traj_rows], "C2-^", ms=3.5, lw=1.5, label="Ablation")
    axes[0].plot(ts, [10 * np.log10(max(r["pj_base"], 1e-6)) for r in traj_rows], "C3-s", ms=3.5, lw=1.5, label="Baseline")
    axes[0].set_title(f"31-Frame Trajectory (SNR=15 dB, alpha={args.alpha})")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Actual Jamming Power (dB)")
    axes[0].grid(True, ls=":", alpha=0.6)
    axes[0].legend(fontsize=8)

    snrs = [r["snr_db"] for r in snr_rows]
    axes[1].plot(snrs, [r["mean_oracle_db"] for r in snr_rows], "k--", lw=1.8, label="Oracle (Mean)")
    axes[1].plot(snrs, [r["mean_al1_db"] for r in snr_rows], "C0-o", lw=2.0, label="AL1 (Mean)")
    axes[1].plot(snrs, [r["mean_ablation_db"] for r in snr_rows], "C2-^", lw=1.6, label="Ablation (Mean)")
    axes[1].plot(snrs, [r["mean_base_db"] for r in snr_rows], "C3-s", lw=1.6, label="Baseline (Mean)")
    axes[1].plot(snrs, [r["p05_al1_db"] for r in snr_rows], "C0:", lw=1.6, label="AL1 (5th-pct)")
    axes[1].plot(snrs, [r["p05_base_db"] for r in snr_rows], "C3:", lw=1.6, label="Baseline (5th-pct)")
    axes[1].set_title(f"SNR Sweep (alpha={args.alpha})")
    axes[1].set_xlabel("Reference SNR at 250 m (dB)")
    axes[1].set_ylabel("Actual Jamming Power (dB)")
    axes[1].grid(True, ls=":", alpha=0.6)
    axes[1].legend(fontsize=7.5)

    alphas = [r["alpha"] for r in alpha_rows]
    axes[2].plot(alphas, [r["mean_oracle_db"] for r in alpha_rows], "k--", lw=1.8, label="Oracle")
    axes[2].plot(alphas, [r["mean_al1_db"] for r in alpha_rows], "C0-o", lw=2.0, label="AL1")
    axes[2].plot(alphas, [r["mean_ablation_db"] for r in alpha_rows], "C2-^", lw=1.6, label="Ablation")
    axes[2].plot(alphas, [r["mean_base_db"] for r in alpha_rows], "C3-s", lw=1.6, label="Baseline")
    axes[2].set_title("Power Budget Ratio alpha Sweep (SNR=10 dB)")
    axes[2].set_xlabel("Total Power Budget Ratio alpha")
    axes[2].set_ylabel("Mean Jamming Power (dB)")
    axes[2].grid(True, ls=":", alpha=0.6)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "al1_stage1_simulation.png")
    plt.close(fig)
    print(f"Saved Stage-1 AL1 results to {out_dir}")


if __name__ == "__main__":
    main()
