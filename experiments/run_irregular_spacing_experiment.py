"""Experiment analyzing scrambled/irregular buoy spacings at high SNR and calibration mismatch."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from maritime_xl import (  # noqa: E402
    az_el_from_vector,
    build_default_maritime_array,
    build_irregular_maritime_array,
    compute_crlb_coherent_nf_3d,
    compute_crlb_noncoherent_3d,
    compute_regime_metrics,
    compute_subarray_2d_spectra,
    estimate_subarray_doa_music,
    generate_channel,
    generate_snapshots,
    localize_coherent_nf_music,
    localize_nc_dpd,
    localize_two_step,
    perturb_maritime_array,
    precompute_2d_doa_grids,
    precompute_nc_dpd_grid,
)
from maritime_xl.viz import (  # noqa: E402
    plot_calibration_mismatch,
    plot_irregular_rmse_vs_snr,
    plot_irregular_topologies_and_spectra,
)


def _run_topo_mc(
    geom,
    uav_pos: np.ndarray,
    grids_2d: list[dict],
    grid_3d: dict,
    snr_db: float,
    num_snapshots: int,
    rician_k_db: float,
    num_trials: int,
    rng: np.random.Generator,
) -> dict:
    sq_gn, sq_nc, sq_hyb, sq_ex = [], [], [], []
    for _ in range(num_trials):
        ch = generate_channel(geom, uav_pos, rician_k_db=rician_k_db, rng=rng)
        snap = generate_snapshots(
            ch["h_total"], geom.subarray_slices, snr_db=snr_db, num_snapshots=num_snapshots, rng=rng
        )
        res_2step = localize_two_step(snap["Y_subarrays"], geom, grid_2d=grids_2d)
        res_nc = localize_nc_dpd(snap["Y_subarrays"], geom, grid_3d=grid_3d, refine=True)
        res_hyb = localize_coherent_nf_music(
            snap["Y_full"], geom, coarse_pos=res_nc["pos_hat"], steering_mode="hybrid"
        )
        res_ex = localize_coherent_nf_music(
            snap["Y_full"], geom, coarse_pos=res_nc["pos_hat"], steering_mode="exact"
        )

        sq_gn.append(float(np.sum((res_2step["pos_gn"] - uav_pos) ** 2)))
        sq_nc.append(float(np.sum((res_nc["pos_hat"] - uav_pos) ** 2)))
        sq_hyb.append(float(np.sum((res_hyb["pos_hat"] - uav_pos) ** 2)))
        sq_ex.append(float(np.sum((res_ex["pos_hat"] - uav_pos) ** 2)))

    crlb_nc = compute_crlb_noncoherent_3d(geom, uav_pos, snr_db=snr_db, num_snapshots=num_snapshots)
    crlb_coh = compute_crlb_coherent_nf_3d(geom, uav_pos, snr_db=snr_db, num_snapshots=num_snapshots)
    return {
        "rmse_two_step_gn": float(np.sqrt(np.mean(sq_gn))),
        "rmse_nc_dpd": float(np.sqrt(np.mean(sq_nc))),
        "rmse_coherent_nf_hybrid": float(np.sqrt(np.mean(sq_hyb))),
        "rmse_coherent_nf_exact": float(np.sqrt(np.mean(sq_ex))),
        "crlb_nc_3d": float(crlb_nc["rmse_3d_m"]),
        "crlb_coh_3d": float(crlb_coh["rmse_3d_m"]),
    }


def _run_calibration_mc(
    geom_nominal,
    uav_pos: np.ndarray,
    grids_2d: list[dict],
    grid_3d: dict,
    snr_db: float,
    num_snapshots: int,
    sigma_pos_m: float,
    num_trials: int,
    rng: np.random.Generator,
) -> dict:
    sq_gn, sq_nc, sq_ex = [], [], []
    for _ in range(num_trials):
        geom_true = perturb_maritime_array(geom_nominal, sigma_pos_m, rng)
        ch = generate_channel(geom_true, uav_pos, rician_k_db=np.inf, rng=rng)
        snap = generate_snapshots(
            ch["h_total"], geom_true.subarray_slices, snr_db=snr_db, num_snapshots=num_snapshots, rng=rng
        )
        res_2step = localize_two_step(snap["Y_subarrays"], geom_nominal, grid_2d=grids_2d)
        res_nc = localize_nc_dpd(snap["Y_subarrays"], geom_nominal, grid_3d=grid_3d, refine=True)
        res_ex = localize_coherent_nf_music(
            snap["Y_full"], geom_nominal, coarse_pos=res_nc["pos_hat"], steering_mode="exact"
        )
        sq_gn.append(float(np.sum((res_2step["pos_gn"] - uav_pos) ** 2)))
        sq_nc.append(float(np.sum((res_nc["pos_hat"] - uav_pos) ** 2)))
        sq_ex.append(float(np.sum((res_ex["pos_hat"] - uav_pos) ** 2)))

    return {
        "rmse_two_step_gn": float(np.sqrt(np.mean(sq_gn))),
        "rmse_nc_dpd": float(np.sqrt(np.mean(sq_nc))),
        "rmse_coherent_nf_exact": float(np.sqrt(np.mean(sq_ex))),
    }


def _collect_sweep(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrambled/Irregular Buoy Spacing Experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc", type=int, default=25)
    parser.add_argument("--mc-cal", type=int, default=25)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    mc = 8 if args.quick else args.mc
    mc_cal = 8 if args.quick else args.mc_cal

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "results" / f"irregular_spacing_{stamp}"
    else:
        out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    uav_pos = np.array([20.0, 15.0, 100.0], dtype=float)

    topo_keys = ["regular_ura", "scrambled_compact", "scrambled_sparse"]
    topo_titles = {
        "regular_ura": "Regular URA (d=0.5λ)",
        "scrambled_compact": "Scrambled Compact (R=2.2m)",
        "scrambled_sparse": "Widely Scrambled Sparse (R=4.0m)",
    }
    geoms = {
        "regular_ura": build_default_maritime_array(),
        "scrambled_compact": build_irregular_maritime_array(
            subarray_radius_m=2.2, min_spacing_m=0.6, center_jitter_std_m=5.0, seed=101
        ),
        "scrambled_sparse": build_irregular_maritime_array(
            subarray_radius_m=4.0, min_spacing_m=1.0, center_jitter_std_m=10.0, seed=202
        ),
    }

    regimes = {k: compute_regime_metrics(geoms[k], uav_pos) for k in topo_keys}
    grids_2d = {k: precompute_2d_doa_grids(geoms[k]) for k in topo_keys}
    grids_3d = {k: precompute_nc_dpd_grid(geoms[k]) for k in topo_keys}

    print("=== Part A: Topology Regime Diagnostics ===", flush=True)
    for k in topo_keys:
        reg = regimes[k]
        print(
            f"{k:18s} | D_sub={reg['d_sub_m']:.2f}m, R_sub={reg['r_rayleigh_sub_m']:.1f}m, "
            f"min_nn={reg['min_inter_buoy_spacing_m']:.2f}m, max_nn={reg['max_nearest_neighbor_m']:.2f}m, "
            f"max_phase_err={reg['max_intra_subarray_phase_err_deg']:.2f}deg, "
            f"hyb_exact_corr2={reg['hybrid_vs_exact_corr_sq']:.6f}",
            flush=True,
        )

    # Part A Figure: SA0 topology and 2D-MUSIC spectra at SNR=20 dB LoS
    az_plot = np.linspace(-180.0, 180.0, 181)
    el_plot = np.linspace(5.0, 85.0, 81)
    spectra_dict = {}
    true_az_deg, true_el_deg, est_az_deg, est_el_deg = {}, {}, {}, {}
    for k in topo_keys:
        g = geoms[k]
        ch = generate_channel(g, uav_pos, rician_k_db=np.inf, rng=rng)
        sn = generate_snapshots(ch["h_total"], g.subarray_slices, snr_db=20.0, num_snapshots=200, rng=rng)
        sa0 = g.subarrays[0]
        spectra_dict[k] = compute_subarray_2d_spectra(
            sn["Y_subarrays"][0], sa0.offsets, g.wavelength, az_plot, el_plot
        )
        t_az, t_el = az_el_from_vector(uav_pos - sa0.center)
        est0 = estimate_subarray_doa_music(
            sn["Y_subarrays"][0], sa0.offsets, g.wavelength, grid_2d=grids_2d[k][0]
        )
        true_az_deg[k] = float(np.rad2deg(t_az))
        true_el_deg[k] = float(np.rad2deg(t_el))
        est_az_deg[k] = float(np.rad2deg(est0["az"]))
        est_el_deg[k] = float(np.rad2deg(est0["el"]))

    plot_irregular_topologies_and_spectra(
        topo_keys,
        topo_titles,
        geoms,
        regimes,
        spectra_dict,
        true_az_deg,
        true_el_deg,
        est_az_deg,
        est_el_deg,
        fig_dir / "fig1_irregular_topologies_spectra.png",
    )

    # Part B: High-SNR Sweep across topologies (LoS and Rician K=15 dB)
    snr_vals = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0], dtype=float)
    rician_k_db = 15.0
    results_los_by_topo = {}
    results_ric_by_topo = {}
    snr_csv_rows = []

    print(f"\n=== Part B: Known Scrambled Spacing SNR Sweep ({mc} MC trials/pt) ===", flush=True)
    for k in topo_keys:
        rows_los, rows_ric = [], []
        for snr_db in snr_vals:
            r_los = _run_topo_mc(
                geoms[k], uav_pos, grids_2d[k], grids_3d[k], snr_db, 200, np.inf, mc, rng
            )
            r_ric = _run_topo_mc(
                geoms[k], uav_pos, grids_2d[k], grids_3d[k], snr_db, 200, rician_k_db, mc, rng
            )
            rows_los.append(r_los)
            rows_ric.append(r_ric)
            snr_csv_rows.append({"topology": k, "channel": "los", "rician_k_db": "inf", "snr_db": snr_db, **r_los})
            snr_csv_rows.append({"topology": k, "channel": "rician", "rician_k_db": rician_k_db, "snr_db": snr_db, **r_ric})
            print(
                f"{k:18s} SNR={snr_db:4.0f}dB | LoS [GN={r_los['rmse_two_step_gn']:.4f}, "
                f"NC={r_los['rmse_nc_dpd']:.4f}, Hyb={r_los['rmse_coherent_nf_hybrid']:.4f}, "
                f"Ex={r_los['rmse_coherent_nf_exact']:.4f}] | Rician Ex={r_ric['rmse_coherent_nf_exact']:.3f}",
                flush=True,
            )
        results_los_by_topo[k] = _collect_sweep(rows_los)
        results_ric_by_topo[k] = _collect_sweep(rows_ric)

    with open(out_dir / "irregular_snr_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(snr_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(snr_csv_rows)

    plot_irregular_rmse_vs_snr(
        snr_vals,
        topo_keys,
        topo_titles,
        results_los_by_topo,
        results_ric_by_topo,
        rician_k_db,
        fig_dir / "fig2_irregular_rmse_vs_snr.png",
    )

    # Part C: Unknown Spacing / Position Calibration Mismatch Sweep
    sigma_lambda_vals = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.35], dtype=float)
    geom_nom = geoms["regular_ura"]
    g2_nom = grids_2d["regular_ura"]
    g3_nom = grids_3d["regular_ura"]
    rows_20, rows_30 = [], []
    cal_csv_rows = []

    print(f"\n=== Part C: Unknown Spacing Calibration Mismatch ({mc_cal} MC trials/pt) ===", flush=True)
    for sig_lam in sigma_lambda_vals:
        sig_m = float(sig_lam) * geom_nom.wavelength
        r20 = _run_calibration_mc(geom_nom, uav_pos, g2_nom, g3_nom, 20.0, 200, sig_m, mc_cal, rng)
        r30 = _run_calibration_mc(geom_nom, uav_pos, g2_nom, g3_nom, 30.0, 200, sig_m, mc_cal, rng)
        rows_20.append(r20)
        rows_30.append(r30)
        cal_csv_rows.append({"snr_db": 20.0, "sigma_lambda": sig_lam, "sigma_m": sig_m, **r20})
        cal_csv_rows.append({"snr_db": 30.0, "sigma_lambda": sig_lam, "sigma_m": sig_m, **r30})
        print(
            f"sigma/lambda={sig_lam:.2f} ({sig_m:.2f}m) | SNR=20dB [GN={r20['rmse_two_step_gn']:.3f}, "
            f"NC={r20['rmse_nc_dpd']:.3f}, CohEx={r20['rmse_coherent_nf_exact']:.3f}] | "
            f"SNR=30dB CohEx={r30['rmse_coherent_nf_exact']:.3f}",
            flush=True,
        )

    with open(out_dir / "calibration_mismatch.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cal_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cal_csv_rows)

    plot_calibration_mismatch(
        sigma_lambda_vals,
        _collect_sweep(rows_20),
        _collect_sweep(rows_30),
        fig_dir / "fig3_unknown_spacing_mismatch.png",
    )

    elapsed_s = time.perf_counter() - t0
    config_payload = {
        "seed": args.seed,
        "mc": mc,
        "mc_cal": mc_cal,
        "quick": args.quick,
        "uav_pos_m": uav_pos.tolist(),
        "snr_vals_db": snr_vals.tolist(),
        "rician_k_db": rician_k_db,
        "sigma_lambda_vals": sigma_lambda_vals.tolist(),
    }
    summary_payload = {
        "elapsed_seconds": elapsed_s,
        "output_dir": str(out_dir),
        "regimes": regimes,
        "los_snr30_by_topo": {
            k: {m: float(results_los_by_topo[k][m][-1]) for m in results_los_by_topo[k]}
            for k in topo_keys
        },
        "rician_snr30_by_topo": {
            k: {m: float(results_ric_by_topo[k][m][-1]) for m in results_ric_by_topo[k]}
            for k in topo_keys
        },
        "calibration_mismatch_snr30": [
            {"sigma_lambda": float(s), **r} for s, r in zip(sigma_lambda_vals, rows_30)
        ],
        "figures": [
            str(fig_dir / "fig1_irregular_topologies_spectra.png"),
            str(fig_dir / "fig2_irregular_rmse_vs_snr.png"),
            str(fig_dir / "fig3_unknown_spacing_mismatch.png"),
        ],
    }

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nCompleted in {elapsed_s:.2f} s. Results saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
