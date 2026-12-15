"""Main experiment runner for Cooperative Maritime Far-Field Subarrays -> XL Near-Field UAV."""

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
    build_default_maritime_array,
    compute_crlb_coherent_nf_3d,
    compute_crlb_local_doa,
    compute_crlb_noncoherent_3d,
    compute_regime_metrics,
    compute_subarray_2d_spectra,
    estimate_channel_global_svd,
    estimate_channel_hybrid_shrinkage,
    estimate_channel_local_svd,
    estimate_channel_parametric_global_nf,
    estimate_channel_parametric_local_ff,
    evaluate_coherent_nf_slice,
    evaluate_nc_dpd_slice,
    generate_channel,
    generate_snapshots,
    localize_coherent_nf_music,
    localize_nc_dpd,
    localize_two_step,
    phase_invariant_nmse,
    precompute_2d_doa_grid,
    precompute_nc_dpd_grid,
)
from maritime_xl.viz import (  # noqa: E402
    plot_blind_channel_nmse,
    plot_geometry_and_subarrays,
    plot_global_nearfield_spectrum,
    plot_local_farfield_doa,
    plot_rmse_vs_snr,
    plot_sensitivity_sweeps,
)


def _run_mc_point(
    geom,
    uav_pos: np.ndarray,
    grid_2d: dict,
    grid_3d: dict,
    snr_db: float,
    num_snapshots: int,
    rician_k_db: float,
    num_trials: int,
    rng: np.random.Generator,
) -> dict:
    """Run Monte Carlo trials for one (SNR, T, Rician K) operating point."""
    sq_err_ls = []
    sq_err_gn = []
    sq_err_nc = []
    sq_err_coh = []

    nmse_loc_svd = []
    nmse_glob_svd = []
    nmse_param_ff = []
    nmse_param_nf = []
    nmse_hybrid = []

    for _ in range(num_trials):
        ch = generate_channel(geom, uav_pos, rician_k_db=rician_k_db, rng=rng)
        snap = generate_snapshots(
            ch["h_total"],
            geom.subarray_slices,
            snr_db=snr_db,
            num_snapshots=num_snapshots,
            rng=rng,
            modulation="qpsk",
        )

        res_2step = localize_two_step(snap["Y_subarrays"], geom, grid_2d=grid_2d)
        res_nc = localize_nc_dpd(snap["Y_subarrays"], geom, grid_3d=grid_3d, refine=True)
        res_coh = localize_coherent_nf_music(
            snap["Y_full"],
            geom,
            coarse_pos=res_nc["pos_hat"],
            steering_mode="hybrid",
        )

        sq_err_ls.append(float(np.sum((res_2step["pos_ls"] - uav_pos) ** 2)))
        sq_err_gn.append(float(np.sum((res_2step["pos_gn"] - uav_pos) ** 2)))
        sq_err_nc.append(float(np.sum((res_nc["pos_hat"] - uav_pos) ** 2)))
        sq_err_coh.append(float(np.sum((res_coh["pos_hat"] - uav_pos) ** 2)))

        # Blind channel estimation metrics
        h_loc_svd = estimate_channel_local_svd(snap["Y_subarrays"])
        loc_svd_val = float(
            np.mean([phase_invariant_nmse(hk, ht)[0] for hk, ht in zip(h_loc_svd, ch["h_subarrays"])])
        )
        h_glob_svd = estimate_channel_global_svd(snap["Y_full"])
        glob_svd_val, _ = phase_invariant_nmse(h_glob_svd, ch["h_total"])

        h_param_ff = estimate_channel_parametric_local_ff(geom, res_2step["u_hats"])
        param_ff_val = float(
            np.mean([phase_invariant_nmse(hk, ht)[0] for hk, ht in zip(h_param_ff, ch["h_subarrays"])])
        )
        h_param_nf = estimate_channel_parametric_global_nf(
            geom, res_coh["pos_hat"], steering_mode="hybrid"
        )
        param_nf_val, _ = phase_invariant_nmse(h_param_nf, ch["h_total"])

        h_hyb = estimate_channel_hybrid_shrinkage(
            snap["Y_full"], geom, res_coh["pos_hat"], steering_mode="hybrid"
        )
        hyb_val, _ = phase_invariant_nmse(h_hyb, ch["h_total"])

        nmse_loc_svd.append(loc_svd_val)
        nmse_glob_svd.append(glob_svd_val)
        nmse_param_ff.append(param_ff_val)
        nmse_param_nf.append(param_nf_val)
        nmse_hybrid.append(hyb_val)

    crlb_nc = compute_crlb_noncoherent_3d(geom, uav_pos, snr_db=snr_db, num_snapshots=num_snapshots)
    crlb_coh = compute_crlb_coherent_nf_3d(geom, uav_pos, snr_db=snr_db, num_snapshots=num_snapshots)

    def to_db(arr: list[float]) -> float:
        return float(10.0 * np.log10(max(float(np.mean(arr)), 1e-15)))

    return {
        "rmse_two_step_ls": float(np.sqrt(np.mean(sq_err_ls))),
        "rmse_two_step_gn": float(np.sqrt(np.mean(sq_err_gn))),
        "rmse_nc_dpd": float(np.sqrt(np.mean(sq_err_nc))),
        "rmse_coherent_nf": float(np.sqrt(np.mean(sq_err_coh))),
        "crlb_nc_3d": float(crlb_nc["rmse_3d_m"]),
        "crlb_coh_3d": float(crlb_coh["rmse_3d_m"]),
        "nmse_db_local_svd": to_db(nmse_loc_svd),
        "nmse_db_global_svd": to_db(nmse_glob_svd),
        "nmse_db_param_ff": to_db(nmse_param_ff),
        "nmse_db_param_nf": to_db(nmse_param_nf),
        "nmse_db_hybrid": to_db(nmse_hybrid),
    }


def _collect_sweep(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(description="Maritime XL Cooperative Buoy-UAV Experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run reduced Monte Carlo trials for fast smoke test")
    parser.add_argument("--mc-snr", type=int, default=40)
    parser.add_argument("--mc-sens", type=int, default=30)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    mc_snr = 10 if args.quick else args.mc_snr
    mc_sens = 8 if args.quick else args.mc_sens

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "results" / f"maritime_xl_uav_{stamp}"
    else:
        out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    geom = build_default_maritime_array()
    uav_pos = np.array([20.0, 15.0, 100.0], dtype=float)
    regime = compute_regime_metrics(geom, uav_pos)

    print("=== Physical Regime Diagnostics ===")
    print(f"fc = {regime['carrier_freq_hz']/1e6:.1f} MHz, wavelength = {regime['wavelength_m']:.2f} m, spacing d = {regime['spacing_m']:.2f} m")
    print(f"Subarray aperture D_sub = {regime['d_sub_m']:.3f} m -> R_Rayleigh_sub = {regime['r_rayleigh_sub_m']:.2f} m")
    print(f"Global aperture D_global = {regime['d_global_m']:.2f} m -> R_Rayleigh_global = {regime['r_rayleigh_global_m']:.1f} m")
    print(f"Slant ranges r_k = {[round(v, 2) for v in regime['slant_ranges_m']]} m")
    print(f"Max intra-subarray planar-wave phase error = {regime['max_intra_subarray_phase_err_rad']:.4f} rad ({regime['max_intra_subarray_phase_err_deg']:.2f} deg)")
    print(f"Hybrid vs Exact steering |corr|^2 = {regime['hybrid_vs_exact_corr_sq']:.6f}")

    grid_2d = precompute_2d_doa_grid(geom.subarrays[0].offsets, geom.wavelength)
    grid_3d = precompute_nc_dpd_grid(geom)

    # =========================================================================
    # Experiment 1: Single-Scenario Deep Dive (SNR = 10 dB, T = 200, K = 15 dB)
    # =========================================================================
    exp1_snr_db = 10.0
    exp1_T = 200
    exp1_k_db = 15.0
    ch1 = generate_channel(geom, uav_pos, rician_k_db=exp1_k_db, rng=rng)
    snap1 = generate_snapshots(
        ch1["h_total"], geom.subarray_slices, snr_db=exp1_snr_db, num_snapshots=exp1_T, rng=rng
    )
    res1_2step = localize_two_step(snap1["Y_subarrays"], geom, grid_2d=grid_2d)
    res1_nc = localize_nc_dpd(snap1["Y_subarrays"], geom, grid_3d=grid_3d, refine=True)
    res1_coh = localize_coherent_nf_music(snap1["Y_full"], geom, coarse_pos=res1_nc["pos_hat"], steering_mode="hybrid")

    crlb1_doa = compute_crlb_local_doa(geom, uav_pos, snr_db=exp1_snr_db, num_snapshots=exp1_T)
    est_az_deg = [float(np.rad2deg(v)) for v in res1_2step["az_hats"]]
    est_el_deg = [float(np.rad2deg(v)) for v in res1_2step["el_hats"]]

    h1_loc = estimate_channel_local_svd(snap1["Y_subarrays"])
    h1_glob = estimate_channel_global_svd(snap1["Y_full"])
    h1_ff = estimate_channel_parametric_local_ff(geom, res1_2step["u_hats"])
    h1_nf = estimate_channel_parametric_global_nf(geom, res1_coh["pos_hat"], steering_mode="hybrid")
    h1_hyb = estimate_channel_hybrid_shrinkage(snap1["Y_full"], geom, res1_coh["pos_hat"], steering_mode="hybrid")

    exp1_metrics = {
        "snr_db": exp1_snr_db,
        "num_snapshots": exp1_T,
        "rician_k_db": exp1_k_db,
        "err_two_step_ls_m": float(np.linalg.norm(res1_2step["pos_ls"] - uav_pos)),
        "err_two_step_gn_m": float(np.linalg.norm(res1_2step["pos_gn"] - uav_pos)),
        "err_nc_dpd_m": float(np.linalg.norm(res1_nc["pos_hat"] - uav_pos)),
        "err_coherent_nf_m": float(np.linalg.norm(res1_coh["pos_hat"] - uav_pos)),
        "est_az_deg": est_az_deg,
        "est_el_deg": est_el_deg,
        "crlb_doa_az_deg": crlb1_doa["az_rmse_deg"],
        "crlb_doa_el_deg": crlb1_doa["el_rmse_deg"],
        "nmse_db_local_svd": float(10.0 * np.log10(np.mean([phase_invariant_nmse(hk, ht)[0] for hk, ht in zip(h1_loc, ch1["h_subarrays"])]))),
        "nmse_db_global_svd": phase_invariant_nmse(h1_glob, ch1["h_total"])[1],
        "nmse_db_param_ff": float(10.0 * np.log10(np.mean([phase_invariant_nmse(hk, ht)[0] for hk, ht in zip(h1_ff, ch1["h_subarrays"])]))),
        "nmse_db_param_nf": phase_invariant_nmse(h1_nf, ch1["h_total"])[1],
        "nmse_db_hybrid": phase_invariant_nmse(h1_hyb, ch1["h_total"])[1],
    }
    print("\n=== Experiment 1 (Single Trial: SNR=10 dB, T=200, Rician K=15 dB) ===")
    print(
        f"3D Errors (m): LS={exp1_metrics['err_two_step_ls_m']:.3f}, "
        f"GN={exp1_metrics['err_two_step_gn_m']:.3f}, "
        f"NC-DPD={exp1_metrics['err_nc_dpd_m']:.3f}, "
        f"Coherent NF={exp1_metrics['err_coherent_nf_m']:.4f}"
    )
    print(
        f"Channel NMSE (dB): LocalSVD={exp1_metrics['nmse_db_local_svd']:.2f}, "
        f"GlobalSVD={exp1_metrics['nmse_db_global_svd']:.2f}, "
        f"ParamFF={exp1_metrics['nmse_db_param_ff']:.2f}, "
        f"ParamNF={exp1_metrics['nmse_db_param_nf']:.2f}, "
        f"Hybrid={exp1_metrics['nmse_db_hybrid']:.2f}"
    )

    # Generate Figs 1-3
    plot_geometry_and_subarrays(
        geom,
        uav_pos,
        res1_nc["pos_hat"],
        res1_coh["pos_hat"],
        res1_2step["u_hats"],
        regime,
        fig_dir / "fig1_geometry_and_subarrays.png",
    )

    az_plot = np.linspace(-180.0, 180.0, 181)
    el_plot = np.linspace(5.0, 85.0, 81)
    spectra_list = [
        compute_subarray_2d_spectra(snap1["Y_subarrays"][k], sa.offsets, geom.wavelength, az_plot, el_plot)
        for k, sa in enumerate(geom.subarrays)
    ]
    plot_local_farfield_doa(
        spectra_list,
        regime["true_az_deg"],
        regime["true_el_deg"],
        est_az_deg,
        est_el_deg,
        exp1_snr_db,
        exp1_k_db,
        fig_dir / "fig2_local_farfield_doa.png",
    )

    x_wide = np.linspace(-100.0, 100.0, 101)
    y_wide = np.linspace(-100.0, 100.0, 101)
    nc_xy_db = evaluate_nc_dpd_slice(snap1["Y_subarrays"], geom, x_wide, y_wide, fixed_axis="z", fixed_val=uav_pos[2])

    x_zoom = np.linspace(uav_pos[0] - 12.0, uav_pos[0] + 12.0, 121)
    y_zoom = np.linspace(uav_pos[1] - 12.0, uav_pos[1] + 12.0, 121)
    z_zoom = np.linspace(uav_pos[2] - 12.0, uav_pos[2] + 12.0, 121)
    coh_xy_db = evaluate_coherent_nf_slice(snap1["Y_full"], geom, x_zoom, y_zoom, fixed_axis="z", fixed_val=uav_pos[2])
    coh_xz_db = evaluate_coherent_nf_slice(snap1["Y_full"], geom, x_zoom, z_zoom, fixed_axis="y", fixed_val=uav_pos[1])
    plot_global_nearfield_spectrum(
        x_wide,
        y_wide,
        nc_xy_db,
        x_zoom,
        y_zoom,
        coh_xy_db,
        z_zoom,
        coh_xz_db,
        uav_pos,
        res1_nc["pos_hat"],
        res1_coh["pos_hat"],
        exp1_snr_db,
        exp1_k_db,
        fig_dir / "fig3_global_nearfield_spectrum.png",
    )

    # =========================================================================
    # Experiment 2: SNR Sweep (Pure LoS vs Maritime Rician K=15 dB)
    # =========================================================================
    snr_vals = np.array([-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0], dtype=float)
    rician_ref_k_db = 15.0
    rows_los = []
    rows_ric = []
    snr_csv_rows = []

    print(f"\n=== Experiment 2: SNR Sweep ({mc_snr} MC trials per point) ===")
    for snr_db in snr_vals:
        r_los = _run_mc_point(geom, uav_pos, grid_2d, grid_3d, snr_db, 200, np.inf, mc_snr, rng)
        r_ric = _run_mc_point(geom, uav_pos, grid_2d, grid_3d, snr_db, 200, rician_ref_k_db, mc_snr, rng)
        rows_los.append(r_los)
        rows_ric.append(r_ric)

        snr_csv_rows.append({"channel": "los", "rician_k_db": "inf", "snr_db": snr_db, **r_los})
        snr_csv_rows.append({"channel": "rician", "rician_k_db": rician_ref_k_db, "snr_db": snr_db, **r_ric})

        print(
            f"SNR={snr_db:5.1f} dB | LoS RMSE [GN={r_los['rmse_two_step_gn']:.3f}, "
            f"NC-DPD={r_los['rmse_nc_dpd']:.3f}, CohNF={r_los['rmse_coherent_nf']:.4f}, "
            f"CRLB_NC={r_los['crlb_nc_3d']:.3f}, CRLB_Coh={r_los['crlb_coh_3d']:.4f}] | "
            f"Rician CohNF={r_ric['rmse_coherent_nf']:.3f}, HybridNMSE={r_ric['nmse_db_hybrid']:.2f} dB",
            flush=True,
        )

    res_los_dict = _collect_sweep(rows_los)
    res_ric_dict = _collect_sweep(rows_ric)

    with open(out_dir / "snr_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(snr_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(snr_csv_rows)

    plot_rmse_vs_snr(snr_vals, res_los_dict, res_ric_dict, rician_ref_k_db, fig_dir / "fig4_rmse_vs_snr.png")
    plot_blind_channel_nmse(snr_vals, res_los_dict, res_ric_dict, rician_ref_k_db, fig_dir / "fig5_blind_channel_nmse.png")

    # =========================================================================
    # Experiment 3: Snapshot Sweep & Rician K-Factor Sweep
    # =========================================================================
    snap_vals = [20, 50, 100, 200, 500, 1000]
    snap_snr_db = 5.0
    snap_k_db = np.inf
    snap_rows = []
    sens_csv_rows = []

    print(f"\n=== Experiment 3A: Snapshot Sweep ({mc_sens} MC trials per point) ===", flush=True)
    for t_snap in snap_vals:
        r_s = _run_mc_point(geom, uav_pos, grid_2d, grid_3d, snap_snr_db, t_snap, snap_k_db, mc_sens, rng)
        snap_rows.append(r_s)
        sens_csv_rows.append(
            {"sweep": "snapshots", "snr_db": snap_snr_db, "num_snapshots": t_snap, "rician_k_db": "inf", **r_s}
        )
        print(
            f"T={t_snap:4d} | GN={r_s['rmse_two_step_gn']:.3f}, NC-DPD={r_s['rmse_nc_dpd']:.3f}, "
            f"CohNF={r_s['rmse_coherent_nf']:.3f}, HybridNMSE={r_s['nmse_db_hybrid']:.2f} dB",
            flush=True,
        )
    snap_res = _collect_sweep(snap_rows)
    snap_res["snapshots"] = np.array(snap_vals, dtype=float)
    snap_res["snr_db"] = snap_snr_db
    snap_res["rician_k_db"] = snap_k_db

    k_vals = [5.0, 10.0, 15.0, 20.0, 30.0, np.inf]
    k_labels = ["5 dB", "10 dB", "15 dB", "20 dB", "30 dB", "LoS"]
    ric_snr_db = 10.0
    ric_T = 200
    ric_rows = []

    print(f"\n=== Experiment 3B: Rician K-Factor Sweep ({mc_sens} MC trials per point) ===")
    for k_val, k_lbl in zip(k_vals, k_labels):
        r_k = _run_mc_point(geom, uav_pos, grid_2d, grid_3d, ric_snr_db, ric_T, k_val, mc_sens, rng)
        ric_rows.append(r_k)
        sens_csv_rows.append(
            {"sweep": "rician_k", "snr_db": ric_snr_db, "num_snapshots": ric_T, "rician_k_db": k_lbl, **r_k}
        )
        print(
            f"K={k_lbl:>5s} | GN={r_k['rmse_two_step_gn']:.3f}, NC-DPD={r_k['rmse_nc_dpd']:.3f}, "
            f"CohNF={r_k['rmse_coherent_nf']:.4f}, ParamNF={r_k['nmse_db_param_nf']:.2f} dB, "
            f"Hybrid={r_k['nmse_db_hybrid']:.2f} dB"
        )
    rician_res = _collect_sweep(ric_rows)
    rician_res["k_labels"] = k_labels
    rician_res["snr_db"] = ric_snr_db
    rician_res["num_snapshots"] = ric_T

    with open(out_dir / "sensitivity_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sens_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sens_csv_rows)

    plot_sensitivity_sweeps(snap_res, rician_res, fig_dir / "fig6_sensitivity_snapshots_rician.png")

    elapsed_s = time.perf_counter() - t0
    config_payload = {
        "seed": args.seed,
        "quick": args.quick,
        "mc_snr": mc_snr,
        "mc_sens": mc_sens,
        "uav_pos_m": uav_pos.tolist(),
        "subarray_centers_m": geom.subarray_centers.tolist(),
        "carrier_freq_hz": geom.carrier_freq_hz,
        "wavelength_m": geom.wavelength,
        "spacing_m": geom.spacing_m,
        "snr_vals_db": snr_vals.tolist(),
        "rician_ref_k_db": rician_ref_k_db,
        "snap_vals": snap_vals,
        "rician_k_vals": [None if np.isinf(v) else float(v) for v in k_vals],
    }
    summary_payload = {
        "elapsed_seconds": elapsed_s,
        "output_dir": str(out_dir),
        "regime_metrics": regime,
        "experiment_1": exp1_metrics,
        "experiment_2_los_snr10": rows_los[int(np.where(snr_vals == 10.0)[0][0])],
        "experiment_2_los_snr20": rows_los[int(np.where(snr_vals == 20.0)[0][0])],
        "experiment_2_rician_snr10": rows_ric[int(np.where(snr_vals == 10.0)[0][0])],
        "experiment_2_rician_snr20": rows_ric[int(np.where(snr_vals == 20.0)[0][0])],
        "figures": [
            str(fig_dir / "fig1_geometry_and_subarrays.png"),
            str(fig_dir / "fig2_local_farfield_doa.png"),
            str(fig_dir / "fig3_global_nearfield_spectrum.png"),
            str(fig_dir / "fig4_rmse_vs_snr.png"),
            str(fig_dir / "fig5_blind_channel_nmse.png"),
            str(fig_dir / "fig6_sensitivity_snapshots_rician.png"),
        ],
    }

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nCompleted in {elapsed_s:.2f} s. Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
