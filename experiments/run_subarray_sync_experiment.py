"""Intra-subarray Master-Slave broadcast sync experiment and closed-loop UAV sensing."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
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
    SyncConfig,
    apply_sync_to_uav_snapshots,
    az_el_from_vector,
    build_default_maritime_array,
    build_irregular_maritime_array,
    build_subarray_neighbor_graph,
    compute_crlb_local_doa,
    compute_crlb_noncoherent_3d,
    compute_sync_crlb,
    estimate_subarray_doa_music,
    generate_channel,
    generate_snapshots,
    localize_nc_dpd,
    localize_two_step,
    precompute_2d_doa_grid,
    precompute_nc_dpd_grid,
    sample_oscillator_states,
    simulate_subarray_master_slave_sync,
    wrap_angle,
)
from maritime_xl.viz import (  # noqa: E402
    plot_sync_accuracy_vs_snr,
    plot_sync_downstream_localization,
    plot_sync_impairments,
    plot_sync_topology_and_holdover,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Intra-Subarray Master-Slave Broadcast Sync Experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mc", type=int, default=40)
    parser.add_argument("--mc-loc", type=int, default=30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    mc = 10 if args.quick else args.mc
    mc_loc = 8 if args.quick else args.mc_loc

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = ROOT / "results" / f"subarray_sync_{stamp}"
    else:
        out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    geom = build_default_maritime_array()
    geom_irr = build_irregular_maritime_array(
        subarray_radius_m=2.2, min_spacing_m=0.6, center_jitter_std_m=5.0, seed=101
    )
    sa0 = geom.subarrays[0]
    sa0_irr = geom_irr.subarrays[0]
    uav_pos = np.array([20.0, 15.0, 100.0], dtype=float)
    sync_cfg = SyncConfig()

    grid_2d_sa0 = precompute_2d_doa_grid(sa0.offsets, geom.wavelength, az_step_deg=2.0, el_step_deg=1.5)
    grid_3d = precompute_nc_dpd_grid(geom)

    # =========================================================================
    # Experiment A: Topology & Coherent Combining Holdover (0 - 30 ms)
    # =========================================================================
    print("=== Experiment A: Broadcast Tree & Coherent Holdover ===", flush=True)
    tree_2hop = build_subarray_neighbor_graph(sa0.offsets, comm_range_m=1.2)
    holdover_times = np.linspace(0.0, 0.030, 121)
    holdover_modes = {
        "unsynced": ("none", None),
        "phase_only": ("phase_only", None),
        "lr_1hop": ("lr", None),
        "ml_1hop": ("ml", None),
        "ml_2hop": ("ml", 1.2),
    }
    eff_curves = {"ideal": np.ones_like(holdover_times)}
    for m_key in holdover_modes:
        eff_curves[m_key] = np.zeros_like(holdover_times)

    num_holdover_trials = 30
    for _ in range(num_holdover_trials):
        osc = sample_oscillator_states(sa0.offsets.shape[0], sync_cfg.cfo_std_hz, rng)
        for m_key, (method, c_range) in holdover_modes.items():
            res = simulate_subarray_master_slave_sync(
                sa0.offsets,
                osc,
                sync_cfg,
                sync_snr_db=15.0,
                method=method,
                comm_range_m=c_range,
                rng=rng,
                listen_times_override=holdover_times,
            )
            eff_curves[m_key] += res.combining_efficiency_curve / float(num_holdover_trials)

    plot_sync_topology_and_holdover(
        sa0.offsets,
        tree_2hop,
        holdover_times * 1e3,
        eff_curves,
        fig_dir / "fig1_sync_topology_and_holdover.png",
    )
    print(
        f"Holdover eta(30 ms): unsynced={eff_curves['unsynced'][-1]:.3f}, "
        f"phase_only={eff_curves['phase_only'][-1]:.3f}, lr={eff_curves['lr_1hop'][-1]:.4f}, "
        f"ml_1hop={eff_curves['ml_1hop'][-1]:.4f}, ml_2hop={eff_curves['ml_2hop'][-1]:.4f}",
        flush=True,
    )

    # =========================================================================
    # Experiment B: Sync CFO & Listening-Midpoint Phase Accuracy vs Sync SNR
    # =========================================================================
    snr_vals = np.array([-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0], dtype=float)
    exp_b_modes = {
        "phase_only": (sa0.offsets, "phase_only", None),
        "lr_1hop": (sa0.offsets, "lr", None),
        "ml_1hop": (sa0.offsets, "ml", None),
        "ml_2hop": (sa0.offsets, "ml", 1.2),
        "ml_irregular": (sa0_irr.offsets, "ml", None),
    }
    res_b = {
        k: {"cfo_rmse_hz": [], "phase_mid_rmse_deg": []}
        for k in exp_b_modes
    }
    crlb_b = {"cfo_rmse_hz": [], "phase_mid_rmse_deg": []}
    sync_csv_rows = []

    print(f"\n=== Experiment B: Sync SNR Sweep ({mc} MC trials/pt) ===", flush=True)
    for sync_snr_db in snr_vals:
        cb = compute_sync_crlb(sync_cfg, sync_snr_db, max_hop=1)
        crlb_b["cfo_rmse_hz"].append(cb["cfo_rmse_hz"])
        crlb_b["phase_mid_rmse_deg"].append(cb["phase_mid_rmse_deg"])

        for m_key, (offsets_m, method, c_range) in exp_b_modes.items():
            cfo_sq, phi_sq = [], []
            for _ in range(mc):
                osc = sample_oscillator_states(offsets_m.shape[0], sync_cfg.cfo_std_hz, rng)
                s_res = simulate_subarray_master_slave_sync(
                    offsets_m, osc, sync_cfg, sync_snr_db=sync_snr_db, method=method, comm_range_m=c_range, rng=rng
                )
                mask = np.arange(offsets_m.shape[0]) != s_res.master_index
                cfo_sq.extend((s_res.cfo_err_hz[mask] ** 2).tolist())
                phi_sq.extend((s_res.phase_err_listen_mid_rad[mask] ** 2).tolist())

            cfo_rmse = float(np.sqrt(np.mean(cfo_sq)))
            phi_rmse = float(np.rad2deg(np.sqrt(np.mean(phi_sq))))
            res_b[m_key]["cfo_rmse_hz"].append(cfo_rmse)
            res_b[m_key]["phase_mid_rmse_deg"].append(phi_rmse)
            sync_csv_rows.append(
                {
                    "mode": m_key,
                    "sync_snr_db": sync_snr_db,
                    "cfo_rmse_hz": cfo_rmse,
                    "phase_mid_rmse_deg": phi_rmse,
                    "crlb_cfo_hz": cb["cfo_rmse_hz"],
                    "crlb_phase_mid_deg": cb["phase_mid_rmse_deg"],
                }
            )

        print(
            f"SyncSNR={sync_snr_db:4.0f}dB | ML_1hop [CFO={res_b['ml_1hop']['cfo_rmse_hz'][-1]:.3f}Hz "
            f"(CRLB {cb['cfo_rmse_hz']:.3f}), Phi={res_b['ml_1hop']['phase_mid_rmse_deg'][-1]:.2f}deg "
            f"(CRLB {cb['phase_mid_rmse_deg']:.2f})] | ML_2hop Phi={res_b['ml_2hop']['phase_mid_rmse_deg'][-1]:.2f}deg",
            flush=True,
        )

    for k in res_b:
        res_b[k] = {metric: np.array(vals) for metric, vals in res_b[k].items()}
    crlb_b = {metric: np.array(vals) for metric, vals in crlb_b.items()}

    with open(out_dir / "sync_snr_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sync_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(sync_csv_rows)

    plot_sync_accuracy_vs_snr(snr_vals, res_b, crlb_b, fig_dir / "fig2_sync_cfo_phase_vs_snr.png")

    # =========================================================================
    # Experiment C: Closed-Loop 4-Subarray UAV DOA & 3D Localization vs Sync SNR
    # =========================================================================
    uav_snr_db = 10.0
    ch_uav = generate_channel(geom, uav_pos, rician_k_db=np.inf, rng=rng)
    true_az_list, true_el_list = [], []
    for sa in geom.subarrays:
        az_k, el_k = az_el_from_vector(uav_pos - sa.center)
        true_az_list.append(az_k)
        true_el_list.append(el_k)

    # Ideal Sync baseline (zero LO error)
    ideal_doa_sq, ideal_gn_sq, ideal_nc_sq = [], [], []
    for _ in range(mc_loc):
        sn_ideal = generate_snapshots(
            ch_uav["h_total"], geom.subarray_slices, snr_db=uav_snr_db,
            num_snapshots=sync_cfg.num_listen_snapshots, rng=rng,
        )
        r_2s = localize_two_step(sn_ideal["Y_subarrays"], geom, grid_2d=grid_2d_sa0)
        r_nc = localize_nc_dpd(sn_ideal["Y_subarrays"], geom, grid_3d=grid_3d, refine=True)
        for k in range(geom.num_subarrays):
            da = np.cos(true_el_list[k]) * wrap_angle(r_2s["az_hats"][k] - true_az_list[k])
            de = r_2s["el_hats"][k] - true_el_list[k]
            ideal_doa_sq.append(float(np.rad2deg(np.hypot(da, de)) ** 2))
        ideal_gn_sq.append(float(np.sum((r_2s["pos_gn"] - uav_pos) ** 2)))
        ideal_nc_sq.append(float(np.sum((r_nc["pos_hat"] - uav_pos) ** 2)))

    ideal_doa_deg = float(np.sqrt(np.mean(ideal_doa_sq)))
    ideal_gn_m = float(np.sqrt(np.mean(ideal_gn_sq)))
    ideal_nc_m = float(np.sqrt(np.mean(ideal_nc_sq)))
    crlb_doa_deg = float(np.sqrt(np.mean(np.array(compute_crlb_local_doa(geom, uav_pos, uav_snr_db, sync_cfg.num_listen_snapshots)["total_ang_rmse_deg"]) ** 2)))
    crlb_nc_m = float(compute_crlb_noncoherent_3d(geom, uav_pos, uav_snr_db, sync_cfg.num_listen_snapshots)["rmse_3d_m"])

    loc_modes = {
        "unsynced": ("none", None),
        "phase_only": ("phase_only", None),
        "lr_1hop": ("lr", None),
        "ml_1hop": ("ml", None),
        "ml_2hop": ("ml", 1.2),
    }
    loc_by_mode = {
        k: {"doa_rmse_deg": [], "rmse_two_step_gn_m": [], "rmse_nc_dpd_m": []}
        for k in loc_modes
    }
    loc_csv_rows = []

    print(f"\n=== Experiment C: Closed-Loop UAV Localization vs Sync SNR ({mc_loc} MC trials/pt) ===", flush=True)
    for sync_snr_db in snr_vals:
        for m_key, (method, c_range) in loc_modes.items():
            doa_sq, gn_sq, nc_sq = [], [], []
            for _ in range(mc_loc):
                # Common UAV symbols observed across all 4 subarrays
                s_re = rng.choice([-1.0, 1.0], size=sync_cfg.num_listen_snapshots)
                s_im = rng.choice([-1.0, 1.0], size=sync_cfg.num_listen_snapshots)
                s_uav = (s_re + 1j * s_im) / np.sqrt(2.0)

                Y_synced_subs = []
                for k, sa in enumerate(geom.subarrays):
                    osc_k = sample_oscillator_states(sa.offsets.shape[0], sync_cfg.cfo_std_hz, rng)
                    sync_k = simulate_subarray_master_slave_sync(
                        sa.offsets, osc_k, sync_cfg, sync_snr_db=sync_snr_db, method=method, comm_range_m=c_range, rng=rng
                    )
                    uav_k = apply_sync_to_uav_snapshots(
                        ch_uav["h_subarrays"][k], uav_snr_db, osc_k, sync_k, sync_cfg, rng=rng, s_uav=s_uav
                    )
                    Y_synced_subs.append(uav_k["Y_synced"])

                r_2s = localize_two_step(Y_synced_subs, geom, grid_2d=grid_2d_sa0)
                r_nc = localize_nc_dpd(Y_synced_subs, geom, grid_3d=grid_3d, refine=True)
                for k in range(geom.num_subarrays):
                    da = np.cos(true_el_list[k]) * wrap_angle(r_2s["az_hats"][k] - true_az_list[k])
                    de = r_2s["el_hats"][k] - true_el_list[k]
                    doa_sq.append(float(np.rad2deg(np.hypot(da, de)) ** 2))
                gn_sq.append(float(np.sum((r_2s["pos_gn"] - uav_pos) ** 2)))
                nc_sq.append(float(np.sum((r_nc["pos_hat"] - uav_pos) ** 2)))

            doa_r = float(np.sqrt(np.mean(doa_sq)))
            gn_r = float(np.sqrt(np.mean(gn_sq)))
            nc_r = float(np.sqrt(np.mean(nc_sq)))
            loc_by_mode[m_key]["doa_rmse_deg"].append(doa_r)
            loc_by_mode[m_key]["rmse_two_step_gn_m"].append(gn_r)
            loc_by_mode[m_key]["rmse_nc_dpd_m"].append(nc_r)
            loc_csv_rows.append(
                {
                    "mode": m_key,
                    "sync_snr_db": sync_snr_db,
                    "doa_rmse_deg": doa_r,
                    "rmse_two_step_gn_m": gn_r,
                    "rmse_nc_dpd_m": nc_r,
                    "ideal_doa_deg": ideal_doa_deg,
                    "ideal_nc_dpd_m": ideal_nc_m,
                }
            )

        print(
            f"SyncSNR={sync_snr_db:4.0f}dB | ML_1hop [DOA={loc_by_mode['ml_1hop']['doa_rmse_deg'][-1]:.2f}deg, "
            f"NC-DPD={loc_by_mode['ml_1hop']['rmse_nc_dpd_m'][-1]:.3f}m] | "
            f"ML_2hop NC-DPD={loc_by_mode['ml_2hop']['rmse_nc_dpd_m'][-1]:.3f}m | "
            f"PhaseOnly NC-DPD={loc_by_mode['phase_only']['rmse_nc_dpd_m'][-1]:.2f}m",
            flush=True,
        )

    for k in loc_by_mode:
        loc_by_mode[k] = {m: np.array(v) for m, v in loc_by_mode[k].items()}

    with open(out_dir / "sync_localization_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(loc_csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(loc_csv_rows)

    plot_sync_downstream_localization(
        snr_vals,
        loc_by_mode,
        ideal_doa_deg,
        crlb_doa_deg,
        ideal_gn_m,
        ideal_nc_m,
        crlb_nc_m,
        uav_snr_db,
        fig_dir / "fig3_sync_to_uav_localization.png",
    )

    # =========================================================================
    # Experiment D: Neighbor Distance Error & Sync-Link Rician Multipath / PN
    # =========================================================================
    mc_imp = 10 if args.quick else 35
    dist_lambda_vals = np.array([0.0, 0.005, 0.01, 0.02, 0.05, 0.10], dtype=float)
    dist_res = {"phase_mid_rmse_deg": [], "doa_rmse_deg": []}
    imp_csv_rows = []

    print(f"\n=== Experiment D: Impairments Sweep ({mc_imp} MC trials/pt) ===", flush=True)
    for d_lam in dist_lambda_vals:
        d_err_m = float(d_lam) * sync_cfg.wavelength_m
        phi_sq, doa_sq = [], []
        for _ in range(mc_imp):
            osc = sample_oscillator_states(sa0.offsets.shape[0], sync_cfg.cfo_std_hz, rng)
            s_res = simulate_subarray_master_slave_sync(
                sa0.offsets, osc, sync_cfg, sync_snr_db=20.0, method="ml", dist_err_std_m=d_err_m, rng=rng
            )
            mask = np.arange(sa0.offsets.shape[0]) != s_res.master_index
            phi_sq.extend((s_res.phase_err_listen_mid_rad[mask] ** 2).tolist())
            uav_0 = apply_sync_to_uav_snapshots(
                ch_uav["h_subarrays"][0], uav_snr_db, osc, s_res, sync_cfg, rng=rng
            )
            doa = estimate_subarray_doa_music(uav_0["Y_synced"], sa0.offsets, geom.wavelength, grid_2d=grid_2d_sa0)
            da = np.cos(true_el_list[0]) * wrap_angle(doa["az"] - true_az_list[0])
            de = doa["el"] - true_el_list[0]
            doa_sq.append(float(np.rad2deg(np.hypot(da, de)) ** 2))

        p_r = float(np.rad2deg(np.sqrt(np.mean(phi_sq))))
        d_r = float(np.sqrt(np.mean(doa_sq)))
        dist_res["phase_mid_rmse_deg"].append(p_r)
        dist_res["doa_rmse_deg"].append(d_r)
        imp_csv_rows.append(
            {"sweep": "dist_error", "param": d_lam, "phase_mid_rmse_deg": p_r, "doa_rmse_deg": d_r}
        )

    k_vals = [5.0, 10.0, 15.0, 20.0, 30.0, np.inf]
    k_labels = ["5 dB", "10 dB", "15 dB", "20 dB", "30 dB", "LoS"]
    rician_pn0 = {"phase_mid_rmse_deg": [], "phase_mid_rmse_2hop_deg": []}
    rician_pn_active = {"phase_mid_rmse_deg": []}

    for k_val, k_lbl in zip(k_vals, k_labels):
        cfg_k_pn0 = replace(sync_cfg, sync_rician_k_db=k_val, phase_noise_std_rad_sqrt_s=0.0)
        cfg_k_pn1 = replace(sync_cfg, sync_rician_k_db=k_val, phase_noise_std_rad_sqrt_s=0.5)
        sq0, sq0_2h, sq1 = [], [], []
        for _ in range(mc_imp):
            osc0 = sample_oscillator_states(sa0.offsets.shape[0], sync_cfg.cfo_std_hz, rng, 0.0)
            r0 = simulate_subarray_master_slave_sync(sa0.offsets, osc0, cfg_k_pn0, sync_snr_db=20.0, method="ml", rng=rng)
            r0_2h = simulate_subarray_master_slave_sync(
                sa0.offsets, osc0, cfg_k_pn0, sync_snr_db=20.0, method="ml", comm_range_m=1.2, rng=rng
            )
            osc1 = sample_oscillator_states(sa0.offsets.shape[0], sync_cfg.cfo_std_hz, rng, 0.5)
            r1 = simulate_subarray_master_slave_sync(sa0.offsets, osc1, cfg_k_pn1, sync_snr_db=20.0, method="ml", rng=rng)

            mask = np.arange(sa0.offsets.shape[0]) != r0.master_index
            sq0.extend((r0.phase_err_listen_mid_rad[mask] ** 2).tolist())
            sq0_2h.extend((r0_2h.phase_err_listen_mid_rad[mask] ** 2).tolist())
            sq1.extend((r1.phase_err_listen_mid_rad[mask] ** 2).tolist())

        p0 = float(np.rad2deg(np.sqrt(np.mean(sq0))))
        p0_2h = float(np.rad2deg(np.sqrt(np.mean(sq0_2h))))
        p1 = float(np.rad2deg(np.sqrt(np.mean(sq1))))
        rician_pn0["phase_mid_rmse_deg"].append(p0)
        rician_pn0["phase_mid_rmse_2hop_deg"].append(p0_2h)
        rician_pn_active["phase_mid_rmse_deg"].append(p1)
        imp_csv_rows.append(
            {
                "sweep": "rician_k",
                "param": k_lbl,
                "phase_mid_rmse_deg": p0,
                "phase_mid_rmse_2hop_deg": p0_2h,
                "phase_mid_rmse_pn05_deg": p1,
            }
        )
        print(f"K_sync={k_lbl:>5s} | ML_1hop={p0:.2f}deg | ML_2hop={p0_2h:.2f}deg | PN(0.5)={p1:.2f}deg", flush=True)

    with open(out_dir / "sync_impairments.csv", "w", newline="", encoding="utf-8") as f:
        fieldnames = ["sweep", "param", "phase_mid_rmse_deg", "doa_rmse_deg", "phase_mid_rmse_2hop_deg", "phase_mid_rmse_pn05_deg"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(imp_csv_rows)

    plot_sync_impairments(
        dist_lambda_vals,
        dist_res,
        k_labels,
        rician_pn0,
        rician_pn_active,
        fig_dir / "fig4_sync_distance_and_multipath.png",
    )

    elapsed_s = time.perf_counter() - t0
    config_payload = {
        "seed": args.seed,
        "mc": mc,
        "mc_loc": mc_loc,
        "mc_imp": mc_imp,
        "quick": args.quick,
        "uav_pos_m": uav_pos.tolist(),
        "uav_snr_db": uav_snr_db,
        "sync_cfg": {
            "carrier_freq_hz": sync_cfg.carrier_freq_hz,
            "fs_sync_hz": sync_cfg.fs_sync_hz,
            "num_sync_samples": sync_cfg.num_sync_samples,
            "guard_gap_s": sync_cfg.guard_gap_s,
            "fs_listen_hz": sync_cfg.fs_listen_hz,
            "num_listen_snapshots": sync_cfg.num_listen_snapshots,
            "cfo_std_hz": sync_cfg.cfo_std_hz,
            "lr_max_lag": sync_cfg.lr_max_lag,
        },
    }
    summary_payload = {
        "elapsed_seconds": elapsed_s,
        "output_dir": str(out_dir),
        "holdover_30ms_efficiency": {k: float(v[-1]) for k, v in eff_curves.items()},
        "exp_b_snr15": {
            k: {
                "cfo_rmse_hz": float(res_b[k]["cfo_rmse_hz"][4]),
                "phase_mid_rmse_deg": float(res_b[k]["phase_mid_rmse_deg"][4]),
            }
            for k in res_b
        },
        "exp_b_crlb_snr15": {
            "cfo_rmse_hz": float(crlb_b["cfo_rmse_hz"][4]),
            "phase_mid_rmse_deg": float(crlb_b["phase_mid_rmse_deg"][4]),
        },
        "exp_c_ideal": {
            "ideal_doa_deg": ideal_doa_deg,
            "crlb_doa_deg": crlb_doa_deg,
            "ideal_gn_m": ideal_gn_m,
            "ideal_nc_m": ideal_nc_m,
            "crlb_nc_m": crlb_nc_m,
        },
        "exp_c_snr15": {
            k: {m: float(loc_by_mode[k][m][4]) for m in loc_by_mode[k]}
            for k in loc_by_mode
        },
        "exp_c_snr25": {
            k: {m: float(loc_by_mode[k][m][6]) for m in loc_by_mode[k]}
            for k in loc_by_mode
        },
        "exp_d_dist_err": dist_res,
        "exp_d_rician": {"k_labels": k_labels, **rician_pn0, "phase_mid_rmse_pn05_deg": rician_pn_active["phase_mid_rmse_deg"]},
        "figures": [
            str(fig_dir / "fig1_sync_topology_and_holdover.png"),
            str(fig_dir / "fig2_sync_cfo_phase_vs_snr.png"),
            str(fig_dir / "fig3_sync_to_uav_localization.png"),
            str(fig_dir / "fig4_sync_distance_and_multipath.png"),
        ],
    }

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"\nCompleted in {elapsed_s:.2f} s. Results saved to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
