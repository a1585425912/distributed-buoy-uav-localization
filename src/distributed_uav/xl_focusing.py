"""Global XL-MIMO near-field beamfocusing evaluation and sensitivity sweeps."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .config import SPEED_OF_LIGHT, SimulationConfig
from .consensus import run_distributed_consensus
from .geometry import (
    BuoyFieldModel,
    ConstantVelocityUAV,
    StaticDriftModel,
    StaticInitialCalibration,
)
from .music import MusicGridCache, estimate_doa_2d_music
from .sensitivity import (
    build_custom_system,
    generate_exact_spherical_snapshots,
    run_drift_impact_analysis,
)
from .signal_model import generate_subarray_snapshots
from .simulator import build_stage1_system
from .topology import NetworkTopology


def _gather_all_buoy_positions(
    field: BuoyFieldModel, frame_idx: int = 0, dt: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pos_true_all, pos_known_all) each of shape (N, 3)."""
    true_list = []
    known_list = []
    for k in range(field.num_subarrays):
        true_list.append(field.true_positions(k, frame_idx, dt))
        known_master = field.known_master_position(k, frame_idx, dt)
        known_rel = field.known_rel_positions(k, frame_idx, dt)
        known_list.append(known_master[None, :] + known_rel)
    return np.vstack(true_list), np.vstack(known_list)


def _measure_3db_width(offsets: np.ndarray, gain_linear: np.ndarray) -> float:
    """Measure contiguous 3-dB width around center peak of a 1D normalized focusing cut."""
    peak_idx = int(np.argmax(gain_linear))
    thresh = 0.5 * float(gain_linear[peak_idx])
    left = peak_idx
    while left > 0 and gain_linear[left - 1] >= thresh:
        left -= 1
    right = peak_idx
    while right < len(gain_linear) - 1 and gain_linear[right + 1] >= thresh:
        right += 1
    return float(offsets[right] - offsets[left])


def compute_xl_focus_slice_xy(
    field: BuoyFieldModel,
    uav_pos_true: np.ndarray,
    uav_pos_est: np.ndarray,
    frame_idx: int = 0,
    dt: float = 0.0,
    span_m: float = 12.0,
    step_m: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute XY near-field focusing gain (dB relative to ideal coherent ceiling N)."""
    pos_true, pos_known = _gather_all_buoy_positions(field, frame_idx, dt)
    n_tot = pos_true.shape[0]
    k0 = 2.0 * np.pi / field.wavelength
    r_est = np.linalg.norm(uav_pos_est[None, :] - pos_known, axis=1)

    xs = np.arange(uav_pos_true[0] - span_m, uav_pos_true[0] + span_m + 1e-9, step_m)
    ys = np.arange(uav_pos_true[1] - span_m, uav_pos_true[1] + span_m + 1e-9, step_m)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, uav_pos_true[2])])
    dists = np.linalg.norm(pts[:, None, :] - pos_true[None, :, :], axis=-1)
    g_lin = np.abs(np.sum(np.exp(1j * k0 * (r_est[None, :] - dists)), axis=1) / n_tot) ** 2
    g_db = 10.0 * np.log10(np.maximum(g_lin, 1e-6))
    return xs, ys, g_db.reshape(gx.shape)


def compute_xl_focus_slice_xz(
    field: BuoyFieldModel,
    uav_pos_true: np.ndarray,
    uav_pos_est: np.ndarray,
    frame_idx: int = 0,
    dt: float = 0.0,
    span_x_m: float = 12.0,
    span_z_m: float = 20.0,
    step_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute XZ range/altitude near-field focusing gain (dB) at y = uav_pos_true[1]."""
    pos_true, pos_known = _gather_all_buoy_positions(field, frame_idx, dt)
    n_tot = pos_true.shape[0]
    k0 = 2.0 * np.pi / field.wavelength
    r_est = np.linalg.norm(uav_pos_est[None, :] - pos_known, axis=1)

    xs = np.arange(uav_pos_true[0] - span_x_m, uav_pos_true[0] + span_x_m + 1e-9, step_m)
    zs = np.arange(max(10.0, uav_pos_true[2] - span_z_m), uav_pos_true[2] + span_z_m + 1e-9, step_m)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    pts = np.column_stack([gx.ravel(), np.full(gx.size, uav_pos_true[1]), gz.ravel()])
    dists = np.linalg.norm(pts[:, None, :] - pos_true[None, :, :], axis=-1)
    g_lin = np.abs(np.sum(np.exp(1j * k0 * (r_est[None, :] - dists)), axis=1) / n_tot) ** 2
    g_db = 10.0 * np.log10(np.maximum(g_lin, 1e-6))
    return xs, zs, g_db.reshape(gx.shape)


def evaluate_xl_nearfield_metrics(
    field: BuoyFieldModel,
    uav_pos_true: np.ndarray,
    uav_pos_est: np.ndarray,
    frame_idx: int = 0,
    dt: float = 0.0,
    span_m: float = 12.0,
    step_m: float = 0.2,
    compute_resolution: bool = True,
) -> dict:
    """Evaluate global XL-MIMO coherent focusing gain, efficiency, and 3D spatial resolution."""
    uav_t = np.asarray(uav_pos_true, dtype=float)
    uav_e = np.asarray(uav_pos_est, dtype=float)
    pos_true, pos_known = _gather_all_buoy_positions(field, frame_idx, dt)
    n_tot = int(pos_true.shape[0])
    k0 = 2.0 * np.pi / field.wavelength

    diff_all = pos_true[:, None, :] - pos_true[None, :, :]
    d_global = float(np.max(np.linalg.norm(diff_all, axis=-1)))
    r_ray_km = (2.0 * (d_global ** 2) / field.wavelength) / 1000.0

    r_est = np.linalg.norm(uav_e[None, :] - pos_known, axis=1)
    r_true = np.linalg.norm(uav_t[None, :] - pos_true, axis=1)
    eta_focus = float(np.abs(np.sum(np.exp(1j * k0 * (r_est - r_true))) / n_tot) ** 2)

    ideal_gain_db = float(10.0 * np.log10(n_tot))
    focus_loss_db = float(10.0 * np.log10(max(eta_focus, 1e-6)))
    eff_gain_db = float(10.0 * np.log10(max(n_tot * eta_focus, 1e-6)))

    out = {
        "num_elements": n_tot,
        "global_aperture_m": d_global,
        "global_rayleigh_km": r_ray_km,
        "ideal_coherent_gain_db": ideal_gain_db,
        "focus_efficiency": eta_focus,
        "focus_loss_db": focus_loss_db,
        "effective_xl_gain_db": eff_gain_db,
    }

    if not compute_resolution:
        return out

    # Intrinsic spatial resolution metrics around true UAV with ideal steering
    span_x = max(12.0, 3.0 * field.wavelength)
    dx_offs = np.arange(-span_x, span_x + 1e-9, 0.05)
    pts_x = np.column_stack(
        [uav_t[0] + dx_offs, np.full(dx_offs.size, uav_t[1]), np.full(dx_offs.size, uav_t[2])]
    )
    d_x = np.linalg.norm(pts_x[:, None, :] - pos_true[None, :, :], axis=-1)
    gx_lin = np.abs(np.sum(np.exp(1j * k0 * (r_true[None, :] - d_x)), axis=1) / n_tot) ** 2
    spot_x = _measure_3db_width(dx_offs, gx_lin)

    span_z = max(30.0, 8.0 * field.wavelength)
    dz_offs = np.arange(-span_z, span_z + 1e-9, 0.1)
    z_vals = uav_t[2] + dz_offs
    valid_z = z_vals >= 5.0
    dz_offs = dz_offs[valid_z]
    pts_z = np.column_stack(
        [np.full(dz_offs.size, uav_t[0]), np.full(dz_offs.size, uav_t[1]), z_vals[valid_z]]
    )
    d_z = np.linalg.norm(pts_z[:, None, :] - pos_true[None, :, :], axis=-1)
    gz_lin = np.abs(np.sum(np.exp(1j * k0 * (r_true[None, :] - d_z)), axis=1) / n_tot) ** 2
    dof_z = _measure_3db_width(dz_offs, gz_lin)

    # 2D XY sidelobe floor & peak sidelobe outside main focal spot
    xs, ys, g_xy_db = compute_xl_focus_slice_xy(
        field, uav_t, uav_t, frame_idx=frame_idx, dt=dt, span_m=span_m, step_m=step_m
    )
    gx_m, gy_m = np.meshgrid(xs, ys, indexing="xy")
    r_from_uav = np.hypot(gx_m - uav_t[0], gy_m - uav_t[1])
    r_main = max(1.5 * spot_x, 0.75 * field.wavelength)
    outer_mask = r_from_uav > r_main
    if np.any(outer_mask):
        outer_lin = 10.0 ** (g_xy_db[outer_mask] / 10.0)
        mean_sl_db = float(10.0 * np.log10(max(float(np.mean(outer_lin)), 1e-6)))
        peak_sl_db = float(np.max(g_xy_db[outer_mask]))
    else:
        mean_sl_db = -30.0
        peak_sl_db = -30.0

    out.update(
        {
            "spot_width_x_3db_m": spot_x,
            "depth_of_focus_z_3db_m": dof_z,
            "nf_mean_sidelobe_db": mean_sl_db,
            "nf_peak_sidelobe_db": peak_sl_db,
        }
    )
    return out


def _eval_mc_xl_point(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    uav_pos: np.ndarray,
    config: SimulationConfig,
    num_trials: int,
    rng: np.random.Generator,
    theta_step_deg: float = 1.0,
    phi_step_deg: float = 1.0,
    top_k_peaks: int = 5,
    consensus_iters: int | None = None,
    use_exact_spherical: bool = False,
) -> dict:
    """Run MC localization trials and evaluate resulting XL-MIMO near-field focusing."""
    k_count = field.num_subarrays
    tc = config.consensus_iterations if consensus_iters is None else int(consensus_iters)
    grid_cache = MusicGridCache()

    true_us = np.empty((k_count, 3), dtype=float)
    ranges = np.empty(k_count, dtype=float)
    true_rels = []
    true_pos_list = []
    known_rels = []
    known_masters = np.empty((k_count, 3), dtype=float)

    for k in range(k_count):
        _, _, u_k, r_k = field.true_doa(k, uav_pos, 0, 0.0)
        true_us[k] = u_k
        ranges[k] = r_k
        true_rels.append(field.true_rel_positions(k, 0, 0.0))
        true_pos_list.append(field.true_positions(k, 0, 0.0))
        known_rels.append(field.known_rel_positions(k, 0, 0.0))
        known_masters[k] = field.known_master_position(k, 0, 0.0)

    pos_sq = []
    etas = []
    eff_gains_lin = []

    for _ in range(num_trials):
        u_hats = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            if use_exact_spherical:
                snap = generate_exact_spherical_snapshots(
                    true_positions=true_pos_list[k],
                    uav_pos=uav_pos,
                    wavelength=field.wavelength,
                    num_snapshots=config.num_snapshots,
                    snr_db=config.snr_db,
                    rng=rng,
                    snr_mode=config.snr_mode,
                    signal_power=config.signal_power,
                    path_loss_ref_range_m=config.path_loss_ref_range_m,
                )
            else:
                snap = generate_subarray_snapshots(
                    true_rel_positions=true_rels[k],
                    true_u=true_us[k],
                    range_m=float(ranges[k]),
                    wavelength=field.wavelength,
                    num_snapshots=config.num_snapshots,
                    snr_db=config.snr_db,
                    rng=rng,
                    snr_mode=config.snr_mode,
                    signal_power=config.signal_power,
                    path_loss_ref_range_m=config.path_loss_ref_range_m,
                )
            est = estimate_doa_2d_music(
                Y_k=snap["Y"],
                known_rel_positions=known_rels[k],
                wavelength=field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=theta_step_deg,
                phi_step_deg=phi_step_deg,
                refine=config.music_refine,
                top_k_peaks=top_k_peaks,
            )
            u_hats[k] = est.u_hat

        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=tc,
            record_history=False,
        )
        p_hat = np.mean(cons.pos_estimates, axis=0)
        pos_sq.append(float(np.sum((p_hat - uav_pos) ** 2)))
        nf = evaluate_xl_nearfield_metrics(
            field, uav_pos, p_hat, frame_idx=0, dt=0.0, compute_resolution=False
        )
        etas.append(nf["focus_efficiency"])
        eff_gains_lin.append(nf["num_elements"] * nf["focus_efficiency"])

    res_metrics = evaluate_xl_nearfield_metrics(
        field, uav_pos, uav_pos, frame_idx=0, dt=0.0, compute_resolution=True
    )
    mean_eta = float(np.mean(etas))
    mean_eff_db = float(10.0 * np.log10(max(float(np.mean(eff_gains_lin)), 1e-6)))
    return {
        "pos_rmse_m": float(np.sqrt(np.mean(pos_sq))),
        "eta_focus": mean_eta,
        "eff_gain_db": mean_eff_db,
        "ideal_gain_db": res_metrics["ideal_coherent_gain_db"],
        "focus_loss_db": float(10.0 * np.log10(max(mean_eta, 1e-6))),
        "spot_width_x_3db_m": res_metrics["spot_width_x_3db_m"],
        "depth_of_focus_z_3db_m": res_metrics["depth_of_focus_z_3db_m"],
        "nf_mean_sidelobe_db": res_metrics["nf_mean_sidelobe_db"],
        "nf_peak_sidelobe_db": res_metrics["nf_peak_sidelobe_db"],
    }


def run_xl_vhf_focusing_sweep(
    base_config: SimulationConfig,
    freqs_mhz: Sequence[float] = (30.0, 50.0, 80.0, 100.0, 150.0, 200.0, 250.0, 300.0),
    num_trials: int = 12,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Evaluate XL-MIMO near-field focusing across 30-300 MHz at off-center frame 22."""
    base_field, topology, uav_model = build_stage1_system(base_config)
    uav_pos = uav_model.position(22, base_config.frame_interval_s)
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 8100)

    rows = []
    for fc_mhz in freqs_mhz:
        lam = SPEED_OF_LIGHT / (float(fc_mhz) * 1.0e6)
        field_f = BuoyFieldModel(
            subarrays=base_field.subarrays,
            wavelength=lam,
            drift_model=StaticDriftModel(),
            calibration=StaticInitialCalibration(base_field.subarrays),
        )
        step = 0.75 if fc_mhz >= 250.0 else 1.0
        pw = _eval_mc_xl_point(
            field_f,
            topology,
            uav_pos,
            base_config,
            num_trials=num_trials,
            rng=rng,
            theta_step_deg=step,
            phi_step_deg=step,
            use_exact_spherical=False,
        )
        ex = _eval_mc_xl_point(
            field_f,
            topology,
            uav_pos,
            base_config,
            num_trials=num_trials,
            rng=rng,
            theta_step_deg=step,
            phi_step_deg=step,
            use_exact_spherical=True,
        )
        rows.append(
            {
                "freq_mhz": float(fc_mhz),
                "wavelength_m": float(lam),
                "ideal_gain_db": pw["ideal_gain_db"],
                "eff_gain_pw_db": pw["eff_gain_db"],
                "eff_gain_exact_db": ex["eff_gain_db"],
                "eta_pw": pw["eta_focus"],
                "eta_exact": ex["eta_focus"],
                "pos_rmse_pw_m": pw["pos_rmse_m"],
                "pos_rmse_exact_m": ex["pos_rmse_m"],
                "spot_width_x_3db_m": pw["spot_width_x_3db_m"],
                "depth_of_focus_z_3db_m": pw["depth_of_focus_z_3db_m"],
                "nf_mean_sidelobe_db": pw["nf_mean_sidelobe_db"],
                "nf_peak_sidelobe_db": pw["nf_peak_sidelobe_db"],
            }
        )
    return rows


def run_xl_k_focusing_sweep(
    base_config: SimulationConfig,
    k_list: Sequence[int] = (2, 3, 4, 6, 8),
    fixed_m: int = 8,
    num_trials: int = 12,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Sweep subarray count K on global XL-MIMO near-field focusing."""
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 8200)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(22, base_config.frame_interval_s)

    rows = []
    for k_val in k_list:
        field, topology, _ = build_custom_system(base_config, int(k_val), int(fixed_m))
        res = _eval_mc_xl_point(
            field, topology, uav_pos, base_config, num_trials=num_trials, rng=rng, consensus_iters=25
        )
        rows.append({"K": int(k_val), "M": int(fixed_m), "N": int(k_val * fixed_m), **res})
    return rows


def run_xl_m_focusing_sweep(
    base_config: SimulationConfig,
    m_list: Sequence[int] = (4, 6, 8, 10, 12, 16),
    fixed_k: int = 4,
    num_trials: int = 12,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Sweep elements per subarray M on global XL-MIMO near-field focusing."""
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 8300)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(22, base_config.frame_interval_s)

    rows = []
    for m_val in m_list:
        field, topology, _ = build_custom_system(base_config, int(fixed_k), int(m_val))
        res = _eval_mc_xl_point(
            field, topology, uav_pos, base_config, num_trials=num_trials, rng=rng
        )
        rows.append({"K": int(fixed_k), "M": int(m_val), "N": int(fixed_k * m_val), **res})
    return rows


def run_xl_fixed_n_focusing_tradeoff(
    base_config: SimulationConfig,
    km_pairs_by_n: dict[int, list[tuple[int, int]]] | None = None,
    num_trials: int = 12,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Evaluate fixed-N (K, M) splits on global XL-MIMO near-field focusing."""
    if km_pairs_by_n is None:
        km_pairs_by_n = {
            24: [(2, 12), (3, 8), (4, 6), (6, 4)],
            32: [(2, 16), (4, 8), (8, 4)],
        }
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 8400)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(22, base_config.frame_interval_s)

    rows = []
    for n_tot, pairs in km_pairs_by_n.items():
        for k_val, m_val in pairs:
            field, topology, _ = build_custom_system(base_config, k_val, m_val)
            res = _eval_mc_xl_point(
                field,
                topology,
                uav_pos,
                base_config,
                num_trials=num_trials,
                rng=rng,
                consensus_iters=25,
            )
            rows.append({"N": int(n_tot), "K": int(k_val), "M": int(m_val), **res})
    return rows


def run_xl_drift_focusing_sweep(
    base_config: SimulationConfig,
    drift_speeds_mps: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5),
    ref_speed_mps: float = 0.3,
) -> dict:
    """Compute per-frame XL-MIMO coherent focusing gain & efficiency across drift speeds & ablations."""
    drift_analysis = run_drift_impact_analysis(
        base_config=base_config,
        drift_speeds_mps=drift_speeds_mps,
        ref_speed_mps=ref_speed_mps,
    )
    dt = float(base_config.frame_interval_s)

    def _traj_xl_series(field_obj: BuoyFieldModel, traj_obj) -> dict:
        etas = []
        eff_dbs = []
        for fr in traj_obj.frames:
            uav_est = np.mean(fr.pos_estimates, axis=0)
            m = evaluate_xl_nearfield_metrics(
                field_obj,
                fr.uav_pos_true,
                uav_est,
                frame_idx=fr.frame_idx,
                dt=dt,
                compute_resolution=False,
            )
            etas.append(m["focus_efficiency"])
            eff_dbs.append(m["effective_xl_gain_db"])
        return {
            "eta_series": np.array(etas, dtype=float),
            "eff_gain_db_series": np.array(eff_dbs, dtype=float),
            "mean_eta": float(np.mean(etas)),
            "mean_eff_gain_db": float(np.mean(eff_dbs)),
            "final_eff_gain_db": float(eff_dbs[-1]),
        }

    speed_xl = {}
    speed_xl_rows = []
    for v_b, pack in drift_analysis["speed_results"].items():
        series = _traj_xl_series(pack["field"], pack["traj"])
        speed_xl[v_b] = series
        speed_xl_rows.append(
            {
                "drift_speed_mps": float(v_b),
                "mean_eta": series["mean_eta"],
                "mean_eff_gain_db": series["mean_eff_gain_db"],
                "final_eff_gain_db": series["final_eff_gain_db"],
                "dist_pos_rmse_m": pack["row"]["dist_pos_rmse_m"],
            }
        )

    ablation_xl = {}
    for name, pack in drift_analysis["ablations"].items():
        ablation_xl[name] = _traj_xl_series(pack["field"], pack["traj"])

    return {
        "drift_analysis": drift_analysis,
        "speed_xl": speed_xl,
        "speed_xl_rows": speed_xl_rows,
        "ablation_xl": ablation_xl,
    }
