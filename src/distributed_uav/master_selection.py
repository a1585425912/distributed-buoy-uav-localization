"""Master-node selection strategies and comparative performance analysis."""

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
    SubarrayInitialSpec,
    angular_error_rad,
    build_initial_subarrays,
)
from .music import MusicGridCache, estimate_doa_2d_music
from .sensitivity import generate_exact_spherical_snapshots
from .signal_model import generate_subarray_snapshots
from .simulator import build_stage1_system
from .topology import NetworkTopology, build_network_topology
from .xl_focusing import evaluate_xl_nearfield_metrics

PHYSICAL_STRATEGIES = (
    "current_edge",
    "random",
    "centroid_nearest",
    "minimax_radius",
    "max_inter_baseline",
    "min_inter_comm",
    "composite_comm",
)

ALL_STRATEGIES = PHYSICAL_STRATEGIES + ("virtual_centroid",)


def select_master_index(
    positions: np.ndarray,
    strategy: str,
    global_center: np.ndarray,
    rng: np.random.Generator | None = None,
) -> int:
    """Elect one physical buoy index in 0..M-1 as the subarray master node."""
    pos = np.asarray(positions, dtype=float)
    m_k = pos.shape[0]
    if strategy == "current_edge":
        return 0
    if strategy == "random":
        if rng is None:
            rng = np.random.default_rng(0)
        return int(rng.integers(0, m_k))
    if strategy == "centroid_nearest":
        centroid = np.mean(pos, axis=0)
        dists = np.linalg.norm(pos - centroid[None, :], axis=1)
        return int(np.argmin(dists))
    if strategy == "minimax_radius":
        diff = pos[:, None, :] - pos[None, :, :]
        pair_dists = np.linalg.norm(diff, axis=-1)
        max_dists = np.max(pair_dists, axis=1)
        return int(np.argmin(max_dists))
    if strategy == "max_inter_baseline":
        dists_glob = np.linalg.norm(pos - np.asarray(global_center, dtype=float)[None, :], axis=1)
        return int(np.argmax(dists_glob))
    if strategy == "min_inter_comm":
        dists_glob = np.linalg.norm(pos - np.asarray(global_center, dtype=float)[None, :], axis=1)
        return int(np.argmin(dists_glob))
    if strategy == "composite_comm":
        diff = pos[:, None, :] - pos[None, :, :]
        pair_dists = np.linalg.norm(diff, axis=-1)
        intra_energy = np.sum(pair_dists ** 2, axis=1)
        intra_max = np.max(pair_dists, axis=1)
        inter_dist = np.linalg.norm(pos - np.asarray(global_center, dtype=float)[None, :], axis=1)

        def _minmax_norm(vec: np.ndarray) -> np.ndarray:
            lo = float(np.min(vec))
            hi = float(np.max(vec))
            if hi - lo <= 1e-12:
                return np.zeros_like(vec, dtype=float)
            return (vec - lo) / (hi - lo)

        score = 0.50 * _minmax_norm(intra_energy) + 0.35 * _minmax_norm(intra_max) + 0.15 * _minmax_norm(inter_dist)
        return int(np.argmin(score))
    raise ValueError(f"Unknown physical master selection strategy: {strategy}")


def _mst_bottleneck_edge(points: np.ndarray) -> float:
    """Return max edge length of the Euclidean Minimum Spanning Tree (Prim's algorithm)."""
    k_count = points.shape[0]
    if k_count <= 1:
        return 0.0
    dists = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    in_tree = np.zeros(k_count, dtype=bool)
    in_tree[0] = True
    min_edge = dists[0].copy()
    max_mst_edge = 0.0
    for _ in range(k_count - 1):
        candidates = np.where(in_tree, np.inf, min_edge)
        nxt = int(np.argmin(candidates))
        max_mst_edge = max(max_mst_edge, float(candidates[nxt]))
        in_tree[nxt] = True
        min_edge = np.minimum(min_edge, dists[nxt])
    return max_mst_edge


def re_elect_subarray_masters(
    base_field: BuoyFieldModel,
    strategy: str,
    comm_radius_m: float,
    rng: np.random.Generator | None = None,
) -> tuple[BuoyFieldModel, NetworkTopology, dict]:
    """Re-elect master buoys on existing physical buoy coordinates & compute link/geometry metrics."""
    all_pts = np.vstack([sa.initial_positions for sa in base_field.subarrays])
    global_center = np.mean(all_pts, axis=0)

    new_specs: list[SubarrayInitialSpec] = []
    elected_orig: list[int] = []
    centroid_offsets: list[float] = []
    max_star_dists: list[float] = []
    star_energy_total = 0.0

    for sa in base_field.subarrays:
        pos = sa.initial_positions.copy()
        m_idx = select_master_index(pos, strategy, global_center, rng=rng)
        elected_orig.append(m_idx)

        order = [m_idx] + [i for i in range(pos.shape[0]) if i != m_idx]
        reordered_pos = pos[order]
        rel_pos = reordered_pos - reordered_pos[0:1, :]
        rel_pos[0, :] = 0.0

        centroid = np.mean(reordered_pos, axis=0)
        centroid_offsets.append(float(np.linalg.norm(reordered_pos[0] - centroid)))
        norms = np.linalg.norm(rel_pos, axis=1)
        max_star_dists.append(float(np.max(norms)))
        star_energy_total += float(np.sum(norms ** 2))

        new_specs.append(
            SubarrayInitialSpec(
                index=sa.index,
                master_global_idx=sa.global_indices[0],
                global_indices=sa.global_indices,
                initial_positions=reordered_pos,
                initial_rel_positions=rel_pos,
                aperture_m=sa.aperture_m,
                min_spacing_m=sa.min_spacing_m,
                aspect_ratio=sa.aspect_ratio,
            )
        )

    topology = build_network_topology(new_specs, comm_radius_m=comm_radius_m)
    new_field = BuoyFieldModel(
        subarrays=tuple(new_specs),
        wavelength=base_field.wavelength,
        drift_model=StaticDriftModel(),
        calibration=StaticInitialCalibration(new_specs),
    )

    masters = np.vstack([sa.initial_positions[0] for sa in new_specs])
    edge_dists = []
    for i in range(len(new_specs)):
        for j in range(i + 1, len(new_specs)):
            if topology.master_adjacency[i, j]:
                edge_dists.append(float(np.linalg.norm(masters[i] - masters[j])))

    metrics = {
        "elected_original_indices": tuple(elected_orig),
        "mean_centroid_offset_m": float(np.mean(centroid_offsets)),
        "mean_max_star_dist_m": float(np.mean(max_star_dists)),
        "total_star_energy_m2": float(star_energy_total),
        "mean_inter_master_dist_m": float(np.mean(edge_dists)) if edge_dists else 0.0,
        "min_connected_rc_m": _mst_bottleneck_edge(masters),
        "spectral_gap_rho": float(topology.spectral_gap_rho),
    }
    return new_field, topology, metrics


def _evaluate_strategy_on_field(
    base_field: BuoyFieldModel,
    strategy: str,
    uav_pos: np.ndarray,
    config: SimulationConfig,
    num_trials: int,
    rng: np.random.Generator,
    use_exact_spherical: bool,
    theta_step_deg: float = 1.0,
    phi_step_deg: float = 1.0,
) -> dict:
    """Run MC localization + XL-MIMO focusing evaluation for a strategy (physical or virtual_centroid)."""
    k_count = base_field.num_subarrays
    grid_cache = MusicGridCache()

    if strategy == "virtual_centroid":
        # Physical buoys remain base_field; MUSIC & triangulation use subarray centroid as reference
        eval_field = base_field
        topology = build_network_topology(base_field.subarrays, comm_radius_m=config.comm_radius_m)
        known_rels = []
        known_masters = np.empty((k_count, 3), dtype=float)
        for k, sa in enumerate(base_field.subarrays):
            cen = np.mean(sa.initial_positions, axis=0)
            known_rels.append(sa.initial_positions - cen[None, :])
            known_masters[k] = cen
    else:
        eval_field, topology, _ = re_elect_subarray_masters(
            base_field, strategy=strategy, comm_radius_m=config.comm_radius_m, rng=rng
        )
        known_rels = [eval_field.known_rel_positions(k, 0, 0.0) for k in range(k_count)]
        known_masters = np.vstack([eval_field.known_master_position(k, 0, 0.0) for k in range(k_count)])

    true_pos_list = [eval_field.true_positions(k, 0, 0.0) for k in range(k_count)]
    true_rels = [eval_field.true_rel_positions(k, 0, 0.0) for k in range(k_count)]
    true_us = np.empty((k_count, 3), dtype=float)
    ranges = np.empty(k_count, dtype=float)
    for k in range(k_count):
        if strategy == "virtual_centroid":
            diff = uav_pos - known_masters[k]
            r_k = float(np.linalg.norm(diff))
            true_us[k] = diff / max(r_k, 1e-15)
            ranges[k] = r_k
        else:
            _, _, u_k, r_k = eval_field.true_doa(k, uav_pos, 0, 0.0)
            true_us[k] = u_k
            ranges[k] = r_k

    doa_sq = []
    pos_sq = []
    xl_lins = []
    etas = []

    for _ in range(num_trials):
        u_hats = np.empty((k_count, 3), dtype=float)
        for k in range(k_count):
            if use_exact_spherical:
                snap = generate_exact_spherical_snapshots(
                    true_positions=true_pos_list[k],
                    uav_pos=uav_pos,
                    wavelength=eval_field.wavelength,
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
                    wavelength=eval_field.wavelength,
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
                wavelength=eval_field.wavelength,
                grid_cache=grid_cache,
                theta_step_deg=theta_step_deg,
                phi_step_deg=phi_step_deg,
                refine=config.music_refine,
                top_k_peaks=5,
            )
            u_hats[k] = est.u_hat
            doa_sq.append(float(np.rad2deg(angular_error_rad(true_us[k], est.u_hat))) ** 2)

        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=config.consensus_iterations,
            record_history=False,
        )
        p_hat = np.mean(cons.pos_estimates, axis=0)
        pos_sq.append(float(np.sum((p_hat - uav_pos) ** 2)))
        nf = evaluate_xl_nearfield_metrics(
            eval_field, uav_pos, p_hat, frame_idx=0, dt=0.0, compute_resolution=False
        )
        etas.append(nf["focus_efficiency"])
        xl_lins.append(nf["num_elements"] * nf["focus_efficiency"])

    return {
        "doa_rmse_deg": float(np.sqrt(np.mean(doa_sq))),
        "pos_rmse_m": float(np.sqrt(np.mean(pos_sq))),
        "xl_gain_db": float(10.0 * np.log10(max(float(np.mean(xl_lins)), 1e-6))),
        "eta": float(np.mean(etas)),
    }


def _build_field_with_seed(config: SimulationConfig, seed: int) -> BuoyFieldModel:
    rng = np.random.default_rng(seed)
    subarrays = build_initial_subarrays(
        master_positions=config.master_positions_m,
        elements_per_subarray=config.elements_per_subarray,
        wavelength=config.wavelength,
        min_spacing_m=config.min_element_spacing_m,
        aperture_min_m=config.aperture_min_m,
        aperture_max_m=config.aperture_max_m,
        rng=rng,
    )
    return BuoyFieldModel(
        subarrays=subarrays,
        wavelength=config.wavelength,
        drift_model=StaticDriftModel(),
        calibration=StaticInitialCalibration(subarrays),
    )


def _rotate_xy_around_point(pts: np.ndarray, center: np.ndarray, angle_rad: float) -> np.ndarray:
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    rel = pts - center[None, :]
    return center[None, :] + rel @ rot.T


def run_master_strategy_comparison(
    base_config: SimulationConfig,
    num_trials: int = 15,
    num_geom_seeds: int = 4,
) -> dict:
    """Compare master selection strategies across localization, XL focusing, VHF, and rotation."""
    default_field, _, uav_model = build_stage1_system(base_config)
    uav_pos = uav_model.position(22, base_config.frame_interval_s)

    # Record default-seed (seed=42) elected indices for Subarray 0 visualization
    default_elected = {}
    for strat in PHYSICAL_STRATEGIES:
        _, _, m_info = re_elect_subarray_masters(
            default_field,
            strategy=strat,
            comm_radius_m=base_config.comm_radius_m,
            rng=np.random.default_rng(base_config.seed + 33),
        )
        default_elected[strat] = m_info["elected_original_indices"]

    geom_fields = [_build_field_with_seed(base_config, base_config.seed + g * 101) for g in range(num_geom_seeds)]

    strategy_rows = []
    for strat in ALL_STRATEGIES:
        pw_pos_sq = []
        pw_doa_sq = []
        pw_xl_lins = []
        pw_etas = []

        ex_pos_sq = []
        ex_doa_sq = []
        ex_xl_lins = []
        ex_etas = []

        cen_offs = []
        max_stars = []
        star_energies = []
        inter_dists = []
        min_rcs = []
        rhos = []

        for g_idx, gf in enumerate(geom_fields):
            rng_g = np.random.default_rng(base_config.seed + 9500 + g_idx * 37)
            if strat == "virtual_centroid":
                topo_g = build_network_topology(gf.subarrays, comm_radius_m=base_config.comm_radius_m)
                masters = np.vstack([np.mean(sa.initial_positions, axis=0) for sa in gf.subarrays])
                star_e = 0.0
                max_st = []
                for sa in gf.subarrays:
                    cen = np.mean(sa.initial_positions, axis=0)
                    norms = np.linalg.norm(sa.initial_positions - cen[None, :], axis=1)
                    max_st.append(float(np.max(norms)))
                    star_e += float(np.sum(norms ** 2))
                ed = [
                    float(np.linalg.norm(masters[i] - masters[j]))
                    for i in range(gf.num_subarrays)
                    for j in range(i + 1, gf.num_subarrays)
                    if topo_g.master_adjacency[i, j]
                ]
                gm = {
                    "mean_centroid_offset_m": 0.0,
                    "mean_max_star_dist_m": float(np.mean(max_st)),
                    "total_star_energy_m2": star_e,
                    "mean_inter_master_dist_m": float(np.mean(ed)) if ed else 0.0,
                    "min_connected_rc_m": _mst_bottleneck_edge(masters),
                    "spectral_gap_rho": float(topo_g.spectral_gap_rho),
                }
            else:
                _, _, gm = re_elect_subarray_masters(
                    gf, strategy=strat, comm_radius_m=base_config.comm_radius_m, rng=rng_g
                )

            cen_offs.append(gm["mean_centroid_offset_m"])
            max_stars.append(gm["mean_max_star_dist_m"])
            star_energies.append(gm["total_star_energy_m2"])
            inter_dists.append(gm["mean_inter_master_dist_m"])
            min_rcs.append(gm["min_connected_rc_m"])
            rhos.append(gm["spectral_gap_rho"])

            pw = _evaluate_strategy_on_field(
                gf, strat, uav_pos, base_config, num_trials=num_trials, rng=rng_g, use_exact_spherical=False
            )
            ex = _evaluate_strategy_on_field(
                gf, strat, uav_pos, base_config, num_trials=num_trials, rng=rng_g, use_exact_spherical=True
            )
            pw_pos_sq.append(pw["pos_rmse_m"] ** 2)
            pw_doa_sq.append(pw["doa_rmse_deg"] ** 2)
            pw_etas.append(pw["eta"])
            pw_xl_lins.append(10.0 ** (pw["xl_gain_db"] / 10.0))

            ex_pos_sq.append(ex["pos_rmse_m"] ** 2)
            ex_doa_sq.append(ex["doa_rmse_deg"] ** 2)
            ex_etas.append(ex["eta"])
            ex_xl_lins.append(10.0 ** (ex["xl_gain_db"] / 10.0))

        strategy_rows.append(
            {
                "strategy": strat,
                "doa_rmse_pw_deg": float(np.sqrt(np.mean(pw_doa_sq))),
                "pos_rmse_pw_m": float(np.sqrt(np.mean(pw_pos_sq))),
                "xl_gain_pw_db": float(10.0 * np.log10(max(float(np.mean(pw_xl_lins)), 1e-6))),
                "eta_pw": float(np.mean(pw_etas)),
                "doa_rmse_exact_deg": float(np.sqrt(np.mean(ex_doa_sq))),
                "pos_rmse_exact_m": float(np.sqrt(np.mean(ex_pos_sq))),
                "xl_gain_exact_db": float(10.0 * np.log10(max(float(np.mean(ex_xl_lins)), 1e-6))),
                "eta_exact": float(np.mean(ex_etas)),
                "mean_centroid_offset_m": float(np.mean(cen_offs)),
                "mean_max_star_dist_m": float(np.mean(max_stars)),
                "total_star_energy_m2": float(np.mean(star_energies)),
                "mean_inter_master_dist_m": float(np.mean(inter_dists)),
                "min_connected_rc_m": float(np.mean(min_rcs)),
                "spectral_gap_rho": float(np.mean(rhos)),
            }
        )

    # VHF Exact Spherical-Wave comparison across key strategies
    vhf_freqs = (30.0, 80.0, 150.0, 200.0, 300.0)
    vhf_strats = ("current_edge", "centroid_nearest", "minimax_radius", "virtual_centroid")
    vhf_rows = []
    rng_vhf = np.random.default_rng(base_config.seed + 9700)
    for fc_mhz in vhf_freqs:
        lam = SPEED_OF_LIGHT / (fc_mhz * 1.0e6)
        step = 0.75 if fc_mhz >= 250.0 else 1.0
        for strat in vhf_strats:
            ex_pos_sq = []
            ex_xl_lins = []
            ex_etas = []
            for gf in geom_fields[:2]:
                gf_lam = BuoyFieldModel(
                    subarrays=gf.subarrays,
                    wavelength=lam,
                    drift_model=StaticDriftModel(),
                    calibration=StaticInitialCalibration(gf.subarrays),
                )
                ex = _evaluate_strategy_on_field(
                    gf_lam,
                    strat,
                    uav_pos,
                    base_config,
                    num_trials=max(8, num_trials // 2),
                    rng=rng_vhf,
                    use_exact_spherical=True,
                    theta_step_deg=step,
                    phi_step_deg=step,
                )
                ex_pos_sq.append(ex["pos_rmse_m"] ** 2)
                ex_etas.append(ex["eta"])
                ex_xl_lins.append(10.0 ** (ex["xl_gain_db"] / 10.0))
            vhf_rows.append(
                {
                    "freq_mhz": float(fc_mhz),
                    "strategy": strat,
                    "pos_rmse_exact_m": float(np.sqrt(np.mean(ex_pos_sq))),
                    "xl_gain_exact_db": float(10.0 * np.log10(max(float(np.mean(ex_xl_lins)), 1e-6))),
                    "eta_exact": float(np.mean(ex_etas)),
                }
            )

    # Eddy rigid-rotation holdover sweep (0..15 deg around subarray centroid)
    rot_angles_deg = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0)
    rot_strats = ("current_edge", "centroid_nearest", "minimax_radius", "max_inter_baseline")
    rot_rows = []
    grid_cache = MusicGridCache()
    for strat in rot_strats:
        elected_field, topo_s, _ = re_elect_subarray_masters(
            default_field, strategy=strat, comm_radius_m=base_config.comm_radius_m
        )
        known_rels = [elected_field.known_rel_positions(k, 0, 0.0) for k in range(elected_field.num_subarrays)]
        known_masters = np.vstack(
            [elected_field.known_master_position(k, 0, 0.0) for k in range(elected_field.num_subarrays)]
        )
        for ang_deg in rot_angles_deg:
            ang_rad = float(np.deg2rad(ang_deg))
            rng_rot = np.random.default_rng(base_config.seed + 9800 + int(ang_deg))
            pos_sq = []
            xl_lins = []
            for _ in range(10):
                u_hats = np.empty((elected_field.num_subarrays, 3), dtype=float)
                true_all = []
                for k, sa in enumerate(elected_field.subarrays):
                    cen = np.mean(sa.initial_positions, axis=0)
                    rot_pos = _rotate_xy_around_point(sa.initial_positions, cen, ang_rad)
                    true_all.append(rot_pos)
                    snap = generate_exact_spherical_snapshots(
                        true_positions=rot_pos,
                        uav_pos=uav_pos,
                        wavelength=elected_field.wavelength,
                        num_snapshots=base_config.num_snapshots,
                        snr_db=base_config.snr_db,
                        rng=rng_rot,
                        snr_mode=base_config.snr_mode,
                        signal_power=base_config.signal_power,
                    )
                    est = estimate_doa_2d_music(
                        Y_k=snap["Y"],
                        known_rel_positions=known_rels[k],
                        wavelength=elected_field.wavelength,
                        grid_cache=grid_cache,
                        theta_step_deg=1.0,
                        phi_step_deg=1.0,
                        refine=True,
                        top_k_peaks=5,
                    )
                    u_hats[k] = est.u_hat
                cons = run_distributed_consensus(
                    u_hats=u_hats,
                    known_master_positions=known_masters,
                    mh_weights=topo_s.mh_weights,
                    num_iterations=base_config.consensus_iterations,
                    record_history=False,
                )
                p_hat = np.mean(cons.pos_estimates, axis=0)
                pos_sq.append(float(np.sum((p_hat - uav_pos) ** 2)))

                # XL-MIMO focusing gain against rotated physical buoys
                pos_true_all = np.vstack(true_all)
                pos_known_all = np.vstack([sa.initial_positions for sa in elected_field.subarrays])
                k0 = 2.0 * np.pi / elected_field.wavelength
                r_est = np.linalg.norm(p_hat[None, :] - pos_known_all, axis=1)
                r_true = np.linalg.norm(uav_pos[None, :] - pos_true_all, axis=1)
                eta = float(np.abs(np.mean(np.exp(1j * k0 * (r_est - r_true)))) ** 2)
                xl_lins.append(pos_true_all.shape[0] * eta)

            rot_rows.append(
                {
                    "strategy": strat,
                    "rotation_deg": float(ang_deg),
                    "pos_rmse_m": float(np.sqrt(np.mean(pos_sq))),
                    "xl_gain_db": float(10.0 * np.log10(max(float(np.mean(xl_lins)), 1e-6))),
                }
            )

    return {
        "uav_eval_pos": uav_pos,
        "default_field": default_field,
        "default_elected_indices": default_elected,
        "strategy_rows": strategy_rows,
        "vhf_rows": vhf_rows,
        "rotation_rows": rot_rows,
    }
