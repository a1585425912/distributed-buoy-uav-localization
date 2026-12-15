"""Sensitivity analyses (VHF band, K/M/N scaling) and buoy-drift impact studies."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from .config import SPEED_OF_LIGHT, SimulationConfig
from .consensus import run_distributed_consensus
from .geometry import (
    BuoyCalibrationInterface,
    BuoyFieldModel,
    ConstantVelocityUAV,
    LinearDriftModel,
    OracleCalibration,
    StaticDriftModel,
    StaticInitialCalibration,
    angular_error_rad,
    build_initial_subarrays,
    unit_vector_from_theta_phi,
)
from .music import MusicGridCache, estimate_doa_2d_music
from .signal_model import farfield_steering_vector, generate_subarray_snapshots
from .simulator import TrajectoryResult, build_stage1_system, run_trajectory_simulation
from .topology import NetworkTopology, build_network_topology


class AnchorOnlyCalibration(BuoyCalibrationInterface):
    """Interface 3 updated (true master anchor), Interface 2 stale (initial rel_positions)."""

    def __init__(self, field: BuoyFieldModel) -> None:
        self._field = field
        self._rel0 = tuple(sa.initial_rel_positions.copy() for sa in field.subarrays)

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._rel0[subarray_idx].copy()

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._field.true_master_position(subarray_idx, frame_idx, dt)


class RelOnlyCalibration(BuoyCalibrationInterface):
    """Interface 2 updated (true rel_positions), Interface 3 stale (initial master anchor)."""

    def __init__(self, field: BuoyFieldModel) -> None:
        self._field = field
        self._master0 = tuple(sa.initial_positions[0].copy() for sa in field.subarrays)

    def known_rel_positions(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._field.true_rel_positions(subarray_idx, frame_idx, dt)

    def known_master_position(self, subarray_idx: int, frame_idx: int, dt: float) -> np.ndarray:
        return self._master0[subarray_idx].copy()


def _make_master_positions(base_config: SimulationConfig, num_subarrays: int) -> tuple[tuple[float, float, float], ...]:
    """Generate K well-conditioned master positions inside the sea domain with connected G_s."""
    if num_subarrays == len(base_config.master_positions_m):
        return base_config.master_positions_m
    if num_subarrays == 2:
        return ((-180.0, -100.0, 0.0), (180.0, 100.0, 0.0))
    radius = 225.0
    angles = np.linspace(0.0, 2.0 * np.pi, num_subarrays, endpoint=False) + 0.25 * np.pi
    return tuple(
        (float(radius * np.cos(ang)), float(radius * np.sin(ang)), 0.0) for ang in angles
    )


def build_custom_system(
    base_config: SimulationConfig,
    num_subarrays: int,
    elements_per_subarray: int,
    carrier_freq_hz: float | None = None,
    seed: int | None = None,
) -> tuple[BuoyFieldModel, NetworkTopology, ConstantVelocityUAV]:
    """Build a custom (K, M) system with optional carrier frequency override."""
    use_seed = base_config.seed if seed is None else int(seed)
    rng = np.random.default_rng(use_seed)
    masters = _make_master_positions(base_config, num_subarrays)

    # Keep physical layout generation decoupled from low-VHF lambda/2 constraint
    nominal_wavelength = base_config.wavelength
    subarrays = build_initial_subarrays(
        master_positions=masters,
        elements_per_subarray=elements_per_subarray,
        wavelength=nominal_wavelength,
        min_spacing_m=base_config.min_element_spacing_m,
        aperture_min_m=base_config.aperture_min_m,
        aperture_max_m=base_config.aperture_max_m,
        rng=rng,
    )
    topology = build_network_topology(subarrays, comm_radius_m=base_config.comm_radius_m)

    target_fc = float(base_config.carrier_freq_hz if carrier_freq_hz is None else carrier_freq_hz)
    target_wavelength = SPEED_OF_LIGHT / target_fc
    field = BuoyFieldModel(
        subarrays=subarrays,
        wavelength=target_wavelength,
        drift_model=StaticDriftModel(),
        calibration=StaticInitialCalibration(subarrays),
    )
    uav_model = ConstantVelocityUAV(
        initial_pos=base_config.uav_initial_pos_m,
        velocity=base_config.uav_velocity_mps,
    )
    return field, topology, uav_model


def generate_exact_spherical_snapshots(
    true_positions: np.ndarray,
    uav_pos: np.ndarray,
    wavelength: float,
    num_snapshots: int,
    snr_db: float,
    rng: np.random.Generator,
    snr_mode: str = "fixed_snr",
    signal_power: float = 1.0,
    path_loss_ref_range_m: float = 250.0,
) -> dict:
    """Generate snapshots using exact spherical-wave ranges ||p_u - p_{k,m}||_2."""
    m_k = true_positions.shape[0]
    ranges_elem = np.linalg.norm(uav_pos[None, :] - true_positions, axis=1)
    r_master = float(ranges_elem[0])
    k0 = 2.0 * np.pi / float(wavelength)
    # Exact spherical-wave relative phase (matches far-field +j k0 Delta p^T u as R -> inf)
    a_exact = np.exp(-1j * k0 * (ranges_elem - r_master))

    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    sigma_s2 = float(signal_power)
    phase_k = float(rng.uniform(0.0, 2.0 * np.pi))
    if snr_mode == "fixed_snr":
        alpha_mag = 1.0
    elif snr_mode == "path_loss":
        alpha_mag = float(path_loss_ref_range_m) / max(r_master, 1e-3)
    else:
        raise ValueError(f"Unsupported snr_mode: {snr_mode}")

    alpha_k = alpha_mag * np.exp(1j * phase_k)
    sigma_n2 = sigma_s2 / snr_linear

    std_s = np.sqrt(sigma_s2 / 2.0)
    s = rng.normal(0.0, std_s, size=(num_snapshots,)) + 1j * rng.normal(0.0, std_s, size=(num_snapshots,))
    std_n = np.sqrt(sigma_n2 / 2.0)
    noise = rng.normal(0.0, std_n, size=(m_k, num_snapshots)) + 1j * rng.normal(
        0.0, std_n, size=(m_k, num_snapshots)
    )
    Y = alpha_k * np.outer(a_exact, s) + noise
    return {
        "Y": Y,
        "alpha": complex(alpha_k),
        "sigma_s2": sigma_s2,
        "sigma_n2": sigma_n2,
        "steering_exact": a_exact,
    }


def compute_psl_and_hpbw(rel_angles_deg: np.ndarray, pattern_db: np.ndarray) -> tuple[float, float]:
    """Compute peak sidelobe level (dB) outside mainlobe and 3-dB beamwidth (deg)."""
    peak_idx = int(np.argmax(pattern_db))
    peak_val = float(pattern_db[peak_idx])
    above_3db = pattern_db >= (peak_val - 3.0)
    left = peak_idx
    while left > 0 and above_3db[left - 1]:
        left -= 1
    right = peak_idx
    while right < len(pattern_db) - 1 and above_3db[right + 1]:
        right += 1
    hpbw = float(rel_angles_deg[right] - rel_angles_deg[left])

    null_left = peak_idx
    while null_left > 0 and pattern_db[null_left - 1] <= pattern_db[null_left]:
        null_left -= 1
    null_right = peak_idx
    while null_right < len(pattern_db) - 1 and pattern_db[null_right + 1] <= pattern_db[null_right]:
        null_right += 1

    sidelobe_vals = np.concatenate(
        [pattern_db[: max(0, null_left)], pattern_db[min(len(pattern_db), null_right + 1) :]]
    )
    psl_db = float(np.max(sidelobe_vals) - peak_val) if len(sidelobe_vals) > 0 else -35.0
    return psl_db, hpbw


def compute_subarray_beampattern_metrics(
    field: BuoyFieldModel,
    uav_pos: np.ndarray,
    frame_idx: int = 0,
    dt: float = 0.0,
) -> tuple[float, float]:
    """Compute mean azimuth HPBW (deg) and mean azimuth PSL (dB) across K subarrays."""
    dphi_deg = np.arange(-180.0, 180.0 + 1e-9, 0.5)
    hpbws = []
    psls = []
    for k in range(field.num_subarrays):
        th_k, ph_k, u_k, _ = field.true_doa(k, uav_pos, frame_idx, dt)
        rel = field.known_rel_positions(k, frame_idx, dt)
        m_k = rel.shape[0]
        w_k = farfield_steering_vector(rel, u_k, field.wavelength)
        phi_scan = ph_k + np.deg2rad(dphi_deg)
        u_scan = unit_vector_from_theta_phi(np.full_like(phi_scan, th_k), phi_scan)
        a_scan = farfield_steering_vector(rel, u_scan, field.wavelength)
        pat_db = 10.0 * np.log10(np.maximum(np.abs((w_k.conj() @ a_scan) / m_k) ** 2, 1e-6))
        psl, hpbw = compute_psl_and_hpbw(dphi_deg, pat_db)
        psls.append(psl)
        hpbws.append(hpbw)
    return float(np.mean(hpbws)), float(np.mean(psls))


def _evaluate_static_point(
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
    """Evaluate Monte Carlo DOA and 3D localization RMSE for a fixed (field, topology, uav_pos)."""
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

    doa_sq = []
    dist_sq = []
    cen_sq = []
    iters_1e4 = []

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
            doa_sq.append(float(np.rad2deg(angular_error_rad(true_us[k], est.u_hat))) ** 2)

        cons = run_distributed_consensus(
            u_hats=u_hats,
            known_master_positions=known_masters,
            mh_weights=topology.mh_weights,
            num_iterations=tc,
            record_history=True,
        )
        dist_sq.extend(np.sum((cons.pos_estimates - uav_pos[None, :]) ** 2, axis=1).tolist())
        cen_sq.append(float(np.sum((cons.pos_centralized - uav_pos) ** 2)))
        gaps = cons.history.pos_gap_to_central
        below = np.flatnonzero(np.isfinite(gaps) & (gaps < 1e-4))
        iters_1e4.append(int(below[0]) if len(below) > 0 else tc)

    return {
        "doa_rmse_deg": float(np.sqrt(np.mean(doa_sq))),
        "dist_pos_rmse_m": float(np.sqrt(np.mean(dist_sq))),
        "centralized_pos_rmse_m": float(np.sqrt(np.mean(cen_sq))),
        "iters_to_1e4_m": float(np.mean(iters_1e4)),
    }


def run_vhf_frequency_sweep(
    base_config: SimulationConfig,
    freqs_mhz: Sequence[float] = (30.0, 50.0, 80.0, 100.0, 150.0, 200.0, 250.0, 300.0),
    num_trials: int = 15,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Sweep across the full VHF band (30-300 MHz) keeping physical buoy positions fixed."""
    base_field, topology, uav_model = build_stage1_system(base_config)
    mid_frame = base_config.num_frames // 2
    uav_pos = uav_model.position(mid_frame, base_config.frame_interval_s)
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 6100)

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
        pw_res = _evaluate_static_point(
            field=field_f,
            topology=topology,
            uav_pos=uav_pos,
            config=base_config,
            num_trials=num_trials,
            rng=rng,
            theta_step_deg=step,
            phi_step_deg=step,
            top_k_peaks=5,
            use_exact_spherical=False,
        )
        ex_res = _evaluate_static_point(
            field=field_f,
            topology=topology,
            uav_pos=uav_pos,
            config=base_config,
            num_trials=num_trials,
            rng=rng,
            theta_step_deg=step,
            phi_step_deg=step,
            top_k_peaks=5,
            use_exact_spherical=True,
        )
        mean_hpbw, mean_psl = compute_subarray_beampattern_metrics(field_f, uav_pos)
        ff = field_f.check_far_field(uav_pos, 0, 0.0)
        apertures = [sa.aperture_m for sa in field_f.subarrays]
        min_spacings = [sa.min_spacing_m for sa in field_f.subarrays]

        rows.append(
            {
                "freq_mhz": float(fc_mhz),
                "wavelength_m": float(lam),
                "mean_aperture_lambda": float(np.mean(apertures) / lam),
                "min_spacing_lambda": float(np.min(min_spacings) / lam),
                "max_rayleigh_m": float(np.max(ff["rayleigh_distances_m"])),
                "min_rayleigh_ratio": float(ff["min_ratio"]),
                "doa_rmse_pw_deg": pw_res["doa_rmse_deg"],
                "pos_rmse_pw_m": pw_res["dist_pos_rmse_m"],
                "doa_rmse_exact_deg": ex_res["doa_rmse_deg"],
                "pos_rmse_exact_m": ex_res["dist_pos_rmse_m"],
                "mean_hpbw_deg": mean_hpbw,
                "mean_psl_db": mean_psl,
            }
        )
    return rows


def run_subarray_count_sweep(
    base_config: SimulationConfig,
    k_list: Sequence[int] = (2, 3, 4, 6, 8),
    fixed_m: int = 8,
    num_trials: int = 15,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Sweep subarray count K with fixed elements per subarray M."""
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 6200)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(base_config.num_frames // 2, base_config.frame_interval_s)

    rows = []
    for k_val in k_list:
        field, topology, _ = build_custom_system(
            base_config, num_subarrays=int(k_val), elements_per_subarray=int(fixed_m)
        )
        res = _evaluate_static_point(
            field=field,
            topology=topology,
            uav_pos=uav_pos,
            config=base_config,
            num_trials=num_trials,
            rng=rng,
            consensus_iters=25,
        )
        rows.append(
            {
                "K": int(k_val),
                "M": int(fixed_m),
                "N": int(k_val * fixed_m),
                "mean_degree": float(np.mean(topology.master_degrees)),
                "spectral_gap_rho": float(topology.spectral_gap_rho),
                "doa_rmse_deg": res["doa_rmse_deg"],
                "dist_pos_rmse_m": res["dist_pos_rmse_m"],
                "centralized_pos_rmse_m": res["centralized_pos_rmse_m"],
                "iters_to_1e4_m": res["iters_to_1e4_m"],
            }
        )
    return rows


def run_elements_per_subarray_sweep(
    base_config: SimulationConfig,
    m_list: Sequence[int] = (4, 6, 8, 10, 12, 16),
    fixed_k: int = 4,
    num_trials: int = 15,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Sweep elements per subarray M with fixed subarray count K."""
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 6300)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(base_config.num_frames // 2, base_config.frame_interval_s)

    rows = []
    for m_val in m_list:
        field, topology, _ = build_custom_system(
            base_config, num_subarrays=int(fixed_k), elements_per_subarray=int(m_val)
        )
        res = _evaluate_static_point(
            field=field,
            topology=topology,
            uav_pos=uav_pos,
            config=base_config,
            num_trials=num_trials,
            rng=rng,
        )
        mean_hpbw, mean_psl = compute_subarray_beampattern_metrics(field, uav_pos)
        rows.append(
            {
                "K": int(fixed_k),
                "M": int(m_val),
                "N": int(fixed_k * m_val),
                "mean_aperture_m": float(np.mean([sa.aperture_m for sa in field.subarrays])),
                "mean_min_spacing_m": float(np.mean([sa.min_spacing_m for sa in field.subarrays])),
                "doa_rmse_deg": res["doa_rmse_deg"],
                "dist_pos_rmse_m": res["dist_pos_rmse_m"],
                "centralized_pos_rmse_m": res["centralized_pos_rmse_m"],
                "mean_hpbw_deg": mean_hpbw,
                "mean_psl_db": mean_psl,
            }
        )
    return rows


def run_fixed_total_nodes_tradeoff(
    base_config: SimulationConfig,
    km_pairs_by_n: dict[int, list[tuple[int, int]]] | None = None,
    num_trials: int = 15,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Compare (K, M) splits under fixed total buoy budget N = K * M."""
    if km_pairs_by_n is None:
        km_pairs_by_n = {
            24: [(2, 12), (3, 8), (4, 6), (6, 4)],
            32: [(2, 16), (4, 8), (8, 4)],
        }
    if rng is None:
        rng = np.random.default_rng(base_config.seed + 6400)
    uav_model = ConstantVelocityUAV(base_config.uav_initial_pos_m, base_config.uav_velocity_mps)
    uav_pos = uav_model.position(base_config.num_frames // 2, base_config.frame_interval_s)

    rows = []
    for n_total, pairs in km_pairs_by_n.items():
        for k_val, m_val in pairs:
            field, topology, _ = build_custom_system(
                base_config, num_subarrays=k_val, elements_per_subarray=m_val
            )
            res = _evaluate_static_point(
                field=field,
                topology=topology,
                uav_pos=uav_pos,
                config=base_config,
                num_trials=num_trials,
                rng=rng,
                consensus_iters=25,
            )
            mean_hpbw, mean_psl = compute_subarray_beampattern_metrics(field, uav_pos)
            rows.append(
                {
                    "N": int(n_total),
                    "K": int(k_val),
                    "M": int(m_val),
                    "doa_rmse_deg": res["doa_rmse_deg"],
                    "dist_pos_rmse_m": res["dist_pos_rmse_m"],
                    "mean_hpbw_deg": mean_hpbw,
                    "mean_psl_db": mean_psl,
                    "spectral_gap_rho": float(topology.spectral_gap_rho),
                }
            )
    return rows


def _make_normalized_drift_directions(field: BuoyFieldModel, seed: int) -> list[np.ndarray]:
    """Generate unit-scale velocity direction templates combining bulk current + local shear."""
    rng = np.random.default_rng(seed)
    k_count = field.num_subarrays
    # Common ocean current direction + subarray-specific eddy + element differential drift
    bulk_dir = np.array([0.85, 0.52, 0.0], dtype=float)
    templates = []
    for k, sa in enumerate(field.subarrays):
        m_k = sa.initial_positions.shape[0]
        eddy_ang = float(rng.uniform(0.0, 2.0 * np.pi))
        eddy_dir = np.array([np.cos(eddy_ang), np.sin(eddy_ang), 0.0], dtype=float)
        sub_base = 0.65 * bulk_dir + 0.35 * eddy_dir

        elem_angs = rng.uniform(0.0, 2.0 * np.pi, size=m_k)
        elem_mags = rng.uniform(0.35, 0.65, size=m_k)
        elem_diff = np.column_stack(
            [elem_mags * np.cos(elem_angs), elem_mags * np.sin(elem_angs), np.zeros(m_k)]
        )
        v_template = sub_base[None, :] + elem_diff
        templates.append(v_template)
    return templates


def run_drift_impact_analysis(
    base_config: SimulationConfig,
    drift_speeds_mps: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5),
    ref_speed_mps: float = 0.3,
) -> dict:
    """Analyze how ocean-current buoy drift degrades Stage-1 performance & figures."""
    base_field, topology, uav_model = build_stage1_system(base_config)
    templates = _make_normalized_drift_directions(base_field, seed=base_config.seed + 7000)
    dt = float(base_config.frame_interval_s)
    last_t = base_config.num_frames - 1

    speed_results: dict[float, dict] = {}
    speed_rows: list[dict] = []

    for v_b in drift_speeds_mps:
        v_float = float(v_b)
        if v_float == 0.0:
            drift_model = StaticDriftModel()
        else:
            velocities = [tpl * v_float for tpl in templates]
            drift_model = LinearDriftModel(velocities)

        field_v = BuoyFieldModel(
            subarrays=base_field.subarrays,
            wavelength=base_field.wavelength,
            drift_model=drift_model,
            calibration=StaticInitialCalibration(base_field.subarrays),
        )
        traj_v = run_trajectory_simulation(
            config=base_config,
            field=field_v,
            topology=topology,
            uav_model=uav_model,
            rng=np.random.default_rng(base_config.seed + 1000),
            record_consensus_history=True,
        )
        intra_rms = float(
            np.sqrt(
                np.mean(
                    [
                        np.sum(field_v.intra_subarray_mismatch(k, last_t, dt)[:, :2] ** 2, axis=1)
                        for k in range(field_v.num_subarrays)
                    ]
                )
            )
        )
        anchor_rms = float(
            np.sqrt(
                np.mean(
                    [
                        np.sum(field_v.master_anchor_error(k, last_t, dt)[:2] ** 2)
                        for k in range(field_v.num_subarrays)
                    ]
                )
            )
        )
        row = {
            "drift_speed_mps": v_float,
            "dist_pos_rmse_m": traj_v.summary["dist_pos_rmse_m"],
            "dist_pos_max_m": traj_v.summary["dist_pos_max_m"],
            "doa_rmse_deg": traj_v.summary["doa_rmse_deg"],
            "doa_max_deg": traj_v.summary["doa_max_deg"],
            "final_intra_rms_m": intra_rms,
            "final_intra_rms_lambda": intra_rms / field_v.wavelength,
            "final_anchor_rms_m": anchor_rms,
        }
        speed_rows.append(row)
        speed_results[v_float] = {"field": field_v, "traj": traj_v, "row": row}

    # Ablations at ref_speed_mps
    ref_v = float(ref_speed_mps)
    ref_drift = LinearDriftModel([tpl * ref_v for tpl in templates])

    field_oracle = BuoyFieldModel(
        subarrays=base_field.subarrays,
        wavelength=base_field.wavelength,
        drift_model=ref_drift,
    )
    field_oracle.set_calibration(OracleCalibration(field_oracle))
    traj_oracle = run_trajectory_simulation(
        config=base_config,
        field=field_oracle,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(base_config.seed + 1000),
        record_consensus_history=True,
    )

    field_if2_only = BuoyFieldModel(
        subarrays=base_field.subarrays,
        wavelength=base_field.wavelength,
        drift_model=ref_drift,
    )
    field_if2_only.set_calibration(AnchorOnlyCalibration(field_if2_only))
    traj_if2_only = run_trajectory_simulation(
        config=base_config,
        field=field_if2_only,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(base_config.seed + 1000),
        record_consensus_history=True,
    )

    field_if3_only = BuoyFieldModel(
        subarrays=base_field.subarrays,
        wavelength=base_field.wavelength,
        drift_model=ref_drift,
    )
    field_if3_only.set_calibration(RelOnlyCalibration(field_if3_only))
    traj_if3_only = run_trajectory_simulation(
        config=base_config,
        field=field_if3_only,
        topology=topology,
        uav_model=uav_model,
        rng=np.random.default_rng(base_config.seed + 1000),
        record_consensus_history=True,
    )

    ablations = {
        "static": speed_results[0.0],
        "uncalibrated": speed_results[ref_v],
        "oracle": {"field": field_oracle, "traj": traj_oracle},
        "interface2_only": {"field": field_if2_only, "traj": traj_if2_only},
        "interface3_only": {"field": field_if3_only, "traj": traj_if3_only},
    }

    return {
        "config": base_config,
        "topology": topology,
        "uav_model": uav_model,
        "ref_speed_mps": ref_v,
        "speed_rows": speed_rows,
        "speed_results": speed_results,
        "ablations": ablations,
    }
