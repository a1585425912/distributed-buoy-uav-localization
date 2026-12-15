"""Intra-subarray Master-Slave broadcast phase and frequency synchronization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .geometry import wrap_angle


@dataclass(frozen=True)
class OscillatorState:
    """Free-running local oscillator state for each buoy in a subarray."""

    cfo_hz: np.ndarray  # (M,)
    init_phase_rad: np.ndarray  # (M,)
    phase_noise_std_rad_sqrt_s: float = 0.0


@dataclass(frozen=True)
class SyncConfig:
    """Physical and timing configuration for Master-Slave broadcast synchronization."""

    carrier_freq_hz: float = 150.0e6
    fs_sync_hz: float = 20.0e3
    num_sync_samples: int = 128
    guard_gap_s: float = 1.0e-3
    fs_listen_hz: float = 20.0e3
    num_listen_snapshots: int = 200
    cfo_std_hz: float = 150.0
    phase_noise_std_rad_sqrt_s: float = 0.0
    lr_max_lag: int = 8
    sync_rician_k_db: float = np.inf

    @property
    def wavelength_m(self) -> float:
        return 3.0e8 / float(self.carrier_freq_hz)

    @property
    def t_sync_s(self) -> float:
        return float(self.num_sync_samples) / float(self.fs_sync_hz)


@dataclass
class SubarraySyncResult:
    """Result of Master-Slave broadcast synchronization across a buoy subarray."""

    master_index: int
    tree_parents: np.ndarray
    hop_depths: np.ndarray
    parent_distances_m: np.ndarray
    cfo_est_hz: np.ndarray
    phase0_est_rad: np.ndarray
    cfo_err_hz: np.ndarray
    phase_err_listen_mid_rad: np.ndarray
    listen_times_s: np.ndarray
    combining_efficiency_curve: np.ndarray
    w_listen: np.ndarray | None = None


def build_subarray_neighbor_graph(
    offsets: np.ndarray, comm_range_m: float | None = None
) -> dict:
    """Elect subarray master (centroid-closest) and build 1-hop star or multi-hop BFS tree."""
    num_nodes = offsets.shape[0]
    diff = offsets[:, None, :] - offsets[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)

    master_idx = int(np.argmin(np.linalg.norm(offsets, axis=-1)))
    parents = np.full(num_nodes, -1, dtype=int)
    hop_depths = np.full(num_nodes, -1, dtype=int)
    parent_dists = np.zeros(num_nodes, dtype=float)
    hop_depths[master_idx] = 0

    if comm_range_m is None:
        neighbor_lists = [
            [j for j in range(num_nodes) if j != i] for i in range(num_nodes)
        ]
        for m in range(num_nodes):
            if m != master_idx:
                parents[m] = master_idx
                hop_depths[m] = 1
                parent_dists[m] = float(dist_mat[master_idx, m])
    else:
        neighbor_lists = []
        for i in range(num_nodes):
            nbrs = [
                j
                for j in range(num_nodes)
                if j != i and dist_mat[i, j] <= float(comm_range_m) + 1e-9
            ]
            # Sort neighbors by distance so BFS tie-breaking prefers closest links
            nbrs.sort(key=lambda j: float(dist_mat[i, j]))
            neighbor_lists.append(nbrs)

        queue: deque[int] = deque([master_idx])
        while queue:
            curr = queue.popleft()
            for nbr in neighbor_lists[curr]:
                if hop_depths[nbr] == -1:
                    hop_depths[nbr] = hop_depths[curr] + 1
                    parents[nbr] = curr
                    parent_dists[nbr] = float(dist_mat[curr, nbr])
                    queue.append(nbr)
                elif hop_depths[nbr] == hop_depths[curr] + 1:
                    # Prefer closer parent within the same hop depth
                    if float(dist_mat[curr, nbr]) < parent_dists[nbr]:
                        parents[nbr] = curr
                        parent_dists[nbr] = float(dist_mat[curr, nbr])

        if np.any(hop_depths < 0):
            unreachable = np.where(hop_depths < 0)[0].tolist()
            raise ValueError(
                f"Subarray neighbor graph disconnected with comm_range_m={comm_range_m}: "
                f"unreachable nodes {unreachable}"
            )

    return {
        "master_index": master_idx,
        "dist_matrix": dist_mat,
        "neighbor_lists": neighbor_lists,
        "tree_parents": parents,
        "hop_depths": hop_depths,
        "parent_distances_m": parent_dists,
        "max_hop": int(np.max(hop_depths)),
    }


def sample_oscillator_states(
    num_nodes: int,
    cfo_std_hz: float,
    rng: np.random.Generator | None = None,
    phase_noise_std_rad_sqrt_s: float = 0.0,
) -> OscillatorState:
    """Sample independent CFO and initial LO phase per buoy."""
    if rng is None:
        rng = np.random.default_rng()
    cfo_hz = rng.normal(0.0, float(cfo_std_hz), size=num_nodes) if cfo_std_hz > 0 else np.zeros(num_nodes)
    init_phase = rng.uniform(-np.pi, np.pi, size=num_nodes)
    return OscillatorState(
        cfo_hz=cfo_hz,
        init_phase_rad=init_phase,
        phase_noise_std_rad_sqrt_s=float(phase_noise_std_rad_sqrt_s),
    )


def estimate_cfo_phase_phase_only(
    z: np.ndarray, t_sync: np.ndarray
) -> tuple[float, float]:
    """Phase-only reference beacon estimator (assumes zero CFO)."""
    del t_sync
    return 0.0, float(np.angle(np.sum(z)))


def estimate_cfo_phase_lr(
    z: np.ndarray, t_sync: np.ndarray, max_lag: int = 8
) -> tuple[float, float]:
    """Luise-Reggiannini multi-lag autocorrelation CFO + phase estimator."""
    t_s = float(t_sync[1] - t_sync[0])
    m_lag = min(int(max_lag), max(1, len(z) // 2))
    r_sum = 0.0 + 0.0j
    for k in range(1, m_lag + 1):
        r_sum += np.mean(z[k:] * np.conj(z[:-k]))
    cfo_hat = float(np.angle(r_sum) / (np.pi * float(m_lag + 1) * t_s))
    de_rot = z * np.exp(-1j * 2.0 * np.pi * cfo_hat * t_sync)
    phase0_hat = float(np.angle(np.sum(de_rot)))
    return cfo_hat, phase0_hat


def estimate_cfo_phase_ml(
    z: np.ndarray, t_sync: np.ndarray, fft_pad_factor: int = 16
) -> tuple[float, float]:
    """Periodogram FFT + continuous 1D bounded refinement ML CFO & phase estimator."""
    num_s = len(z)
    t_s = float(t_sync[1] - t_sync[0])
    n_fft = 1 << int(np.ceil(np.log2(max(num_s * int(fft_pad_factor), 64))))
    spectrum = np.abs(np.fft.fft(z, n=n_fft))
    freqs = np.fft.fftfreq(n_fft, d=t_s)
    best_idx = int(np.argmax(spectrum))
    f_coarse = float(freqs[best_idx])
    df_bin = 1.0 / (float(n_fft) * t_s)

    # Search +/- 2 DFT bins around FFT peak for exact continuous maximum
    two_pi_t = 2.0 * np.pi * t_sync

    def neg_corr(f: float) -> float:
        return -float(np.abs(np.sum(z * np.exp(-1j * f * two_pi_t))))

    res = minimize_scalar(
        neg_corr,
        bounds=(f_coarse - 2.0 * df_bin, f_coarse + 2.0 * df_bin),
        method="bounded",
        options={"xatol": 1e-6},
    )
    cfo_hat = float(res.x)
    phase0_hat = float(np.angle(np.sum(z * np.exp(-1j * cfo_hat * two_pi_t))))
    return cfo_hat, phase0_hat


def compute_sync_crlb(
    sync_cfg: SyncConfig, sync_snr_db: float, max_hop: int = 1
) -> dict:
    """Compute Rife-Boorstyn CFO CRLB and extrapolated listening-midpoint phase CRLB."""
    gamma = 10.0 ** (float(sync_snr_db) / 10.0)
    num_l = float(sync_cfg.num_sync_samples)
    t_s = 1.0 / float(sync_cfg.fs_sync_hz)

    var_f = 6.0 / (((2.0 * np.pi) ** 2) * (t_s ** 2) * gamma * num_l * (num_l ** 2 - 1.0))
    t_center = 0.5 * (num_l - 1.0) * t_s
    var_phi_center = 1.0 / (2.0 * num_l * gamma)
    var_phi0 = (2.0 * num_l - 1.0) / (gamma * num_l * (num_l + 1.0))

    t_listen_start = float(max_hop) * sync_cfg.t_sync_s + float(sync_cfg.guard_gap_s)
    t_mid = t_listen_start + 0.5 * float(sync_cfg.num_listen_snapshots - 1) / float(
        sync_cfg.fs_listen_hz
    )
    var_phi_mid = var_phi_center + ((2.0 * np.pi) ** 2) * ((t_mid - t_center) ** 2) * var_f

    return {
        "cfo_rmse_hz": float(np.sqrt(var_f)),
        "phase0_rmse_deg": float(np.rad2deg(np.sqrt(var_phi0))),
        "phase_mid_rmse_deg": float(np.rad2deg(np.sqrt(var_phi_mid))),
        "t_mid_s": float(t_mid),
    }


def _simulate_wiener_phase_walk(
    num_nodes: int,
    times: np.ndarray,
    sigma_rad_sqrt_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate independent Wiener LO phase noise on sorted timestamps (num_nodes, len(times))."""
    if sigma_rad_sqrt_s <= 0.0 or len(times) == 0:
        return np.zeros((num_nodes, len(times)), dtype=float)
    w = np.zeros((num_nodes, len(times)), dtype=float)
    dts = np.diff(times)
    # Handle zero-dt points safely
    stds = sigma_rad_sqrt_s * np.sqrt(np.maximum(dts, 0.0))
    increments = rng.normal(0.0, 1.0, size=(num_nodes, len(dts))) * stds[None, :]
    w[:, 1:] = np.cumsum(increments, axis=1)
    return w


def simulate_subarray_master_slave_sync(
    offsets: np.ndarray,
    osc_state: OscillatorState,
    sync_cfg: SyncConfig,
    sync_snr_db: float,
    method: str = "ml",
    comm_range_m: float | None = None,
    dist_err_std_m: float = 0.0,
    rng: np.random.Generator | None = None,
    listen_times_override: np.ndarray | None = None,
) -> SubarraySyncResult:
    """Simulate intra-subarray Master-Slave broadcast CFO and phase synchronization."""
    if rng is None:
        rng = np.random.default_rng()

    num_nodes = offsets.shape[0]
    tree = build_subarray_neighbor_graph(offsets, comm_range_m=comm_range_m)
    master_idx = tree["master_index"]
    parents = tree["tree_parents"]
    hop_depths = tree["hop_depths"]
    parent_dists = tree["parent_distances_m"]
    max_hop = max(1, tree["max_hop"])

    t_s = 1.0 / float(sync_cfg.fs_sync_hz)
    num_l = int(sync_cfg.num_sync_samples)
    t_sync_slots = [
        slot * sync_cfg.t_sync_s + np.arange(num_l, dtype=float) * t_s
        for slot in range(max_hop)
    ]

    if listen_times_override is None:
        t_listen_start = float(max_hop) * sync_cfg.t_sync_s + float(sync_cfg.guard_gap_s)
        listen_times = t_listen_start + np.arange(sync_cfg.num_listen_snapshots, dtype=float) / float(
            sync_cfg.fs_listen_hz
        )
    else:
        listen_times = np.asarray(listen_times_override, dtype=float)

    # Build unified sorted timeline for continuous Wiener phase walk if enabled
    all_segments = t_sync_slots + [listen_times]
    all_t = np.concatenate(all_segments)
    w_all = _simulate_wiener_phase_walk(
        num_nodes, all_t, osc_state.phase_noise_std_rad_sqrt_s, rng
    )
    slot_w: list[np.ndarray] = []
    cursor = 0
    for seg in t_sync_slots:
        slot_w.append(w_all[:, cursor : cursor + len(seg)])
        cursor += len(seg)
    w_listen = w_all[:, cursor : cursor + len(listen_times)]

    cfo_est = np.zeros(num_nodes, dtype=float)
    phase0_est = np.zeros(num_nodes, dtype=float)

    k0 = 2.0 * np.pi / sync_cfg.wavelength_m
    if np.isinf(sync_snr_db):
        noise_std = 0.0
    else:
        sigma_v2 = 10.0 ** (-float(sync_snr_db) / 10.0)
        noise_std = np.sqrt(sigma_v2 / 2.0)

    # Known reference beacon (despreading removes s_ref cleanly)
    for hop in range(1, max_hop + 1):
        slot_idx = hop - 1
        t_slot = t_sync_slots[slot_idx]
        w_slot = slot_w[slot_idx]
        nodes_at_hop = np.where(hop_depths == hop)[0]

        for m in nodes_at_hop:
            p = int(parents[m])
            d_true = float(parent_dists[m])
            dist_err = float(rng.normal(0.0, dist_err_std_m)) if dist_err_std_m > 0.0 else 0.0
            d_known = d_true + dist_err

            # Parent p transmits with its own LO + its estimated pre-compensation
            theta_tx_p = (
                2.0 * np.pi * (osc_state.cfo_hz[p] + cfo_est[p]) * t_slot
                + (osc_state.init_phase_rad[p] + phase0_est[p])
                + w_slot[p]
            )
            theta_lo_m = (
                2.0 * np.pi * osc_state.cfo_hz[m] * t_slot
                + osc_state.init_phase_rad[m]
                + w_slot[m]
            )

            # Sea-surface sync channel (LoS or Rician) with known-distance compensation
            if np.isinf(sync_cfg.sync_rician_k_db):
                h_eff = np.exp(1j * k0 * (d_known - d_true))
            else:
                k_lin = 10.0 ** (float(sync_cfg.sync_rician_k_db) / 10.0)
                g = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
                h_los_link = np.exp(-1j * k0 * d_true)
                h_link = np.sqrt(k_lin / (k_lin + 1.0)) * h_los_link + np.sqrt(
                    1.0 / (k_lin + 1.0)
                ) * g
                h_eff = h_link * np.exp(1j * k0 * d_known)

            if noise_std > 0.0:
                v = noise_std * (
                    rng.standard_normal(num_l) + 1j * rng.standard_normal(num_l)
                )
            else:
                v = np.zeros(num_l, dtype=complex)

            z_m = h_eff * np.exp(1j * (theta_tx_p - theta_lo_m)) + v

            if method == "none":
                f_hat, phi_hat = 0.0, 0.0
            elif method == "phase_only":
                f_hat, phi_hat = estimate_cfo_phase_phase_only(z_m, t_slot)
            elif method == "lr":
                f_hat, phi_hat = estimate_cfo_phase_lr(
                    z_m, t_slot, max_lag=sync_cfg.lr_max_lag
                )
            elif method == "ml":
                f_hat, phi_hat = estimate_cfo_phase_ml(z_m, t_slot)
            else:
                raise ValueError(f"Unsupported sync method: {method!r}")

            cfo_est[m] = f_hat
            phase0_est[m] = phi_hat

    # Residual errors relative to master at listening midpoint and combining efficiency curve
    true_rel_cfo = osc_state.cfo_hz[master_idx] - osc_state.cfo_hz
    true_rel_phase0 = osc_state.init_phase_rad[master_idx] - osc_state.init_phase_rad
    cfo_err = true_rel_cfo - cfo_est
    phase0_err = wrap_angle(true_rel_phase0 - phase0_est)

    # Exact post-compensation residual phase error over listen_times relative to master
    rel_w_listen = w_listen - w_listen[master_idx : master_idx + 1, :]
    res_phase_curve = (
        2.0 * np.pi * cfo_err[:, None] * listen_times[None, :]
        + phase0_err[:, None]
        - rel_w_listen
    )
    eff_curve = np.abs(np.mean(np.exp(1j * res_phase_curve), axis=0)) ** 2

    mid_idx = len(listen_times) // 2
    phase_err_mid = wrap_angle(res_phase_curve[:, mid_idx])

    return SubarraySyncResult(
        master_index=master_idx,
        tree_parents=parents,
        hop_depths=hop_depths,
        parent_distances_m=parent_dists,
        cfo_est_hz=cfo_est,
        phase0_est_rad=phase0_est,
        cfo_err_hz=cfo_err,
        phase_err_listen_mid_rad=phase_err_mid,
        listen_times_s=listen_times,
        combining_efficiency_curve=eff_curve,
        w_listen=w_listen,
    )


def apply_sync_to_uav_snapshots(
    h_sub: np.ndarray,
    uav_snr_db: float,
    osc_state: OscillatorState,
    sync_res: SubarraySyncResult,
    sync_cfg: SyncConfig,
    rng: np.random.Generator | None = None,
    modulation: str = "qpsk",
    s_uav: np.ndarray | None = None,
) -> dict:
    """Simulate single-antenna UAV listening with free-running LOs and apply sync compensation."""
    if rng is None:
        rng = np.random.default_rng()

    num_nodes = h_sub.shape[0]
    t_listen = sync_res.listen_times_s
    num_snap = len(t_listen)

    if s_uav is None:
        if modulation == "qpsk":
            s_re = rng.choice([-1.0, 1.0], size=num_snap)
            s_im = rng.choice([-1.0, 1.0], size=num_snap)
            s_uav = (s_re + 1j * s_im) / np.sqrt(2.0)
        elif modulation == "gaussian":
            s_uav = (
                rng.standard_normal(num_snap) + 1j * rng.standard_normal(num_snap)
            ) / np.sqrt(2.0)
        else:
            raise ValueError(f"Unsupported modulation: {modulation!r}")

    if sync_res.w_listen is not None and sync_res.w_listen.shape == (num_nodes, num_snap):
        w_listen = sync_res.w_listen
    else:
        w_listen = _simulate_wiener_phase_walk(
            num_nodes, t_listen, osc_state.phase_noise_std_rad_sqrt_s, rng
        )
    lo_phase = (
        2.0 * np.pi * osc_state.cfo_hz[:, None] * t_listen[None, :]
        + osc_state.init_phase_rad[:, None]
        + w_listen
    )

    sigma_n2 = 10.0 ** (-float(uav_snr_db) / 10.0)
    noise_std = np.sqrt(sigma_n2 / 2.0)
    noise = noise_std * (
        rng.standard_normal((num_nodes, num_snap))
        + 1j * rng.standard_normal((num_nodes, num_snap))
    )

    y_raw = (h_sub[:, None] * s_uav[None, :]) * np.exp(-1j * lo_phase) + noise
    comp_phase = (
        2.0 * np.pi * sync_res.cfo_est_hz[:, None] * t_listen[None, :]
        + sync_res.phase0_est_rad[:, None]
    )
    y_synced = y_raw * np.exp(-1j * comp_phase)

    return {
        "Y_raw": y_raw,
        "Y_synced": y_synced,
        "s_uav": s_uav,
        "sigma_n2": float(sigma_n2),
    }
