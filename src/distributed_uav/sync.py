"""Synchronization module for Stage-1 pipeline (decentralized consensus & centralized baselines)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from .geometry import BuoyFieldModel
from .topology import NetworkTopology


def wrap_angle(rad: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) into [-pi, pi)."""
    wrapped = (np.asarray(rad, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(rad) == 0:
        return float(wrapped)
    return wrapped


@dataclass(frozen=True)
class SyncPipelineConfig:
    """Configuration for TDD buoy carrier synchronization."""

    sync_mode: str = "decentralized_consensus_ml"
    fs_sync_hz: float = 20.0e3
    num_sync_samples: int = 128
    guard_gap_s: float = 0.6e-3
    proc_delay_s: float = 2.0e-3
    fs_listen_hz: float = 20.0e3
    cfo_std_hz: float = 150.0
    phase_noise_std_rad_sqrt_s: float = 0.0
    inter_master_sync_snr_db: float = 20.0
    intra_subarray_sync_snr_db: float = 25.0
    consensus_sync_iterations: int = 20
    root_subarray_idx: int = 0

    def __post_init__(self) -> None:
        valid_modes = (
            "decentralized_consensus_ml",
            "two_tier_ml",
            "intra_only_ml",
            "phase_only",
            "unsynced",
            "ideal",
        )
        if self.sync_mode not in valid_modes:
            raise ValueError(f"Unsupported sync_mode: {self.sync_mode!r}. Expected one of {valid_modes}.")
        if self.fs_sync_hz <= 0.0 or self.fs_listen_hz <= 0.0:
            raise ValueError("Sampling frequencies must be positive.")
        if self.num_sync_samples < 8:
            raise ValueError("num_sync_samples must be >= 8.")
        if self.consensus_sync_iterations < 1:
            raise ValueError("consensus_sync_iterations must be >= 1.")

    @property
    def t_sync_s(self) -> float:
        return float(self.num_sync_samples) / float(self.fs_sync_hz)


@dataclass(frozen=True)
class NetworkOscillatorState:
    """Free-running local oscillator CFO (Hz) and initial phase (rad) for K x M buoys."""

    cfo_hz: np.ndarray  # (K, M)
    init_phase_rad: np.ndarray  # (K, M)


@dataclass(frozen=True)
class SyncConsensusHistory:
    """Per-iteration convergence of decentralized CFO & phase consensus across masters."""

    iterations: np.ndarray  # (T_c + 1,)
    cfo_spread_hz: np.ndarray  # (T_c + 1,) max_{k,j} |res_cfo_k - res_cfo_j|
    phase_coherence_efficiency: np.ndarray  # (T_c + 1,) |(1/K) sum_k exp(j * res_phi_k)|^2


@dataclass(frozen=True)
class NetworkSyncResult:
    """Output of Slot-1/Slot-2b TDD synchronization across all K x M buoys."""

    sync_mode: str
    root_subarray_idx: int
    master_tree_parents: np.ndarray  # (K,)
    master_hop_depths: np.ndarray  # (K,)
    residual_cfo_hz: np.ndarray  # (K, M)
    residual_phase0_rad: np.ndarray  # (K, M)
    listen_start_s: float
    listen_times_s: np.ndarray  # (L,)
    jam_time_s: float
    rx_phase_err_rad: np.ndarray  # (K, M, L)
    jam_phase_err_rad: np.ndarray  # (K, M)
    sync_combining_efficiency_jam: float
    sync_consensus_history: SyncConsensusHistory | None = None


def build_master_sync_tree(
    master_adjacency: np.ndarray, root_idx: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Construct BFS spanning tree on master consensus graph G_s from root_idx."""
    adj = np.asarray(master_adjacency, dtype=bool)
    k_count = adj.shape[0]
    if not (0 <= root_idx < k_count):
        raise ValueError(f"root_idx={root_idx} out of range [0, {k_count}).")

    parents = np.full(k_count, -1, dtype=int)
    hop_depths = np.full(k_count, -1, dtype=int)
    hop_depths[root_idx] = 0
    queue: deque[int] = deque([int(root_idx)])
    while queue:
        cur = queue.popleft()
        for nb in np.flatnonzero(adj[cur]):
            nb_i = int(nb)
            if hop_depths[nb_i] == -1:
                hop_depths[nb_i] = hop_depths[cur] + 1
                parents[nb_i] = cur
                queue.append(nb_i)
    if np.any(hop_depths < 0):
        raise ValueError("Master graph G_s is disconnected; cannot build spanning tree.")
    return parents, hop_depths


def _greedy_graph_coloring(adj: np.ndarray) -> np.ndarray:
    """Assign non-conflicting TDD beacon slots (colors) to nodes in undirected graph adj."""
    k_count = adj.shape[0]
    colors = np.full(k_count, -1, dtype=int)
    for k in range(k_count):
        used = {int(colors[j]) for j in np.flatnonzero(adj[k]) if colors[j] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[k] = c
    return colors


def sample_network_oscillators(
    num_subarrays: int,
    elements_per_subarray: int,
    cfo_std_hz: float,
    rng: np.random.Generator,
) -> NetworkOscillatorState:
    """Sample independent free-running crystal CFOs and random initial phases."""
    cfo = rng.normal(0.0, float(cfo_std_hz), size=(num_subarrays, elements_per_subarray))
    phi0 = rng.uniform(-np.pi, np.pi, size=(num_subarrays, elements_per_subarray))
    return NetworkOscillatorState(cfo_hz=cfo, init_phase_rad=phi0)


def estimate_link_cfo_phase_ml(
    rx_signal: np.ndarray,
    sample_times_s: np.ndarray,
    known_dist_m: float,
    wavelength: float,
    t_ref_s: float = 0.0,
) -> tuple[float, float]:
    """ML joint estimation of (f_rx - f_tx) and phase (phi_rx(t_ref) - phi_tx(t_ref))."""
    y = np.asarray(rx_signal, dtype=complex)
    t_rel = np.asarray(sample_times_s, dtype=float) - float(t_ref_s)
    n_samp = y.shape[0]
    fs = 1.0 / float(np.mean(np.diff(t_rel)))

    n_fft = max(2048, 16 * n_samp)
    spec = np.fft.fft(y, n=n_fft)
    freqs = np.fft.fftfreq(n_fft, d=1.0 / fs)
    peak_idx = int(np.argmax(np.abs(spec)))
    nu_coarse = float(freqs[peak_idx])
    df = fs / float(n_fft)

    def neg_mag(nu: float) -> float:
        return -float(np.abs(np.sum(y * np.exp(-1j * 2.0 * np.pi * nu * t_rel))))

    res = minimize_scalar(
        neg_mag,
        bounds=(nu_coarse - 2.0 * df, nu_coarse + 2.0 * df),
        method="bounded",
        options={"xatol": 1e-11},
    )
    nu_hat = float(res.x)
    z = np.sum(y * np.exp(-1j * 2.0 * np.pi * nu_hat * t_rel))
    k0 = 2.0 * np.pi / float(wavelength)

    delta_f_est = -nu_hat
    delta_phi_ref_est = float(wrap_angle(-np.angle(z) - k0 * float(known_dist_m)))
    return delta_f_est, delta_phi_ref_est


def estimate_link_phase_only(
    rx_signal: np.ndarray,
    sample_times_s: np.ndarray,
    known_dist_m: float,
    wavelength: float,
) -> tuple[float, float]:
    """Phase-only estimation ignoring CFO (aligns phase near slot midpoint only)."""
    _ = sample_times_s
    z = np.sum(np.asarray(rx_signal, dtype=complex))
    k0 = 2.0 * np.pi / float(wavelength)
    delta_phi0_est = float(wrap_angle(-np.angle(z) - k0 * float(known_dist_m)))
    return 0.0, delta_phi0_est


def _simulate_sync_link(
    tx_res_cfo_hz: float,
    tx_res_phi_ref_rad: float,
    rx_raw_cfo_hz: float,
    rx_raw_phi_ref_rad: float,
    true_dist_m: float,
    known_dist_m: float,
    t_start_s: float,
    sync_cfg: SyncPipelineConfig,
    wavelength: float,
    sync_snr_db: float,
    phase_only: bool,
    rng: np.random.Generator,
    t_ref_s: float = 0.0,
) -> tuple[float, float]:
    """Simulate one wireless CW sync beacon link and return receiver's residual (cfo, phi_ref)."""
    n_samp = sync_cfg.num_sync_samples
    t_vec = t_start_s + np.arange(n_samp, dtype=float) / float(sync_cfg.fs_sync_hz)
    t_rel = t_vec - float(t_ref_s)
    k0 = 2.0 * np.pi / float(wavelength)

    phase_sig = (
        2.0 * np.pi * (tx_res_cfo_hz - rx_raw_cfo_hz) * t_rel
        + (tx_res_phi_ref_rad - rx_raw_phi_ref_rad)
        - k0 * float(true_dist_m)
    )
    clean = np.exp(1j * phase_sig)

    if np.isfinite(sync_snr_db):
        noise_var = 10.0 ** (-float(sync_snr_db) / 10.0)
        std = np.sqrt(noise_var / 2.0)
        noise = rng.normal(0.0, std, size=n_samp) + 1j * rng.normal(0.0, std, size=n_samp)
        rx_sig = clean + noise
    else:
        rx_sig = clean

    if phase_only:
        df_hat, dphi_hat = estimate_link_phase_only(rx_sig, t_vec, known_dist_m, wavelength)
    else:
        df_hat, dphi_hat = estimate_link_cfo_phase_ml(
            rx_sig, t_vec, known_dist_m, wavelength, t_ref_s=t_ref_s
        )

    new_res_cfo = float(rx_raw_cfo_hz - df_hat)
    new_res_phi_ref = float(wrap_angle(rx_raw_phi_ref_rad - dphi_hat))
    return new_res_cfo, new_res_phi_ref


def _run_decentralized_consensus_sync(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    true_pos_all: list[np.ndarray],
    known_pos_all: list[np.ndarray],
    num_listen_snapshots: int,
    sync_cfg: SyncPipelineConfig,
    osc_state: NetworkOscillatorState,
    rng: np.random.Generator,
) -> NetworkSyncResult:
    """Slot-1 intra-subarray ML + Slot-2b decentralized MH consensus inter-subarray sync."""
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    W = np.asarray(topology.mh_weights, dtype=float)
    adj = np.asarray(topology.master_adjacency, dtype=bool)
    tc = int(sync_cfg.consensus_sync_iterations)

    # TDD timeline:
    # Slot 1: intra-subarray 1-hop master-to-slave sync [0, T_sync]
    # Slot 2a: passive UAV listening [slot_len, slot_len + T_listen]
    # Slot 2b: neighbor master preamble exchange (num_colors slots) + MH consensus (proc_delay_s)
    # Slot 3: near-field UAV jamming at jam_time_s
    slot_len = sync_cfg.t_sync_s + float(sync_cfg.guard_gap_s)
    listen_start_s = slot_len
    listen_times_s = listen_start_s + np.arange(num_listen_snapshots, dtype=float) / float(
        sync_cfg.fs_listen_hz
    )
    listen_end_s = listen_start_s + float(num_listen_snapshots) / float(sync_cfg.fs_listen_hz)

    colors = _greedy_graph_coloring(adj)
    num_colors = int(np.max(colors)) + 1
    inter_start_s = listen_end_s + float(sync_cfg.guard_gap_s)
    jam_time_s = inter_start_s + float(num_colors) * slot_len + float(sync_cfg.proc_delay_s)

    # Raw master clock parameters (no privileged root!)
    raw_cfo = np.asarray(osc_state.cfo_hz, dtype=float)
    raw_phi0 = np.asarray(osc_state.init_phase_rad, dtype=float)
    master_cfo = raw_cfo[:, 0].copy()  # (K,)
    master_phi_jam = wrap_angle(2.0 * np.pi * master_cfo * jam_time_s + raw_phi0[:, 0])  # (K,)

    # --- Slot 1: Intra-subarray 1-hop ML sync (slaves lock to local master r_k) ---
    intra_res_cfo = np.empty((k_count, m_per), dtype=float)
    intra_res_phi0 = np.empty((k_count, m_per), dtype=float)
    for k in range(k_count):
        intra_res_cfo[k, 0] = master_cfo[k]
        intra_res_phi0[k, 0] = raw_phi0[k, 0]
        for m in range(1, m_per):
            d_true = float(np.linalg.norm(true_pos_all[k][m] - true_pos_all[k][0]))
            d_known = float(np.linalg.norm(known_pos_all[k][m] - known_pos_all[k][0]))
            intra_res_cfo[k, m], intra_res_phi0[k, m] = _simulate_sync_link(
                tx_res_cfo_hz=master_cfo[k],
                tx_res_phi_ref_rad=raw_phi0[k, 0],
                rx_raw_cfo_hz=raw_cfo[k, m],
                rx_raw_phi_ref_rad=raw_phi0[k, m],
                true_dist_m=d_true,
                known_dist_m=d_known,
                t_start_s=0.0,
                sync_cfg=sync_cfg,
                wavelength=field.wavelength,
                sync_snr_db=sync_cfg.intra_subarray_sync_snr_db,
                phase_only=False,
                rng=rng,
                t_ref_s=0.0,
            )

    # Slot 2a receive phase errors (relative to common master_cfo/phi0 cancels in R_k)
    rx_phase_err_rad = (
        2.0 * np.pi * intra_res_cfo[:, :, None] * listen_times_s[None, None, :]
        + intra_res_phi0[:, :, None]
    )

    # --- Slot 2b: Pairwise inter-master ML measurements at t_ref_s = jam_time_s ---
    y_cfo_meas = np.zeros((k_count, k_count), dtype=float)  # y_{kj}^(f) ~ f_j - f_k
    y_phi_meas = np.zeros((k_count, k_count), dtype=float)  # y_{kj}^(Phi) ~ Phi_j(t_jam) - Phi_k(t_jam)
    for k in range(k_count):
        for j in np.flatnonzero(adj[k]):
            j_i = int(j)
            t_tx_start = inter_start_s + float(colors[j_i]) * slot_len
            d_true = float(np.linalg.norm(true_pos_all[k][0] - true_pos_all[j_i][0]))
            d_known = float(np.linalg.norm(known_pos_all[k][0] - known_pos_all[j_i][0]))
            # Measure tx=j at rx=k referenced to jam_time_s
            res_cfo_kj, res_phi_kj = _simulate_sync_link(
                tx_res_cfo_hz=master_cfo[j_i],
                tx_res_phi_ref_rad=master_phi_jam[j_i],
                rx_raw_cfo_hz=master_cfo[k],
                rx_raw_phi_ref_rad=master_phi_jam[k],
                true_dist_m=d_true,
                known_dist_m=d_known,
                t_start_s=t_tx_start,
                sync_cfg=sync_cfg,
                wavelength=field.wavelength,
                sync_snr_db=sync_cfg.inter_master_sync_snr_db,
                phase_only=False,
                rng=rng,
                t_ref_s=jam_time_s,
            )
            # res_cfo_kj = master_cfo[k] - df_hat = master_cfo[j_i] + est_err
            # => df_hat = master_cfo[k] - res_cfo_kj ~ master_cfo[k] - master_cfo[j_i]
            y_cfo_meas[k, j_i] = res_cfo_kj - master_cfo[k]  # ~ f_j - f_k
            y_phi_meas[k, j_i] = wrap_angle(res_phi_kj - master_phi_jam[k])  # ~ Phi_j - Phi_k

    # Symmetrize bidirectional measurements along each edge (k, j) in E_s
    y_cfo_sym = np.zeros((k_count, k_count), dtype=float)
    U_phi_sym = np.zeros((k_count, k_count), dtype=complex)
    for k in range(k_count):
        for j in np.flatnonzero(adj[k]):
            j_i = int(j)
            y_cfo_sym[k, j_i] = 0.5 * (y_cfo_meas[k, j_i] - y_cfo_meas[j_i, k])
            u_sum = np.exp(1j * y_phi_meas[k, j_i]) + np.exp(-1j * y_phi_meas[j_i, k])
            mag = float(np.abs(u_sum))
            if mag > 1e-6:
                U_phi_sym[k, j_i] = u_sum / mag
            else:
                U_phi_sym[k, j_i] = np.exp(1j * y_phi_meas[k, j_i])

    # --- Decentralized MH Consensus (CFO + Dual-Channel Hermitian Phase) ---
    x_cfo = np.zeros(k_count, dtype=float)
    # Two deterministic channels guarantee max(|C_0|, |C_1|) >= 1/K (immune to splay states!)
    z_phase = np.ones((2, k_count), dtype=complex)
    z_phase[1, 0] = -1.0 + 0.0j

    iters = np.arange(tc + 1, dtype=int)
    cfo_spread = np.empty(tc + 1, dtype=float)
    phase_coh = np.empty(tc + 1, dtype=float)

    def _record_sync_iter(tau: int) -> None:
        cur_cfo = master_cfo - x_cfo
        cfo_spread[tau] = float(np.max(cur_cfo) - np.min(cur_cfo))
        # Each master selects channel s* = argmax_s |z_phase[s, k]|
        chosen = np.argmax(np.abs(z_phase), axis=0)
        phi_corr = -np.angle(z_phase[chosen, np.arange(k_count)])
        cur_phi = wrap_angle(master_phi_jam - phi_corr)
        phase_coh[tau] = float(np.abs(np.mean(np.exp(1j * cur_phi))) ** 2)

    _record_sync_iter(0)
    cfo_drive = np.sum(W * y_cfo_sym, axis=1)  # sum_{j in N_k} W_{kj} y_{kj}^(f,sym)
    W_diag = np.diag(W)
    W_herm = W * U_phi_sym  # off-diagonal entries have U_{kj}^{sym}, diagonal is 0

    for tau in range(tc):
        x_cfo = W @ x_cfo - cfo_drive
        z_phase = W_diag[None, :] * z_phase + (z_phase @ W_herm.T)
        _record_sync_iter(tau + 1)

    chosen_final = np.argmax(np.abs(z_phase), axis=0)
    phi_inter_corr = -np.angle(z_phase[chosen_final, np.arange(k_count)])  # (K,)

    # Broadcast master corrections to local slaves: shift all K x M buoys onto emergent consensus clock
    res_cfo = intra_res_cfo - x_cfo[:, None]
    jam_phase_err_rad = wrap_angle(
        2.0 * np.pi * intra_res_cfo * jam_time_s + intra_res_phi0 - phi_inter_corr[:, None]
    )
    res_phi0 = wrap_angle(jam_phase_err_rad - 2.0 * np.pi * res_cfo * jam_time_s)

    if sync_cfg.phase_noise_std_rad_sqrt_s > 0.0:
        sigma_pn = float(sync_cfg.phase_noise_std_rad_sqrt_s)
        dt_l = 1.0 / float(sync_cfg.fs_listen_hz)
        pn_listen = np.cumsum(
            rng.normal(0.0, sigma_pn * np.sqrt(dt_l), size=(k_count, m_per, num_listen_snapshots)),
            axis=-1,
        )
        rx_phase_err_rad = rx_phase_err_rad + pn_listen
        dt_hold = max(0.0, jam_time_s - listen_end_s)
        jam_phase_err_rad = jam_phase_err_rad + pn_listen[:, :, -1] + rng.normal(
            0.0, sigma_pn * np.sqrt(dt_hold), size=(k_count, m_per)
        )

    rx_phase_err_rad = wrap_angle(rx_phase_err_rad)
    jam_phase_err_rad = wrap_angle(jam_phase_err_rad)
    eff_jam = float(np.abs(np.mean(np.exp(1j * jam_phase_err_rad))) ** 2)

    return NetworkSyncResult(
        sync_mode="decentralized_consensus_ml",
        root_subarray_idx=-1,
        master_tree_parents=np.full(k_count, -1, dtype=int),
        master_hop_depths=np.zeros(k_count, dtype=int),
        residual_cfo_hz=res_cfo,
        residual_phase0_rad=res_phi0,
        listen_start_s=listen_start_s,
        listen_times_s=listen_times_s,
        jam_time_s=jam_time_s,
        rx_phase_err_rad=rx_phase_err_rad,
        jam_phase_err_rad=jam_phase_err_rad,
        sync_combining_efficiency_jam=eff_jam,
        sync_consensus_history=SyncConsensusHistory(
            iterations=iters,
            cfo_spread_hz=cfo_spread,
            phase_coherence_efficiency=phase_coh,
        ),
    )


def run_network_synchronization(
    field: BuoyFieldModel,
    topology: NetworkTopology,
    frame_idx: int,
    dt: float,
    num_listen_snapshots: int,
    sync_cfg: SyncPipelineConfig,
    osc_state: NetworkOscillatorState,
    rng: np.random.Generator,
) -> NetworkSyncResult:
    """Execute TDD synchronization and compute Slot-2/3 phase residuals."""
    k_count = field.num_subarrays
    m_per = field.subarrays[0].initial_positions.shape[0]
    true_pos_all = [field.true_positions(k, frame_idx, dt) for k in range(k_count)]
    known_masters = [field.known_master_position(k, frame_idx, dt) for k in range(k_count)]
    known_rels = [field.known_rel_positions(k, frame_idx, dt) for k in range(k_count)]
    known_pos_all = [known_masters[k][None, :] + known_rels[k] for k in range(k_count)]

    mode = sync_cfg.sync_mode
    if mode == "decentralized_consensus_ml":
        return _run_decentralized_consensus_sync(
            field=field,
            topology=topology,
            true_pos_all=true_pos_all,
            known_pos_all=known_pos_all,
            num_listen_snapshots=num_listen_snapshots,
            sync_cfg=sync_cfg,
            osc_state=osc_state,
            rng=rng,
        )

    root_k = int(sync_cfg.root_subarray_idx)
    parents, hop_depths = build_master_sync_tree(topology.master_adjacency, root_idx=root_k)
    max_hops = int(np.max(hop_depths))

    slot_len = sync_cfg.t_sync_s + float(sync_cfg.guard_gap_s)
    listen_start_s = float(max_hops + 1) * slot_len
    listen_times_s = listen_start_s + np.arange(num_listen_snapshots, dtype=float) / float(
        sync_cfg.fs_listen_hz
    )
    listen_end_s = listen_start_s + float(num_listen_snapshots) / float(sync_cfg.fs_listen_hz)
    jam_time_s = listen_end_s + float(sync_cfg.proc_delay_s)

    root_cfo = float(osc_state.cfo_hz[root_k, 0])
    root_phi0 = float(osc_state.init_phase_rad[root_k, 0])
    rel_raw_cfo = osc_state.cfo_hz - root_cfo
    rel_raw_phi0 = wrap_angle(osc_state.init_phase_rad - root_phi0)

    res_cfo = np.zeros((k_count, m_per), dtype=float)
    res_phi0 = np.zeros((k_count, m_per), dtype=float)

    if mode == "ideal":
        pass
    elif mode == "unsynced":
        res_cfo = rel_raw_cfo.copy()
        res_phi0 = rel_raw_phi0.copy()
    elif mode == "intra_only_ml":
        t_intra_start = float(max_hops) * slot_len
        for k in range(k_count):
            res_cfo[k, 0] = float(rel_raw_cfo[k, 0])
            res_phi0[k, 0] = float(rel_raw_phi0[k, 0])
            for m in range(1, m_per):
                d_true = float(np.linalg.norm(true_pos_all[k][m] - true_pos_all[k][0]))
                d_known = float(np.linalg.norm(known_pos_all[k][m] - known_pos_all[k][0]))
                res_cfo[k, m], res_phi0[k, m] = _simulate_sync_link(
                    tx_res_cfo_hz=res_cfo[k, 0],
                    tx_res_phi_ref_rad=res_phi0[k, 0],
                    rx_raw_cfo_hz=float(rel_raw_cfo[k, m]),
                    rx_raw_phi_ref_rad=float(rel_raw_phi0[k, m]),
                    true_dist_m=d_true,
                    known_dist_m=d_known,
                    t_start_s=t_intra_start,
                    sync_cfg=sync_cfg,
                    wavelength=field.wavelength,
                    sync_snr_db=sync_cfg.intra_subarray_sync_snr_db,
                    phase_only=False,
                    rng=rng,
                )
    else:
        use_phase_only = mode == "phase_only"
        res_cfo[root_k, 0] = 0.0
        res_phi0[root_k, 0] = 0.0
        for h in range(1, max_hops + 1):
            t_hop_start = float(h - 1) * slot_len
            for k in range(k_count):
                if hop_depths[k] == h:
                    p_k = int(parents[k])
                    d_true = float(np.linalg.norm(true_pos_all[k][0] - true_pos_all[p_k][0]))
                    d_known = float(np.linalg.norm(known_pos_all[k][0] - known_pos_all[p_k][0]))
                    res_cfo[k, 0], res_phi0[k, 0] = _simulate_sync_link(
                        tx_res_cfo_hz=float(res_cfo[p_k, 0]),
                        tx_res_phi_ref_rad=float(res_phi0[p_k, 0]),
                        rx_raw_cfo_hz=float(rel_raw_cfo[k, 0]),
                        rx_raw_phi_ref_rad=float(rel_raw_phi0[k, 0]),
                        true_dist_m=d_true,
                        known_dist_m=d_known,
                        t_start_s=t_hop_start,
                        sync_cfg=sync_cfg,
                        wavelength=field.wavelength,
                        sync_snr_db=sync_cfg.inter_master_sync_snr_db,
                        phase_only=use_phase_only,
                        rng=rng,
                    )

        t_intra_start = float(max_hops) * slot_len
        for k in range(k_count):
            for m in range(1, m_per):
                d_true = float(np.linalg.norm(true_pos_all[k][m] - true_pos_all[k][0]))
                d_known = float(np.linalg.norm(known_pos_all[k][m] - known_pos_all[k][0]))
                res_cfo[k, m], res_phi0[k, m] = _simulate_sync_link(
                    tx_res_cfo_hz=float(res_cfo[k, 0]),
                    tx_res_phi_ref_rad=float(res_phi0[k, 0]),
                    rx_raw_cfo_hz=float(rel_raw_cfo[k, m]),
                    rx_raw_phi_ref_rad=float(rel_raw_phi0[k, m]),
                    true_dist_m=d_true,
                    known_dist_m=d_known,
                    t_start_s=t_intra_start,
                    sync_cfg=sync_cfg,
                    wavelength=field.wavelength,
                    sync_snr_db=sync_cfg.intra_subarray_sync_snr_db,
                    phase_only=use_phase_only,
                    rng=rng,
                )

    rx_phase_err_rad = (
        2.0 * np.pi * res_cfo[:, :, None] * listen_times_s[None, None, :]
        + res_phi0[:, :, None]
    )
    jam_phase_err_rad = 2.0 * np.pi * res_cfo * jam_time_s + res_phi0

    if sync_cfg.phase_noise_std_rad_sqrt_s > 0.0 and mode != "ideal":
        sigma_pn = float(sync_cfg.phase_noise_std_rad_sqrt_s)
        dt_l = 1.0 / float(sync_cfg.fs_listen_hz)
        pn_listen = np.cumsum(
            rng.normal(0.0, sigma_pn * np.sqrt(dt_l), size=(k_count, m_per, num_listen_snapshots)),
            axis=-1,
        )
        rx_phase_err_rad = rx_phase_err_rad + pn_listen
        dt_hold = max(0.0, jam_time_s - listen_end_s)
        jam_phase_err_rad = jam_phase_err_rad + pn_listen[:, :, -1] + rng.normal(
            0.0, sigma_pn * np.sqrt(dt_hold), size=(k_count, m_per)
        )

    rx_phase_err_rad = wrap_angle(rx_phase_err_rad)
    jam_phase_err_rad = wrap_angle(jam_phase_err_rad)
    eff_jam = float(np.abs(np.mean(np.exp(1j * jam_phase_err_rad))) ** 2)

    return NetworkSyncResult(
        sync_mode=mode,
        root_subarray_idx=root_k,
        master_tree_parents=parents,
        master_hop_depths=hop_depths,
        residual_cfo_hz=res_cfo,
        residual_phase0_rad=res_phi0,
        listen_start_s=listen_start_s,
        listen_times_s=listen_times_s,
        jam_time_s=jam_time_s,
        rx_phase_err_rad=rx_phase_err_rad,
        jam_phase_err_rad=jam_phase_err_rad,
        sync_combining_efficiency_jam=eff_jam,
    )


def apply_rx_sync_residual(Y_k: np.ndarray, rx_phase_err_k: np.ndarray) -> np.ndarray:
    """Apply residual LO phase error exp(-j * eps_{k,m}(t_l)) to subarray snapshots."""
    return np.asarray(Y_k, dtype=complex) * np.exp(-1j * np.asarray(rx_phase_err_k, dtype=float))
