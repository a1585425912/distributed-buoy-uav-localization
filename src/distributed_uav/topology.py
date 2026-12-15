"""Network topology, subarray partition, and Metropolis-Hastings consensus weights."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .geometry import SubarrayInitialSpec


@dataclass(frozen=True)
class NetworkTopology:
    """Global static graph G, subarray partition, master graph G_s, and MH weight matrix W."""

    num_nodes: int
    num_subarrays: int
    elements_per_subarray: int
    comm_radius_m: float
    global_adjacency: np.ndarray  # (N, N) bool
    subarray_node_sets: tuple[tuple[int, ...], ...]
    master_indices: tuple[int, ...]
    master_adjacency: np.ndarray  # (K, K) bool
    master_neighbors: tuple[tuple[int, ...], ...]
    master_degrees: np.ndarray  # (K,) int
    mh_weights: np.ndarray  # (K, K) float
    spectral_gap_rho: float


def is_connected_graph(adj: np.ndarray) -> bool:
    """Check whether an undirected graph represented by boolean adjacency matrix is connected."""
    n = adj.shape[0]
    if n == 0:
        return False
    if n == 1:
        return True
    visited = np.zeros(n, dtype=bool)
    queue: deque[int] = deque([0])
    visited[0] = True
    while queue:
        cur = queue.popleft()
        neighbors = np.flatnonzero(adj[cur])
        for nb in neighbors:
            if not visited[nb]:
                visited[nb] = True
                queue.append(int(nb))
    return bool(np.all(visited))


def build_metropolis_hastings_weights(master_adj: np.ndarray) -> np.ndarray:
    """Construct symmetric doubly-stochastic Metropolis-Hastings matrix W per MD Section I.3.

    W_{kj} = 1 / (1 + max(d_k, d_j)) for (r_k, r_j) in E_s, k != j;
    W_{kk} = 1 - sum_{l in N_k} W_{kl};
    0 otherwise.
    """
    adj = np.asarray(master_adj, dtype=bool)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError("master_adj must be square.")
    if not np.array_equal(adj, adj.T):
        raise ValueError("master_adj must be symmetric.")
    if np.any(np.diag(adj)):
        adj = adj.copy()
        np.fill_diagonal(adj, False)

    k_count = adj.shape[0]
    degrees = np.sum(adj, axis=1).astype(int)
    weights = np.zeros((k_count, k_count), dtype=float)
    for k in range(k_count):
        off_sum = 0.0
        for j in range(k_count):
            if k != j and adj[k, j]:
                w_kj = 1.0 / (1.0 + float(max(degrees[k], degrees[j])))
                weights[k, j] = w_kj
                off_sum += w_kj
        weights[k, k] = 1.0 - off_sum
    return weights


def build_network_topology(
    subarrays: Sequence[SubarrayInitialSpec], comm_radius_m: float
) -> NetworkTopology:
    """Build global graph G and master consensus graph G_s from initial t=0 positions."""
    k_count = len(subarrays)
    if k_count < 2:
        raise ValueError("Need at least 2 subarrays.")

    all_pos = np.vstack([sa.initial_positions for sa in subarrays])
    n_total = int(all_pos.shape[0])
    m_per = int(subarrays[0].initial_positions.shape[0])

    # Verify disjoint partition V = union V_k
    seen: set[int] = set()
    node_sets: list[tuple[int, ...]] = []
    master_indices: list[int] = []
    for sa in subarrays:
        if sa.initial_positions.shape[0] != m_per:
            raise ValueError("All subarrays must have equal element count M.")
        for gid in sa.global_indices:
            if gid in seen:
                raise ValueError(f"Duplicate global node index {gid} in subarray partition.")
            seen.add(gid)
        node_sets.append(sa.global_indices)
        master_indices.append(sa.master_global_idx)
    if seen != set(range(n_total)):
        raise ValueError("Subarray partition does not cover 0..N-1.")

    # Global adjacency matrix G: ||p_i(0) - p_j(0)||_2 <= R_c
    diff = all_pos[:, None, :] - all_pos[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    global_adj = (dists <= float(comm_radius_m))
    np.fill_diagonal(global_adj, False)

    # Verify intra-subarray slave-to-master direct connections
    for sa in subarrays:
        r_idx = sa.master_global_idx
        for gid in sa.global_indices:
            if gid != r_idx and not global_adj[r_idx, gid]:
                raise ValueError(
                    f"Slave node {gid} is outside comm_radius_m={comm_radius_m} of master {r_idx}."
                )

    if not is_connected_graph(global_adj):
        raise ValueError(f"Global graph G is disconnected at comm_radius_m={comm_radius_m}.")

    # Master graph G_s induced on master_indices
    idx_arr = np.array(master_indices, dtype=int)
    master_adj = global_adj[np.ix_(idx_arr, idx_arr)].copy()
    if not is_connected_graph(master_adj):
        raise ValueError(f"Master consensus graph G_s is disconnected at comm_radius_m={comm_radius_m}.")

    master_neighbors = tuple(tuple(int(j) for j in np.flatnonzero(master_adj[k])) for k in range(k_count))
    master_degrees = np.sum(master_adj, axis=1).astype(int)
    mh_weights = build_metropolis_hastings_weights(master_adj)

    # Spectral convergence rate rho = ||W - (1/K) 1 1^T||_2
    avg_proj = np.full((k_count, k_count), 1.0 / float(k_count), dtype=float)
    rho = float(np.linalg.norm(mh_weights - avg_proj, ord=2))

    return NetworkTopology(
        num_nodes=n_total,
        num_subarrays=k_count,
        elements_per_subarray=m_per,
        comm_radius_m=float(comm_radius_m),
        global_adjacency=global_adj,
        subarray_node_sets=tuple(node_sets),
        master_indices=tuple(master_indices),
        master_adjacency=master_adj,
        master_neighbors=master_neighbors,
        master_degrees=master_degrees,
        mh_weights=mh_weights,
        spectral_gap_rho=rho,
    )
