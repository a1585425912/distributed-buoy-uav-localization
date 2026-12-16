# Stage 1: Problem Formulation (P1) and Algorithm 1 (AL1)

## 1. System Model & Physical Feasibility Conditions

Consider a distributed maritime buoy network partitioned into $M$ disjoint non-uniform sparse subarrays (fixed topology $\mathcal{G}_s = (\mathcal{M}, \mathcal{E}_s)$ and static buoys in Stage 1). Subarray $m \in \{1, \dots, M\}$ consists of $N_m$ single-antenna buoys at static 3D coordinates $\{\mathbf{p}_{m,n}\}_{n=1}^{N_m}$, with total buoy count $N_{\text{tot}} = \sum_{m=1}^{M} N_m$.

Feasibility conditions for the local-far-field / global-near-field architecture:
- **Subarray DOF & non-collinearity**: $N_m \ge 4$ for all $m$, with non-collinear 2D layout so local 2D-MUSIC has a non-empty noise subspace.
- **Communication connectivity**: Intra-subarray links $\|\mathbf{p}_{m,n} - \mathbf{p}_{r_m}\|_2 \le R_c^{\text{intra}}$ and connected master graph $\mathcal{G}_s$ with edges $\|\mathbf{p}_{r_m} - \mathbf{p}_{r_j}\|_2 \le R_c$.
- **Hybrid spatial regime**: $\frac{2 D_m^2}{\lambda} < r_m < \frac{2 D_{\text{glob}}^2}{\lambda}$ and minimum element spacing $d_{\min} > \lambda / 2$ (non-uniform sparse array to suppress equal-height grating lobes).

## 2. Stage-1 Optimization Problem (P1)

Let $\mathbf{w}(t) = [\mathbf{w}_1(t)^\top, \dots, \mathbf{w}_M(t)^\top]^\top \in \mathbb{C}^{N_{\text{tot}}}$ be the transmit jamming beamfocusing weights, where subarray $m$'s transmit power is $P_m(t) = \|\mathbf{w}_m(t)\|_2^2$. At fast-timescale frame $t$, we maximize the expected near-field jamming power at the unknown true UAV position $\mathbf{p}_u(t) = \hat{\mathbf{p}}_u(t) - \mathbf{e}_p(t)$:

$$\text{(P1)} \quad \max_{\{\hat{\mathbf{p}}_u^{(m)}(t)\},\; \{\mathbf{w}_m(t)\}_{m=1}^M} \; \mathbb{E}_{\mathbf{e}_p(t)} \!\left[ \left| \sum_{m=1}^{M} \mathbf{h}_m\!\left(\mathbf{p}_u(t)\right)^H \mathbf{w}_m(t) \right|^2 \right]$$

$$\text{s.t.} \quad \text{(C1)} \;\; \|\mathbf{w}_m(t)\|_2^2 \le P_m^{\max} = N_m P_0, \quad \forall m = 1, \dots, M$$
$$\quad\quad \text{(C2)} \;\; \sum_{m=1}^{M} \|\mathbf{w}_m(t)\|_2^2 \le P_{\text{tot}} \quad \left(P_{\text{tot}} < \sum_{m=1}^M P_m^{\max}\right)$$
$$\quad\quad \text{(C3)} \;\; \hat{\mathbf{p}}_u^{(m)}(t) \text{ is obtained via local snapshots } \mathbf{Y}_m(t) \text{ and } T_c \text{ neighbor consensus rounds on } \mathcal{G}_s$$

## 3. Exact Subarray-Level Reduction

Under the local far-field condition for each subarray, $\mathbf{u}_{m,n} \approx \mathbf{u}_m$, yielding the inter-subarray decoherence factor:

$$\rho_{m,j} = \exp\!\left(-\frac{1}{2}k_0^2 (\mathbf{u}_m - \mathbf{u}_j)^\top \hat{\mathbf{\Sigma}}_p (\mathbf{u}_m - \mathbf{u}_j)\right) \in (0, 1]$$

By Cauchy-Schwarz and positivity of $\rho_{m,j}$, the $N_{\text{tot}}$-dimensional complex problem reduces without loss of optimality to:
1. **Closed-form local MRT alignment**: $\mathbf{w}_m^* = a_m^* \frac{\mathbf{h}_m(\hat{\mathbf{p}}_u)}{\|\mathbf{h}_m(\hat{\mathbf{p}}_u)\|_2}$;
2. **$M$-dimensional real subarray power allocation**:
   $$\text{(P1-sub)} \quad \max_{\mathbf{a} \in \mathbb{R}_+^M} \; \mathbf{a}^\top \mathbf{Q} \mathbf{a} \quad \text{s.t.} \quad 0 \le a_m^2 \le P_m^{\max}, \;\; \sum_{m=1}^{M} a_m^2 \le P_{\text{tot}}$$
   where $Q_{m,j} = \tilde{g}_m \tilde{g}_j \rho_{m,j} > 0$ and $\tilde{g}_m = \sqrt{N_m} / \|\hat{\mathbf{p}}_u - \bar{\mathbf{p}}_m\|_2$.

## 4. Algorithm 1 (AL1) Summary

1. **Offline ($t=0$)**: Compute subarray centroids $\bar{\mathbf{p}}_m$ and centroid-referenced offsets $\Delta\mathbf{p}_{m,n} = \mathbf{p}_{m,n} - \bar{\mathbf{p}}_m$.
2. **Phase 1 (Local 2D-MUSIC & Variance)**: Each subarray computes $\hat{\mathbf{R}}_{y,m}(t) = \frac{1}{L}\mathbf{Y}_m(t)\mathbf{Y}_m(t)^H$, extracts $(\hat{\mathbf{u}}_m(t), \mathbf{P}_m^\perp(t))$, and estimates local $\widehat{\text{SNR}}_m(t)$ and $\hat{\sigma}_{\text{DOA}, m}^2(t)$ solely from the sample covariance eigenvalues.
3. **Phase 2 (Inverse-Variance Weighted Consensus)**: Run $T_c$ rounds of Metropolis-Hastings consensus on $\mathbf{A}_m^{(0)} = \omega_m \mathbf{P}_m^\perp$ and $\mathbf{b}_m^{(0)} = \omega_m \mathbf{P}_m^\perp \bar{\mathbf{p}}_m$ with $\omega_m = (\hat{r}_m^2 \hat{\sigma}_{\text{DOA}, m}^2)^{-1}$ to obtain $\hat{\mathbf{p}}_u^{(m)}(t) = (\mathbf{A}_m^{(T_c)})^{-1}\mathbf{b}_m^{(T_c)}$ and $\hat{\mathbf{\Sigma}}_p^{(m)}(t) = (M \mathbf{A}_m^{(T_c)})^{-1}$.
4. **Phase 3 (Subarray Power Allocation & Local Focusing)**: Solve (P1-sub) locally via Projected Power Iteration (MM, monotonic ascent, ~5 iterations for $M=4$) and reconstruct $\mathbf{w}_m^*(t)$.

## 5. Verified Stage-1 Benchmark Results

Under exact spherical-wave snapshots with path-loss SNR ($f_c = 150\text{ MHz}$, $M=4$, $N_m=8$, $P_m^{\max}=8$, $\alpha = 0.5 \Rightarrow P_{\text{tot}}=16$, 31-frame UAV trajectory at $\text{SNR}_{\text{ref}} = 15\text{ dB}$):

| Method | Pos RMSE (m) | Mean Jamming Power (dB) | 5th-Pct Jamming Power (dB) |
| :--- | :---: | :---: | :---: |
| Oracle (True Pos + Opt Power) | 0.00 | 25.37 | — |
| **AL1 (Proposed)** | **0.48** | **24.11** | **21.69** |
| Ablation (Weighted Centroid + Equal Power) | 0.48 | 23.89 | 20.73 |
| Baseline (Edge Master + Equal Weight/Power) | 1.77 | 14.39 | -0.70 |

## 6. Quickstart

```bash
python experiments/run_stage1_al1.py --mc-trials 25 --alpha 0.5
```
