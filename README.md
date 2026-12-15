# Distributed Maritime Buoy Non-Cooperative UAV Localization

Modeling, simulation, sensitivity analysis, and experimental results for a **distributed sea-surface buoy array** performing non-cooperative UAV localization and cooperative XL near-field beamfocusing.

## Architecture Overview

- **Local Far-Field 2D-MUSIC**: Each non-uniform sparse buoy subarray ($M \ge 6$ elements, $D_k \in [8, 12]\,\text{m}$, $d_{\min} > \lambda/2$) estimates local $(\hat{\theta}_k, \hat{\phi}_k)$ via 2D-MUSIC with strong mainlobe and suppressed grating lobes.
- **Distributed Average-Consensus Intersection**: Subarray master nodes exchange 12 scalars per iteration over a connected graph $\mathcal{G}_s$ using symmetric Metropolis-Hastings weights $\mathbf{W}$ to solve the 3D UAV position $\hat{\mathbf{p}}_u^{(k)}(t)$ in closed form.
- **Stage-2 Reserved Interfaces**: Decouples physical buoy drift $\boldsymbol{\delta}_{k,m}(t)$ (Interface 1), intra-subarray relative geometry knowledge $\Delta\hat{\mathbf{p}}_{k,m}(t)$ (Interface 2), and master anchor knowledge $\hat{\mathbf{p}}_{r_k}(t)$ (Interface 3).
- **Cooperative XL Near-Field Focusing & Sync**: Includes global XL near-field focusing evaluation, VHF/array-size/drift ablations, master-node election comparisons, wireless intra-subarray CFO/phase synchronization, and hybrid-regime CRLB/channel estimation studies.

## Directory Layout

- `configs/` — Benchmark JSON configuration (`stage1_static.json`)
- `src/distributed_uav/` — Formal Stage-1 modeling, consensus, XL focusing, sensitivity/drift analysis, master selection, and visualization
- `src/maritime_xl/` — Hybrid far-field subarray / XL near-field localization, CRLB, blind channel estimation, irregular spacing, and subarray wireless synchronization
- `src/+dcc/` — MATLAB distributed coherent combining and 2D phase-drift tracking baselines
- `experiments/` — Reproducible experiment scripts
- `tests/` — Unit tests covering geometry, topology, MUSIC, consensus, synchronization, and Stage-2 interfaces
- `results/` — Generated summaries, CSVs, and figures

## Quickstart

```bash
# Run unit tests
python -m pytest -p no:anyio tests/ -v

# Stage-1 static buoy + dynamic UAV experiment
python experiments/run_stage1_static_buoy.py --mc-trials 20

# Generate core Stage-1 figures (beampattern, consensus error, near-field array)
python experiments/generate_stage1_figures.py --mc-trials 20

# Sensitivity, drift ablation, XL focusing, and master-selection studies
python experiments/run_sensitivity_and_drift.py
python experiments/run_xl_focusing_sensitivity.py
python experiments/run_master_selection_study.py
```
