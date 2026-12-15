"""Unit tests for the maritime_xl cooperative buoy XL-array simulation package."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from maritime_xl import (  # noqa: E402
    az_el_from_vector,
    build_default_maritime_array,
    build_irregular_maritime_array,
    compute_crlb_coherent_nf_3d,
    compute_crlb_local_doa,
    compute_crlb_noncoherent_3d,
    compute_regime_metrics,
    estimate_channel_global_svd,
    estimate_channel_hybrid_shrinkage,
    estimate_channel_local_svd,
    estimate_channel_parametric_global_nf,
    estimate_subarray_doa_music,
    generate_channel,
    generate_snapshots,
    global_nearfield_steering,
    localize_coherent_nf_music,
    localize_nc_dpd,
    localize_two_step,
    phase_invariant_nmse,
    precompute_2d_doa_grid,
    precompute_2d_doa_grids,
    precompute_nc_dpd_grid,
)
from maritime_xl.crlb import _exact_los_and_grad, _local_farfield_steering_and_grad_pos  # noqa: E402


class TestMaritimeXL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = build_default_maritime_array()
        cls.uav_pos = np.array([20.0, 15.0, 100.0], dtype=float)
        cls.grid_2d = precompute_2d_doa_grid(cls.geom.subarrays[0].offsets, cls.geom.wavelength)
        cls.grid_3d = precompute_nc_dpd_grid(cls.geom)

    def test_1_regime_metrics_and_steering_consistency(self) -> None:
        metrics = compute_regime_metrics(self.geom, self.uav_pos)
        self.assertGreater(metrics["min_slant_range_m"], 10.0 * metrics["r_rayleigh_sub_m"])
        self.assertLess(metrics["max_slant_range_m"], 0.01 * metrics["r_rayleigh_global_m"])
        self.assertGreater(metrics["hybrid_vs_exact_corr_sq"], 0.999)
        self.assertLess(metrics["max_intra_subarray_phase_err_rad"], 0.05)

    def test_2_analytical_crlb_derivatives_match_finite_diff(self) -> None:
        eps = 1e-5
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf)
        r_ref = ch["r_ref"]

        # Exact spherical wave gradient
        _, dh_dp = _exact_los_and_grad(
            self.geom.all_positions, self.uav_pos, self.geom.wavelength, r_ref
        )
        for dim in range(3):
            delta = np.zeros(3, dtype=float)
            delta[dim] = eps
            h_plus, _ = _exact_los_and_grad(
                self.geom.all_positions, self.uav_pos + delta, self.geom.wavelength, r_ref
            )
            h_minus, _ = _exact_los_and_grad(
                self.geom.all_positions, self.uav_pos - delta, self.geom.wavelength, r_ref
            )
            fd = (h_plus - h_minus) / (2.0 * eps)
            rel_err = np.linalg.norm(fd - dh_dp[:, dim]) / np.linalg.norm(dh_dp[:, dim])
            self.assertLess(rel_err, 1e-6)

        # Local far-field steering gradient
        sa0 = self.geom.subarrays[0]
        _, da_dp = _local_farfield_steering_and_grad_pos(
            sa0.offsets, sa0.center, self.uav_pos, self.geom.wavelength
        )
        for dim in range(3):
            delta = np.zeros(3, dtype=float)
            delta[dim] = eps
            a_plus, _ = _local_farfield_steering_and_grad_pos(
                sa0.offsets, sa0.center, self.uav_pos + delta, self.geom.wavelength
            )
            a_minus, _ = _local_farfield_steering_and_grad_pos(
                sa0.offsets, sa0.center, self.uav_pos - delta, self.geom.wavelength
            )
            fd = (a_plus - a_minus) / (2.0 * eps)
            rel_err = np.linalg.norm(fd - da_dp[:, dim]) / np.linalg.norm(da_dp[:, dim])
            self.assertLess(rel_err, 1e-6)

    def test_3_noiseless_single_subarray_2d_music_recovers_doa(self) -> None:
        rng = np.random.default_rng(123)
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap = generate_snapshots(
            ch["h_total"], self.geom.subarray_slices, snr_db=60.0, num_snapshots=200, rng=rng
        )
        for k, sa in enumerate(self.geom.subarrays):
            true_az, true_el = az_el_from_vector(self.uav_pos - sa.center)
            est = estimate_subarray_doa_music(
                snap["Y_subarrays"][k], sa.offsets, self.geom.wavelength, grid_2d=self.grid_2d
            )
            az_err_deg = abs(np.rad2deg((est["az"] - true_az + np.pi) % (2 * np.pi) - np.pi))
            el_err_deg = abs(np.rad2deg(est["el"] - true_el))
            self.assertLess(az_err_deg, 0.25)
            self.assertLess(el_err_deg, 0.25)

    def test_4_noiseless_3d_localization_accuracy(self) -> None:
        rng = np.random.default_rng(456)
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap = generate_snapshots(
            ch["h_total"], self.geom.subarray_slices, snr_db=60.0, num_snapshots=200, rng=rng
        )
        res_2step = localize_two_step(snap["Y_subarrays"], self.geom, grid_2d=self.grid_2d)
        res_nc = localize_nc_dpd(snap["Y_subarrays"], self.geom, grid_3d=self.grid_3d)
        res_coh = localize_coherent_nf_music(
            snap["Y_full"], self.geom, coarse_pos=res_nc["pos_hat"], steering_mode="hybrid"
        )
        # Note: Two-Step and NC-DPD use planar-wave approximation (tiny <0.1m bias at r~145m);
        # Coherent NF-MUSIC uses hybrid near-field steering and achieves sub-centimeter accuracy.
        self.assertLess(np.linalg.norm(res_2step["pos_ls"] - self.uav_pos), 0.15)
        self.assertLess(np.linalg.norm(res_2step["pos_gn"] - self.uav_pos), 0.15)
        self.assertLess(np.linalg.norm(res_nc["pos_hat"] - self.uav_pos), 0.15)
        self.assertLess(np.linalg.norm(res_coh["pos_hat"] - self.uav_pos), 0.05)

    def test_5_inter_subarray_phase_invariance(self) -> None:
        rng = np.random.default_rng(789)
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap0 = generate_snapshots(
            ch["h_total"], self.geom.subarray_slices, snr_db=15.0, num_snapshots=150, rng=rng
        )
        psi = np.array([0.7, -1.9, 2.4, -0.3])
        Y_rot = [Y_k * np.exp(1j * p_k) for Y_k, p_k in zip(snap0["Y_subarrays"], psi)]

        res0 = localize_two_step(snap0["Y_subarrays"], self.geom, grid_2d=self.grid_2d)
        res1 = localize_two_step(Y_rot, self.geom, grid_2d=self.grid_2d)
        nc0 = localize_nc_dpd(snap0["Y_subarrays"], self.geom, grid_3d=self.grid_3d)
        nc1 = localize_nc_dpd(Y_rot, self.geom, grid_3d=self.grid_3d)

        self.assertLess(np.linalg.norm(res0["pos_gn"] - res1["pos_gn"]), 1e-6)
        self.assertLess(np.linalg.norm(nc0["pos_hat"] - nc1["pos_hat"]), 1e-6)

    def test_6_crlb_ordering_and_snapshot_scaling(self) -> None:
        c_coh_1 = compute_crlb_coherent_nf_3d(self.geom, self.uav_pos, snr_db=10.0, num_snapshots=100)
        c_coh_4 = compute_crlb_coherent_nf_3d(self.geom, self.uav_pos, snr_db=10.0, num_snapshots=400)
        c_nc_1 = compute_crlb_noncoherent_3d(self.geom, self.uav_pos, snr_db=10.0, num_snapshots=100)
        c_doa = compute_crlb_local_doa(self.geom, self.uav_pos, snr_db=10.0, num_snapshots=100)

        self.assertLess(c_coh_1["rmse_3d_m"], c_nc_1["rmse_3d_m"])
        self.assertAlmostEqual(c_coh_4["rmse_3d_m"], 0.5 * c_coh_1["rmse_3d_m"], places=10)
        self.assertEqual(len(c_doa["az_rmse_deg"]), self.geom.num_subarrays)

    def test_7_blind_channel_nmse_properties(self) -> None:
        rng = np.random.default_rng(321)
        ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
        # Low-SNR regime where global 4x array gain beats local per-subarray SVD
        snap = generate_snapshots(
            ch["h_total"], self.geom.subarray_slices, snr_db=-10.0, num_snapshots=100, rng=rng
        )

        # Phase invariance check
        h_rot = ch["h_total"] * np.exp(1j * 1.234) * 3.7
        nmse_rot, _ = phase_invariant_nmse(h_rot, ch["h_total"])
        self.assertLess(nmse_rot, 1e-14)

        # Global SVD vs Local SVD at low SNR
        h_loc = estimate_channel_local_svd(snap["Y_subarrays"])
        loc_nmse = np.mean([phase_invariant_nmse(hk, ht)[0] for hk, ht in zip(h_loc, ch["h_subarrays"])])
        h_glob = estimate_channel_global_svd(snap["Y_full"])
        glob_nmse, _ = phase_invariant_nmse(h_glob, ch["h_total"])
        self.assertLess(glob_nmse, loc_nmse)

        # Hybrid shrinkage improves over global SVD in LoS
        res_nc = localize_nc_dpd(snap["Y_subarrays"], self.geom, grid_3d=self.grid_3d)
        res_coh = localize_coherent_nf_music(snap["Y_full"], self.geom, coarse_pos=res_nc["pos_hat"])
        h_hyb = estimate_channel_hybrid_shrinkage(snap["Y_full"], self.geom, res_coh["pos_hat"])
        hyb_nmse, _ = phase_invariant_nmse(h_hyb, ch["h_total"])
        self.assertLess(hyb_nmse, glob_nmse)

    def test_8_coherent_nf_music_no_grating_hop_high_snr(self) -> None:
        rng = np.random.default_rng(2026)
        sq_errs = []
        for _ in range(15):
            ch = generate_channel(self.geom, self.uav_pos, rician_k_db=np.inf, rng=rng)
            snap = generate_snapshots(
                ch["h_total"], self.geom.subarray_slices, snr_db=20.0, num_snapshots=200, rng=rng
            )
            res_nc = localize_nc_dpd(snap["Y_subarrays"], self.geom, grid_3d=self.grid_3d)
            res_coh = localize_coherent_nf_music(
                snap["Y_full"], self.geom, coarse_pos=res_nc["pos_hat"], steering_mode="hybrid"
            )
            sq_errs.append(float(np.sum((res_coh["pos_hat"] - self.uav_pos) ** 2)))
        rmse = float(np.sqrt(np.mean(sq_errs)))
        self.assertLess(rmse, 0.08)

    def test_9_irregular_per_subarray_localization_accuracy(self) -> None:
        # 1) Scrambled compact (R=2.2m): strictly local far-field, all methods < 0.15 m
        geom_cmp = build_irregular_maritime_array(
            subarray_radius_m=2.2, min_spacing_m=0.6, center_jitter_std_m=5.0, seed=101
        )
        rng = np.random.default_rng(909)
        ch_c = generate_channel(geom_cmp, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap_c = generate_snapshots(
            ch_c["h_total"], geom_cmp.subarray_slices, snr_db=25.0, num_snapshots=200, rng=rng
        )
        res_c_2step = localize_two_step(snap_c["Y_subarrays"], geom_cmp, grid_2d=precompute_2d_doa_grids(geom_cmp))
        res_c_nc = localize_nc_dpd(snap_c["Y_subarrays"], geom_cmp, grid_3d=precompute_nc_dpd_grid(geom_cmp))
        res_c_coh = localize_coherent_nf_music(
            snap_c["Y_full"], geom_cmp, coarse_pos=res_c_nc["pos_hat"], steering_mode="exact"
        )
        self.assertLess(np.linalg.norm(res_c_2step["pos_gn"] - self.uav_pos), 0.15)
        self.assertLess(np.linalg.norm(res_c_nc["pos_hat"] - self.uav_pos), 0.15)
        self.assertLess(np.linalg.norm(res_c_coh["pos_hat"] - self.uav_pos), 0.03)

        # 2) Widely scrambled sparse (R=4.0m): local far-field sees ~0.2-0.3m Fresnel bias,
        # while exact spherical-wave Coherent NF-MUSIC still achieves sub-3cm accuracy.
        geom_sp = build_irregular_maritime_array(
            subarray_radius_m=4.0, min_spacing_m=1.0, center_jitter_std_m=10.0, seed=202
        )
        ch_s = generate_channel(geom_sp, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap_s = generate_snapshots(
            ch_s["h_total"], geom_sp.subarray_slices, snr_db=25.0, num_snapshots=200, rng=rng
        )
        res_s_2step = localize_two_step(snap_s["Y_subarrays"], geom_sp, grid_2d=precompute_2d_doa_grids(geom_sp))
        res_s_nc = localize_nc_dpd(snap_s["Y_subarrays"], geom_sp, grid_3d=precompute_nc_dpd_grid(geom_sp))
        res_s_coh = localize_coherent_nf_music(
            snap_s["Y_full"], geom_sp, coarse_pos=res_s_nc["pos_hat"], steering_mode="exact"
        )
        self.assertLess(np.linalg.norm(res_s_2step["pos_gn"] - self.uav_pos), 0.35)
        self.assertLess(np.linalg.norm(res_s_nc["pos_hat"] - self.uav_pos), 0.25)
        self.assertLess(np.linalg.norm(res_s_coh["pos_hat"] - self.uav_pos), 0.03)

    def test_10_irregular_vectorized_matches_general_steering(self) -> None:
        geom_irr = build_irregular_maritime_array(
            subarray_radius_m=4.0, min_spacing_m=1.0, center_jitter_std_m=10.0, seed=202
        )
        rng = np.random.default_rng(1010)
        ch = generate_channel(geom_irr, self.uav_pos, rician_k_db=np.inf, rng=rng)
        snap = generate_snapshots(
            ch["h_total"], geom_irr.subarray_slices, snr_db=20.0, num_snapshots=100, rng=rng
        )
        u1 = localize_coherent_nf_music(
            snap["Y_full"], geom_irr, coarse_pos=self.uav_pos, steering_mode="hybrid", refine=False
        )["u1"]
        test_pts = np.array(
            [
                [20.0, 15.0, 100.0],
                [18.5, 16.2, 98.4],
                [22.1, 13.7, 102.3],
            ],
            dtype=float,
        )
        for mode in ("hybrid", "exact"):
            B_ref = global_nearfield_steering(geom_irr, test_pts, mode=mode)
            B_ref_norm = B_ref / np.linalg.norm(B_ref, axis=0, keepdims=True)
            ref_scores = np.abs(u1.conj() @ B_ref_norm) ** 2

            # Verify single-point evaluation and refine=True consistency
            k0 = 2.0 * np.pi / geom_irr.wavelength
            centers = geom_irr.subarray_centers
            offsets_all = np.stack([sa.offsets for sa in geom_irr.subarrays], axis=0)
            if mode == "hybrid":
                diff = test_pts[:, None, :] - centers[None, :, :]
                r_k = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)
                u_k = diff / r_k[:, :, None]
                local_proj = np.einsum("kmc,gkc->gkm", offsets_all, u_k)
                center_term = np.exp(-1j * k0 * r_k) / r_k
                B_vec = (center_term[:, :, None] * np.exp(1j * k0 * local_proj)).reshape(test_pts.shape[0], -1)
                norms_sq = np.sum(np.abs(B_vec) ** 2, axis=1)
                vec_scores = (np.abs(B_vec @ u1.conj()) ** 2) / norms_sq
            else:
                diff = test_pts[:, None, :] - geom_irr.all_positions[None, :, :]
                r = np.maximum(np.linalg.norm(diff, axis=-1), 1e-6)
                B_vec = np.exp(-1j * k0 * r) / r
                norms_sq = np.sum(1.0 / (r * r), axis=1)
                vec_scores = (np.abs(B_vec @ u1.conj()) ** 2) / norms_sq
            self.assertLess(float(np.max(np.abs(vec_scores - ref_scores))), 1e-12)


if __name__ == "__main__":
    unittest.main()
