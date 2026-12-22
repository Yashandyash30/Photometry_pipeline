"""Unit tests for photpipe.photometry: OPT patching, noise scaling, and unresolved_galaxy (M4)."""

from __future__ import annotations

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from astropy.table import Table

from photpipe import config as cfg_mod
from photpipe import photometry as phot_mod


class TestOptAndNoise(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_patch_daophot_opt_stages_template_and_patches_th_hi_wa(self):
        tpl = cfg_mod.REPO_ROOT / "templates" / "opt" / "daophot.opt"
        self.assertTrue(tpl.is_file(), "templates/opt/daophot.opt must exist")
        dst = self.tmp / "daophot.opt"
        shutil.copy2(tpl, dst)

        phot_mod.patch_daophot_opt(
            dst, fwhm=3.8, ga=4.5, re=3.46,
            fi_mult=1.0, ps_mult=3.0, detect_sigma=2.5, saturation=58000.0, watch_progress=-2
        )
        kv = {}
        for ln in dst.read_text(encoding="utf-8").splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                kv[k.strip().upper()[:2]] = float(v.split("#")[0].strip())

        self.assertAlmostEqual(kv["FW"], 3.8, places=2)
        self.assertAlmostEqual(kv["FI"], 3.8, places=2)
        self.assertAlmostEqual(kv["PS"], 11.4, places=2)
        self.assertAlmostEqual(kv["GA"], 4.5, places=2)
        self.assertAlmostEqual(kv["RE"], 3.46, places=2)
        self.assertAlmostEqual(kv["TH"], 2.5, places=2)
        self.assertAlmostEqual(kv["HI"], 58000.0, places=1)
        self.assertEqual(int(kv["WA"]), -2)

    def test_detector_noise_scaling_no_double_scale_and_sum_fix(self):
        # Stage 3 header already has effective GAIN/RDNOISE alongside NCOMBINE+COMBINE -> NO double scaling
        s3 = phot_mod.compute_effective_detector_params(
            gain=15.0, rdnoise=5.7735, n_combine=3, combine="average", header_already_effective=True
        )
        self.assertAlmostEqual(s3["eff_gain"], 15.0, places=4)
        self.assertAlmostEqual(s3["eff_rdnoise"], 5.7735, places=4)
        self.assertEqual(s3["find_frames_str"], "1,1")
        self.assertFalse(s3["rescaled"])

        # Single-frame manual average (N=4)
        avg = phot_mod.compute_effective_detector_params(gain=5.0, rdnoise=10.0, n_combine=4, combine="average")
        self.assertAlmostEqual(avg["eff_gain"], 20.0, places=5)
        self.assertAlmostEqual(avg["eff_rdnoise"], 5.0, places=5)
        self.assertEqual(avg["find_frames_str"], "4,1")

        # Single-frame manual sum (FRAMES_SUM fix: N=4 -> eff_gain=G, eff_rn=sqrt(N)*RN, FIND='1,4')
        sm = phot_mod.compute_effective_detector_params(gain=5.0, rdnoise=10.0, n_combine=4, combine="sum")
        self.assertAlmostEqual(sm["eff_gain"], 5.0, places=5)
        self.assertAlmostEqual(sm["eff_rdnoise"], 20.0, places=5)
        self.assertEqual(sm["find_frames_str"], "1,4")

        # Single-frame manual median (N=6 -> N_eff=4)
        med = phot_mod.compute_effective_detector_params(gain=5.0, rdnoise=10.0, n_combine=6, combine="median")
        self.assertAlmostEqual(med["eff_gain"], 20.0, places=5)
        self.assertAlmostEqual(med["eff_rdnoise"], 5.0, places=5)

    def test_substar_exclusion_and_unresolved_galaxy_kron_recovery(self):
        fwhm = 4.0
        sigma_psf = fwhm / 2.35482
        ny, nx = 256, 256
        yy, xx = np.mgrid[:ny, :nx]
        rng = np.random.default_rng(123)
        sky_level = 500.0
        img = np.full((ny, nx), sky_level, dtype=np.float64) + rng.normal(0.0, 2.0, (ny, nx))

        zp_true = 27.5
        # 6 clean foreground ZP stars (point sources)
        star_coords = [(45, 45), (210, 45), (45, 210), (210, 210), (45, 130), (210, 130)]
        star_mags = [15.5, 16.0, 16.2, 15.8, 16.5, 15.9]
        for (sx, sy), smag in zip(star_coords, star_mags):
            tot_flux = 10.0 ** ((zp_true - smag) / 2.5)
            amp = tot_flux / (2.0 * math.pi * sigma_psf**2)
            img += amp * np.exp(-0.5 * (((xx - sx) ** 2 + (yy - sy) ** 2) / sigma_psf**2))

        # Extended compact host galaxy at center (128, 128), true total mag = 16.0
        gx, gy = 128.0, 128.0
        m_gal_true = 16.0
        gal_flux_true = 10.0 ** ((zp_true - m_gal_true) / 2.5)
        sig_a, sig_b = 4.5, 3.2  # ~2.5x wider than stellar PSF
        gal_amp = gal_flux_true / (2.0 * math.pi * sig_a * sig_b)
        img += gal_amp * np.exp(-0.5 * (((xx - gx) / sig_a) ** 2 + ((yy - gy) / sig_b) ** 2))

        # 1. Verify SUBSTAR exclusion keeps ALL detections within 2.5*FWHM (10 px) of target
        als_tbl = Table({
            "ID": [1, 2, 3, 4],
            "XCENTER": [128.0, 134.0, 150.0, 45.0],
            "YCENTER": [128.0, 130.0, 128.0, 45.0],
        })
        sub_ids, excl_ids = phot_mod.filter_substar_exclusions(als_tbl, gx, gy, fwhm, exclude_radius_fwhm=2.5)
        self.assertEqual(excl_ids, [1, 2])  # dist=0 and dist=6.32 <= 10.0
        self.assertEqual(sub_ids, [3, 4])   # dist=22.0 and dist=117.4 > 10.0

        # 2. Verify ZP_ap on the 6 ZP stars
        zp_tbl = Table({
            "xcenter": [c[0] for c in star_coords],
            "ycenter": [c[1] for c in star_coords],
            "m_ref": star_mags,
            "auto_reject": [""] * len(star_coords),
            "clipped": [False] * len(star_coords),
            "manual_reject": [False] * len(star_coords),
        })
        zp_ap, zp_ap_err, n_used = phot_mod.compute_aperture_zero_point(img, zp_tbl, fwhm, ap_radius_fwhm=4.0)
        self.assertEqual(n_used, 6)
        # m_ap_inst uses DAOPHOT's +25.0 instrumental offset, so ZP_ap == zp_true - 25.0
        self.assertAlmostEqual(zp_ap, zp_true - 25.0, delta=0.02)

        # 3. Verify Kron + ZP_ap recovers true galaxy mag accurately (much better than PSF-sized 1*FWHM aperture)
        gal_phot = phot_mod.measure_unresolved_galaxy_photometry(img, gx, gy, fwhm, gain=5.0, rdnoise=10.0)
        kron_cal = gal_phot["kron_inst_mag"] + zp_ap
        psf_like_ap_cal = gal_phot["cog_mags"][0] + zp_ap  # 1.0 * FWHM aperture

        self.assertAlmostEqual(kron_cal, m_gal_true, delta=0.08)
        self.assertGreater(psf_like_ap_cal - m_gal_true, 0.5)  # small PSF-like aperture misses >0.5 mag

        # 4. Verify 3-panel diagnostic PNG renders cleanly
        diag_png = self.tmp / "gal_diag.png"
        phot_mod.plot_unresolved_galaxy_diagnostic(img, img, gx, gy, fwhm, gal_phot, diag_png, target_name="HostGal")
        self.assertTrue(diag_png.is_file() and diag_png.stat().st_size > 1000)

    def test_adaptive_zp_max_chi_and_target_coord_lock(self):
        # PSF median CHI <= 1.5 keeps base threshold
        eff_lo, rel_lo = phot_mod.compute_adaptive_zp_max_chi(2.0, 1.2)
        self.assertEqual(eff_lo, 2.0)
        self.assertFalse(rel_lo)

        # PSF median CHI = 2.11 relaxes to 1.5 * 2.11 = 3.165 (capped at 3.5)
        eff_hi, rel_hi = phot_mod.compute_adaptive_zp_max_chi(2.0, 2.11)
        self.assertAlmostEqual(eff_hi, 3.165, places=3)
        self.assertTrue(rel_hi)

        # High CHI capped at 3.5
        eff_cap, _ = phot_mod.compute_adaptive_zp_max_chi(2.0, 4.0, cap=3.5)
        self.assertEqual(eff_cap, 3.5)

        # Target lock: adopt_refined_coords=False keeps exact initial coords
        ra_k, dec_k = phot_mod.select_target_search_coords(248.74775, 26.58261, 248.74820, 26.58320, adopt_refined_coords=False)
        self.assertEqual((ra_k, dec_k), (248.74775, 26.58261))
        ra_a, dec_a = phot_mod.select_target_search_coords(248.74775, 26.58261, 248.74820, 26.58320, adopt_refined_coords=True)
        self.assertEqual((ra_a, dec_a), (248.74820, 26.58320))

    def test_unresolved_galaxy_sky_plane_gradient_and_low_snr_cap(self):
        rng = np.random.default_rng(7)
        ny, nx = 200, 200
        yy, xx = np.mgrid[0:ny, 0:nx]
        gx, gy = 100.0, 100.0
        fwhm = 4.0
        sig = 2.0

        # (a) Compact galaxy on a strong linear bright-star halo gradient (20 ADU/px)
        true_flux = 80000.0
        true_inst_mag = -2.5 * np.log10(true_flux) + 25.0
        gal = (true_flux / (2.0 * np.pi * sig**2)) * np.exp(-0.5 * ((xx - gx) ** 2 + (yy - gy) ** 2) / sig**2)
        bg = 1000.0 + 18.0 * (xx - gx) - 12.0 * (yy - gy) + rng.normal(0.0, 5.0, size=(ny, nx))
        img_grad = bg + gal

        res_plane = phot_mod.measure_unresolved_galaxy_photometry(
            img_grad, gx, gy, fwhm=fwhm, gain=2.0, rdnoise=5.0, use_sky_plane=True
        )
        self.assertEqual(res_plane["sky_method"], "plane")
        self.assertGreater(res_plane["sky_grad_adu_per_px"], 15.0)
        self.assertLess(abs(res_plane["kron_inst_mag"] - true_inst_mag), 0.05)
        self.assertLess(abs(res_plane["cog_inst_mag"] - true_inst_mag), 0.05)

        # (b) Low-S/N (~4 sigma) source triggers LOW_SNR_FALLBACK_PSF and caps a_kron <= 3.0*FWHM
        faint_flux = 160.0
        gal_faint = (faint_flux / (2.0 * np.pi * sig**2)) * np.exp(-0.5 * ((xx - gx) ** 2 + (yy - gy) ** 2) / sig**2)
        img_faint = 1000.0 + rng.normal(0.0, 12.0, size=(ny, nx)) + gal_faint
        res_lo = phot_mod.measure_unresolved_galaxy_photometry(
            img_faint, gx, gy, fwhm=fwhm, gain=2.0, rdnoise=5.0, use_sky_plane=True
        )
        self.assertIn("LOW_SNR_FALLBACK_PSF", res_lo["flags"])
        self.assertLessEqual(res_lo["kron_a_px"], 3.0 * fwhm + 1e-6)

    def test_stage5_detector_params_n_eff_and_daophot_opt_adu_units(self):
        import importlib
        from unittest import mock

        s5 = importlib.import_module("stages.stage5_daophot")
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(s5, "WORK_DIR", tmp), \
                 mock.patch.object(s5, "DETECTOR_PARAMS_MODE", "fits_header"), \
                 mock.patch.object(s5, "FRAMES_AVG", 3), \
                 mock.patch.object(s5, "_RUN_CFG", None), \
                 mock.patch.object(s5, "_INSTRUMENT_CFG", None):
                # 1. Single-frame FITS (GAIN=5, RDNOISE=10, no NCOMBINE) -> n_eff=1, GA=5.000, RE=2.000 ADU
                hdr_single = {"GAIN": 5.0, "RDNOISE": 10.0}
                d1 = s5.resolve_detector_params(hdr_single)
                self.assertEqual(d1["n_combine"], 1)
                self.assertAlmostEqual(d1["eff_gain"], 5.0, places=4)
                self.assertAlmostEqual(d1["eff_rn"], 10.0, places=4)
                self.assertAlmostEqual(d1["re_adu"], 2.0, places=4)
                s5.update_daophot_opt(fwhm=4.0, header=hdr_single)
                opt1 = (Path(tmp) / "daophot.opt").read_text(encoding="utf-8")
                self.assertIn("GA = 5.000", opt1)
                self.assertIn("RE = 2.000", opt1)

                # 2. Stacked FITS (NCOMBINE=3, GAIN=5, RDNOISE=10) -> eff_gain=15.0, eff_rn=5.7735, GA=15.000, RE=1.155 ADU
                hdr_stack = {"NCOMBINE": 3, "GAIN": 5.0, "RDNOISE": 10.0}
                d3 = s5.resolve_detector_params(hdr_stack)
                self.assertEqual(d3["n_combine"], 3)
                self.assertAlmostEqual(d3["eff_gain"], 15.0, places=4)
                self.assertAlmostEqual(d3["eff_rn"], 10.0 / math.sqrt(3.0), places=4)
                self.assertAlmostEqual(d3["re_adu"], 10.0 / (5.0 * math.sqrt(3.0)), places=4)
                s5.update_daophot_opt(fwhm=4.0, header=hdr_stack)
                opt3 = (Path(tmp) / "daophot.opt").read_text(encoding="utf-8")
                self.assertIn("GA = 15.000", opt3)
                self.assertIn("RE = 1.155", opt3)


if __name__ == "__main__":
    unittest.main()
