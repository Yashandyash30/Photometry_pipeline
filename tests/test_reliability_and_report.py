"""Phase B.2 unit tests: reliability auditor, dark-bleed masking, radial profile, and Markdown reports."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from photpipe.photometry import (
    build_empirical_psf_stamp,
    compute_linearity_ceiling,
    compute_radial_aperture_profile,
    empirical_sky_forced_psf_limits,
    plot_psf_model_and_map,
    plot_radial_aperture_profile,
)
from photpipe.reliability import evaluate_detection_reliability
from photpipe.report import audit_autophot_reduced_dir, write_markdown_report


def _add_star(img: np.ndarray, x0: float, y0: float, flux: float, sigma: float) -> None:
    ny, nx = img.shape
    yy, xx = np.ogrid[:ny, :nx]
    g = np.exp(-0.5 * (((xx - x0) ** 2 + (yy - y0) ** 2) / (sigma ** 2)))
    img += flux * (g / np.sum(g))


class TestReliabilityAndReport(unittest.TestCase):
    def test_host_wing_false_detection_and_clean_detection(self):
        # Host-wing false detection: centroid walk + nearby source + forced mismatch
        rel_bad = evaluate_detection_reliability(
            {
                "detected": True,
                "free_detected": True,
                "subtract_requested": False,
                "subtraction_applied": False,
                "fwhm_arcsec": 1.6,
                "delta_pos_arcsec": 1.15,
                "forced_snr": 1.2,
                "nearby_source_dist_arcsec": 2.03,
                "cal_mag": 21.42,
                "ul_3sig_cal": 22.6,
                "n_zp_stars": 12,
                "zp_err": 0.01,
            },
            mode="grb",
            engine="daophot",
        )
        self.assertEqual(rel_bad["verdict"], "SUSPECT_FALSE_DETECTION")
        codes = {c["code"] for c in rel_bad["checks"]}
        self.assertIn("CENTROID_WALK", codes)
        self.assertIn("NEARBY_SOURCE_CONTAMINATION", codes)
        self.assertIn("FORCED_VS_FREE_MISMATCH", codes)

        # Clean genuine point-source detection (no nearby source, small offset, high forced SNR)
        rel_ok = evaluate_detection_reliability(
            {
                "detected": True,
                "free_detected": True,
                "subtract_requested": False,
                "subtraction_applied": False,
                "fwhm_arcsec": 1.6,
                "delta_pos_arcsec": 0.12,
                "forced_snr": 9.5,
                "cal_mag": 20.5,
                "ul_3sig_cal": 22.6,
                "n_zp_stars": 12,
                "zp_err": 0.01,
            },
            mode="grb",
            engine="daophot",
        )
        self.assertEqual(rel_ok["verdict"], "RELIABLE")

    def test_non_detection_verdict_precedence_with_warnings(self):
        # Clean non-detection with negative bleed & ZP warnings must remain NON_DETECTION_UPPER_LIMIT
        rel = evaluate_detection_reliability(
            {
                "detected": False,
                "free_detected": False,
                "forced_snr": -2.5,
                "ul_3sig_cal": 19.5,
                "n_neg_bleed_px": 120,
                "n_zp_stars": 4,
                "zp_err": 0.04,
            },
            mode="grb",
            engine="daophot",
        )
        self.assertEqual(rel["verdict"], "NON_DETECTION_UPPER_LIMIT")
        codes = {c["code"] for c in rel["checks"]}
        self.assertIn("NEGATIVE_BLEED_CONTAMINATION", codes)
        self.assertIn("ZP_HEALTH", codes)

        # Single cold pixel (< 5) should not trigger NEGATIVE_BLEED_CONTAMINATION
        rel_1px = evaluate_detection_reliability(
            {"detected": False, "free_detected": False, "n_neg_bleed_px": 2, "n_zp_stars": 10, "zp_err": 0.01},
            mode="grb",
            engine="daophot",
        )
        self.assertNotIn("NEGATIVE_BLEED_CONTAMINATION", {c["code"] for c in rel_1px["checks"]})

    def test_dark_bleed_masking_in_empirical_ul_and_radial_profile_gate(self):
        rng = np.random.default_rng(11)
        ny, nx = 220, 220
        sky_med, sky_std = 55000.0, 200.0
        img = rng.normal(sky_med, sky_std, size=(ny, nx))
        fwhm = 4.0
        sigma = fwhm / 2.35482

        stars_0b = [(40.0, 40.0), (180.0, 40.0), (40.0, 180.0), (180.0, 180.0), (110.0, 175.0)]
        for sx, sy in stars_0b:
            _add_star(img, sx, sy, 120000.0, sigma)

        # Inject a dark negative bleed patch in the blank-sky annulus region
        img[70:105, 65:95] = 25000.0

        psf_stamp = build_empirical_psf_stamp(img, [(sx + 1, sy + 1) for sx, sy in stars_0b], fwhm=fwhm, coords_1based=True)
        self.assertIsNotNone(psf_stamp)

        tx, ty = 110.0, 110.0
        lim = empirical_sky_forced_psf_limits(img, psf_stamp, tx, ty, n_sites=50, fwhm=fwhm, zp_vpsf=6.2)
        self.assertTrue(math.isfinite(lim["ul_3sig_cal"]))
        # Should not be catastrophically ruined by the 25,000 ADU dark patch
        self.assertGreater(lim["ul_3sig_cal"], 17.5)

        # Faint target (core S/N < 5) should gate radial_excess_mag to NaN and still plot cleanly
        prof_faint = compute_radial_aperture_profile(img, psf_stamp, tx, ty, fwhm=fwhm, pixel_scale=0.4)
        self.assertFalse(math.isfinite(prof_faint["radial_excess_mag"]))

        # Bright target + nearby bright companion -> triggers radial excess
        _add_star(img, tx, ty, 30000.0, sigma)
        _add_star(img, tx + 2.5 * fwhm, ty, 80000.0, sigma)
        prof_blend = compute_radial_aperture_profile(img, psf_stamp, tx, ty, fwhm=fwhm, pixel_scale=0.4)
        self.assertGreater(prof_blend["core_1fwhm_snr"], 5.0)
        self.assertGreater(prof_blend["radial_excess_mag"], 0.35)

        with tempfile.TemporaryDirectory() as tmp:
            p_png = plot_radial_aperture_profile(prof_faint, Path(tmp) / "rad_faint.png", target_name="T", filter_band="z")
            self.assertTrue(p_png.is_file() and p_png.stat().st_size > 5000)

    def test_autophot_audit_and_markdown_report_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            red = Path(tmp) / "autophot_subtract_REDUCED"
            stem_dir = red / "img_i_wcs"
            stem_dir.mkdir(parents=True)
            # Create one real PNG and leave others absent to test graceful skipping
            real_png = stem_dir / "Optimum_Aperture_img_i_wcs.png"
            real_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")

            csv_p = red / "LightCurve_Output.csv"
            csv_p.write_text(
                "filename,filter,mag_psf,mag_psf_err,snr_psf,is_detection,limiting_mag_3s2n,limiting_mag_5s2n,"
                "zp_psf,zp_psf_err,zp_psf_nsrc,fwhm_psf,separation,preformsubtractioned\n"
                "img_i_wcs,i,21.42,0.09,11.0,True,22.6,22.0,27.5,0.02,15,3.9,1.16,False\n",
                encoding="utf-8",
            )

            res = audit_autophot_reduced_dir(
                red, target_name="GRB261010A", target_ra=248.74775, target_dec=26.582611, subtract_requested=True, mode="grb"
            )
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["reliability"]["verdict"], "SUSPECT_FALSE_DETECTION")
            codes = {c["code"] for c in res[0]["reliability"]["checks"]}
            self.assertIn("SUBTRACTION_NOT_APPLIED", codes)
            self.assertIn("CENTROID_WALK", codes)

            md_text = Path(res[0]["report_md"]).read_text(encoding="utf-8")
            self.assertIn("![Optimum_Aperture_img_i_wcs](img_i_wcs/Optimum_Aperture_img_i_wcs.png)", md_text)
            self.assertNotIn(str(red), md_text)

            # Missing PNG passed explicitly must be skipped cleanly
            md2 = Path(tmp) / "sub" / "manual_report.md"
            write_markdown_report(
                {"target_name": "T", "filter_band": "i", "science_mode": "grb", "engine": "daophot"},
                {"verdict": "RELIABLE", "recommended_result": "OK", "checks": []},
                {"finding_chart_png": str(Path(tmp) / "does_not_exist.png"), "radial_aperture_profile_png": str(real_png)},
                md2,
            )
            md2_text = md2.read_text(encoding="utf-8")
            self.assertNotIn("does_not_exist.png", md2_text)
            self.assertIn("../autophot_subtract_REDUCED/img_i_wcs/Optimum_Aperture_img_i_wcs.png", md2_text)

    def test_high_sky_linearity_expanding_ul_and_psf_map(self):
        # 1. Headroom-aware linearity ceiling
        self.assertAlmostEqual(compute_linearity_ceiling(65000.0, 56000.0), 63050.0)
        self.assertAlmostEqual(compute_linearity_ceiling(65000.0, 500.0), 55325.0)

        # 2. Expanding-annulus sky-site recovery when local annulus is masked
        rng = np.random.default_rng(77)
        ny, nx = 260, 260
        img = rng.normal(1000.0, 20.0, size=(ny, nx))
        fwhm = 4.0
        sigma = fwhm / 2.35482
        stars_0b = [(35.0, 35.0), (225.0, 35.0), (35.0, 225.0), (225.0, 225.0), (130.0, 230.0)]
        for sx, sy in stars_0b:
            _add_star(img, sx, sy, 50000.0, sigma)

        psf = build_empirical_psf_stamp(img, [(sx + 1, sy + 1) for sx, sy in stars_0b], fwhm=fwhm, coords_1based=True)
        self.assertIsNotNone(psf)
        self.assertTrue(np.all(psf >= 0.0))

        # Mask entire local 90px annulus around center (130, 130)
        src_mask = np.zeros((ny, nx), dtype=bool)
        yy, xx = np.ogrid[:ny, :nx]
        src_mask[((xx - 130.0) ** 2 + (yy - 130.0) ** 2) <= 95.0 ** 2] = True
        lim = empirical_sky_forced_psf_limits(img, psf, 130.0, 130.0, source_mask=src_mask, n_sites=40, fwhm=fwhm, zp_vpsf=25.0)
        self.assertFalse(lim["ul_used_analytical_fallback"])
        self.assertGreaterEqual(lim["n_sky_sites_used"], 25)

        # Mask entire frame -> analytical fallback
        lim_fb = empirical_sky_forced_psf_limits(img, psf, 130.0, 130.0, source_mask=np.ones((ny, nx), dtype=bool), n_sites=40, fwhm=fwhm, zp_vpsf=25.0)
        self.assertTrue(lim_fb["ul_used_analytical_fallback"])
        self.assertEqual(lim_fb["n_sky_sites_used"], 0)

        # 3. plot_psf_model_and_map + Section 4 report linking
        with tempfile.TemporaryDirectory() as tmp:
            p_map = plot_psf_model_and_map(
                img, psf, [(sx + 1, sy + 1) for sx, sy in stars_0b],
                pruned_stars_xy=[(60.0, 60.0)], fwhm=fwhm,
                out_png=Path(tmp) / "zero_point" / "T_z_psf_model_and_map.png",
                target_xy=(130.0, 130.0), target_name="T", filter_band="z",
            )
            self.assertTrue(p_map.is_file() and p_map.stat().st_size > 5000)

            md_p = Path(tmp) / "T_z_grb_report.md"
            write_markdown_report(
                {"target_name": "T", "filter_band": "z", "science_mode": "grb", "engine": "daophot"},
                {"verdict": "NON_DETECTION_UPPER_LIMIT", "recommended_result": "Review", "checks": []},
                {"psf_model_and_map_png": str(p_map)},
                md_p,
            )
            self.assertIn("zero_point/T_z_psf_model_and_map.png", md_p.read_text(encoding="utf-8"))

    def test_new_reliability_guardrails_and_qualified_ul_recommendation(self):
        rel = evaluate_detection_reliability(
            {
                "detected": False,
                "free_detected": False,
                "n_psf_stars": 3,
                "n_sky_sites_used": 8,
                "ul_used_analytical_fallback": True,
                "sky_med": 56000.0,
                "sat_val": 65000.0,
                "n_neg_bleed_px": 150,
                "ul_3sig_cal": 19.0,
            },
            mode="grb",
            engine="daophot",
        )
        self.assertEqual(rel["verdict"], "NON_DETECTION_UPPER_LIMIT")
        codes = {c["code"] for c in rel["checks"]}
        self.assertIn("POOR_PSF_MODEL", codes)
        self.assertIn("LOW_UL_SKY_SITES", codes)
        self.assertIn("HIGH_SKY_NEAR_SATURATION", codes)
        self.assertIn("manual review required", rel["recommended_result"].lower())

    def test_autophot_audit_external_stem_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "autophot_direct_REDUCED"
            stem_dir = rdir / "NGC253_R"
            stem_dir.mkdir(parents=True)
            (stem_dir / "PSF_Image_NGC253_R.png").write_bytes(b"png")
            (stem_dir / "Zeropoint_NGC253_R.png").write_bytes(b"png")
            (rdir / "LightCurve_Output.csv").write_text(
                "filename,filter,is_detection,preformsubtractioned,fwhm_psf,snr_psf,mag_psf,mag_psf_err,limiting_mag_3s2n,zp_psf,zp_psf_err,zp_psf_nsrc\n"
                "NGC253_R.fits,R,True,False,4.0,18.5,19.25,0.06,22.1,25.4,0.02,15\n",
                encoding="utf-8",
            )
            rows = audit_autophot_reduced_dir(rdir, target_name="NGC253", mode="resolved_galaxy")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["stem"], "NGC253_R")
            rep_md = Path(rows[0]["report_md"])
            self.assertEqual(rep_md.name, "NGC253_R_autophot_report.md")
            self.assertTrue(rep_md.is_file())
            txt = rep_md.read_text(encoding="utf-8")
            self.assertIn("NGC253_R/PSF_Image_NGC253_R.png", txt)
            self.assertIn("NGC253_R/Zeropoint_NGC253_R.png", txt)

    def test_autophot_pipeline_log_matches_daophot_sections_and_calib_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "autophot_direct_REDUCED"
            stem_dir = rdir / "GRB_r_wcs"
            stem_dir.mkdir(parents=True)
            (stem_dir / "Zeropoint_GRB_r_wcs.png").write_bytes(b"png")
            (stem_dir / "Calib_GRB_r_wcs.csv").write_text(
                "# Output dictionary\n"
                "#filename: GRB_r_wcs\n"
                "RA,DEC,r,r_err,inst_r_PSF,inst_r_PSF_err,snr_psf,reduced_chi2\n"
                "248.646069,26.684278,18.013,0.004,-9.714,0.012,85.2,1.15\n"
                "248.651234,26.690111,18.540,0.006,-9.190,0.018,62.4,1.08\n",
                encoding="utf-8",
            )
            (rdir / "LightCurve_Output.csv").write_text(
                "filename,filename_path,date,mjd,filter,is_detection,preformsubtractioned,"
                "fwhm_psf,image_fwhm,psf_model,background_method,background_residual_sigma,"
                "snr_psf,snr_ap,mag_psf,mag_psf_err,mag_ap,mag_ap_err,"
                "inst_mag_psf,inst_mag_psf_err,inst_mag_ap,inst_mag_ap_err,"
                "limiting_mag_3s2n,limiting_mag_5s2n,limiting_mag,zp_psf,zp_psf_err,zp_psf_nsrc,zp_psf_neff,"
                "zp_ap,zp_ap_err,zp_ap_nsrc,zp_ap_neff,zp_ap_psf_offset,zp_ap_psf_offset_err,"
                "zp_ref,magsys,has_color_term,color_term_psf,color_term_psf_err,color_term_ap,color_term_ap_err,color_index,"
                "ra,dec,xpix,ypix,separation,reduced_chi2,telescope,instrument,exposure_time,airmass,"
                "detection_reason,epoch_verdict,photometry_flags,quality_flags\n"
                "GRB_r_wcs,/tmp/GRB_r_wcs.fits,2026-10-14 19:55:29,61327.83020,r,True,False,"
                "3.81,3.81,epsf,mesh,1.01,12.5,10.2,21.45,0.09,21.30,0.11,"
                "-6.277,0.088,-6.339,0.108,22.80,22.25,22.80,27.727,0.021,61,33.3,"
                "27.639,0.024,61,10.1,-0.088,0.007,pan_starrs_r,abmag,False,NaN,NaN,NaN,NaN,NaN,"
                "248.74775,26.58261,967.5,964.4,0.12,1.12,3.6m DOT,dot_adfosc_2x2,300.0,1.05,"
                "primary_snr,ok,0,0\n",
                encoding="utf-8",
            )
            rows = audit_autophot_reduced_dir(
                rdir, target_name="GRB261010A", target_ra=248.74775, target_dec=26.58261, mode="grb"
            )
            self.assertEqual(len(rows), 1)
            plog = Path(rows[0]["pipeline_log"])
            self.assertEqual(plog.name, "GRB_r_wcs_autophot_pipeline.log")
            self.assertTrue(plog.is_file())
            ltxt = plog.read_text(encoding="utf-8")
            self.assertIn("PIPELINE RUN: GRB261010A", ltxt)
            self.assertIn("--- IMAGE QUALITY SUMMARY ---", ltxt)
            self.assertIn("--- ZERO POINT CALIBRATION ---", ltxt)
            self.assertIn("Calibration Stars (2 matched from Calib_GRB_r_wcs.csv):", ltxt)
            self.assertIn("248.646069", ltxt)
            self.assertIn("27.7270", ltxt)
            self.assertIn("--- PHOTOMETRY RESULTS ---", ltxt)
            self.assertIn("FINAL PSF MAG   : 21.450 ± 0.090 mag (r-band)", ltxt)
            self.assertIn("--- RELIABILITY AUDIT ---", ltxt)


if __name__ == "__main__":
    unittest.main()
