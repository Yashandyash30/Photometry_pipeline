"""Hermetic unit tests for Phase 1-3: auto-trim, 4-box trim GUI, and 19-column Stage 5 CSV."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from photpipe import config as cfg_mod
from photpipe import gui as gui_mod
from photpipe import preproc_py
from photpipe import report as rep_mod
from photpipe import trim as trim_mod


def _write_2d_fits(path: Path, data: np.ndarray, header: dict | None = None) -> Path:
    hdr = fits.Header()
    for k, v in (header or {}).items():
        hdr[k] = v
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(str(path), overwrite=True)
    return path


class TestAutoTrimAndStage1Consistency(unittest.TestCase):
    def test_trimsec_datasec_parsing_and_crpix_shift(self):
        # 1-based inclusive [11:190, 21:180] on (200, 200) -> left=10, right=10, bottom=20, top=20
        self.assertEqual(trim_mod.parse_fits_section("[11:190, 21:180]", (200, 200)), (20, 10, 20, 10))
        self.assertIsNone(trim_mod.parse_fits_section("[0:190, 1:180]", (200, 200)))
        self.assertIsNone(trim_mod.parse_fits_section("[1:250, 1:180]", (200, 200)))
        self.assertIsNone(trim_mod.parse_fits_section("invalid", (200, 200)))

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            img = np.full((200, 200), 500.0, dtype=np.float32)
            src = _write_2d_fits(
                t / "raw.fits",
                img,
                header={"TRIMSEC": "[11:190, 21:180]", "CRPIX1": 100.5, "CRPIX2": 95.25},
            )
            det = trim_mod.detect_overscan_trim(science_files=[src], trim_mode="header", enable_trim=True)
            self.assertEqual((det["bottom"], det["left"], det["top"], det["right"]), (20, 10, 20, 10))
            self.assertEqual(det["source"], "header")

            trimmed = trim_mod.trim_frame_list(
                [src], t / "out", trim_bottom=20, trim_left=10, trim_top=20, trim_right=10
            )
            self.assertEqual(len(trimmed), 1)
            with fits.open(trimmed[0]) as hdul:
                self.assertEqual(hdul[0].data.shape, (160, 180))
                self.assertAlmostEqual(float(hdul[0].header["CRPIX1"]), 90.5, places=4)
                self.assertAlmostEqual(float(hdul[0].header["CRPIX2"]), 75.25, places=4)
                self.assertTrue(any("Trimmed edges:" in str(h) for h in hdul[0].header.get("HISTORY", [])))

            # Fast no-op when all 4 margins are 0
            noop = trim_mod.trim_frame_list([src], t / "noop", 0, 0, 0, 0)
            self.assertEqual(noop, [str(src)])
            self.assertFalse((t / "noop").exists())

    def test_synthetic_dot4k_overscan_signature_exact_101(self):
        """Synthetic 10s DOT 4K signature: bottom=101, right=101, top=0, left=0."""
        rng = np.random.default_rng(42)
        h, w = 2148, 2148
        img = rng.normal(499.0, 3.0, size=(h, w)).astype(np.float32)

        # Left edge bright amp-glow gradient (505-513 ADU) — active CCD, must stay left=0
        x_ramp = np.linspace(14.0, 0.0, 80, dtype=np.float32)
        img[:, :80] += x_ramp[None, :]

        # Bottom overscan: y=0..99 at ~486 ADU, y=100 transition at ~494 ADU
        img[:100, :] = rng.normal(486.0, 2.5, size=(100, w)).astype(np.float32)
        img[100, :] = rng.normal(494.0, 2.5, size=(w,)).astype(np.float32)

        # Right overscan: x=2048..2146 at ~485 ADU, x=2147 hot rim at 665, x=2047 seam at 827
        img[:, 2048:2147] = rng.normal(485.0, 2.5, size=(h, 99)).astype(np.float32)
        img[:, 2147] = rng.normal(665.0, 5.0, size=(h,)).astype(np.float32)
        img[:, 2047] = rng.normal(827.0, 5.0, size=(h,)).astype(np.float32)

        res = trim_mod.detect_overscan_trim_from_array(img, is_flat=False)
        self.assertEqual(
            (res["bottom"], res["right"], res["top"], res["left"]),
            (101, 101, 0, 0),
        )
        self.assertEqual(res["source"], "science_overscan")

    def test_black_borders_illuminated_flat_clean_sky_safety_cap_and_manual_override(self):
        rng = np.random.default_rng(7)

        # (b) Black / zero / NaN borders on left=12, right=15, bottom=18
        blk = rng.normal(300.0, 4.0, size=(400, 400)).astype(np.float32)
        blk[:18, :] = 0.0
        blk[:, :12] = np.nan
        blk[:, -15:] = 0.0
        res_blk = trim_mod.detect_overscan_trim_from_array(blk, is_flat=False)
        self.assertEqual((res_blk["bottom"], res_blk["left"], res_blk["top"], res_blk["right"]), (18, 12, 0, 15))
        self.assertEqual(res_blk["source"], "black_border")

        # (c) Illuminated flat with unilluminated overscan strip on right=24, bottom=20
        flt = rng.normal(25000.0, 120.0, size=(512, 512)).astype(np.float32)
        flt[:20, :] = rng.normal(500.0, 3.0, size=(20, 512)).astype(np.float32)
        flt[:, -24:] = rng.normal(500.0, 3.0, size=(512, 24)).astype(np.float32)
        res_flt = trim_mod.detect_overscan_trim_from_array(flt, is_flat=True)
        self.assertEqual((res_flt["bottom"], res_flt["left"], res_flt["top"], res_flt["right"]), (20, 0, 0, 24))
        self.assertEqual(res_flt["source"], "flat")

        # (d) Clean noisy sky frame with bright stars near edges -> (0, 0, 0, 0)
        sky = rng.normal(450.0, 6.0, size=(512, 512)).astype(np.float32)
        for cy, cx in ((15, 250), (495, 260), (255, 18), (260, 495)):
            yy, xx = np.ogrid[:512, :512]
            sky += 4000.0 * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / 9.0)
        res_sky = trim_mod.detect_overscan_trim_from_array(sky, is_flat=False)
        self.assertEqual((res_sky["bottom"], res_sky["left"], res_sky["top"], res_sky["right"]), (0, 0, 0, 0))
        self.assertEqual(res_sky["source"], "none")

        # (e) Over-trim safety cap: reject-to-0 (NEVER clamp) + warning
        rej_m, _, rej_warns = trim_mod._apply_safety_caps((260, 0, 0, 0), (2148, 2148), max_trim_px=220)
        self.assertEqual(rej_m, (0, 0, 0, 0))
        self.assertTrue(any("rejected oversized" in w for w in rej_warns))

        # Synthetic 260 px border with trim_max_px=220 -> rejected to 0 (not clamped to 220)
        oversized = rng.normal(500.0, 3.0, size=(2148, 2148)).astype(np.float32)
        oversized[:260, :] = rng.normal(480.0, 2.0, size=(260, 2148)).astype(np.float32)
        res_over = trim_mod.detect_overscan_trim_from_array(oversized, is_flat=False, max_trim_px=220)
        self.assertEqual(res_over["bottom"], 0)
        self.assertTrue(any("260 px" in w or "rejected oversized" in w for w in res_over["warnings"]))

        # Synthetic 202 px overscan (1x1 DOT 4K scale): passes at trim_max_px=220, rejected at 150
        unbinned = rng.normal(500.0, 3.0, size=(2000, 2000)).astype(np.float32)
        unbinned[:202, :] = rng.normal(480.0, 2.0, size=(202, 2000)).astype(np.float32)
        res_202_ok = trim_mod.detect_overscan_trim_from_array(unbinned, is_flat=False, max_trim_px=220)
        self.assertEqual(res_202_ok["bottom"], 202)
        res_202_rej = trim_mod.detect_overscan_trim_from_array(unbinned, is_flat=False, max_trim_px=150)
        self.assertEqual(res_202_rej["bottom"], 0)
        self.assertTrue(any("rejected oversized" in w for w in res_202_rej["warnings"]))

        # (f) Manual non-zero trim overrides auto; enable_trim=False disables trimming
        with tempfile.TemporaryDirectory() as tmp:
            p_sci = _write_2d_fits(Path(tmp) / "s.fits", blk)
            res_man = trim_mod.detect_overscan_trim(
                science_files=[p_sci],
                trim_mode="auto",
                manual_trim={"bottom": 5, "left": 6, "top": 7, "right": 8},
                enable_trim=True,
            )
            self.assertEqual((res_man["bottom"], res_man["left"], res_man["top"], res_man["right"]), (5, 6, 7, 8))
            self.assertEqual(res_man["source"], "manual")

            res_off = trim_mod.detect_overscan_trim(
                science_files=[p_sci], trim_mode="auto", enable_trim=False
            )
            self.assertEqual((res_off["bottom"], res_off["left"], res_off["top"], res_off["right"]), (0, 0, 0, 0))
            self.assertEqual(res_off["source"], "disabled")

    def test_cube_mode_slice_and_trim_shapes_match_calibration(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 3-D science cube (3, 300, 300) with bottom=20, right=16 overscan
            cube = rng.normal(500.0, 3.0, size=(3, 300, 300)).astype(np.float32)
            cube[:, :20, :] = rng.normal(480.0, 2.0, size=(3, 20, 300)).astype(np.float32)
            cube[:, :, -16:] = rng.normal(480.0, 2.0, size=(3, 300, 16)).astype(np.float32)
            cube_p = t / "sci_cube.fits"
            fits.PrimaryHDU(data=cube).writeto(str(cube_p), overwrite=True)

            bias_p = _write_2d_fits(t / "bias.fits", rng.normal(480.0, 2.0, size=(300, 300)))
            sliced = preproc_py.slice_fits_cube(cube_p, t / "sci" / "sci_slice")
            self.assertEqual(len(sliced), 3)

            det = trim_mod.detect_overscan_trim(science_files=sliced, trim_mode="auto", enable_trim=True)
            self.assertEqual((det["bottom"], det["right"], det["top"], det["left"]), (20, 16, 0, 0))

            t_bias = trim_mod.trim_frame_list(
                [bias_p], t / "bias_out", det["bottom"], det["left"], det["top"], det["right"]
            )
            t_sci = trim_mod.trim_frame_list(
                sliced, t / "sci_out", det["bottom"], det["left"], det["top"], det["right"]
            )
            with fits.open(t_bias[0]) as hb, fits.open(t_sci[0]) as hs:
                self.assertEqual(hb[0].data.shape, (280, 284))
                self.assertEqual(hs[0].data.shape, hb[0].data.shape)


class TestFourBoxTrimGuiHelpers(unittest.TestCase):
    def test_trim_box_roundtrip_none_preservation_and_validation(self):
        # None -> all "0"; roundtrip in auto/header mode preserves None
        self.assertEqual(
            gui_mod.trim_dict_to_box_values(None),
            {"top": "0", "right": "0", "bottom": "0", "left": "0"},
        )
        self.assertIsNone(
            gui_mod.parse_trim_box_values({"top": "0", "right": "", "bottom": "0", "left": "0"}, orig_val=None, trim_mode="auto")
        )
        self.assertIsNone(
            gui_mod.parse_trim_box_values({"top": "0", "right": "0", "bottom": "0", "left": "0"}, orig_val=None, trim_mode="header")
        )

        # Non-zero values -> {bottom, left, top, right}
        out = gui_mod.parse_trim_box_values({"top": "4", "right": "101", "bottom": "101", "left": "0"}, orig_val=None, trim_mode="auto")
        self.assertEqual(out, {"bottom": 101, "left": 0, "top": 4, "right": 101})

        # Partial dict loads cleanly
        self.assertEqual(
            gui_mod.trim_dict_to_box_values({"bottom": 50, "right": 20}),
            {"top": "0", "right": "20", "bottom": "50", "left": "0"},
        )

        # Rejects negatives, decimals, and non-numeric text
        for bad in ("-5", "1.5", "abc"):
            with self.assertRaises(ValueError):
                gui_mod.parse_trim_box_values({"top": bad, "right": "0", "bottom": "0", "left": "0"})

        # Default config has enable_trim=True and trim_mode='auto'
        rcfg = cfg_mod.default_run_config("grb")
        self.assertTrue(rcfg["preproc"]["enable_trim"])
        self.assertEqual(rcfg["preproc"]["trim_mode"], "auto")
        self.assertIsNone(rcfg["preproc"]["trim"])


class TestStage5SummaryCsvExport(unittest.TestCase):
    def test_19_column_csv_headers_normalization_nondetection_and_upsert(self):
        expected_cols = [
            "GRBname", "UTC(DATE-OBS)", "Filter", "exposure(single frame)", "Frames (no)",
            "detection", "mag", "mag_err", "3sigma", "3sigma_err", "5sigma", "5sigma_err",
            "Gain(header)", "ReadN(header)", "fwhm", "skymean", "skystd", "ZP", "ZP_err",
        ]
        self.assertEqual(list(rep_mod.STAGE5_SUMMARY_CSV_COLUMNS), expected_cols)
        self.assertEqual(len(rep_mod.STAGE5_SUMMARY_CSV_COLUMNS), 19)

        # Quirky DOT DATE-OBS normalization
        self.assertEqual(
            rep_mod.normalize_date_obs_iso('2017-11-21"T"19:01:32.627'),
            "2017-11-21T19:01:32.627",
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "05_photometry" / "photometry_summary.csv"

            # 1. Detected multi-frame summed stack with Stage-3 effective headers
            hdr_det = fits.Header()
            hdr_det["DATE-OBS"] = '2017-11-21"T"19:01:32.627'
            hdr_det["EXPTIME"] = 900.0
            hdr_det["COMBINE"] = "sum"
            hdr_det["NCOMBINE"] = 3
            hdr_det["GAIN"] = (5.0, "Effective gain (e-/ADU)")
            hdr_det["RDNOISE"] = (17.3205, "Effective read noise (e-)")

            row_det = rep_mod.build_stage5_csv_row(
                grb_name="GRB171017A",
                header=hdr_det,
                filter_band="R",
                n_frames=3,
                detected=True,
                mag=21.45,
                mag_err=0.08,
                ul_3sig=22.90,
                ul_3sig_err=None,
                ul_5sig=22.35,
                ul_5sig_err=None,
                fwhm_px=6.42,
                sky_mean=499.12,
                sky_std=3.05,
                zp=26.15,
                zp_err=0.03,
                n_sky_sites=80,
            )
            rep_mod.upsert_photometry_summary_csv(csv_p, row_det)

            # 2. Non-detection single frame with MISSING Gain & ReadN headers -> blank mag, mag_err, Gain, ReadN
            hdr_nd = fits.Header()
            hdr_nd["DATE-OBS"] = "2017-11-21 19:20:00.000"
            hdr_nd["EXPTIME"] = 300.0

            row_nd = rep_mod.build_stage5_csv_row(
                grb_name="GRB171017A",
                header=hdr_nd,
                filter_band="I",
                n_frames=1,
                detected=False,
                mag=None,
                mag_err=None,
                ul_3sig=22.10,
                ul_3sig_err=None,
                ul_5sig=21.55,
                ul_5sig_err=None,
                fwhm_px=5.80,
                sky_mean=610.50,
                sky_std=4.10,
                zp=25.80,
                zp_err=0.04,
                n_sky_sites=60,
            )
            rep_mod.upsert_photometry_summary_csv(csv_p, row_nd)

            # 3. Upsert re-run for same (GRBname, Filter, UTC) -> updates in place (no duplicate row)
            row_det_updated = dict(row_det)
            row_det_updated["mag"] = "21.4100"
            rep_mod.upsert_photometry_summary_csv(csv_p, row_det_updated)

            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, expected_cols)
                rows = list(reader)

            self.assertEqual(len(rows), 2)
            r0, r1 = rows[0], rows[1]
            self.assertEqual(r0["UTC(DATE-OBS)"], "2017-11-21T19:01:32.627")
            self.assertEqual(r0["exposure(single frame)"], "300.000")
            self.assertEqual(r0["Frames (no)"], "3")
            self.assertEqual(r0["detection"], "Yes")
            self.assertEqual(r0["mag"], "21.4100")
            self.assertAlmostEqual(float(r0["Gain(header)"]), 5.0, places=2)
            self.assertAlmostEqual(float(r0["ReadN(header)"]), 10.0, places=2)
            self.assertGreater(float(r0["3sigma_err"]), 0.03)
            self.assertGreater(float(r0["5sigma_err"]), 0.03)

            self.assertEqual(r1["UTC(DATE-OBS)"], "2017-11-21T19:20:00.000")
            self.assertEqual(r1["exposure(single frame)"], "300.000")
            self.assertEqual(r1["Frames (no)"], "1")
            self.assertEqual(r1["detection"], "No")
            self.assertEqual(r1["mag"], "")
            self.assertEqual(r1["mag_err"], "")
            self.assertEqual(r1["Gain(header)"], "")
            self.assertEqual(r1["ReadN(header)"], "")

    def test_stage1_trim_diagnostic_plot_headless(self):
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            sci = _write_2d_fits(t / "sci.fits", rng.normal(500.0, 3.0, size=(200, 200)))
            flt = _write_2d_fits(t / "flat.fits", rng.normal(25000.0, 100.0, size=(200, 200)))
            bias = _write_2d_fits(t / "bias.fits", rng.normal(480.0, 2.0, size=(200, 200)))

            # 3-frame non-zero trim
            p3 = trim_mod.save_trim_diagnostic_plot(
                t / "p3.png", science_file=sci, flat_file=flt, bias_file=bias,
                trim_bottom=20, trim_left=0, trim_top=0, trim_right=16, source="science_overscan",
            )
            self.assertIsNotNone(p3)
            self.assertTrue(p3.is_file() and p3.stat().st_size > 1000)

            # 1-frame science-only zero trim & disabled trim
            p1 = trim_mod.save_trim_diagnostic_plot(
                t / "p1.png", science_file=sci,
                trim_bottom=0, trim_left=0, trim_top=0, trim_right=0, source="none",
            )
            self.assertIsNotNone(p1)
            self.assertTrue(p1.is_file() and p1.stat().st_size > 1000)

            p_dis = trim_mod.save_trim_diagnostic_plot(
                t / "p_dis.png", science_file=sci, source="disabled",
                warnings_list=["Auto-trim rejected oversized bottom edge"],
            )
            self.assertIsNotNone(p_dis)
            self.assertTrue(p_dis.is_file() and p_dis.stat().st_size > 1000)

    def test_csv_mode_and_coordinate_gating(self):
        self.assertTrue(rep_mod.should_export_photometry_summary(science_mode="grb"))
        self.assertTrue(rep_mod.should_export_photometry_summary(science_mode="unresolved_galaxy"))
        self.assertTrue(rep_mod.should_export_photometry_summary(science_mode="resolved_galaxy", target_ra=248.7, target_dec=26.5))
        self.assertTrue(rep_mod.should_export_photometry_summary(science_mode="resolved_galaxy", target_xy=(120.5, 240.0)))
        self.assertTrue(rep_mod.should_export_photometry_summary({"science_mode": "resolved_galaxy", "target": {"ra": "16:34:59", "dec": "+26:34:57"}}))
        self.assertFalse(rep_mod.should_export_photometry_summary(science_mode="resolved_galaxy"))
        self.assertFalse(rep_mod.should_export_photometry_summary({"science_mode": "resolved_galaxy", "target": {"ra": None, "dec": None}}))

    def test_stage5b_autophot_19_column_csv_export_and_upsert(self):
        rng = np.random.default_rng(23)
        expected_cols = list(rep_mod.STAGE5_SUMMARY_CSV_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "autophot_direct_REDUCED"
            s_r = rdir / "GRB_R_wcs"
            s_i = rdir / "GRB_I_wcs"
            s_r.mkdir(parents=True)
            s_i.mkdir(parents=True)

            # Synthetic stacked FITS for R (3-frame average with Stage-3 effective GAIN/RDNOISE)
            hdr_r = fits.Header()
            hdr_r["DATE-OBS"] = '2017-11-21"T"19:01:32.627'
            hdr_r["EXPTIME"] = 300.0
            hdr_r["NCOMBINE"] = 3
            hdr_r["COMBINE"] = "average"
            hdr_r["GAIN"] = (15.0, "Effective gain (e-/ADU)")
            hdr_r["RDNOISE"] = (5.7735, "Effective read noise (e-)")
            fits.PrimaryHDU(data=rng.normal(500.0, 3.0, size=(64, 64)).astype(np.float32), header=hdr_r).writeto(
                str(s_r / "GRB_R_wcs.fits"), overwrite=True
            )

            # Synthetic single-frame FITS for I (no GAIN/RDNOISE headers)
            hdr_i = fits.Header()
            hdr_i["DATE-OBS"] = "2017-11-21 19:20:00.000"
            hdr_i["EXPTIME"] = 180.0
            fits.PrimaryHDU(data=rng.normal(600.0, 4.0, size=(64, 64)).astype(np.float32), header=hdr_i).writeto(
                str(s_i / "GRB_I_wcs.fits"), overwrite=True
            )

            # AutoPhOT LightCurve_Output.csv: R detected (only 3-sigma UL provided), I non-detection
            (rdir / "LightCurve_Output.csv").write_text(
                "filename,filename_path,date,filter,is_detection,preformsubtractioned,"
                "fwhm_psf,snr_psf,mag_psf,mag_psf_err,limiting_mag_3s2n,limiting_mag_5s2n,limiting_mag_err,"
                "empirical_n_sites,zp_psf,zp_psf_err,zp_psf_nsrc\n"
                f"GRB_R_wcs,{s_r / 'GRB_R_wcs.fits'},2017-11-21 19:01:32,R,True,False,"
                "4.20,15.0,21.35,0.07,22.80,NaN,0.055,60,26.10,0.025,40\n"
                f"GRB_I_wcs,{s_i / 'GRB_I_wcs.fits'},2017-11-21 19:20:00,I,False,False,"
                "3.90,1.2,22.50,0.50,22.10,21.55,NaN,50,25.80,0.030,35\n",
                encoding="utf-8",
            )

            # Run twice to verify upsert deduplication
            res1 = rep_mod.audit_autophot_reduced_dir(
                rdir, target_name="GRB171017A", target_ra=248.74, target_dec=26.58, mode="grb"
            )
            res2 = rep_mod.audit_autophot_reduced_dir(
                rdir, target_name="GRB171017A", target_ra=248.74, target_dec=26.58, mode="grb"
            )
            self.assertEqual(len(res1), 2)
            self.assertEqual(len(res2), 2)
            csv_p = rdir / "photometry_summary.csv"
            self.assertTrue(csv_p.is_file())

            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, expected_cols)
                rows = list(reader)

            self.assertEqual(len(rows), 2)
            rr, ri = rows[0], rows[1]
            self.assertEqual(rr["UTC(DATE-OBS)"], "2017-11-21T19:01:32.627")
            self.assertEqual(rr["exposure(single frame)"], "300.000")
            self.assertEqual(rr["Frames (no)"], "3")
            self.assertEqual(rr["detection"], "Yes")
            self.assertEqual(rr["mag"], "21.3500")
            self.assertAlmostEqual(float(rr["Gain(header)"]), 5.0, places=2)
            self.assertAlmostEqual(float(rr["ReadN(header)"]), 10.0, places=2)
            self.assertAlmostEqual(float(rr["3sigma"]), 22.80, places=3)
            self.assertAlmostEqual(float(rr["5sigma"]), 22.80 - 2.5 * math.log10(5.0 / 3.0), places=3)
            self.assertAlmostEqual(float(rr["3sigma_err"]), 0.055, places=4)
            self.assertAlmostEqual(float(rr["fwhm"]), 4.20, places=2)
            self.assertAlmostEqual(float(rr["skymean"]), 500.0, delta=2.0)

            self.assertEqual(ri["detection"], "No")
            self.assertEqual(ri["mag"], "")
            self.assertEqual(ri["mag_err"], "")
            self.assertEqual(ri["Gain(header)"], "")
            self.assertEqual(ri["ReadN(header)"], "")
            self.assertGreater(float(ri["3sigma_err"]), 0.03)
            self.assertGreater(float(ri["5sigma_err"]), 0.03)


if __name__ == "__main__":
    unittest.main()
