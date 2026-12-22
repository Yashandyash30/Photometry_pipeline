"""Phase A unit tests: widget-free GUI saves, finding charts, VizieR failover, and Stage 5 logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from photpipe.catalogs import (
    VIZIER_MIRRORS,
    ordered_vizier_mirrors,
    reset_vizier_mirror_cache,
    vizier_query_region,
)
from photpipe.finding_chart import generate_finding_chart
from photpipe.gui import (
    DonutPickerController,
    GalaxySegController,
    TargetConfirmController,
    ZPReviewController,
    confirm_target_interactive,
)


def _make_dummy_zp_table() -> Table:
    return Table(
        {
            "id": [1, 2, 3],
            "xcenter": [20.0, 40.0, 60.0],
            "ycenter": [25.0, 45.0, 65.0],
            "m_inst": [10.0, 10.5, 11.0],
            "merr": [0.01, 0.01, 0.02],
            "m_ref": [17.2, 17.7, 18.2],
            "zp_star": [7.2, 7.2, 7.2],
            "chi": [1.1, 1.2, 1.3],
            "sharp": [0.05, -0.04, 0.02],
            "auto_reject": ["", "", ""],
            "clipped": [False, False, False],
            "manual_reject": [False, False, False],
        }
    )


def _make_wcs_fits(path: Path, shape: tuple[int, int] = (128, 128)) -> Path:
    w = WCS(naxis=2)
    w.wcs.crpix = [shape[1] / 2.0, shape[0] / 2.0]
    w.wcs.cdelt = [-0.4 / 3600.0, 0.4 / 3600.0]
    w.wcs.crval = [248.74775, 26.582611]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    hdr = w.to_header()
    hdr["TELESCOP"] = "3.6m DOT"
    hdr["INSTRUME"] = "dot_adfosc_2x2"
    hdr["FILTER"] = "i"
    hdr["DATE-OBS"] = "2026-10-20T19:22:55"
    hdr["GAIN"] = 9.6
    hdr["RDNOISE"] = 3.27
    rng = np.random.default_rng(42)
    data = rng.normal(1000.0, 10.0, size=shape).astype(np.float32)
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
    return path


class TestWidgetFreeGuiSaves(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_controllers_show_widgets_false_have_no_widget_axes_or_footer(self) -> None:
        img = np.random.default_rng(0).normal(100.0, 5.0, size=(80, 80))
        zp_tbl = _make_dummy_zp_table()

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # 1. ZPReviewController
            zp_no_w = ZPReviewController(img, zp_tbl, lambda _r: (7.2, 0.01, 0.01, 3), show_widgets=False)
            self.assertEqual(len(zp_no_w._widget_axes), 0)
            self.assertEqual(len(zp_no_w.fig.axes), 2)
            p_zp = zp_no_w.save(d / "zp_clean.png")
            self.assertTrue(p_zp.exists() and p_zp.stat().st_size > 1000)

            # 2. TargetConfirmController
            tc_no_w = TargetConfirmController(img, 40.0, 40.0, [], 0.4, show_widgets=False)
            self.assertEqual(len(tc_no_w._widget_axes), 0)
            self.assertEqual(len(tc_no_w.fig.axes), 3)
            p_tc = tc_no_w.save(d / "tc_clean.png")
            self.assertTrue(p_tc.exists() and p_tc.stat().st_size > 1000)

            # 3. DonutPickerController
            dp_no_w = DonutPickerController(img, [], show_widgets=False)
            self.assertEqual(len(dp_no_w._widget_axes), 0)
            self.assertEqual(len(dp_no_w.fig.axes), 1)
            p_dp = dp_no_w.save(d / "dp_clean.png")
            self.assertTrue(p_dp.exists() and p_dp.stat().st_size > 1000)

            # 4. GalaxySegController
            gs_no_w = GalaxySegController(
                img,
                lambda _n, _f, _a, _d, _c: np.zeros_like(img, dtype=bool),
                {"nsigma": 6.0, "fwhm": 5.0, "min_area": 100, "dilate_pix": 5},
                show_widgets=False,
            )
            self.assertEqual(len(gs_no_w._widget_axes), 0)
            self.assertEqual(len(gs_no_w.fig.axes), 2)
            p_gs = gs_no_w.save(d / "gs_clean.png")
            self.assertTrue(p_gs.exists() and p_gs.stat().st_size > 1000)

    def test_save_on_widget_controller_hides_and_restores_widgets(self) -> None:
        img = np.random.default_rng(1).normal(100.0, 5.0, size=(80, 80))
        zp_tbl = _make_dummy_zp_table()

        with tempfile.TemporaryDirectory() as td:
            ctrl = ZPReviewController(img, zp_tbl, lambda _r: (7.2, 0.01, 0.01, 3), show_widgets=True)
            self.assertEqual(len(ctrl._widget_axes), 2)
            orig_bottom = float(ctrl.fig.subplotpars.bottom)
            out = ctrl.save(Path(td) / "zp_hidden.png")
            self.assertTrue(out.exists())
            # Restored after save
            self.assertAlmostEqual(float(ctrl.fig.subplotpars.bottom), orig_bottom, places=4)
            self.assertTrue(all(ax.get_visible() for ax in ctrl._widget_axes))

            # confirm_target_interactive auto mode saves widget-free PNG
            tc_out = Path(td) / "tc_auto.png"
            res = confirm_target_interactive(img, 40.0, 40.0, [], 0.4, mode="auto", save_path=tc_out)
            self.assertEqual(res["action"], "keep")
            self.assertTrue(tc_out.exists())


class TestFindingChartModes(unittest.TestCase):
    def test_finding_chart_grb_vs_other_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp = _make_wcs_fits(Path(td) / "test_i_wcs.fits")

            out_grb = generate_finding_chart(
                fp, 248.74775, 26.582611, target_name="GRB261010A",
                science_mode="grb", out_dir=td, prefix="fc_grb", save_pdf=False,
            )
            self.assertTrue(Path(out_grb["png"]).exists())
            self.assertNotIn("pdf", out_grb)

            out_gal = generate_finding_chart(
                fp, 248.74775, 26.582611, target_name="HostG1",
                science_mode="unresolved_galaxy", out_dir=td, prefix="fc_gal", save_pdf=False,
            )
            self.assertTrue(Path(out_gal["png"]).exists())


class TestVizierMirrorFailover(unittest.TestCase):
    def setUp(self) -> None:
        reset_vizier_mirror_cache()

    def test_merged_mirror_list_contains_existing_and_autophot_mirrors(self) -> None:
        expected = {
            "vizier.idia.ac.za",
            "vizier.cfa.harvard.edu",
            "vizier.iucaa.in",
            "vizier.nao.ac.jp",
            "vizier.hia.nrc.ca",
            "vizier.ast.cam.ac.uk",
            "vizier.china-vo.org",
            "data.bao.ac.cn",
            "vizier.cds.unistra.fr",
        }
        self.assertEqual(set(VIZIER_MIRRORS), expected)
        self.assertEqual(len(VIZIER_MIRRORS), 9)

    def test_failover_skips_dead_mirrors_and_caches_winner(self) -> None:
        tried: list[str] = []

        class _FakeVizier:
            def __init__(self, columns=None, row_limit=3000, timeout=15):
                self.VIZIER_SERVER = ""

            def query_region(self, center, radius=None, catalog=None):
                tried.append(self.VIZIER_SERVER)
                if self.VIZIER_SERVER in (VIZIER_MIRRORS[0], VIZIER_MIRRORS[1]):
                    raise TimeoutError(f"{self.VIZIER_SERVER} timed out")
                return [Table({"RAJ2000": [248.7], "DEJ2000": [26.5]})]

        tbl, srv = vizier_query_region(
            center=None, radius=None, catalog="II/349/ps1", columns=["RAJ2000"], vizier_cls=_FakeVizier
        )
        self.assertIsNotNone(tbl)
        self.assertEqual(srv, VIZIER_MIRRORS[2])
        self.assertEqual(tried, [VIZIER_MIRRORS[0], VIZIER_MIRRORS[1], VIZIER_MIRRORS[2]])

        # Second call should try cached winner first
        ordered = ordered_vizier_mirrors()
        self.assertEqual(ordered[0], VIZIER_MIRRORS[2])
        self.assertIn(VIZIER_MIRRORS[0], ordered[-2:])


class TestStage5Logging(unittest.TestCase):
    def test_write_comprehensive_log_preserves_zp_and_appends_mode_summary(self) -> None:
        import stages.stage5_daophot as s5

        with tempfile.TemporaryDirectory() as td:
            fp = _make_wcs_fits(Path(td) / "test_i_wcs.fits")
            zp_tbl = _make_dummy_zp_table()
            zp_tbl.meta["catalog_used"] = "Pan-STARRS (primary)"
            zp_tbl.meta["vizier_server"] = "vizier.iucaa.in"

            final_res = {
                "science_mode": "unresolved_galaxy",
                "fwhm": 4.2,
                "sky": 1000.0,
                "std_sky": 10.0,
                "als_table": Table({"ID": [1, 2]}),
                "zp": 7.200,
                "zp_err": 0.010,
                "zp_table": zp_tbl,
                "detected": True,
                "cal_mag": 20.95,
                "cal_mag_err": 0.04,
                "inst_mag": 13.75,
                "inst_merr": 0.03,
                "chi": 1.1,
                "sharp": 0.12,
                "unresolved_galaxy": {
                    "primary_kron_cal_mag": 20.98,
                    "primary_kron_cal_err": 0.05,
                    "cog_cal_mag": 20.96,
                    "cog_cal_err": 0.04,
                    "psf_cal_mag": 20.95,
                    "extendedness_psf_minus_kron": -0.03,
                    "zp_ap": 7.25,
                    "zp_ap_err": 0.02,
                    "n_zp_ap_stars": 12,
                    "kron_a_px": 9.5,
                    "kron_b_px": 8.2,
                    "kron_r_first_moment_px": 3.8,
                    "sky_method": "plane",
                    "sky_grad_adu_per_px": 0.12,
                    "core_snr": 25.0,
                    "flags": [],
                    "warnings": [],
                    "substar_used": True,
                    "substar_excluded_ids": [101],
                },
                "artifacts": {
                    "finding_chart_png": str(Path(td) / "fc.png"),
                },
            }

            with patch.object(s5, "PLOTS_DIR", td), patch.object(s5, "TARGET_NAME", "TestHost"), patch.object(s5, "FILTER_BAND", "i"):
                s5.write_comprehensive_log(final_res, "auto", image_path=str(fp), target_ra=248.74775, target_dec=26.582611)

            log_text = (Path(td) / "TestHost_pipeline.log").read_text(encoding="utf-8")
            self.assertIn("Science Mode: unresolved_galaxy", log_text)
            self.assertIn("Calibration : Pan-STARRS (primary) | VizieR: vizier.iucaa.in", log_text)
            self.assertIn("--- IMAGE QUALITY SUMMARY ---", log_text)
            self.assertIn("--- ZERO POINT CALIBRATION ---", log_text)
            self.assertIn("Calibration Stars (All Matched):", log_text)
            self.assertIn("Calibration Stars (ONLY USED):", log_text)
            self.assertIn("--- PHOTOMETRY RESULTS ---", log_text)
            self.assertIn("--- MODE SUMMARY: UNRESOLVED GALAXY (i-band) ---", log_text)
            # Mode summary MUST come after PHOTOMETRY RESULTS
            self.assertGreater(
                log_text.index("--- MODE SUMMARY: UNRESOLVED GALAXY (i-band) ---"),
                log_text.index("--- PHOTOMETRY RESULTS ---"),
            )


if __name__ == "__main__":
    unittest.main()
