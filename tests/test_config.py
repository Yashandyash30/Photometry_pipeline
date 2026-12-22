"""Unit tests for photpipe.config (M1; unittest-compatible for astro_photometry)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from photpipe import config as cfg_mod


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_list_and_load_all_instrument_presets(self):
        presets = cfg_mod.list_instrument_presets()
        for expected in ("dot_imager_4k", "dot_adfosc", "dfot_2k", "dfot_512", "custom_template"):
            self.assertIn(expected, presets)
            inst = cfg_mod.load_instrument_preset(expected)
            self.assertEqual(inst["name"], expected)
            self.assertGreater(inst["effective_pixel_scale_arcsec"], 0)
            self.assertIn("gain", inst["mode_config"])
            self.assertIn("rdnoise", inst["mode_config"])
            self.assertIn("filter", inst["header_map"])

    def test_instrument_binning_scales_pixel_scale(self):
        inst_1x1 = cfg_mod.load_instrument_preset("dot_imager_4k", readout_mode="1x1_1mhz")
        inst_2x2 = cfg_mod.load_instrument_preset("dot_imager_4k", readout_mode="2x2_1mhz")
        self.assertEqual(inst_1x1["binning"], 1)
        self.assertEqual(inst_2x2["binning"], 2)
        self.assertAlmostEqual(
            inst_2x2["effective_pixel_scale_arcsec"],
            2.0 * inst_1x1["effective_pixel_scale_arcsec"],
            places=6,
        )

    def test_load_site_config_defaults_and_env_key(self):
        example_site = cfg_mod.load_site_config(cfg_mod.CONFIG_DIR / "site.example.yaml")
        self.assertEqual(example_site["envs"]["pyraf_env"], "pyraf")
        self.assertEqual(example_site["envs"]["astro_env"], "astro_photometry")
        self.assertTrue(Path(example_site["daophot"]["opt_template_dir"]).is_dir())

        with mock.patch.dict(os.environ, {"ASTROMETRY_API_KEY": "test-secret-key"}):
            site_with_env = cfg_mod.load_site_config(cfg_mod.CONFIG_DIR / "site.example.yaml")
            self.assertEqual(site_with_env["astrometry"]["astrometry_net_api_key"], "test-secret-key")

    def test_run_config_roundtrip_and_science_modes(self):
        grb = cfg_mod.default_run_config("grb")
        self.assertFalse(grb["photometry"]["galaxy_seg"]["enable"])
        self.assertEqual(grb["inputs"], {"cr_cleaned_dir": None, "stacked_image": None, "wcs_image": None})
        self.assertIn("exclude_patterns", grb["classifier"])
        self.assertEqual(grb["photometry"]["unresolved_galaxy"]["exclude_radius_fwhm"], 2.5)

        gal = cfg_mod.default_run_config("resolved_galaxy")
        self.assertTrue(gal["photometry"]["galaxy_seg"]["enable"])
        self.assertFalse(gal["preproc"]["apply_illum_flatten"])

        unres = cfg_mod.default_run_config("unresolved_galaxy")
        self.assertEqual(unres["science_mode"], "unresolved_galaxy")

        out = cfg_mod.save_run_config(grb, self.tmp / "run_config.yaml")
        loaded = cfg_mod.load_run_config(out)
        self.assertEqual(loaded["target"]["name"], "Target")
        self.assertEqual(loaded["filter"], "r")

    def test_detector_params_resolution_modes(self):
        inst = cfg_mod.load_instrument_preset("dot_imager_4k", readout_mode="2x2_1mhz")
        run_cfg = cfg_mod.default_run_config("grb")

        hdr_good = {"GAIN": 3.2, "RDNOISE": 6.4, "SATURATE": 58000}
        res_hdr = cfg_mod.resolve_detector_params(run_cfg, inst, header=hdr_good)
        self.assertEqual(res_hdr["gain"], 3.2)
        self.assertEqual(res_hdr["rdnoise"], 6.4)
        self.assertEqual(res_hdr["saturation"], 58000.0)
        self.assertEqual(res_hdr["gain_source"], "fits_header:GAIN")

        hdr_bad = {"GAIN": -1.0, "RDNOISE": 0.0}
        res_fb = cfg_mod.resolve_detector_params(run_cfg, inst, header=hdr_bad)
        self.assertEqual(res_fb["gain"], 5.0)
        self.assertEqual(res_fb["rdnoise"], 10.0)
        self.assertTrue(res_fb["gain_source"].startswith("preset:"))

        run_cfg["instrument"]["detector_params_mode"] = "manual"
        run_cfg["instrument"]["manual_gain"] = 4.2
        run_cfg["instrument"]["manual_rdnoise"] = 8.1
        res_man = cfg_mod.resolve_detector_params(run_cfg, inst, header=hdr_good)
        self.assertEqual(res_man["gain"], 4.2)
        self.assertEqual(res_man["rdnoise"], 8.1)
        self.assertEqual(res_man["gain_source"], "manual")

    def test_normalize_filter_name(self):
        inst = cfg_mod.load_instrument_preset("dot_imager_4k")
        self.assertEqual(cfg_mod.normalize_filter_name("SDSS-z", inst), "z")
        self.assertEqual(cfg_mod.normalize_filter_name("Bessell-R", inst), "R")
        self.assertEqual(cfg_mod.normalize_filter_name("u'", inst), "u")
        self.assertEqual(cfg_mod.normalize_filter_name("Johnson_V", inst), "V")
        self.assertEqual(cfg_mod.normalize_filter_name("r", inst), "r")
        self.assertIsNone(cfg_mod.normalize_filter_name("", inst))

    def test_resolve_stage_dirs_and_load_stage_context(self):
        run_cfg = cfg_mod.default_run_config("grb")
        run_cfg["work_dir"] = str(self.tmp / "runs" / "GRB261010A")
        run_cfg["filter"] = "z"
        cfg_path = cfg_mod.save_run_config(run_cfg, self.tmp / "run_config.yaml")

        dirs = cfg_mod.resolve_stage_dirs(run_cfg)
        self.assertEqual(dirs["preproc"].name, "01_preproc")
        self.assertEqual(dirs["photometry_work"].parent.name, "grb")
        self.assertEqual(dirs["photometry_work"].parent.parent.name, "05_photometry")
        self.assertEqual(dirs["photometry_run_config"], dirs["photometry"] / "run_config.yaml")
        self.assertEqual(dirs["root"].name, "z")

        # Switching science_mode resolves a separate 05_photometry/<mode>/ namespace while sharing 01..04
        dirs_unres = cfg_mod.resolve_stage_dirs(run_cfg, science_mode="unresolved_galaxy")
        self.assertEqual(dirs_unres["astrometry"], dirs["astrometry"])
        self.assertEqual(dirs_unres["photometry"].name, "unresolved_galaxy")
        self.assertNotEqual(dirs_unres["photometry_output"], dirs["photometry_output"])

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PHOTPIPE_RUN_CONFIG", None)
            self.assertIsNone(cfg_mod.load_stage_context())

        with mock.patch.dict(os.environ, {"PHOTPIPE_RUN_CONFIG": str(cfg_path)}):
            ctx = cfg_mod.load_stage_context()
            self.assertIsNotNone(ctx)
            self.assertEqual(ctx["run_cfg"]["filter"], "z")
            self.assertEqual(ctx["instrument_cfg"]["name"], "dot_imager_4k")

    def test_stamp_instrument_headers(self):
        inst = cfg_mod.load_instrument_preset("dot_adfosc", readout_mode="2x2_default")
        hdr = {}
        stamped = cfg_mod.stamp_instrument_headers(hdr, inst, filter_band="r")
        self.assertEqual(stamped["TELESCOP"], "3.6m DOT")
        self.assertEqual(stamped["INSTRUME"], "dot_adfosc_2x2")
        self.assertEqual(stamped["FILTER"], "r")
        self.assertEqual(hdr["TELESCOP"][0], "3.6m DOT")
        self.assertEqual(hdr["INSTRUME"][0], "dot_adfosc_2x2")

        # Existing non-empty observatory cards are preserved when overwrite=False
        hdr2 = {"TELESCOP": "CUSTOM_TEL", "INSTRUME": "CUSTOM_INST", "FILTER": "i"}
        stamped2 = cfg_mod.stamp_instrument_headers(hdr2, inst, filter_band="r", overwrite=False)
        self.assertEqual(stamped2, {})
        self.assertEqual(hdr2["TELESCOP"], "CUSTOM_TEL")
        self.assertEqual(hdr2["INSTRUME"], "CUSTOM_INST")
        self.assertEqual(hdr2["FILTER"], "i")

    def test_photometry_engine_autophot_and_classifier_auto_confirm_defaults(self):
        rcfg = cfg_mod.default_run_config("grb")
        self.assertEqual(rcfg["photometry_engine"], "daophot")
        self.assertEqual(rcfg["autophot"]["subtract"], False)
        self.assertEqual(rcfg["autophot"]["catalog"], "auto")
        self.assertTrue(rcfg["classifier"]["auto_confirm"])

    def test_resolve_stage5_input_image_priority_and_fallbacks(self):
        import numpy as np
        from astropy.io import fits

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            raw_dir = tpath / "raw"
            work_dir = tpath / "runs" / "NGC253"
            raw_dir.mkdir(parents=True)

            def _make_fits(p: Path, flt: str = "r", with_wcs: bool = True):
                p.parent.mkdir(parents=True, exist_ok=True)
                hdu = fits.PrimaryHDU(np.zeros((32, 32), dtype=np.float32))
                hdu.header["FILTER"] = flt
                if with_wcs:
                    hdu.header["CTYPE1"] = "RA---TAN"
                    hdu.header["CRVAL1"] = 11.888
                hdu.writeto(p, overwrite=True)

            cfg = cfg_mod.default_run_config("resolved_galaxy")
            cfg["work_dir"] = str(work_dir)
            cfg["raw_dir"] = str(raw_dir)
            cfg["filter"] = "r"
            cfg["target"]["name"] = "NGC253"
            cfg["stages_enabled"] = ["photometry"]

            # 4. Single WCS science FITS in raw_dir when Stages 1-4 disabled
            raw_wcs = raw_dir / "ngc253_r_wcs.fits"
            _make_fits(raw_wcs, flt="r", with_wcs=True)
            self.assertEqual(cfg_mod.resolve_stage5_input_image(cfg, band="r"), raw_wcs.resolve())

            # 3. 03_stack beats raw_dir fallback
            stk = work_dir / "r" / "03_stack" / "NGC253_r_stack.fits"
            _make_fits(stk, flt="r", with_wcs=False)
            self.assertEqual(cfg_mod.resolve_stage5_input_image(cfg, band="r"), stk.resolve())

            # 2. 04_astrometry beats 03_stack
            wcs = work_dir / "r" / "04_astrometry" / "NGC253_r_wcs.fits"
            _make_fits(wcs, flt="r", with_wcs=True)
            self.assertEqual(cfg_mod.resolve_stage5_input_image(cfg, band="r"), wcs.resolve())

            # 1. Explicit photometry.input_image ({filter} template) beats 04_astrometry
            custom_r = tpath / "custom_r.fits"
            _make_fits(custom_r, flt="r", with_wcs=True)
            cfg["photometry"]["input_image"] = str(tpath / "custom_{filter}.fits")
            self.assertEqual(cfg_mod.resolve_stage5_input_image(cfg, band="r"), custom_r.resolve())

            # Explicit dict mapping by band
            custom_i = tpath / "custom_i_only.fits"
            _make_fits(custom_i, flt="i", with_wcs=True)
            cfg["photometry"]["input_image"] = {"i": str(custom_i)}
            self.assertEqual(cfg_mod.resolve_stage5_input_image(cfg, band="i"), custom_i.resolve())

            # Explicit missing input_image fails immediately
            cfg["photometry"]["input_image"] = str(tpath / "does_not_exist.fits")
            with self.assertRaises(FileNotFoundError):
                cfg_mod.resolve_stage5_input_image(cfg, band="r")

            # Missing all inputs raises actionable FileNotFoundError
            cfg["photometry"]["input_image"] = None
            with self.assertRaises(FileNotFoundError) as ctx:
                cfg_mod.resolve_stage5_input_image(cfg, band="z")
            self.assertIn("--input-image", str(ctx.exception))

    def test_resolved_galaxy_seg_preview_uses_resolved_input_without_03_stack(self):
        import importlib
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
        from astropy.io import fits

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            pre_img = tpath / "ngc253_pre_reduced_r.fits"
            rng = np.random.default_rng(42)
            data = rng.normal(100.0, 5.0, (64, 64)).astype(np.float32)
            yy, xx = np.ogrid[:64, :64]
            data += 500.0 * np.exp(-((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2 * 6.0 ** 2))
            hdu = fits.PrimaryHDU(data)
            hdu.header["FILTER"] = "r"
            hdu.header["CTYPE1"] = "RA---TAN"
            hdu.header["CRVAL1"] = 11.888
            hdu.header["CTYPE2"] = "DEC--TAN"
            hdu.header["CRVAL2"] = -25.288
            hdu.header["CRPIX1"] = 32.0
            hdu.header["CRPIX2"] = 32.0
            hdu.header["CDELT1"] = -0.4 / 3600.0
            hdu.header["CDELT2"] = 0.4 / 3600.0
            hdu.writeto(pre_img, overwrite=True)

            cfg = cfg_mod.default_run_config("resolved_galaxy")
            cfg["work_dir"] = str(tpath / "runs" / "NGC253")
            cfg["filter"] = "r"
            cfg["target"]["name"] = "NGC253"
            cfg["stages_enabled"] = ["photometry"]
            cfg["photometry"]["input_image"] = str(pre_img)

            resolved = cfg_mod.resolve_stage5_input_image(cfg, band="r")
            self.assertEqual(resolved, pre_img.resolve())
            self.assertFalse((tpath / "runs" / "NGC253" / "r" / "03_stack").exists())

            s5 = importlib.import_module("stages.stage5_daophot")
            out_dir = tpath / "out"
            mask = s5.plot_galaxy_segmentation_preview(
                image_path=str(resolved),
                target_ra=11.888,
                target_dec=-25.288,
                nsigma=3.0,
                fwhm_smooth=5.0,
                min_area=20,
                dilate_pix=4,
                save_dir=str(out_dir),
                target_name="NGC253",
            )
            self.assertTrue((out_dir / "zero_point" / "NGC253_galaxy_segmentation_preview.png").is_file())
            self.assertEqual(mask.shape, (64, 64))


if __name__ == "__main__":
    unittest.main()
