"""Comprehensive mocked Questionary tests for hierarchical CLI menus (Phase C)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from typer.testing import CliRunner

from photpipe import cli as cli_mod
from photpipe import config as cfg_mod


class _FP:
    def __init__(self, val):
        self._val = val

    def ask(self):
        return self._val


class TestCliInteractiveFlow(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.cli = CliRunner()
        self.hist_file = self.tmp / "history.json"

    def tearDown(self):
        self._td.cleanup()

    def test_hub_default_cursor_and_single_config_auto_pick(self):
        import typer

        old_cwd = Path.cwd()
        try:
            os.chdir(self.tmp)
            # No config in CWD -> hub defaults to 'init'
            seen_defaults = []

            def fake_sel(prompt, choices=None, default=None, **kw):
                seen_defaults.append(default)
                return _FP("exit")

            with mock.patch("questionary.select", side_effect=fake_sel):
                with self.assertRaises(typer.Exit):
                    cli_mod._interactive_hub()
            self.assertEqual(seen_defaults[-1], "init")

            # Add 1 config in ./runs/Obj/run_config.yaml -> hub defaults to 'run' & _pick_run_config_path auto-selects
            rcfg = cfg_mod.default_run_config("grb")
            cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "runs" / "Obj" / "run_config.yaml")

            with mock.patch("questionary.select", side_effect=fake_sel):
                with self.assertRaises(typer.Exit):
                    cli_mod._interactive_hub()
            self.assertEqual(seen_defaults[-1], "run")

            with mock.patch("questionary.select", side_effect=AssertionError("Should auto-select single config")):
                picked = cli_mod._pick_run_config_path(None)
            self.assertEqual(picked, cfg_p.resolve())
        finally:
            os.chdir(old_cwd)

    def test_init_stages_1_to_3_skips_coords_and_t0_and_auto_detects_cube(self):
        raw_dir = self.tmp / "raw_cube"
        raw_dir.mkdir()
        out_cfg = self.tmp / "run_config.yaml"
        # 3-D cube FITS triggers automatic science_input_mode='cube'
        fits.PrimaryHDU(
            np.zeros((2, 16, 16), dtype=np.float32),
            fits.Header({"FILTER": "r", "EXPTIME": 60.0, "IMAGETYP": "OBJECT"}),
        ).writeto(raw_dir / "cube_r_01.fits", overwrite=True)

        sel_it = iter(["dot_adfosc", "2x2_default", "Exit"])
        txt_it = iter(["CubeTarget"])
        chk_it = iter([["r"], ["prephot"], ["preproc", "cosmic_ray", "stack"]])  # No Stage 4 WCS, No Stage 5
        cnf_it = iter([False])  # Configure advanced? False

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it))), \
             mock.patch("questionary.text", side_effect=lambda *a, **kw: _FP(next(txt_it))), \
             mock.patch("questionary.path", return_value=_FP(str(raw_dir))), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_it))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))):
            res = self.cli.invoke(cli_mod.app, ["init", "--output", str(out_cfg)])

        self.assertEqual(res.exit_code, 0, res.output)
        saved = cfg_mod.load_run_config(out_cfg)
        self.assertEqual(saved["preproc"]["science_input_mode"], "cube")
        self.assertEqual(saved["stages_enabled"], ["preproc", "cosmic_ray", "stack"])
        self.assertIsNone(saved["target"]["ra"])
        self.assertIsNone(saved["target"]["grb_t0"])

    def test_init_stage4_wcs_single_line_coords_t0_and_advanced_menu(self):
        raw_dir = self.tmp / "raw_wcs"
        raw_dir.mkdir()
        out_cfg = self.tmp / "run_config.yaml"
        fits.PrimaryHDU(
            np.zeros((16, 16), dtype=np.float32),
            fits.Header({"FILTER": "i", "EXPTIME": 60.0, "IMAGETYP": "OBJECT"}),
        ).writeto(raw_dir / "sci_i_01.fits", overwrite=True)

        sel_it = iter([
            "dot_adfosc", "2x2_default",
            "DAOPHOT (5a) & Calibration", "auto", "Gaia", "true",
            "AutoPhOT (5b)", "panstarrs",
            "Done / Back", "Exit",
        ])
        txt_it = iter([
            "SingleLineObj",
            "248.747750 +26.582611",  # single-line RA Dec
            "2026-10-10 19:17:03.16",  # GRB T0
            "0.005",  # zp_sys_floor
            "100",    # ul_n_sky_sites
            "4.0",    # cutout_arcmin
        ])
        chk_it = iter([["i"], ["prephot"], ["preproc", "cosmic_ray", "stack", "plate_solve"]])
        cnf_it = iter([True, False, True, True])  # adv=True, adopt_refined=False, sub=True, fixed=True
        path_it = iter([str(raw_dir), ""])  # raw_dir, autophot template

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it))), \
             mock.patch("questionary.text", side_effect=lambda *a, **kw: _FP(next(txt_it))), \
             mock.patch("questionary.path", side_effect=lambda *a, **kw: _FP(next(path_it))), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_it))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))):
            res = self.cli.invoke(cli_mod.app, ["init", "--output", str(out_cfg)])

        self.assertEqual(res.exit_code, 0, res.output)
        saved = cfg_mod.load_run_config(out_cfg)
        self.assertEqual(saved["target"]["ra"], "248.747750")
        self.assertEqual(saved["target"]["dec"], "+26.582611")
        self.assertEqual(saved["target"]["grb_t0"], "2026-10-10 19:17:03.16")
        self.assertTrue(saved["photometry"]["zp"]["enable_color_term"])
        self.assertAlmostEqual(saved["photometry"]["zp"]["zp_sys_floor"], 0.005)
        self.assertEqual(saved["photometry"]["ul_n_sky_sites"], 100)
        self.assertEqual(saved["autophot"]["catalog"], "panstarrs")
        self.assertEqual(saved["autophot"]["cutout_arcmin"], 4.0)

    def test_photometry_submenu_autophot_subtract_with_template(self):
        run_dir = self.tmp / "ApSubRun"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["target"] = {"name": "ApObj", "ra": "248.74775", "dec": "+26.58261", "grb_t0": None}
        rcfg["filter"] = "i"
        cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        chk_it = iter([["i"], ["phot"], ["autophot"]])
        sel_it = iter([True, "semi-auto", "Dry-run first"])  # Template Subtraction (--subtract), exec mode, Dry-run
        cnf_it = iter([False, False])  # adv=False, launch=False

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_it))), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it))), \
             mock.patch("questionary.path", return_value=_FP("/tmp/late_tmpl.fits")), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))):
            res = self.cli.invoke(cli_mod.app, ["run", "--config", str(run_dir), "-i"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("--autophot-subtract", res.output)
        self.assertIn("--autophot-template /tmp/late_tmpl.fits", res.output)

    def test_selective_force_handler_0_1_and_2plus_done_stages(self):
        matrix = {"i": {"preproc": False, "cosmic_ray": False, "stack": True, "plate_solve": True, "photometry": False, "autophot": False}}

        # 0 DONE -> no prompts
        rem0, f0 = cli_mod._prompt_selective_force(["preproc", "cosmic_ray"], matrix, ["i"])
        self.assertEqual(rem0, ["preproc", "cosmic_ray"])
        self.assertFalse(f0)

        # 1 DONE -> Skip keeps pending only
        with mock.patch("questionary.select", return_value=_FP("skip")):
            rem1, f1 = cli_mod._prompt_selective_force(["preproc", "stack"], matrix, ["i"])
        self.assertEqual(rem1, ["preproc"])
        self.assertFalse(f1)

        # 2+ DONE -> Pick subset keeps checked DONE + pending with force=True
        with mock.patch("questionary.select", return_value=_FP("pick")), \
             mock.patch("questionary.checkbox", return_value=_FP(["stack"])):
            rem2, f2 = cli_mod._prompt_selective_force(["preproc", "stack", "plate_solve"], matrix, ["i"])
        self.assertEqual(rem2, ["preproc", "stack"])
        self.assertTrue(f2)

        # Multi-filter partial DONE: I has Stages 1-3 DONE, R has all PENDING.
        # Choosing Skip or Pick must NOT drop preproc/cosmic_ray for pending filter R.
        multi_matrix = {
            "I": {"preproc": True, "cosmic_ray": True, "stack": True, "plate_solve": False, "photometry": False, "autophot": False},
            "R": {"preproc": False, "cosmic_ray": False, "stack": False, "plate_solve": False, "photometry": False, "autophot": False},
        }
        all_4 = ["preproc", "cosmic_ray", "stack", "plate_solve"]
        with mock.patch("questionary.select", return_value=_FP("skip")):
            rem_m, fm = cli_mod._prompt_selective_force(all_4, multi_matrix, ["I", "R"])
        self.assertEqual(rem_m, all_4)
        self.assertFalse(fm)

        with mock.patch("questionary.select", return_value=_FP("pick")), \
             mock.patch("questionary.checkbox", return_value=_FP(["stack"])):
            rem_p, fp = cli_mod._prompt_selective_force(all_4, multi_matrix, ["I", "R"])
        self.assertEqual(rem_p, all_4)
        self.assertTrue(fp)

    def test_advanced_open_in_editor_both_temp_and_existing_path(self):
        import yaml

        # 1. cfg_path=None (init) with multi-word EDITOR="zed --wait"
        cfg_init = cfg_mod.default_run_config("grb")
        cfg_init["target"]["name"] = "BeforeEdit"
        seen_cmds = []

        def fake_run_temp(cmd, **kw):
            seen_cmds.append(list(cmd))
            p = Path(cmd[-1])
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            data["target"]["name"] = "AfterTempEdit"
            p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            return mock.Mock(returncode=0)

        sel_it1 = iter(["Open run_config.yaml in $EDITOR", "Done / Back"])
        with mock.patch.dict(os.environ, {"EDITOR": "zed --wait"}), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it1))), \
             mock.patch("subprocess.run", side_effect=fake_run_temp):
            dirty1 = cli_mod._prompt_advanced_options(cfg_init, cfg_path=None, is_init=True)

        self.assertTrue(dirty1)
        self.assertEqual(seen_cmds[0][:2], ["zed", "--wait"])
        self.assertEqual(cfg_init["target"]["name"], "AfterTempEdit")

        # 2. Existing cfg_path with VISUAL fallback
        cfg_p = self.tmp / "edit_run_config.yaml"
        cfg_exist = cfg_mod.default_run_config("grb")
        cfg_exist["work_dir"] = str(self.tmp)
        cfg_mod.save_run_config(cfg_exist, cfg_p)

        def fake_run_file(cmd, **kw):
            seen_cmds.append(list(cmd))
            loaded = cfg_mod.load_run_config(Path(cmd[-1]))
            loaded["target"]["name"] = "AfterFileEdit"
            cfg_mod.save_run_config(loaded, Path(cmd[-1]))
            return mock.Mock(returncode=0)

        sel_it2 = iter(["Open run_config.yaml in $EDITOR", "Done / Back"])
        with mock.patch.dict(os.environ, {"EDITOR": "", "VISUAL": "code --wait"}), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it2))), \
             mock.patch("subprocess.run", side_effect=fake_run_file):
            dirty2 = cli_mod._prompt_advanced_options(cfg_exist, cfg_path=cfg_p, is_init=False)

        self.assertTrue(dirty2)
        self.assertEqual(seen_cmds[1], ["code", "--wait", str(cfg_p)])
        self.assertEqual(cfg_exist["target"]["name"], "AfterFileEdit")

    def test_photometry_execution_mode_override_both_engines_from_auto_config(self):
        run_dir = self.tmp / "BothExecMode"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["mode"] = "auto"
        rcfg["photometry_engine"] = "both"
        rcfg["target"] = {"name": "BothObj", "ra": "248.74775", "dec": "+26.58261", "grb_t0": None}
        rcfg["filter"] = "i"
        cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        chk_it = iter([["i"], ["phot"], ["photometry", "autophot"]])
        # science_mode='grb', autophot Normal=False, Photometry execution mode='semi-auto', Proceed='Dry-run first'
        sel_it = iter(["grb", False, "semi-auto", "Dry-run first"])
        cnf_it = iter([False, False])  # adv=False, launch=False

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_it))), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))):
            res = self.cli.invoke(cli_mod.app, ["run", "--config", str(run_dir), "-i"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("--mode semi-auto", res.output)
        self.assertIn("Mode: semi-auto / grb", res.output)

    def test_init_photometry_only_sets_input_image_from_raw_wcs(self):
        import numpy as np
        from astropy.io import fits

        raw_dir = self.tmp / "raw_prereduced"
        raw_dir.mkdir(parents=True, exist_ok=True)
        hdu = fits.PrimaryHDU(np.ones((32, 32), dtype=np.float32) * 100.0)
        hdu.header["FILTER"] = "r"
        hdu.header["OBJECT"] = "NGC253"
        hdu.header["CTYPE1"] = "RA---TAN"
        hdu.header["CRVAL1"] = 11.888
        hdu.header["CTYPE2"] = "DEC--TAN"
        hdu.header["CRVAL2"] = -25.288
        sci_fits = raw_dir / "NGC253_r_wcs.fits"
        hdu.writeto(sci_fits, overwrite=True)

        out_cfg = self.tmp / "ngc253_run_config.yaml"
        # select: preset, readout_mode (if >1), science_mode, exec_mode, next_step
        # Actually inspect preset: dot_adfosc has multiple modes or 1? Use dot_adfosc -> 2x2 or check list_instrument_presets
        presets = cfg_mod.list_instrument_presets()
        preset = presets[0]
        sel_it = iter([preset, "resolved_galaxy", "auto", "Exit"])
        txt_it = iter(["NGC253", "11.888 -25.288"])
        pth_it = iter([str(raw_dir)])
        chk_it = iter([["r"], ["phot"], ["photometry"]])
        cnf_it = iter([False])

        def _sel(msg, choices=None, **kw):
            if "Readout / binning mode:" in msg:
                return _FP(kw.get("default") or choices[0])
            return _FP(next(sel_it))

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.select", side_effect=_sel), \
             mock.patch("questionary.text", side_effect=lambda *a, **kw: _FP(next(txt_it))), \
             mock.patch("questionary.path", side_effect=lambda *a, **kw: _FP(next(pth_it))), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_it))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))):
            res = self.cli.invoke(cli_mod.app, ["init", "--output", str(out_cfg)])

        self.assertEqual(res.exit_code, 0, res.output)
        loaded = cfg_mod.load_run_config(out_cfg)
        self.assertEqual(loaded["stages_enabled"], ["photometry"])
        self.assertEqual(loaded["photometry"]["input_image"], str(sci_fits.resolve()))


if __name__ == "__main__":
    unittest.main()
