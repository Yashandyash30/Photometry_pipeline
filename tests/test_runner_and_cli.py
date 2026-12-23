"""Unit tests for photpipe.runner and photpipe.cli (M6)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from typer.testing import CliRunner

from photpipe import classifier as cls_mod
from photpipe import config as cfg_mod
from photpipe import runner as run_mod
from photpipe.cli import app


class TestRunnerAndCli(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.site = cfg_mod.load_site_config()
        self.cli = CliRunner()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_stage_selection_and_skip_plate_solve(self):
        self.assertEqual(run_mod.parse_stage_selection(steps="1,3,5"), ["preproc", "stack", "photometry"])
        self.assertEqual(run_mod.parse_stage_selection(steps="1,2,3,4"), ["preproc", "cosmic_ray", "stack", "plate_solve"])
        self.assertEqual(run_mod.parse_stage_selection(steps="5a"), ["photometry"])
        self.assertEqual(run_mod.parse_stage_selection(steps="daophot"), ["photometry"])
        self.assertEqual(run_mod.parse_stage_selection(steps="5b"), ["autophot"])
        self.assertEqual(run_mod.parse_stage_selection(steps="autophot"), ["autophot"])
        self.assertEqual(run_mod.parse_stage_selection(steps="both"), ["photometry", "autophot"])
        self.assertEqual(
            run_mod.parse_stage_selection(steps="1,2,3,4,both"),
            ["preproc", "cosmic_ray", "stack", "plate_solve", "photometry", "autophot"],
        )
        self.assertEqual(run_mod.parse_stage_selection(from_step="3", to_step="5"), ["stack", "plate_solve", "photometry"])
        self.assertEqual(
            run_mod.parse_stage_selection(from_step="3", to_step="5", skip_plate_solve=True),
            ["stack", "photometry"],
        )

    def test_build_stage_env_gui_forwarding_and_headless_astap_offscreen(self):
        cfg_p = self.tmp / "run_config.yaml"
        cfg_mod.save_run_config(cfg_mod.default_run_config("grb"), cfg_p)

        # Wayland/X11 vars forwarded + REPO_ROOT in PYTHONPATH
        env_gui = run_mod.build_stage_env(
            "pyraf", self.site, cfg_p, stage_name="preproc",
            base_env={"WAYLAND_DISPLAY": "wayland-0", "XDG_RUNTIME_DIR": "/run/user/1000", "PATH": "/usr/bin"},
        )
        self.assertIn(str(cfg_mod.REPO_ROOT), env_gui["PYTHONPATH"])
        self.assertEqual(env_gui["WAYLAND_DISPLAY"], "wayland-0")
        self.assertEqual(env_gui["XDG_RUNTIME_DIR"], "/run/user/1000")
        self.assertEqual(env_gui["PHOTPIPE_RUN_CONFIG"], str(cfg_p.resolve()))

        # Headless Stage 4 injects QT_QPA_PLATFORM=offscreen for ASTAP
        env_hl = run_mod.build_stage_env(
            "astro", self.site, cfg_p, stage_name="plate_solve",
            base_env={"PATH": "/usr/bin"},
        )
        self.assertEqual(env_hl.get("QT_QPA_PLATFORM"), "offscreen")

    def test_execution_plan_skip_exists_vs_force(self):
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(self.tmp / "runs" / "T1")
        rcfg["target"]["name"] = "T1"
        rcfg["filter"] = "r"
        cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "run_config.yaml")

        dirs = cfg_mod.resolve_stage_dirs(rcfg)
        dirs["stack"].mkdir(parents=True, exist_ok=True)
        (dirs["stack"] / "T1_r_stack.fits").write_bytes(b"stub")

        plan_resume = run_mod.build_execution_plan(rcfg, self.site, cfg_p, ["stack", "plate_solve"], force=False)
        self.assertTrue(plan_resume[0]["will_skip"])
        self.assertFalse(plan_resume[1]["will_skip"])

        plan_force = run_mod.build_execution_plan(rcfg, self.site, cfg_p, ["stack", "plate_solve"], force=True)
        self.assertFalse(plan_force[0]["will_skip"])

    def test_cli_help_commands(self):
        for sub in ("run", "init", "classify", "doctor"):
            res = self.cli.invoke(app, [sub, "--help"])
            self.assertEqual(res.exit_code, 0, f"{sub} --help failed: {res.output}")

    def test_multi_filter_mixed_night_dry_run(self):
        work_dir = self.tmp / "runs" / "Night1"
        raw_dir = self.tmp / "raw"
        raw_dir.mkdir(parents=True)
        manifest = {
            "raw_dir": str(raw_dir),
            "dominant_shape": "512x512",
            "bias": {"512x512": [str(raw_dir / "Bias_01.fits")]},
            "flats": {"g": [str(raw_dir / "flat_g.fits")], "r": [str(raw_dir / "flat_r.fits")]},
            "science": {"g": [str(raw_dir / "sci_g.fits")], "r": [str(raw_dir / "sci_r.fits")]},
            "excluded": [],
        }
        cls_mod.write_frames_manifest(manifest, work_dir / "frames_manifest.yaml")

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["raw_dir"] = str(raw_dir)
        rcfg["layout"] = "mixed_night"
        rcfg["mode"] = "auto"
        cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "run_config.yaml")

        res_all = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--filters", "all", "--dry-run"])
        self.assertEqual(res_all.exit_code, 0, res_all.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (g)", res_all.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (r)", res_all.output)

        res_sub = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--filters", "r", "--dry-run"])
        self.assertEqual(res_sub.exit_code, 0, res_sub.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (r)", res_sub.output)
        self.assertNotIn("DRY-RUN EXECUTION PLAN (g)", res_sub.output)

    def test_relative_paths_resolve_to_external_dir_and_cwd_never_repo_root(self):
        from unittest import mock
        import yaml

        ext_dir = self.tmp / "external_obs_dir"
        ext_dir.mkdir()
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["raw_dir"] = "."
        rcfg["work_dir"] = "./runs/test_obj"
        rcfg["filter"] = "i"
        cfg_p = cfg_mod.save_run_config(rcfg, ext_dir / "run_config.yaml")

        loaded = cfg_mod.load_run_config(cfg_p)
        self.assertEqual(Path(loaded["raw_dir"]), ext_dir.resolve())
        self.assertEqual(Path(loaded["work_dir"]), (ext_dir / "runs" / "test_obj").resolve())
        self.assertNotIn(str(cfg_mod.REPO_ROOT), loaded["raw_dir"])
        self.assertNotIn(str(cfg_mod.REPO_ROOT), loaded["work_dir"])

        # Per-filter run_config.yaml saved inside <work_dir>/<i>/ must store absolute paths
        dirs = cfg_mod.resolve_stage_dirs(loaded, filter_band="i")
        per_flt_cfg = cfg_mod.save_run_config(loaded, dirs["run_config"])
        raw_saved = yaml.safe_load(per_flt_cfg.read_text(encoding="utf-8"))
        self.assertTrue(Path(raw_saved["raw_dir"]).is_absolute())
        self.assertTrue(Path(raw_saved["work_dir"]).is_absolute())
        self.assertEqual(Path(raw_saved["raw_dir"]), ext_dir.resolve())

        # execute_stage must pass cwd=<work_dir>/<i>, NEVER REPO_ROOT
        plan = run_mod.build_execution_plan(loaded, self.site, per_flt_cfg, ["preproc"], force=True)
        captured_cwd = {}

        def fake_run(cmd, env=None, cwd=None, **kwargs):
            captured_cwd["cwd"] = cwd
            return mock.Mock(returncode=0)

        with mock.patch("subprocess.run", side_effect=fake_run):
            run_mod.execute_stage(
                plan[0], self.site, per_flt_cfg, mode="semi-auto",
                logs_dir=dirs["logs"], pipeline_log_path=dirs["logs"] / "p.log",
            )
        self.assertEqual(Path(captured_cwd["cwd"]), dirs["root"].resolve())
        self.assertNotEqual(Path(captured_cwd["cwd"]), cfg_mod.REPO_ROOT.resolve())

    def test_unified_engine_workflows_dry_run(self):
        work_dir = self.tmp / "runs" / "UnifiedGRB"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["target"] = {"name": "UnifiedGRB", "ra": "16:34:59.46", "dec": "+26:34:57.4", "grb_t0": None}
        rcfg["filter"] = "i"
        cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "run_config.yaml")

        # 1. Pre-photometry only (1-4)
        res_pre = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--steps", "1,2,3,4", "--dry-run"])
        self.assertEqual(res_pre.exit_code, 0, res_pre.output)
        self.assertIn("plate_solve", res_pre.output)
        self.assertNotIn("Stage 5b: AutoPhOT", res_pre.output)
        self.assertNotIn("stage5_daophot.py", res_pre.output)

        # 2. Full 1-4 + AutoPhOT (5b)
        res_ap = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--steps", "1,2,3,4,5b", "--dry-run"])
        self.assertEqual(res_ap.exit_code, 0, res_ap.output)
        self.assertIn("Stage 5b: AutoPhOT", res_ap.output)
        self.assertIn("use_catalog: panstarrs", res_ap.output)

        # 3. Full 1-4 + Both (5a + 5b)
        res_both = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--steps", "1,2,3,4,both", "--dry-run"])
        self.assertEqual(res_both.exit_code, 0, res_both.output)
        self.assertIn("photometry", res_both.output)
        self.assertIn("Stage 5b: AutoPhOT", res_both.output)

        # 4. Photometry only Both (5a + 5b)
        res_p5 = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--steps", "5a,5b", "--dry-run"])
        self.assertEqual(res_p5.exit_code, 0, res_p5.output)
        self.assertNotIn("preproc", res_p5.output)
        self.assertIn("photometry", res_p5.output)
        self.assertIn("Stage 5b: AutoPhOT", res_p5.output)

    def test_classifier_auto_confirm_decoupled_from_semi_auto_mode(self):
        from unittest import mock

        work_dir = self.tmp / "runs" / "Decoupled"
        raw_dir = self.tmp / "raw_dec"
        raw_dir.mkdir(parents=True)
        manifest = {
            "raw_dir": str(raw_dir),
            "dominant_shape": "512x512",
            "bias": {"512x512": [str(raw_dir / "Bias_01.fits")]},
            "flats": {"r": [str(raw_dir / "flat_r.fits")]},
            "science": {"r": [str(raw_dir / "sci_r.fits")]},
            "excluded": [],
        }
        cls_mod.write_frames_manifest(manifest, work_dir / "frames_manifest.yaml")

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["raw_dir"] = str(raw_dir)
        rcfg["layout"] = "mixed_night"
        rcfg["mode"] = "semi-auto"
        rcfg["classifier"]["auto_confirm"] = True
        cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "run_config.yaml")

        captured_modes: list[str] = []

        def fake_exec(step_plan, site_cfg, config_path, mode, logs_dir, pipeline_log_path):
            captured_modes.append(mode)
            return {"stage": step_plan["stage"], "returncode": 0, "elapsed_sec": 0.1, "log_file": "x.log"}

        with mock.patch("photpipe.cli.execute_stage", side_effect=fake_exec), \
             mock.patch("questionary.confirm", side_effect=AssertionError("Should NOT prompt when auto_confirm=True")):
            res = self.cli.invoke(app, ["run", "--config", str(cfg_p), "--steps", "5a", "--force"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(captured_modes, ["semi-auto"])

    def test_daophot_science_mode_prompt_in_run_i_and_init(self):
        from unittest import mock

        class _FP:
            def __init__(self, v):
                self._v = v
            def ask(self):
                return self._v

        run_dir = self.tmp / "SciModeTest"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["target"] = {"name": "SciModeTest", "ra": "16:34:59.46", "dec": "+26:34:57.4", "grb_t0": None}
        rcfg["filter"] = "r"
        cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        # 1. Selecting 5a+5b prompts for all 3 science modes and propagates --science-mode
        sci_choices_seen = []
        chk_both = iter([["r"], ["prephot", "phot"], ["preproc", "cosmic_ray", "stack", "plate_solve"], ["photometry", "autophot"]])
        sel_both = iter(["unresolved_galaxy", False, "semi-auto", "Dry-run first"])
        cnf_both = iter([False, False])

        def fake_select_both(prompt, choices=None, **kw):
            if "science mode" in prompt.lower():
                sci_choices_seen.extend([c.value for c in (choices or [])])
            return _FP(next(sel_both))

        with mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_both))), \
             mock.patch("questionary.select", side_effect=fake_select_both), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_both))):
            res = self.cli.invoke(app, ["run", "--config", str(run_dir), "-i"])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(sci_choices_seen, ["grb", "unresolved_galaxy", "resolved_galaxy"])
        self.assertIn("--science-mode unresolved_galaxy", res.output)

        # 2. Selecting pre-photometry only (1-4) does NOT prompt for DAOPHOT science mode
        prompts_pre = []
        chk_pre = iter([["r"], ["prephot"], ["preproc", "cosmic_ray", "stack", "plate_solve"]])
        sel_pre = iter(["Dry-run first"])
        cnf_pre = iter([False, False])

        def fake_select_pre(prompt, choices=None, **kw):
            prompts_pre.append(prompt)
            return _FP(next(sel_pre))

        with mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_pre))), \
             mock.patch("questionary.select", side_effect=fake_select_pre), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_pre))):
            res_pre = self.cli.invoke(app, ["run", "--config", str(run_dir), "-i"])
        self.assertEqual(res_pre.exit_code, 0, res_pre.output)
        self.assertFalse(any("science mode" in p.lower() for p in prompts_pre))

        # 3. Selecting AutoPhOT only (5b) does NOT prompt for DAOPHOT science mode
        prompts_5b = []
        chk_5b = iter([["r"], ["phot"], ["autophot"]])
        sel_5b = iter([False, "auto", "Dry-run first"])
        cnf_5b = iter([False, False])

        def fake_select_5b(prompt, choices=None, **kw):
            prompts_5b.append(prompt)
            return _FP(next(sel_5b))

        with mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_5b))), \
             mock.patch("questionary.select", side_effect=fake_select_5b), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_5b))):
            res_5b = self.cli.invoke(app, ["run", "--config", str(run_dir), "-i"])
        self.assertEqual(res_5b.exit_code, 0, res_5b.output)
        self.assertFalse(any("science mode" in p.lower() for p in prompts_5b))

    def test_stage5_namespacing_preserves_modes_and_autophot_direct_vs_subtract(self):
        from photpipe import cli as cli_mod

        work_dir = self.tmp / "runs" / "NsTest"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["target"] = {"name": "NsTest", "ra": "16:34:59.46", "dec": "+26:34:57.4", "grb_t0": None}
        rcfg["filter"] = "r"
        cfg_p = cfg_mod.save_run_config(rcfg, self.tmp / "run_config.yaml")

        # Mark grb Stage 5a DONE
        dirs_grb = cfg_mod.resolve_stage_dirs(rcfg, filter_band="r", science_mode="grb")
        dirs_grb["photometry_output"].mkdir(parents=True, exist_ok=True)
        (dirs_grb["photometry_output"] / "NsTest_r_summary.json").write_text('{"mode":"grb"}', encoding="utf-8")

        # grb should be skipped (DONE), but unresolved_galaxy must NOT be skipped
        plan_grb = run_mod.build_execution_plan(rcfg, self.site, cfg_p, ["photometry"], force=False)
        self.assertTrue(plan_grb[0]["will_skip"])

        rcfg_unres = dict(rcfg, science_mode="unresolved_galaxy")
        plan_unres = run_mod.build_execution_plan(rcfg_unres, self.site, cfg_p, ["photometry"], force=False)
        self.assertFalse(plan_unres[0]["will_skip"])
        self.assertIn("unresolved_galaxy", plan_unres[0]["output"])

        # AutoPhOT direct vs subtract resolve separate directories
        ap_dir = run_mod.prepare_and_run_autophot(rcfg, self.site, filters=["r"], subtract=False, dry_run=True)
        ap_sub = run_mod.prepare_and_run_autophot(rcfg, self.site, filters=["r"], subtract=True, dry_run=True)
        self.assertEqual(ap_dir["ap_work"].name, "autophot_direct")
        self.assertEqual(ap_sub["ap_work"].name, "autophot_subtract")
        self.assertNotEqual(ap_dir["lc_csv"], ap_sub["lc_csv"])

        # Mode tags report completed 5a/5b sub-modes accurately
        tags = cli_mod.inspect_stage5_mode_tags(rcfg, "r")
        self.assertEqual(tags["photometry"], ["grb"])
        self.assertEqual(tags["autophot"], [])

    def test_filter_discovery_excludes_flat_only_bands_and_keeps_wcs_ready(self):
        import numpy as np
        from astropy.io import fits
        from photpipe import cli as cli_mod

        raw_dir = self.tmp / "raw_flt_test"
        raw_dir.mkdir()
        work_dir = self.tmp / "work_flt_test"

        # Science frames in i & r; flat-only in g (0 science frames)
        for name, flt, exp, typ in [
            ("Bias_01.fits", "", 0.0, "BIAS"),
            ("flat_g_01.fits", "g", 1.0, "FLAT"),
            ("flat_i_01.fits", "i", 1.0, "FLAT"),
            ("sci_i_01.fits", "i", 300.0, "OBJECT"),
            ("sci_i_02.fits", "i", 300.0, "OBJECT"),
            ("sci_r_01.fits", "r", 300.0, "OBJECT"),
        ]:
            hdr = fits.Header({"EXPTIME": exp, "IMAGETYP": typ})
            if flt:
                hdr["FILTER"] = flt
            fits.PrimaryHDU(np.full((32, 32), 10000.0, dtype=np.float32), hdr).writeto(raw_dir / name, overwrite=True)

        # Also create an existing WCS output for z-band (even though z has no raw files)
        z_wcs_dir = work_dir / "z" / "04_astrometry"
        z_wcs_dir.mkdir(parents=True)
        (z_wcs_dir / "T_z_wcs.fits").write_bytes(b"stub")

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["raw_dir"] = str(raw_dir)
        rcfg["work_dir"] = str(work_dir)
        rcfg["filter"] = "i"

        meta = cli_mod.discover_filter_metadata(rcfg)
        self.assertEqual(meta["science_counts"], {"i": 2, "r": 1})
        self.assertEqual(meta["flat_only"], ["g"])
        self.assertTrue(meta["wcs_ready"]["z"])
        self.assertEqual(meta["valid_bands"], ["i", "r", "z"])

        flts, _ = cli_mod.inspect_run_status(rcfg)
        self.assertEqual(flts, ["i", "r", "z"])
        self.assertNotIn("g", flts)

    def test_run_i_adjust_overrides_for_prephot_and_full_pipeline(self):
        from unittest import mock

        class _FP:
            def __init__(self, v):
                self._v = v
            def ask(self):
                return self._v

        run_dir = self.tmp / "OverrideTest"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["target"] = {"name": "OvGRB", "ra": "10:00:00.0", "dec": "+10:00:00.0", "grb_t0": None}
        rcfg["filter"] = "i"
        cfg_p = cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        # Case A: Pre-photometry only (1-4) -> Adjust solver or target options? Yes
        confirm_prompts_a = []
        text_prompts_a = []
        chk_a = iter([["i"], ["prephot"], ["preproc", "cosmic_ray", "stack", "plate_solve"]])
        sel_a = iter(["Target & Timing", "Astrometry & Solver", "astrometry_local", "Done / Back", "Dry-run first"])
        cnf_a = iter([True, False, False])  # adjust=True, strict=False, launch=False
        txt_a = iter(["16:34:59.46", "+26:34:57.4", "2026-10-10 19:17:03.16", "1.5"])

        def fake_cnf_a(prompt, **kw):
            confirm_prompts_a.append(prompt)
            return _FP(next(cnf_a))

        def fake_txt_a(prompt, **kw):
            text_prompts_a.append(prompt)
            return _FP(next(txt_a))

        with mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_a))), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_a))), \
             mock.patch("questionary.confirm", side_effect=fake_cnf_a), \
             mock.patch("questionary.text", side_effect=fake_txt_a):
            res_a = self.cli.invoke(app, ["run", "--config", str(run_dir), "-i"])

        self.assertEqual(res_a.exit_code, 0, res_a.output)
        self.assertTrue(any("advanced" in p.lower() for p in confirm_prompts_a))
        self.assertTrue(any("Target RA" in p for p in text_prompts_a))
        self.assertTrue(any("Target Dec" in p for p in text_prompts_a))
        self.assertTrue(any("GRB T0" in p for p in text_prompts_a))
        self.assertTrue(any("Search radius" in p for p in text_prompts_a))
        updated = cfg_mod.load_run_config(cfg_p)
        self.assertEqual(updated["target"]["ra"], "16:34:59.46")
        self.assertEqual(updated["plate_solve"]["search_radius_deg"], 1.5)

        # Case B: Full pipeline (1-4 + 5a) -> Adjust solver, catalog, or target options? Yes
        confirm_prompts_b = []
        select_prompts_b = []
        chk_b = iter([["i"], ["prephot", "phot"], ["preproc", "cosmic_ray", "stack", "plate_solve"], ["photometry"]])
        sel_b = iter(["grb", "semi-auto", "Astrometry & Solver", "astap", "DAOPHOT (5a) & Calibration", "semi-auto", "SDSS", "auto", "Done / Back", "Dry-run first"])
        cnf_b = iter([True, False, False, False])  # adjust=True, strict=False, adopt_refined=False, launch=False
        txt_b = iter(["2.0", "0.001", "80"])

        def fake_cnf_b(prompt, **kw):
            confirm_prompts_b.append(prompt)
            return _FP(next(cnf_b))

        def fake_sel_b(prompt, **kw):
            select_prompts_b.append(prompt)
            return _FP(next(sel_b))

        with mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FP(next(chk_b))), \
             mock.patch("questionary.select", side_effect=fake_sel_b), \
             mock.patch("questionary.confirm", side_effect=fake_cnf_b), \
             mock.patch("questionary.text", side_effect=lambda *a, **kw: _FP(next(txt_b))):
            res_b = self.cli.invoke(app, ["run", "--config", str(run_dir), "-i"])

        self.assertEqual(res_b.exit_code, 0, res_b.output)
        self.assertTrue(any("advanced" in p.lower() for p in confirm_prompts_b))
        self.assertTrue(any("DAOPHOT calibration catalog" in p for p in select_prompts_b))
        self.assertIn("Catalog Route: SDSS", res_b.output)

    def test_init_multi_filter_selection_and_dry_run_dispatch(self):
        from unittest import mock
        import numpy as np
        from astropy.io import fits

        class _FP:
            def __init__(self, v):
                self._v = v
            def ask(self):
                return self._v

        raw_dir = self.tmp / "init_raw"
        raw_dir.mkdir()
        work_dir = self.tmp / "init_work"
        out_cfg = self.tmp / "init_run_config.yaml"

        for name, flt, exp, typ in [
            ("Bias_01.fits", "", 0.0, "BIAS"),
            ("flat_g_01.fits", "g", 1.0, "FLAT"),
            ("sci_i_01.fits", "i", 300.0, "OBJECT"),
            ("sci_r_01.fits", "r", 300.0, "OBJECT"),
        ]:
            hdr = fits.Header({"EXPTIME": exp, "IMAGETYP": typ})
            if flt:
                hdr["FILTER"] = flt
            fits.PrimaryHDU(np.full((32, 32), 10000.0, dtype=np.float32), hdr).writeto(raw_dir / name, overwrite=True)

        sel_it = iter(["dot_adfosc", "2x2_default", "Dry-run now"])
        txt_it = iter(["MultiGRB", "16:34:59.46 +26:34:57.4", ""])
        path_it = iter([str(raw_dir)])
        cnf_it = iter([False])
        chk_it = iter([["i", "r"], ["prephot"], ["preproc", "cosmic_ray", "stack", "plate_solve"]])
        chk_choices = []

        def fake_chk(prompt, choices=None, **kw):
            if not chk_choices:
                chk_choices.extend([c.value for c in (choices or [])])
            return _FP(next(chk_it))

        with mock.patch("questionary.select", side_effect=lambda *a, **kw: _FP(next(sel_it))), \
             mock.patch("questionary.text", side_effect=lambda *a, **kw: _FP(next(txt_it))), \
             mock.patch("questionary.path", side_effect=lambda *a, **kw: _FP(next(path_it))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FP(next(cnf_it))), \
             mock.patch("questionary.checkbox", side_effect=fake_chk):
            res = self.cli.invoke(app, ["init", "--output", str(out_cfg)])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(chk_choices, ["i", "r"])
        saved = cfg_mod.load_run_config(out_cfg)
        self.assertEqual(saved["filters"], ["i", "r"])
        self.assertIn("DRY-RUN EXECUTION PLAN (i)", res.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (r)", res.output)

    def test_autophot_subtract_keys_template_fixed_coords_and_hard_failure(self):
        from unittest import mock

        work_dir = self.tmp / "ap_sub_test"
        wcs_dir = work_dir / "i" / "04_astrometry"
        wcs_dir.mkdir(parents=True)
        (wcs_dir / "T_i_wcs.fits").write_bytes(b"stub")
        tmpl_file = self.tmp / "late_i_template.fits"
        tmpl_file.write_bytes(b"tmpl")

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["target"] = {"name": "T", "ra": "16:34:59.46", "dec": "+26:34:57.4", "grb_t0": None}
        rcfg["filter"] = "i"

        # 1. Archival subtract + fixed_coords -> download_templates=True, method=sfft, tight xy bounds
        res_arch = run_mod.prepare_and_run_autophot(rcfg, self.site, filters=["i"], subtract=True, fixed_coords=True, dry_run=True)
        ts_arch = res_arch["ap_input"]["default_input"]["template_subtraction"]
        ph_arch = res_arch["ap_input"]["default_input"]["photometry"]
        self.assertTrue(ts_arch["do_subtraction"])
        self.assertTrue(ts_arch["download_templates"])
        self.assertEqual(ts_arch["method"], "sfft")
        self.assertEqual(ph_arch["fitting_xy_bounds"], 0.5)
        self.assertEqual(ph_arch["detection_max_offset_arcsec"], 0.6)

        # 2. Local --template -> download_templates=False
        res_loc = run_mod.prepare_and_run_autophot(rcfg, self.site, filters=["i"], subtract=True, template=tmpl_file, dry_run=True)
        self.assertFalse(res_loc["ap_input"]["default_input"]["template_subtraction"]["download_templates"])

        # 3. Hard post-run failure when --subtract produces zero difference FITS files
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)):
            res_fail = run_mod.prepare_and_run_autophot(rcfg, self.site, filters=["i"], subtract=True, template=tmpl_file, dry_run=False)
        self.assertEqual(res_fail["returncode"], 2)
        self.assertFalse(res_fail["subtraction_verified"])
        self.assertIn("ZERO difference/subtracted FITS", res_fail["error"])
        self.assertTrue((res_fail["ap_work"] / "templates" / "i_template" / "late_i_template.fits").is_file())

    def test_autophot_cutout_staging_preserves_wcs_and_headers(self):
        import numpy as np
        from astropy.io import fits
        from astropy.wcs import WCS

        # Synthetic 400x400 FITS at 1.5"/px -> 10'x10' FOV
        w = WCS(naxis=2)
        w.wcs.crpix = [200.0, 200.0]
        w.wcs.cdelt = [-1.5 / 3600.0, 1.5 / 3600.0]
        w.wcs.crval = [248.74775, 26.582611]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        hdr = w.to_header()
        hdr["FILTER"] = "i"
        hdr["EXPTIME"] = 300.0
        hdr["GAIN"] = 3.2
        hdr["RDNOISE"] = 5.66
        hdr["TELESCOP"] = "3.6m DOT"
        hdr["INSTRUME"] = "dot_adfosc_2x2"
        src = self.tmp / "wide_i_wcs.fits"
        fits.PrimaryHDU(np.zeros((400, 400), dtype=np.float32), hdr).writeto(src, overwrite=True)

        # 6' cutout -> ~240x240, preserving headers & valid WCS
        dst_crop = self.tmp / "cropped_i.fits"
        did_crop = run_mod._crop_fits_cutout(src, dst_crop, 248.74775, 26.582611, cutout_arcmin=6.0)
        self.assertTrue(did_crop)
        with fits.open(dst_crop) as hdul:
            self.assertEqual(hdul[0].data.shape, (240, 240))
            self.assertEqual(hdul[0].header["FILTER"], "i")
            self.assertEqual(hdul[0].header["GAIN"], 3.2)
            self.assertEqual(hdul[0].header["TELESCOP"], "3.6m DOT")
            self.assertTrue(WCS(hdul[0].header, naxis=2).has_celestial)

        # cutout_arcmin=0 -> skips cropping (keeps 400x400)
        dst_full = self.tmp / "full_i.fits"
        did_crop0 = run_mod._crop_fits_cutout(src, dst_full, 248.74775, 26.582611, cutout_arcmin=0.0)
        self.assertFalse(did_crop0)
        with fits.open(dst_full) as hdul:
            self.assertEqual(hdul[0].data.shape, (400, 400))

        # Local --template cutout is padded by +1.5' relative to science cutout (6.0' -> 7.5' = 300x300)
        dst_tmpl = self.tmp / "cropped_tmpl_i.fits"
        did_crop_t = run_mod._crop_fits_cutout(src, dst_tmpl, 248.74775, 26.582611, cutout_arcmin=6.0 + 1.5)
        self.assertTrue(did_crop_t)
        with fits.open(dst_tmpl) as hdul:
            self.assertEqual(hdul[0].data.shape, (300, 300))
            self.assertGreater(hdul[0].data.shape[0], 240)

    def test_autophot_external_fits_staging_headers_and_downstream_contract(self):
        from unittest import mock
        import numpy as np
        from astropy.io import fits

        ext_fits = self.tmp / "NGC253_R.fits"
        hdu = fits.PrimaryHDU(np.ones((64, 64), dtype=np.float32) * 50.0)
        hdu.header["CTYPE1"] = "RA---TAN"
        hdu.header["CRVAL1"] = 11.888
        hdu.header["CTYPE2"] = "DEC--TAN"
        hdu.header["CRVAL2"] = -25.288
        hdu.header["CRPIX1"] = 32.0
        hdu.header["CRPIX2"] = 32.0
        hdu.header["CDELT1"] = -0.4 / 3600.0
        hdu.header["CDELT2"] = 0.4 / 3600.0
        # Intentionally omit FILTER, GAIN, RDNOISE, EXPTIME on original external FITS
        hdu.writeto(ext_fits, overwrite=True)

        work_dir = self.tmp / "ext_runs" / "NGC253"
        rcfg = cfg_mod.default_run_config("resolved_galaxy")
        rcfg["work_dir"] = str(work_dir)
        rcfg["filter"] = "R"
        rcfg["filters"] = ["R"]
        rcfg["stages_enabled"] = ["autophot"]
        rcfg["target"] = {"name": "NGC253", "ra": 11.888, "dec": -25.288, "grb_t0": None}
        rcfg["photometry"]["input_image"] = str(ext_fits)

        # Verify resolve_downstream_inputs contract + alias
        self.assertEqual(cfg_mod.resolve_science_image(rcfg, band="R"), ext_fits.resolve())
        ds = cfg_mod.resolve_downstream_inputs(rcfg, band="R")
        self.assertEqual(ds["image_path"], ext_fits.resolve())
        self.assertEqual(ds["stem"], "NGC253_R")
        self.assertEqual(ds["band"], "R")
        self.assertEqual(ds["target"]["name"], "NGC253")
        self.assertIn("effective_pixel_scale_arcsec", ds["instrument"])

        # Confirm no 03_stack / 04_astrometry dirs exist
        self.assertFalse((work_dir / "R" / "03_stack").exists())
        self.assertFalse((work_dir / "R" / "04_astrometry").exists())

        site_cfg = cfg_mod.load_site_config()
        fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")
        with mock.patch("photpipe.runner.subprocess.run", return_value=fake_proc):
            ap_res = run_mod.prepare_and_run_autophot(
                run_cfg=rcfg,
                site_cfg=site_cfg,
                filters=["R"],
                subtract=False,
                dry_run=False,
            )

        self.assertEqual(ap_res["returncode"], 0)
        staged = ap_res["ap_work"] / "NGC253_R.fits"
        self.assertTrue(staged.is_file())
        # Staged copy has fallback FILTER, GAIN, RDNOISE, EXPTIME
        staged_hdr = fits.getheader(staged, 0)
        self.assertEqual(staged_hdr["FILTER"], "R")
        self.assertGreater(float(staged_hdr["GAIN"]), 0.0)
        self.assertGreater(float(staged_hdr["RDNOISE"]), 0.0)
        self.assertEqual(float(staged_hdr["EXPTIME"]), 1.0)
        # Original external FITS is completely untouched
        orig_hdr = fits.getheader(ext_fits, 0)
        self.assertNotIn("GAIN", orig_hdr)
        self.assertNotIn("RDNOISE", orig_hdr)
        self.assertNotIn("FILTER", orig_hdr)

    def test_autophot_discovers_multiband_sanitized_wcs_stems(self):
        """Regression: target.name='2023_03_29_30' with on-disk 2023032930_{I,R,V}_wcs.fits."""
        from unittest import mock

        import numpy as np
        from astropy.io import fits

        with tempfile.TemporaryDirectory() as tmp:
            work_root = Path(tmp) / "runs" / "2023_03_29_30"
            expected_paths = {}
            for band in ("I", "R", "V"):
                astrom_dir = work_root / band / "04_astrometry"
                astrom_dir.mkdir(parents=True, exist_ok=True)
                wcs_p = astrom_dir / f"2023032930_{band}_wcs.fits"
                hdu = fits.PrimaryHDU(np.ones((24, 24), dtype=np.float32))
                hdu.header["CTYPE1"] = "RA---TAN"
                hdu.header["CTYPE2"] = "DEC--TAN"
                hdu.header["CRVAL1"] = 291.007667
                hdu.header["CRVAL2"] = 80.009583
                hdu.header["FILTER"] = band
                hdu.writeto(wcs_p, overwrite=True)
                expected_paths[band] = wcs_p.resolve()

            rcfg = cfg_mod.default_run_config("grb")
            rcfg["work_dir"] = str(work_root)
            rcfg["target"]["name"] = "2023_03_29_30"
            rcfg["target"]["ra"] = "19:24:01.84"
            rcfg["target"]["dec"] = "+80:00:34.5"
            rcfg["filter"] = "I"
            rcfg["filters"] = ["I", "R", "V"]

            for band in ("I", "R", "V"):
                self.assertEqual(
                    cfg_mod.resolve_stage5_input_image(rcfg, band=band),
                    expected_paths[band],
                )
                band_cfg = dict(rcfg)
                band_cfg["filter"] = band
                band_dirs = cfg_mod.resolve_stage_dirs(band_cfg)
                exists, _, out_p = run_mod.stage_output_status("plate_solve", band_cfg, band_dirs)
                self.assertTrue(exists)
                self.assertEqual(Path(out_p).resolve(), expected_paths[band])

            ap_dry = run_mod.prepare_and_run_autophot(
                run_cfg=rcfg,
                site_cfg=self.site,
                filters=["I", "R", "V"],
                subtract=False,
                dry_run=True,
            )
            self.assertEqual(sorted(ap_dry["wcs_files"]), sorted(expected_paths.values()))

            fake_proc = mock.MagicMock(returncode=0, stdout="", stderr="")
            with mock.patch("photpipe.runner.subprocess.run", return_value=fake_proc):
                ap_run = run_mod.prepare_and_run_autophot(
                    run_cfg=rcfg,
                    site_cfg=self.site,
                    filters=["I", "R", "V"],
                    subtract=False,
                    dry_run=False,
                )
            self.assertEqual(ap_run["returncode"], 0)
            self.assertTrue(Path(ap_run["run_log"]).is_file())
            self.assertIn("START AutoPhOT", Path(ap_run["run_log"]).read_text(encoding="utf-8"))
            for band in ("I", "R", "V"):
                self.assertTrue((ap_run["ap_work"] / f"2023032930_{band}_wcs.fits").is_file())


if __name__ == "__main__":
    unittest.main()
