import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from photpipe import config as cfg_mod
from photpipe import gui as gui_mod
from photpipe import runner as run_mod


class TestPreflightGuiAndDocs(unittest.TestCase):
    def test_config_param_docs_covers_all_default_keys(self):
        rcfg = cfg_mod.default_run_config("grb")
        flat = cfg_mod.flatten_config_keys(rcfg)
        missing = []
        empty_desc = []
        for dk, _val in flat:
            if dk not in cfg_mod.CONFIG_PARAM_DOCS:
                missing.append(dk)
            elif not str(cfg_mod.CONFIG_PARAM_DOCS[dk].get("description") or "").strip():
                empty_desc.append(dk)
        self.assertEqual(missing, [], f"Missing CONFIG_PARAM_DOCS entries: {missing}")
        self.assertEqual(empty_desc, [], f"Empty CONFIG_PARAM_DOCS descriptions: {empty_desc}")

        tip = cfg_mod.format_param_tooltip("photometry.detect_sigma")
        self.assertIn("photometry.detect_sigma", tip)
        self.assertIn("sigma", tip)

    def test_hover_tooltips_init_and_format_without_display(self):
        seen: list[str] = []

        class _FakeWidget:
            def __init__(self):
                self.binds = {}

            def bind(self, seq, fn, add=None):
                self.binds[seq] = fn

            def after(self, ms, fn):
                return "after_1"

            def after_cancel(self, aid):
                pass

            def identify_row(self, y):
                return "photometry.detect_sigma" if y > 0 else ""

            def selection(self):
                return ("photometry.detect_sigma",)

        fw = _FakeWidget()
        ht = gui_mod.HoverToolTip(fw, cfg_mod.format_param_tooltip("photometry.detect_sigma"), on_hover=seen.append)
        self.assertIn("FIND Detect Sigma", ht.format_text())
        ht._on_enter()
        self.assertEqual(len(seen), 1)
        ht._on_leave()

        tv = _FakeWidget()
        tht = gui_mod.TreeviewHoverToolTip(tv, cfg_mod.format_param_tooltip, on_hover=seen.append)
        tht._on_motion(type("Ev", (), {"y": 10, "x_root": 50, "y_root": 50})())
        self.assertIn("photometry.detect_sigma", tht.format_text())
        tht._on_leave()

    def test_detector_overrides_in_preview_stage5_and_autophot_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            fits_p = tpath / "img_r.fits"
            hdu = fits.PrimaryHDU(np.ones((32, 32), dtype=np.float32) * 100.0)
            hdu.header["GAIN"] = 5.0
            hdu.header["RDNOISE"] = 10.0
            hdu.header["SATURATE"] = 60000.0
            hdu.writeto(fits_p, overwrite=True)

            rcfg = cfg_mod.default_run_config("grb")
            rcfg["photometry"]["gain_override"] = 2.0
            rcfg["photometry"]["rdnoise_override"] = 6.0
            rcfg["photometry"]["n_combine_override"] = 4
            rcfg["photometry"]["saturate_override"] = 50000.0

            hinfo = gui_mod._inspect_fits_header_for_gui(rcfg, band="r", phase="photometry", resolved_image=fits_p)
            prev = gui_mod.compute_live_detector_preview(rcfg, hinfo)
            self.assertEqual(prev["n_combine"], 4)
            self.assertAlmostEqual(prev["eff_gain"], 8.0, places=4)
            self.assertAlmostEqual(prev["eff_rn"], 3.0, places=4)
            self.assertAlmostEqual(prev["re_adu"], 1.5, places=4)
            self.assertAlmostEqual(prev["saturate"], 50000.0, places=1)
            self.assertEqual(prev["gain_source"], "manual_override")
            self.assertEqual(prev["rn_source"], "manual_override")
            self.assertEqual(prev["sat_source"], "manual_override")

            s5 = importlib.import_module("stages.stage5_daophot")
            with mock.patch.object(s5, "_RUN_CFG", rcfg), \
                 mock.patch.object(s5, "_INSTRUMENT_CFG", {}):
                d5 = s5.resolve_detector_params(hinfo["header"])
                self.assertEqual(d5["n_combine"], 4)
                self.assertAlmostEqual(d5["eff_gain"], 8.0, places=4)
                self.assertAlmostEqual(d5["re_adu"], 1.5, places=4)
                self.assertEqual(d5["gain_source"], "manual_override")

            # Staged AutoPhOT copy gets overrides without mutating original FITS
            staged_p = tpath / "staged.fits"
            staged_p.write_bytes(fits_p.read_bytes())
            run_mod._ensure_staged_fits_headers(staged_p, band="r", run_cfg=rcfg, inst_cfg={})
            shdr = fits.getheader(staged_p, 0)
            self.assertAlmostEqual(float(shdr["GAIN"]), 2.0, places=4)
            self.assertAlmostEqual(float(shdr["RDNOISE"]), 6.0, places=4)
            self.assertAlmostEqual(float(shdr["SATURATE"]), 50000.0, places=1)
            self.assertEqual(int(shdr["NCOMBINE"]), 4)
            ohdr = fits.getheader(fits_p, 0)
            self.assertAlmostEqual(float(ohdr["GAIN"]), 5.0, places=4)

    def test_headless_round_trip_and_runner_preflight_gating(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            cfg_p = tpath / "runs" / "Tgt" / "r" / "run_config.yaml"
            rcfg = cfg_mod.default_run_config("grb")
            rcfg["work_dir"] = str(tpath / "runs" / "Tgt")
            rcfg["filter"] = "r"
            rcfg["mode"] = "auto"
            cfg_mod.save_run_config(rcfg, cfg_p)

            # 1. auto mode bypasses preflight completely
            act_auto, _, _ = run_mod.run_preflight_review(rcfg, band="r", phase="photometry", cfg_path=cfg_p, dry_run=False)
            self.assertEqual(act_auto, "bypass")

            # 2. semi-auto + dry_run bypasses preflight completely
            rcfg["mode"] = "semi-auto"
            cfg_mod.save_run_config(rcfg, cfg_p)
            act_dry, _, _ = run_mod.run_preflight_review(rcfg, band="r", phase="photometry", cfg_path=cfg_p, dry_run=True)
            self.assertEqual(act_dry, "bypass")

            # 3. headless editor round-trip edits Stage 1-4 & Stage 5 keys
            def _fake_editor(cmd, check=False):
                yf = Path(cmd[-1])
                d = yaml.safe_load(yf.read_text(encoding="utf-8"))
                d["preproc"]["bias_combine"] = "median"
                d["photometry"]["variable_psf"] = 1
                d["photometry"]["detect_sigma"] = 4.5
                d["photometry"]["galaxy_seg"]["enable"] = True
                d["photometry"]["gain_override"] = 3.2
                yf.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
                return mock.MagicMock(returncode=0)

            with mock.patch.dict(os.environ, {"DISPLAY": "", "WAYLAND_DISPLAY": "", "EDITOR": "fake-ed"}), \
                 mock.patch("builtins.input", return_value="e"), \
                 mock.patch("subprocess.run", side_effect=_fake_editor):
                act_hd, edited_cfg = gui_mod.review_run_config_gui(rcfg, band="r", phase="photometry", cfg_path=cfg_p)
            self.assertEqual(act_hd, "save_and_run")
            self.assertEqual(edited_cfg["preproc"]["bias_combine"], "median")
            self.assertEqual(edited_cfg["photometry"]["variable_psf"], 1)
            self.assertAlmostEqual(edited_cfg["photometry"]["detect_sigma"], 4.5)
            self.assertTrue(edited_cfg["photometry"]["galaxy_seg"]["enable"])
            self.assertAlmostEqual(edited_cfg["photometry"]["gain_override"], 3.2)

            # 4. run_once preserves disk YAML while writing ephemeral YAML
            mod_cfg = cfg_mod.default_run_config("grb")
            mod_cfg["work_dir"] = rcfg["work_dir"]
            mod_cfg["mode"] = "semi-auto"
            mod_cfg["photometry"]["detect_sigma"] = 5.5
            with mock.patch("photpipe.gui.review_run_config_gui", return_value=("run_once", mod_cfg)):
                act_once, eff_cfg, eff_p = run_mod.run_preflight_review(rcfg, band="r", phase="photometry", cfg_path=cfg_p)
            self.assertEqual(act_once, "run_once")
            self.assertAlmostEqual(eff_cfg["photometry"]["detect_sigma"], 5.5)
            self.assertNotEqual(eff_p, cfg_p)
            self.assertTrue(eff_p.is_file())
            disk_cfg = cfg_mod.load_run_config(cfg_p)
            self.assertAlmostEqual(disk_cfg["photometry"]["detect_sigma"], 3.0)

            # 5. save_and_run updates disk YAML
            with mock.patch("photpipe.gui.review_run_config_gui", return_value=("save_and_run", mod_cfg)):
                act_save, _, out_p = run_mod.run_preflight_review(rcfg, band="r", phase="photometry", cfg_path=cfg_p)
            self.assertEqual(act_save, "save_and_run")
            self.assertEqual(out_p, cfg_p.resolve())
            self.assertAlmostEqual(cfg_mod.load_run_config(cfg_p)["photometry"]["detect_sigma"], 5.5)

            # 6. cancel stops cleanly
            with mock.patch("photpipe.gui.review_run_config_gui", return_value=("cancel", rcfg)):
                act_can, _, _ = run_mod.run_preflight_review(rcfg, band="r", phase="prephotometry", cfg_path=cfg_p)
            self.assertEqual(act_can, "cancel")

    def test_parse_widget_value_preserves_underscored_target_name(self):
        v1 = gui_mod._parse_widget_value("2023_03_29_30", "2023_03_29_30", "target.name")
        self.assertIsInstance(v1, str)
        self.assertEqual(v1, "2023_03_29_30")

        v2 = gui_mod._parse_widget_value("2023_03_29_30", None, "target.name")
        self.assertIsInstance(v2, str)
        self.assertEqual(v2, "2023_03_29_30")

        v3 = gui_mod._parse_widget_value("2023_03_29_30", None, "other.key")
        self.assertIsInstance(v3, str)
        self.assertEqual(v3, "2023_03_29_30")


if __name__ == "__main__":
    unittest.main()
