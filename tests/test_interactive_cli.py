"""Unit tests for photpipe.history and interactive CLI/TUI flows."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from photpipe import cli as cli_mod
from photpipe import config as cfg_mod
from photpipe import history as hist_mod


class _FakePrompt:
    def __init__(self, value):
        self._value = value

    def ask(self):
        return self._value


class TestInteractiveCliAndHistory(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.hist_file = self.tmp / "history.yaml"
        self.cli = CliRunner()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_history_save_dedup_and_prune(self):
        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}):
            for i in range(5):
                cpath = self.tmp / f"run_{i}" / "run_config.yaml"
                rcfg = cfg_mod.default_run_config("grb")
                rcfg["target"]["name"] = f"GRB_{i}"
                cfg_mod.save_run_config(rcfg, cpath)
                hist_mod.record_run_history(cpath, rcfg, filters=["r"], max_entries=3)

            entries = hist_mod.load_history(existing_only=True)
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries[0]["target_name"], "GRB_4")

            # Re-recording GRB_2 moves it to top without duplicating
            c2 = self.tmp / "run_2" / "run_config.yaml"
            rc2 = cfg_mod.load_run_config(c2)
            hist_mod.record_run_history(c2, rc2, filters=["r", "i"], max_entries=3)
            entries2 = hist_mod.load_history(existing_only=True)
            self.assertEqual(len(entries2), 3)
            self.assertEqual(entries2[0]["target_name"], "GRB_2")
            self.assertEqual(entries2[0]["filters"], ["r", "i"])

    def test_directory_shortcut_resolution_and_dry_run(self):
        run_dir = self.tmp / "GRB_Dir"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["target"]["name"] = "GRB_Dir"
        cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        self.assertEqual(hist_mod.resolve_config_path(run_dir), (run_dir / "run_config.yaml").resolve())
        res = self.cli.invoke(cli_mod.app, ["run", "--config", str(run_dir), "--dry-run"])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (r)", res.output)

    def test_stage_status_matrix_done_vs_pending(self):
        work_dir = self.tmp / "work"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(work_dir)
        rcfg["target"]["name"] = "StatusTest"
        rcfg["filter"] = "r"

        dirs = cfg_mod.resolve_stage_dirs(rcfg, filter_band="r")
        (dirs["preproc"] / "science").mkdir(parents=True, exist_ok=True)
        (dirs["preproc"] / "science" / "fb_01.fits").write_bytes(b"x")
        dirs["stack"].mkdir(parents=True, exist_ok=True)
        (dirs["stack"] / "StatusTest_r_stack.fits").write_bytes(b"x")

        flts, matrix = cli_mod.inspect_run_status(rcfg)
        self.assertIn("r", flts)
        self.assertTrue(matrix["r"]["preproc"])
        self.assertFalse(matrix["r"]["cosmic_ray"])
        self.assertTrue(matrix["r"]["stack"])
        self.assertFalse(matrix["r"]["plate_solve"])
        self.assertFalse(matrix["r"]["photometry"])
        self.assertFalse(matrix["r"]["autophot"])

    def test_top_level_hub_has_exact_5_items_no_duplicate_autophot(self):
        captured_choices = []

        def fake_select(prompt, choices=None, **kwargs):
            captured_choices.extend(choices or [])
            return _FakePrompt("exit")

        import typer
        with mock.patch("questionary.select", side_effect=fake_select):
            with self.assertRaises(typer.Exit):
                cli_mod._interactive_hub()

        values = [c.value for c in captured_choices]
        titles = [c.title for c in captured_choices]
        self.assertEqual(values, ["init", "run", "classify", "doctor", "exit"])
        self.assertFalse(any("AutoPhOT" in t for t in titles))

    def test_non_tty_bare_photpipe_prints_help_without_blocking(self):
        res = self.cli.invoke(cli_mod.app, [])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("Usage:", res.output)
        self.assertIn("doctor", res.output)

    def test_mocked_interactive_run_wizard_dry_run(self):
        run_dir = self.tmp / "InterRun"
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(run_dir)
        rcfg["target"]["name"] = "InterGRB"
        rcfg["filter"] = "r"
        cfg_p = cfg_mod.save_run_config(rcfg, run_dir / "run_config.yaml")

        # Prompt sequence for `photpipe run --config <dir> -i`:
        # checkbox: filters -> sections -> engines
        # select: science_mode('grb') -> action('Dry-run first')
        # confirm: adjust_advanced(False) -> launch_now(False)
        # text: empty coords('')
        chk_answers = iter([["r"], ["phot"], ["photometry"]])
        select_answers = iter(["grb", "semi-auto", "Dry-run first"])
        confirm_answers = iter([False, False])

        with mock.patch.dict(os.environ, {"PHOTPIPE_HISTORY_FILE": str(self.hist_file)}), \
             mock.patch("questionary.checkbox", side_effect=lambda *a, **kw: _FakePrompt(next(chk_answers))), \
             mock.patch("questionary.select", side_effect=lambda *a, **kw: _FakePrompt(next(select_answers))), \
             mock.patch("questionary.confirm", side_effect=lambda *a, **kw: _FakePrompt(next(confirm_answers))), \
             mock.patch("questionary.text", return_value=_FakePrompt("")):
            res = self.cli.invoke(cli_mod.app, ["run", "--config", str(run_dir), "-i"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("Equivalent CLI Command", res.output)
        self.assertIn("--steps 5a --mode semi-auto", res.output)
        self.assertIn("DRY-RUN EXECUTION PLAN (r)", res.output)

    def test_per_filter_layout_discovers_all_filters_in_raw_dir(self):
        import numpy as np
        from astropy.io import fits

        raw_dir = self.tmp / "raw_multi"
        raw_dir.mkdir()
        work_dir = self.tmp / "work_multi"

        # Put both i-band and r-band science frames in raw_dir
        fits.PrimaryHDU(np.zeros((32, 32), dtype=np.float32), fits.Header({"FILTER": "i", "EXPTIME": 60.0})).writeto(
            raw_dir / "obj_i_01.fits", overwrite=True
        )
        fits.PrimaryHDU(np.zeros((32, 32), dtype=np.float32), fits.Header({"FILTER": "r", "EXPTIME": 60.0})).writeto(
            raw_dir / "obj_r_01.fits", overwrite=True
        )

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["layout"] = "per_filter"
        rcfg["raw_dir"] = str(raw_dir)
        rcfg["work_dir"] = str(work_dir)
        rcfg["filter"] = "i"
        # Mark i-band Stage 5 done
        dirs_i = cfg_mod.resolve_stage_dirs(rcfg, filter_band="i")
        dirs_i["photometry_output"].mkdir(parents=True, exist_ok=True)
        (dirs_i["photometry_output"] / "Target_i_summary.json").write_text("{}", encoding="utf-8")

        flts, matrix = cli_mod.inspect_run_status(rcfg)
        self.assertIn("i", flts)
        self.assertIn("r", flts)
        self.assertTrue(matrix["i"]["photometry"])
        self.assertFalse(matrix["r"]["photometry"])


if __name__ == "__main__":
    unittest.main()
