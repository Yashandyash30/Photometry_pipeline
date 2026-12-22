"""Unit tests for upgraded `photpipe doctor` (Phase 1A)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from typer.testing import CliRunner

from photpipe import cli as cli_mod


class TestDoctorCommand(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_doctor_core_pass_with_optional_engines_absent(self):
        fake_astap = self.root / "astap_cli"
        fake_astap.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_db = self.root / "astap_db"
        fake_db.mkdir()
        (fake_db / "d50_0001.290").write_bytes(b"x")

        fake_sf = self.root / "solve-field"
        fake_sf.write_text("#!/bin/sh\n", encoding="utf-8")
        fake_idx = self.root / "indices"
        fake_idx.mkdir()
        (fake_idx / "index-4204-00.fits").write_bytes(b"x")

        fake_site = {
            "_config_path": str(self.root / "machine.yaml"),
            "_config_source": "xdg",
            "envs": {"astro_env": "astro_photometry", "autophot_env": "autophot", "pyraf_env": "pyraf"},
            "astrometry": {"astap_bin": str(fake_astap), "astap_db_dir": str(fake_db), "solve_field_bin": str(fake_sf), "astrometry_index_dir": str(fake_idx)},
            "daophot": {"daophot_bin": "nonexistent_daophot_bin", "allstar_bin": "nonexistent_allstar_bin", "opt_template_dir": str(self.root / "no_opt")},
        }

        def fake_resolve_env(role, cfg):
            if role == "astro":
                return {"cmd_prefix": ["/usr/bin/python3"], "env_prefix": Path("/usr"), "bin_dir": Path("/usr/bin"), "env_name": "astro_photometry", "method": "active_python", "found": True}
            return {"cmd_prefix": ["conda", "run", "-n", role, "python"], "env_prefix": None, "bin_dir": None, "env_name": role, "method": "conda_run", "found": False}

        with mock.patch.object(cli_mod, "load_site_config", return_value=fake_site), \
             mock.patch.object(cli_mod, "resolve_env_command", side_effect=fake_resolve_env), \
             mock.patch.object(cli_mod, "_probe_env", return_value=(True, "pkgs OK")), \
             mock.patch.object(cli_mod, "_probe_tkinter", return_value=(True, "Tk 8.6")), \
             mock.patch.object(cli_mod, "_probe_solve_field_image2pnm", return_value=(True, "image2pnm OK")), \
             mock.patch.object(cli_mod, "_probe_daophot_bin", return_value=(False, "missing", "not configured", None)), \
             mock.patch("photpipe.runtime.resolve_astap", return_value={"bin_path": fake_astap, "db_dir": fake_db, "db_count": 1, "db_tags": ["D50"]}), \
             mock.patch("photpipe.runtime.resolve_binary", return_value=fake_sf), \
             mock.patch("photpipe.runtime.resolve_data_dir", side_effect=lambda k, c: fake_idx if k == "astrometry_indices" else None):
            res = self.runner.invoke(cli_mod.app, ["doctor"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("Core Python Env", res.output)
        self.assertIn("Container Runtime", res.output)
        self.assertIn("D50", res.output)
        self.assertIn("OPTIONAL", res.output)
        self.assertNotIn("FAIL", res.output)

    def test_doctor_reports_failures_and_remediation_hints(self):
        fake_site = {
            "_config_path": None,
            "_config_source": "default",
            "envs": {"astro_env": "astro_photometry", "autophot_env": "autophot", "pyraf_env": "pyraf"},
            "astrometry": {"astap_bin": None, "astap_db_dir": None, "solve_field_bin": "solve-field", "astrometry_index_dir": None},
            "daophot": {"daophot_bin": "nonexistent_dao", "allstar_bin": "nonexistent_als", "opt_template_dir": str(self.root / "no_opt")},
        }

        def fake_resolve_env(role, cfg):
            return {"cmd_prefix": ["conda", "run", "-n", role, "python"], "env_prefix": None, "bin_dir": None, "env_name": role, "method": "conda_run", "found": False}

        with mock.patch.object(cli_mod, "load_site_config", return_value=fake_site), \
             mock.patch.object(cli_mod, "resolve_env_command", side_effect=fake_resolve_env), \
             mock.patch.object(cli_mod, "_probe_env", return_value=(False, "missing: astropy")), \
             mock.patch.object(cli_mod, "_probe_tkinter", return_value=(False, "tkinter missing")), \
             mock.patch.object(cli_mod, "_probe_daophot_bin", return_value=(False, "missing", "not configured", None)), \
             mock.patch("photpipe.runtime.resolve_astap", return_value={"bin_path": None, "db_dir": None, "db_count": 0, "db_tags": []}), \
             mock.patch("photpipe.runtime.resolve_binary", return_value=None), \
             mock.patch("photpipe.runtime.resolve_data_dir", return_value=None):
            res = self.runner.invoke(cli_mod.app, ["doctor"])

        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("FAIL", res.output)
        self.assertIn("Suggested fixes:", res.output)
        self.assertIn("envs/environment.yml", res.output)
        self.assertIn("download_catalogs.py", res.output)

    def test_doctor_and_configure_status_never_print_api_key(self):
        sentinel = "SENTINEL_SECRET_KEY_XYZ987"
        fake_site = {
            "_config_path": str(self.root / "machine.yaml"),
            "_config_source": "xdg",
            "envs": {"astro_env": "astro_photometry", "autophot_env": "autophot", "pyraf_env": "pyraf"},
            "astrometry": {"astap_bin": None, "astap_db_dir": None, "solve_field_bin": "solve-field", "astrometry_index_dir": None},
            "daophot": {"daophot_bin": "daophot", "allstar_bin": "allstar", "opt_template_dir": str(self.root / "no_opt")},
        }

        def fake_resolve_env(role, cfg):
            return {"cmd_prefix": ["/usr/bin/python3"], "env_prefix": Path("/usr"), "bin_dir": Path("/usr/bin"), "env_name": role, "method": "active_python", "found": role == "astro"}

        with mock.patch.object(cli_mod, "load_site_config", return_value=fake_site), \
             mock.patch.object(cli_mod, "resolve_env_command", side_effect=fake_resolve_env), \
             mock.patch.object(cli_mod, "_probe_env", return_value=(True, "pkgs OK")), \
             mock.patch.object(cli_mod, "_probe_tkinter", return_value=(True, "Tk 8.6")), \
             mock.patch.object(cli_mod, "_probe_daophot_bin", return_value=(False, "missing", "not configured", None)), \
             mock.patch("photpipe.runtime.resolve_astap", return_value={"bin_path": None, "db_dir": None, "db_count": 0, "db_tags": []}), \
             mock.patch("photpipe.runtime.resolve_binary", return_value=None), \
             mock.patch("photpipe.runtime.resolve_data_dir", return_value=None), \
             mock.patch("photpipe.runtime.resolve_astrometry_api_key", return_value=(sentinel, "keyring")):
            res_doc = self.runner.invoke(cli_mod.app, ["doctor"])
            res_st = self.runner.invoke(cli_mod.app, ["configure-astrometry-key", "--status"])

        self.assertEqual(res_doc.exit_code, 0, res_doc.output)
        self.assertIn("source=keyring", res_doc.output)
        self.assertNotIn(sentinel, res_doc.output)

        self.assertEqual(res_st.exit_code, 0, res_st.output)
        self.assertIn("configured (source=keyring)", res_st.output)
        self.assertNotIn(sentinel, res_st.output)


if __name__ == "__main__":
    unittest.main()
