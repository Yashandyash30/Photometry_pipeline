"""Unit tests for photpipe.runtime and scripts/download_catalogs.py (Phase 1A).

All tests are mocked/hermetic and do not depend on /home/void or live binaries.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from photpipe import runtime as rt


def _make_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestRuntimeResolver(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_no_cli_or_scientific_deps_imported(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, photpipe.runtime; "
                "assert not any(m in sys.modules for m in ('typer','rich','questionary','astropy','numpy','scipy'))",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_machine_config_precedence_and_env_overrides(self):
        xdg_dir = self.root / "xdg_cfg"
        xdg_file = xdg_dir / "photpipe" / "machine.yaml"
        xdg_file.parent.mkdir(parents=True, exist_ok=True)
        xdg_file.write_text(yaml.safe_dump({"envs": {"astro_env": "from_xdg"}}), encoding="utf-8")

        env_file = self.root / "env_site.yaml"
        env_file.write_text(yaml.safe_dump({"envs": {"astro_env": "from_env_cfg"}}), encoding="utf-8")

        explicit_file = self.root / "explicit_site.yaml"
        explicit_file.write_text(yaml.safe_dump({"envs": {"astro_env": "from_explicit"}}), encoding="utf-8")

        repo_cfg_dir = self.root / "repo_cfg"
        repo_cfg_dir.mkdir()
        (repo_cfg_dir / "site.yaml").write_text(yaml.safe_dump({"envs": {"astro_env": "from_repo_site"}}), encoding="utf-8")

        base_env = {k: v for k, v in os.environ.items() if not k.startswith("PHOTPIPE_")}
        base_env["XDG_CONFIG_HOME"] = str(xdg_dir)

        with mock.patch.object(rt, "CONFIG_DIR", repo_cfg_dir):
            # 1. Explicit --site wins over everything
            with mock.patch.dict(os.environ, {**base_env, "PHOTPIPE_SITE_CONFIG": str(env_file)}, clear=True):
                cfg = rt.load_machine_config(site_path=explicit_file)
                self.assertEqual(cfg["envs"]["astro_env"], "from_explicit")
                self.assertEqual(cfg["_config_source"], "explicit")

            # 2. $PHOTPIPE_SITE_CONFIG wins over XDG and repo site.yaml
            with mock.patch.dict(os.environ, {**base_env, "PHOTPIPE_SITE_CONFIG": str(env_file)}, clear=True):
                cfg = rt.load_machine_config()
                self.assertEqual(cfg["envs"]["astro_env"], "from_env_cfg")
                self.assertEqual(cfg["_config_source"], "env")

            # 3. XDG machine.yaml wins over repo site.yaml
            with mock.patch.dict(os.environ, base_env, clear=True):
                cfg = rt.load_machine_config()
                self.assertEqual(cfg["envs"]["astro_env"], "from_xdg")
                self.assertEqual(cfg["_config_source"], "xdg")

            # 4. Repo site.yaml used when XDG missing
            xdg_file.unlink()
            with mock.patch.dict(os.environ, base_env, clear=True):
                cfg = rt.load_machine_config()
                self.assertEqual(cfg["envs"]["astro_env"], "from_repo_site")
                self.assertEqual(cfg["_config_source"], "repo_site")

            # 5. PHOTPIPE_* env vars override loaded YAML values
            with mock.patch.dict(
                os.environ,
                {**base_env, "PHOTPIPE_ASTAP_BIN": "/custom/astap_cli", "PHOTPIPE_AUTOPHOT_PYTHON": "/custom/ap/python"},
                clear=True,
            ):
                cfg = rt.load_machine_config()
                self.assertEqual(cfg["astrometry"]["astap_bin"], "/custom/astap_cli")
                self.assertEqual(cfg["envs"]["autophot_python"], "/custom/ap/python")

    def test_binary_aliases_prefer_astap_cli_and_wrapper_shlex(self):
        bin_dir = self.root / "bin"
        cli_bin = _make_exe(bin_dir / "astap_cli")
        gui_bin = _make_exe(bin_dir / "astap")
        sex_bin = _make_exe(bin_dir / "sex")

        # astap_cli preferred over astap when both exist
        found_astap = rt.resolve_binary(rt.ASTAP_BIN_ALIASES, extra_dirs=(bin_dir,))
        self.assertEqual(found_astap, cli_bin)

        # Falls back to astap if astap_cli removed
        cli_bin.unlink()
        found_astap2 = rt.resolve_binary(rt.ASTAP_BIN_ALIASES, extra_dirs=(bin_dir,))
        self.assertEqual(found_astap2, gui_bin)

        # SExtractor alias resolution finds `sex`
        with mock.patch("shutil.which", return_value=None):
            found_sex = rt.resolve_binary(rt.SEXTRACTOR_BIN_ALIASES, extra_dirs=(bin_dir,))
            self.assertEqual(found_sex, sex_bin)

        # Multi-word wrapper command (e.g. distrobox/apptainer) parsed via shlex.split
        fake_wrapper = _make_exe(bin_dir / "distrobox")
        cmd = rt.resolve_command("daophot", configured=f"{fake_wrapper} enter astro-box -- bash -c '~/dao2/daophot'")
        self.assertEqual(cmd, [str(fake_wrapper), "enter", "astro-box", "--", "bash", "-c", "~/dao2/daophot"])

    def test_astap_db_globbing_d80_d50_d20(self):
        for db_name, files, expected_tag in (
            ("d80_dir", ["d80_0101.1476", "d80_0102.1476"], "D80"),
            ("d50_dir", ["d50_0001.290", "d50_0002.290", "d50_0003.290"], "D50"),
            ("d20_dir", ["d20_0001.1476"], "D20"),
        ):
            d = self.root / db_name
            d.mkdir()
            for f in files:
                (d / f).write_bytes(b"star")
            cnt, tags = rt.count_astap_db_files(d)
            self.assertEqual(cnt, len(files))
            self.assertEqual(tags, [expected_tag])

    def test_build_solve_field_env_sets_path_and_pythonpath(self):
        fake_env = self.root / "fake_conda"
        sf_bin = _make_exe(fake_env / "bin" / "solve-field")
        site_pkgs = fake_env / "lib" / "python3.11" / "site-packages"
        site_pkgs.mkdir(parents=True)

        env = rt.build_solve_field_env(sf_bin, base_env={"PATH": "/usr/bin"})
        self.assertTrue(env["PATH"].startswith(str(fake_env / "bin")))
        self.assertIn(str(site_pkgs), env["PYTHONPATH"].split(os.pathsep))

    def test_env_yaml_specs_valid(self):
        repo = rt.REPO_ROOT
        for rel in ("envs/environment.yml", "envs/environment-autophot.yml"):
            p = repo / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            raw_text = p.read_text(encoding="utf-8")
            data = yaml.safe_load(raw_text)
            self.assertIsInstance(data, dict)
            self.assertIn("dependencies", data)
            self.assertIn("conda-forge", data.get("channels", []))
            deps = data["dependencies"]
            self.assertIn("pip", deps, f"{rel} must list 'pip' under conda dependencies")
            for dep in deps:
                self.assertFalse(
                    isinstance(dep, dict) and "pip" in dep,
                    f"{rel} must not contain a pip: section (use isolated run_env_pip in scripts/install.sh)",
                )
        ap_raw = (repo / "envs/environment-autophot.yml").read_text(encoding="utf-8")
        self.assertIn("setuptools<81", ap_raw)
        self.assertNotIn("autophot==1.5.14", ap_raw)

    def test_download_catalogs_dry_run_fov_selection(self):
        script = rt.REPO_ROOT / "scripts" / "download_catalogs.py"
        self.assertTrue(script.is_file())
        proc = subprocess.run(
            [sys.executable, str(script), "--fov-arcmin", "6.5", "--astap-db", "d80", "--data-dir", str(self.root / "data"), "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ASTAP D80", proc.stdout)
        self.assertIn("4203", proc.stdout)
        self.assertIn("4204", proc.stdout)
        # Dry run must not create downloaded files
        self.assertFalse((self.root / "data").exists())

    def test_astrometry_api_key_precedence_secure_config_and_clear(self):
        cfg_file = self.root / "astropy_cfg" / "astroquery.cfg"
        cfg_file.parent.mkdir(parents=True)
        cfg_file.write_text("[other_section]\nkeep_me = yes\n", encoding="utf-8")

        fake_keyring = mock.MagicMock()
        fake_keyring.get_password.return_value = "KEYRING_SECRET_VAL"

        base_env = {k: v for k, v in os.environ.items() if k != "PHOTPIPE_ASTROMETRY_API_KEY"}
        with mock.patch.object(rt, "_astroquery_cfg_candidates", return_value=[cfg_file]):
            # 1. Missing when env/keyring/cfg all absent
            fake_keyring.get_password.return_value = None
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                self.assertEqual(rt.resolve_astrometry_api_key(), (None, "missing"))

            # 2. Save to config with auto fallback when keyring raises (headless server)
            fake_keyring.set_password.side_effect = RuntimeError("No keyring backend")
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                dest = rt.save_astrometry_api_key("CFG_SECRET_VAL", storage="auto")
            self.assertIn("astroquery.cfg", dest)
            # Check 0o600 permissions and unrelated section preservation
            mode = cfg_file.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)
            txt = cfg_file.read_text(encoding="utf-8")
            self.assertIn("keep_me = yes", txt)
            self.assertIn("CFG_SECRET_VAL", txt)

            # 3. Config resolves when env & keyring absent (and keyring raises gracefully)
            fake_keyring.get_password.side_effect = RuntimeError("headless dbus error")
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                self.assertEqual(rt.resolve_astrometry_api_key(), ("CFG_SECRET_VAL", "astroquery.cfg"))

            # 4. Keyring beats astroquery.cfg
            fake_keyring.get_password.side_effect = None
            fake_keyring.get_password.return_value = "KEYRING_SECRET_VAL"
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                self.assertEqual(rt.resolve_astrometry_api_key(), ("KEYRING_SECRET_VAL", "keyring"))

            # 5. Env var beats keyring and astroquery.cfg
            with mock.patch.dict(os.environ, {**base_env, "PHOTPIPE_ASTROMETRY_API_KEY": "ENV_SECRET_VAL"}, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                self.assertEqual(rt.resolve_astrometry_api_key(), ("ENV_SECRET_VAL", "env:PHOTPIPE_ASTROMETRY_API_KEY"))

            # 6. Clear removes key from config while preserving unrelated section
            with mock.patch.dict(os.environ, base_env, clear=True), \
                 mock.patch.dict(sys.modules, {"keyring": fake_keyring}):
                res = rt.clear_astrometry_api_key()
            self.assertIn(str(cfg_file), res["cleared_configs"])
            self.assertIn("keep_me = yes", cfg_file.read_text(encoding="utf-8"))
            self.assertNotIn("CFG_SECRET_VAL", cfg_file.read_text(encoding="utf-8"))

    def test_install_sh_dry_run_non_blocking_with_closed_stdin(self):
        proc = subprocess.run(
            ["bash", str(rt.REPO_ROOT / "scripts" / "install.sh"), "--dry-run"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("configure-astrometry-key", proc.stdout)
        self.assertIn("Install global launcher", proc.stdout)

        # --no-global-shim skips launcher creation
        proc_no_shim = subprocess.run(
            ["bash", str(rt.REPO_ROOT / "scripts" / "install.sh"), "--dry-run", "--no-global-shim"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_no_shim.returncode, 0, proc_no_shim.stderr)
        self.assertIn("Skipping global launcher (--no-global-shim)", proc_no_shim.stdout)

        # --non-interactive --dry-run and CI=true both succeed non-blocking and keep Step 5 intact
        proc_ni = subprocess.run(
            ["bash", str(rt.REPO_ROOT / "scripts" / "install.sh"), "--non-interactive", "--dry-run"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_ni.returncode, 0, proc_ni.stderr)
        self.assertIn("5. (Optional) Online WCS key: photpipe configure-astrometry-key", proc_ni.stdout)
        self.assertNotIn("configure a nova.astrometry.net API key for online WCS fallback now?", proc_ni.stdout)

        proc_ci = subprocess.run(
            ["env", "-i", f"PATH={os.environ.get('PATH', '')}", f"HOME={os.environ.get('HOME', '')}", "CI=true",
             "bash", str(rt.REPO_ROOT / "scripts" / "install.sh"), "--dry-run"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc_ci.returncode, 0, proc_ci.stderr)
        self.assertIn("5. (Optional) Online WCS key: photpipe configure-astrometry-key", proc_ci.stdout)
        self.assertNotIn("configure a nova.astrometry.net API key for online WCS fallback now?", proc_ci.stdout)

    def test_install_sh_does_not_overwrite_unrelated_local_bin_photpipe(self):
        fake_home = self.root / "fake_home"
        custom_shim = fake_home / ".local" / "bin" / "photpipe"
        custom_shim.parent.mkdir(parents=True)
        custom_shim.write_text("#!/bin/sh\necho custom-user-script\n", encoding="utf-8")

        env = dict(os.environ)
        env["HOME"] = str(fake_home)
        proc = subprocess.run(
            ["bash", str(rt.REPO_ROOT / "scripts" / "install.sh"), "--dry-run"],
            stdin=subprocess.DEVNULL,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("lacks '# photpipe global launcher' marker; skipping", proc.stderr)
        self.assertIn("custom-user-script", custom_shim.read_text(encoding="utf-8"))

    def test_install_sh_pip_isolation_and_dry_run_autophot(self):
        import re

        install_sh = rt.REPO_ROOT / "scripts" / "install.sh"
        txt = install_sh.read_text(encoding="utf-8")
        self.assertNotIn("--break-system-packages", txt)
        self.assertNotIn("sudo pip", txt)
        for lineno, line in enumerate(txt.splitlines(), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("echo "):
                continue
            self.assertIsNone(
                re.search(r"(^|[;&|]\s*)(pip|pip3)\s", stripped),
                f"scripts/install.sh:{lineno} invokes bare pip/pip3: {line!r}",
            )

        # Syntax check shell scripts
        for sh_name in ("install.sh", "setup_daophot.sh"):
            chk = subprocess.run(
                ["bash", "-n", str(rt.REPO_ROOT / "scripts" / sh_name)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

        # Hermetic run_env_pip isolation test against poisoned pip.conf + env vars
        poison_cfg = self.root / "poison_pip.conf"
        poison_cfg.write_text("[global]\nrequire-virtualenv = true\nuser = true\n", encoding="utf-8")
        fake_py = self.root / "fake_conda_env" / "bin" / "python"
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text(
            "#!/usr/bin/env bash\n"
            "if [[ \"$1\" == \"-c\" && \"$2\" == \"import pip\" ]]; then exit 0; fi\n"
            "echo \"ARGS=$*\"\n"
            "echo \"PIP_REQUIRE_VIRTUALENV=${PIP_REQUIRE_VIRTUALENV:-UNSET}\"\n"
            "echo \"PIP_USER=${PIP_USER:-UNSET}\"\n"
            "echo \"PIP_CONFIG_FILE=${PIP_CONFIG_FILE:-UNSET}\"\n"
            "echo \"PYTHONNOUSERSITE=${PYTHONNOUSERSITE:-UNSET}\"\n"
            "echo \"PYTHONPATH=${PYTHONPATH:-UNSET}\"\n"
            "echo \"PYTHONUSERBASE=${PYTHONUSERBASE:-UNSET}\"\n"
            "echo \"pip 24.0 (mock)\"\n",
            encoding="utf-8",
        )
        fake_py.chmod(0o755)
        poison_env = dict(os.environ)
        poison_env.update({
            "PHOTPIPE_INSTALL_SOURCE_ONLY": "1",
            "PIP_CONFIG_FILE": str(poison_cfg),
            "PIP_REQUIRE_VIRTUALENV": "1",
            "PIP_USER": "1",
            "PYTHONPATH": "/tmp/poison_photpipe_path",
            "PYTHONUSERBASE": "/tmp/poison_userbase",
        })
        iso_proc = subprocess.run(
            ["bash", "-c", f'source "{install_sh}" && run_env_pip "{fake_py}" --version'],
            env=poison_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(iso_proc.returncode, 0, iso_proc.stderr)
        self.assertIn("ARGS=-m pip --version", iso_proc.stdout)
        self.assertIn("PIP_REQUIRE_VIRTUALENV=0", iso_proc.stdout)
        self.assertIn("PIP_USER=0", iso_proc.stdout)
        self.assertIn("PIP_CONFIG_FILE=/dev/null", iso_proc.stdout)
        self.assertIn("PYTHONNOUSERSITE=1", iso_proc.stdout)
        self.assertIn("PYTHONPATH=UNSET", iso_proc.stdout)
        self.assertIn("PYTHONUSERBASE=UNSET", iso_proc.stdout)

        # Missing-pip guard must fail cleanly with actionable message (never fall back to system pip)
        no_pip_py = self.root / "no_pip_env" / "bin" / "python"
        no_pip_py.parent.mkdir(parents=True, exist_ok=True)
        no_pip_py.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        no_pip_py.chmod(0o755)
        nopip_proc = subprocess.run(
            ["bash", "-c", f'source "{install_sh}" && run_env_pip "{no_pip_py}" --version'],
            env=poison_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(nopip_proc.returncode, 0)
        self.assertIn("pip is missing", nopip_proc.stderr)

        # System Python path must be rejected by run_env_pip
        sys_proc = subprocess.run(
            ["bash", "-c", f'source "{install_sh}" && run_env_pip /usr/bin/python3 --version'],
            env=poison_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertNotEqual(sys_proc.returncode, 0)
        self.assertIn("system Python", sys_proc.stderr)

        # Dry-run with --with-autophot from /tmp prints verified GitHub tarball URL + sfft + sip_tpv
        dry_proc = subprocess.run(
            ["bash", str(install_sh), "--with-autophot", "--dry-run"],
            cwd="/tmp",
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(dry_proc.returncode, 0, dry_proc.stderr)
        self.assertIn("https://github.com/Astro-Sean/autophot/archive/", dry_proc.stdout)
        self.assertIn("sfft==1.7.3", dry_proc.stdout)
        self.assertIn("sip_tpv==1.1", dry_proc.stdout)
        self.assertIn("PIP_CONFIG_FILE=/dev/null", dry_proc.stdout)

    def test_probe_astap_binary_detects_glibc_mismatch(self):
        fake_err = "/usr/local/bin/astap_cli: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found"
        with mock.patch("subprocess.run", return_value=mock.Mock(returncode=1, stdout="", stderr=fake_err)), \
             mock.patch.object(rt, "detect_host_glibc_version", return_value="2.31"):
            res = rt.probe_astap_binary("/usr/local/bin/astap_cli")
        self.assertFalse(res["ok"])
        self.assertTrue(res["glibc_incompatible"])
        self.assertEqual(res["missing_glibc"], "GLIBC_2.34")
        self.assertEqual(res["host_glibc"], "2.31")
        self.assertIn("2.31", res["detail"])
        self.assertIn("GLIBC_2.34", res["detail"])


if __name__ == "__main__":
    unittest.main()
