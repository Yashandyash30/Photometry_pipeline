"""Hermetic unit tests for Phase 2 DAOPHOT II runtime resolution & container probes.

Zero dependency on live containers, dao2.zip, or /home/void.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from photpipe import cli as cli_mod
from photpipe import runtime as rt


def _make_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestDaophotRuntime(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_custom_wrapper_auto_inserts_distrobox_no_tty_and_preserves_tilde_arg(self):
        site_cfg = {
            "daophot": {
                "backend": "auto",
                "daophot_bin": "distrobox enter astro-box -- bash -c '~/dao2/daophot'",
                "allstar_bin": "distrobox enter -T astro-box -- bash -c '~/dao2/allstar'",
            }
        }
        argv_d, bk_d = rt.resolve_daophot_command("daophot", site_cfg)
        self.assertEqual(bk_d, "custom")
        self.assertEqual(
            argv_d,
            ["distrobox", "enter", "-T", "astro-box", "--", "bash", "-c", "~/dao2/daophot"],
        )

        # Already has -T -> do not duplicate
        argv_a, bk_a = rt.resolve_daophot_command("allstar", site_cfg)
        self.assertEqual(bk_a, "custom")
        self.assertEqual(argv_a.count("-T"), 1)
        self.assertEqual(argv_a[-1], "~/dao2/allstar")

    def test_distrobox_backend_direct_vs_tilde_path(self):
        bin_dir = self.root / "dao_bins"
        bin_dir.mkdir()
        site_cfg = {
            "daophot": {
                "backend": "distrobox",
                "container_name": "photpipe-daophot",
                "bin_dir": str(bin_dir),
                "daophot_bin": "daophot",
                "allstar_bin": "~/dao2/allstar",
            }
        }
        with mock.patch("shutil.which", side_effect=lambda x: "/usr/bin/distrobox" if x == "distrobox" else None):
            argv_d, bk_d = rt.resolve_daophot_command("daophot", site_cfg)
            self.assertEqual(bk_d, "distrobox")
            self.assertEqual(
                argv_d,
                ["/usr/bin/distrobox", "enter", "-T", "photpipe-daophot", "--", str(bin_dir / "daophot")],
            )

            argv_a, bk_a = rt.resolve_daophot_command("allstar", site_cfg)
            self.assertEqual(bk_a, "distrobox")
            self.assertEqual(
                argv_a,
                ["/usr/bin/distrobox", "enter", "-T", "photpipe-daophot", "--", "bash", "-c", "~/dao2/allstar"],
            )

    def test_apptainer_backend_binds_resolved_work_dir_and_bin_dir(self):
        sif = self.root / "photpipe-daophot.sif"
        sif.write_bytes(b"fake-sif")
        bin_dir = self.root / "dao_bins"
        bin_dir.mkdir()
        work_dir = self.root / "work with spaces"
        work_dir.mkdir()

        site_cfg = {
            "daophot": {
                "backend": "apptainer",
                "sif_path": str(sif),
                "bin_dir": str(bin_dir),
                "daophot_bin": "daophot",
            }
        }
        with mock.patch("shutil.which", side_effect=lambda x: "/usr/bin/apptainer" if x == "apptainer" else None):
            argv, bk = rt.resolve_daophot_command("daophot", site_cfg, work_dir=work_dir)
        self.assertEqual(bk, "apptainer")
        self.assertEqual(argv[0], "/usr/bin/apptainer")
        self.assertEqual(argv[1], "exec")
        self.assertIn("--pwd", argv)
        self.assertIn(f"{work_dir.resolve()}:{work_dir.resolve()}", argv)
        self.assertIn(f"{bin_dir.resolve()}:{bin_dir.resolve()}:ro", argv)
        self.assertEqual(argv[-2], str(sif.resolve()))
        self.assertEqual(argv[-1], str(bin_dir / "daophot"))

    def test_native_and_auto_priority_and_missing(self):
        bin_dir = self.root / "dao_bins"
        dao_exe = _make_exe(bin_dir / "daophot")

        site_cfg = {
            "daophot": {
                "backend": "auto",
                "container_name": "nonexistent-box",
                "bin_dir": str(bin_dir),
                "daophot_bin": "daophot",
            }
        }
        with mock.patch("shutil.which", return_value=None):
            argv, bk = rt.resolve_daophot_command("daophot", site_cfg)
        self.assertEqual(bk, "native")
        self.assertEqual(argv, [str(dao_exe.resolve())])

        # Remove binary -> auto returns missing cleanly
        dao_exe.unlink()
        with mock.patch("shutil.which", return_value=None):
            argv2, bk2 = rt.resolve_daophot_command("daophot", site_cfg)
        self.assertEqual(bk2, "missing")
        self.assertEqual(argv2, [])

    def test_probe_daophot_stages_opt_files_and_diagnoses_libg2c_and_ncurses(self):
        opt_dir = self.root / "opt"
        opt_dir.mkdir()
        for name in ("daophot.opt", "allstar.opt", "photo.opt"):
            (opt_dir / name).write_text("WA = -2\n", encoding="utf-8")

        site_cfg = {"daophot": {"backend": "native", "daophot_bin": "/fake/daophot", "opt_template_dir": str(opt_dir)}}

        seen_calls = []

        def fake_run(argv, **kw):
            seen_calls.append((argv, kw))
            # Verify shell=False and *.opt files copied into temp cwd
            self.assertFalse(kw.get("shell"))
            cwd_p = Path(kw["cwd"])
            self.assertTrue((cwd_p / "daophot.opt").is_file())
            self.assertEqual(kw["input"], "EX\n")
            return mock.Mock(
                returncode=127,
                stdout="",
                stderr="error while loading shared libraries: libg2c.so.0: cannot open shared object file",
            )

        with mock.patch("photpipe.runtime.resolve_daophot_command", return_value=(["/fake/daophot"], "native")), \
             mock.patch("subprocess.run", side_effect=fake_run):
            ok, bk, detail, fix = cli_mod._probe_daophot_bin("daophot", site_cfg)
        self.assertFalse(ok)
        self.assertEqual(bk, "native")
        self.assertIn("libg2c.so.0", detail)
        self.assertIn("setup_daophot.sh", fix)

        # Also check libncurses5 and ld-linux diagnostics
        reason_nc, _ = cli_mod._diagnose_daophot_failure("libncurses.so.5: cannot open", "distrobox")
        self.assertIn("libncurses.so.5", reason_nc)
        reason_ld, _ = cli_mod._diagnose_daophot_failure("ld-linux.so.2: No such file or directory", "native")
        self.assertIn("ld-linux.so.2", reason_ld)

    def test_check_container_runtime_parses_apparmor_subuid_and_arch(self):
        with mock.patch("platform.machine", return_value="aarch64"), \
             mock.patch("shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("podman", "distrobox") else None), \
             mock.patch.object(rt, "_has_subid_entry", return_value=False), \
             mock.patch.object(Path, "is_file", return_value=True), \
             mock.patch.object(Path, "read_text", return_value="1\n"):
            info = rt.check_container_runtime()
        self.assertEqual(info["arch"], "aarch64")
        self.assertFalse(info["is_x86_64"])
        self.assertFalse(info["subuid_ok"])
        self.assertTrue(info["apparmor_userns_restricted"])

    def test_setup_daophot_dry_run_and_nested_zip_layout(self):
        script = rt.REPO_ROOT / "scripts" / "setup_daophot.sh"
        self.assertTrue(script.is_file())

        # Create dummy nested dao2/dao2/ zip fixture
        zpath = self.root / "dao2.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("dao2/dao2/daophot", "#!/bin/sh\necho 'Command:'\n")
            zf.writestr("dao2/dao2/allstar", "#!/bin/sh\necho 'ALLSTAR'\n")
            zf.writestr("dao2/dao2/ndaomatch", "#!/bin/sh\nexit 0\n")
            zf.writestr("dao2/dao2/ndaomaster", "#!/bin/sh\nexit 0\n")

        proc = subprocess.run(
            ["bash", str(script), "--backend", "distrobox", "--dao2-zip", str(zpath), "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Selected backend: distrobox", proc.stdout)
        self.assertIn("[dry-run] distrobox create", proc.stdout)


if __name__ == "__main__":
    unittest.main()
