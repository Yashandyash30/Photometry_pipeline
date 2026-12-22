"""Unit tests for photpipe.astrometry (M3).

Uses unittest so it runs directly inside `astro_photometry`.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from photpipe import astrometry as astro_mod
from photpipe import config as cfg_mod


def _make_tan_wcs_header(shape=(494, 494), ra=248.74775, dec=26.58261, scale_arcsec=0.64, with_sip=False):
    ny, nx = shape
    w = WCS(naxis=2)
    w.wcs.crpix = [nx / 2.0, ny / 2.0]
    w.wcs.crval = [ra, dec]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    deg_per_px = scale_arcsec / 3600.0
    w.wcs.cd = np.array([[-deg_per_px, 0.0], [0.0, deg_per_px]])
    hdr = w.to_header()
    if with_sip:
        hdr["CTYPE1"] = "RA---TAN-SIP"
        hdr["CTYPE2"] = "DEC--TAN-SIP"
        hdr["A_ORDER"] = 2
        hdr["B_ORDER"] = 2
        hdr["A_0_2"] = 1.0e-7
        hdr["B_2_0"] = -1.0e-7
    return hdr


def _write_fits(path: Path, shape=(494, 494), header=None):
    data = np.zeros(shape, dtype=np.float32)
    hdr = header.copy() if header is not None else fits.Header()
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)


class TestAstrometry(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.inst = cfg_mod.load_instrument_preset("dfot_512")  # 0.64"/px
        self.site = cfg_mod.load_site_config(cfg_mod.CONFIG_DIR / "site.example.yaml")
        self.run_cfg = cfg_mod.default_run_config("grb")
        self.run_cfg["target"]["ra"] = "16:34:59.46"
        self.run_cfg["target"]["dec"] = "+26:34:57.4"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_no_cli_deps_imported(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, photpipe.astrometry; assert not any(m in sys.modules for m in ('typer','rich','questionary'))"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_solver_queue_resolution(self):
        self.assertEqual(
            astro_mod.build_solver_queue("auto", ["astap", "astrometry_local", "ref_image"], strict=False),
            ["astap", "astrometry_local", "ref_image"],
        )
        self.assertEqual(
            astro_mod.build_solver_queue("astrometry_local", ["astap", "astrometry_local", "ref_image"], strict=False),
            ["astrometry_local", "astap", "ref_image"],
        )
        self.assertEqual(
            astro_mod.build_solver_queue("astap", ["astap", "astrometry_local"], strict=True),
            ["astap"],
        )
        with self.assertRaises(ValueError):
            astro_mod.build_solver_queue("nonexistent")

    def test_astap_and_solve_field_command_construction(self):
        # Trimmed 494x494 frame at 0.64"/px -> vertical FOV = 494*0.64/3600 = 0.08782 deg
        scale, fov = astro_mod.compute_scale_and_fov((494, 494), self.inst)
        self.assertAlmostEqual(scale, 0.64, places=4)
        self.assertAlmostEqual(fov, 494 * 0.64 / 3600.0, places=6)

        ra, dec, src = astro_mod.parse_seed_coords(self.run_cfg, self.inst)
        self.assertEqual(src, "target_config")
        self.assertAlmostEqual(ra, 248.74775, places=3)
        self.assertAlmostEqual(dec, 26.58261, places=3)

        astap_cmd = astro_mod.build_astap_command(
            "/opt/astap/astap", "/tmp/w.fits", "/opt/astap", fov, search_radius_deg=2.0, ra_deg=ra, dec_deg=dec
        )
        self.assertIn("-fov", astap_cmd)
        self.assertEqual(astap_cmd[astap_cmd.index("-fov") + 1], f"{fov:.4f}")
        self.assertIn("-ra", astap_cmd)
        self.assertIn("-spd", astap_cmd)
        self.assertAlmostEqual(float(astap_cmd[astap_cmd.index("-ra") + 1]), ra / 15.0, places=4)
        self.assertAlmostEqual(float(astap_cmd[astap_cmd.index("-spd") + 1]), 90.0 + dec, places=4)
        self.assertIn("-update", astap_cmd)

        sf_cmd = astro_mod.build_solve_field_command(
            "solve-field", "/tmp/in.fits", "/tmp/out.fits", "/tmp/d", "/tmp/astrometry.cfg",
            scale_arcsec=0.64, scale_tolerance=0.15, ra_deg=ra, dec_deg=dec, search_radius_deg=2.0, timeout_sec=120
        )
        self.assertIn("--backend-config", sf_cmd)
        self.assertIn("--no-plots", sf_cmd)
        self.assertIn("--new-fits", sf_cmd)
        self.assertEqual(sf_cmd[sf_cmd.index("--new-fits") + 1], "/tmp/out.fits")
        self.assertIn("--scale-units", sf_cmd)
        self.assertIn("--cpulimit", sf_cmd)
        self.assertEqual(sf_cmd[sf_cmd.index("--cpulimit") + 1], "120")
        self.assertIn("--objs", sf_cmd)
        self.assertEqual(sf_cmd[sf_cmd.index("--objs") + 1], "200")
        self.assertIn("--depth", sf_cmd)
        self.assertEqual(sf_cmd[sf_cmd.index("--depth") + 1], "10,20,30,40,60,80")

        sf_cmd_custom = astro_mod.build_solve_field_command(
            "solve-field", "/tmp/in.fits", "/tmp/out.fits", "/tmp/d", "/tmp/astrometry.cfg",
            timeout_sec=240, max_objs=120, depth="10,20,30"
        )
        self.assertEqual(sf_cmd_custom[sf_cmd_custom.index("--cpulimit") + 1], "240")
        self.assertEqual(sf_cmd_custom[sf_cmd_custom.index("--objs") + 1], "120")
        self.assertEqual(sf_cmd_custom[sf_cmd_custom.index("--depth") + 1], "10,20,30")

    def test_dot_imager_4k_binned_scale_and_solve_field_flags(self):
        inst_1x1 = cfg_mod.load_instrument_preset("dot_imager_4k", readout_mode="1x1_1mhz")
        inst_2x2 = cfg_mod.load_instrument_preset("dot_imager_4k", readout_mode="2x2_1mhz")
        scale_1x1, _ = astro_mod.compute_scale_and_fov((4096, 4096), inst_1x1)
        scale_2x2, fov_2x2 = astro_mod.compute_scale_and_fov((2148, 2148), inst_2x2)
        self.assertAlmostEqual(scale_1x1, 0.095, places=4)
        self.assertAlmostEqual(scale_2x2, 0.190, places=4)
        self.assertAlmostEqual(fov_2x2 * 60.0, 2148 * 0.190 / 60.0, places=2)

        sf_cmd = astro_mod.build_solve_field_command(
            "solve-field", "/tmp/dot_r.fits", "/tmp/dot_out.fits", "/tmp/d", "/tmp/astrometry.cfg",
            scale_arcsec=scale_2x2, scale_tolerance=0.15, ra_deg=291.0, dec_deg=80.0,
            search_radius_deg=2.0, timeout_sec=180,
        )
        self.assertIn("--no-plots", sf_cmd)
        self.assertEqual(sf_cmd[sf_cmd.index("--objs") + 1], "200")
        self.assertEqual(sf_cmd[sf_cmd.index("--cpulimit") + 1], "180")
        self.assertEqual(sf_cmd[sf_cmd.index("--depth") + 1], "10,20,30,40,60,80")
        self.assertEqual(sf_cmd[sf_cmd.index("--scale-units") + 1], "arcsecperpix")
        self.assertAlmostEqual(float(sf_cmd[sf_cmd.index("--scale-low") + 1]), 0.190 * 0.85, places=4)
        self.assertAlmostEqual(float(sf_cmd[sf_cmd.index("--scale-high") + 1]), 0.190 * 1.15, places=4)
        self.assertNotIn("--downsample", sf_cmd)

    def test_missing_header_radec_warning_and_suppression(self):
        import io
        from contextlib import redirect_stdout

        in_missing = self.tmp / "no_radec.fits"
        _write_fits(in_missing, (64, 64), fits.Header({"GAIN": 4.5}))
        in_present = self.tmp / "has_radec.fits"
        _write_fits(in_present, (64, 64), fits.Header({"GAIN": 4.5, "OBJRA": "16:34:59.46", "OBJDEC": "+26:34:57.4"}))

        self.assertFalse(astro_mod._header_has_usable_radec(fits.getheader(in_missing), self.inst))
        self.assertTrue(astro_mod._header_has_usable_radec(fits.getheader(in_present), self.inst))

        def _fake_solve(in_p, tmp_dir, *args, **kwargs):
            out = tmp_dir / "solved.fits"
            _write_fits(out, (64, 64), _make_tan_wcs_header(shape=(64, 64)))
            return out

        rcfg = dict(self.run_cfg)
        rcfg["plate_solve"] = dict(self.run_cfg["plate_solve"], solver="astrometry_local", strict=True)

        buf1 = io.StringIO()
        with mock.patch.object(astro_mod, "_solve_astrometry_local", side_effect=_fake_solve), redirect_stdout(buf1):
            astro_mod.plate_solve_image(in_missing, self.tmp / "out1.fits", rcfg, self.site, self.inst, force=True)
        self.assertEqual(buf1.getvalue().count("FITS header has no usable RA/Dec"), 1)

        buf2 = io.StringIO()
        with mock.patch.object(astro_mod, "_solve_astrometry_local", side_effect=_fake_solve), redirect_stdout(buf2):
            astro_mod.plate_solve_image(in_present, self.tmp / "out2.fits", rcfg, self.site, self.inst, force=True)
        self.assertNotIn("FITS header has no usable RA/Dec", buf2.getvalue())

    def test_solve_field_wider_radius_retry_and_no_retry_on_cpu_or_missing_indices(self):
        in_fits = self.tmp / "stack.fits"
        _write_fits(in_fits, (64, 64), fits.Header({"GAIN": 4.5}))
        idx_dir = self.tmp / "indices_retry"
        idx_dir.mkdir()
        (idx_dir / "index-4201-00.fits").write_bytes(b"SIMPLE  =                    T" + b" " * 80)
        site = dict(self.site)
        site["astrometry"] = dict(self.site["astrometry"], solve_field_bin="/bin/true", astrometry_index_dir=str(idx_dir))

        # 1. Clean "Did not solve" at radius=2.0 -> retries once at radius=5.0 with remaining cpulimit
        tmp1 = self.tmp / "sf_retry_ok"
        tmp1.mkdir()
        calls_1: list[list[str]] = []

        def fake_retry_ok(cmd, **kwargs):
            calls_1.append(cmd)
            if len(calls_1) == 1:
                return mock.Mock(returncode=0, stdout="Field 1: did not solve.\nDid not solve (or no WCS file was written).", stderr="")
            out_p = Path(cmd[cmd.index("--new-fits") + 1])
            _write_fits(out_p, (64, 64), _make_tan_wcs_header(shape=(64, 64), ra=291.0, dec=80.0, scale_arcsec=0.19))
            return mock.Mock(returncode=0, stdout="solved", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_retry_ok):
            res_p = astro_mod._solve_astrometry_local(
                in_fits, tmp1, site, 0.19, 0.15, 2.0, 291.0, 80.0, 120
            )
        self.assertTrue(res_p.is_file())
        self.assertEqual(len(calls_1), 2)
        self.assertEqual(calls_1[0][calls_1[0].index("--radius") + 1], "2.00")
        self.assertEqual(calls_1[1][calls_1[1].index("--radius") + 1], "5.00")
        self.assertLessEqual(int(calls_1[1][calls_1[1].index("--cpulimit") + 1]), 120)

        # 2. CPU time limit reached -> must NOT retry
        tmp2 = self.tmp / "sf_retry_cpu"
        tmp2.mkdir()
        calls_2: list[list[str]] = []

        def fake_cpu(cmd, **kwargs):
            calls_2.append(cmd)
            return mock.Mock(returncode=0, stdout="CPU time limit reached!\nDid not solve.", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_cpu):
            with self.assertRaises(RuntimeError):
                astro_mod._solve_astrometry_local(in_fits, tmp2, site, 0.19, 0.15, 2.0, 291.0, 80.0, 120)
        self.assertEqual(len(calls_2), 1)

        # 3. Missing indices -> must NOT retry
        empty_idx = self.tmp / "empty_indices"
        empty_idx.mkdir()
        site_empty = dict(site)
        site_empty["astrometry"] = dict(site["astrometry"], astrometry_index_dir=str(empty_idx))
        tmp3 = self.tmp / "sf_retry_empty"
        tmp3.mkdir()
        calls_3: list[list[str]] = []

        def fake_empty(cmd, **kwargs):
            calls_3.append(cmd)
            return mock.Mock(returncode=0, stdout="Did not solve.", stderr="")

        with mock.patch("subprocess.run", side_effect=fake_empty):
            with self.assertRaises(RuntimeError):
                astro_mod._solve_astrometry_local(in_fits, tmp3, site_empty, 0.19, 0.15, 2.0, 291.0, 80.0, 120)
        self.assertEqual(len(calls_3), 1)

    def test_astap_glibc_mismatch_skips_cleanly_without_retrying_z(self):
        in_fits = self.tmp / "stack.fits"
        _write_fits(in_fits, (494, 494), fits.Header({"GAIN": 4.5}))
        tmp_dir = self.tmp / "astap_tmp"
        tmp_dir.mkdir()
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return mock.Mock(
                returncode=1,
                stdout="",
                stderr="/home/u/.local/bin/astap_cli: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.34' not found",
            )

        with mock.patch("photpipe.runtime.resolve_astap", return_value={"bin_path": Path("/fake/astap_cli"), "db_dir": Path("/fake/db"), "db_count": 10, "db_tags": ["d80"]}), \
             mock.patch("subprocess.run", side_effect=fake_run):
            with self.assertRaises(RuntimeError) as ctx:
                astro_mod._solve_astap(in_fits, tmp_dir, self.site, 0.1, 2.0, 248.7, 26.5, 60)
        self.assertEqual(len(calls), 1, "glibc mismatch should abort immediately instead of retrying -z values")
        self.assertIn("GLIBC_2.34", str(ctx.exception))
        self.assertIn("falling back", str(ctx.exception))

    def test_solve_field_writes_autoindex_in_astrometry_cfg(self):
        in_fits = self.tmp / "stack.fits"
        _write_fits(in_fits, (494, 494), fits.Header({"GAIN": 4.5}))
        idx_dir = self.tmp / "indices"
        idx_dir.mkdir()
        site = dict(self.site)
        site["astrometry"] = dict(self.site["astrometry"], solve_field_bin="/bin/true", astrometry_index_dir=str(idx_dir))
        tmp_dir = self.tmp / "sf_tmp"
        tmp_dir.mkdir()

        def fake_run(cmd, **kwargs):
            cfg_txt = (tmp_dir / "astrometry.cfg").read_text(encoding="utf-8")
            self.assertIn("autoindex", cfg_txt)
            self.assertIn(f"add_path {idx_dir.resolve()}", cfg_txt)
            return mock.Mock(returncode=1, stdout="", stderr="mock_stop")

        with mock.patch("subprocess.run", side_effect=fake_run):
            with self.assertRaises(RuntimeError):
                astro_mod._solve_astrometry_local(in_fits, tmp_dir, site, 0.64, 0.15, 2.0, 248.7, 26.5, 60)

    def test_ref_image_wcs_copy_preserves_headers_and_rejects_shape_mismatch(self):
        in_hdr = fits.Header({"GAIN": 4.5, "RDNOISE": 3.4641, "NCOMBINE": 3, "COMBINE": "average", "FILTER": "r", "EXPTIME": 60.0})
        in_fits = self.tmp / "stack.fits"
        _write_fits(in_fits, (494, 494), in_hdr)

        ref_hdr = _make_tan_wcs_header((494, 494), scale_arcsec=0.64, with_sip=True)
        ref_fits = self.tmp / "ref.fits"
        _write_fits(ref_fits, (494, 494), ref_hdr)

        out_fits = self.tmp / "04_astrometry" / "out_wcs.fits"
        self.run_cfg["plate_solve"]["solver"] = "ref_image"
        self.run_cfg["plate_solve"]["strict"] = True
        self.run_cfg["plate_solve"]["astrometry_ref_image"] = str(ref_fits)

        res = astro_mod.plate_solve_image(in_fits, out_fits, self.run_cfg, self.site, self.inst)
        self.assertTrue(res["solved"])
        self.assertEqual(res["solver"], "ref_image")
        self.assertTrue(res["verification"]["target_in_bounds"])

        with fits.open(out_fits) as h:
            hdr = h[0].header
            self.assertAlmostEqual(hdr["GAIN"], 4.5, places=3)
            self.assertEqual(hdr["NCOMBINE"], 3)
            self.assertEqual(hdr["FILTER"], "r")
            self.assertEqual(hdr["WCS_SOLV"], "REF_IMAGE")
            self.assertEqual(hdr["A_ORDER"], 2)  # SIP preserved

        # Shape mismatch must fail
        bad_ref = self.tmp / "ref_wrong_shape.fits"
        _write_fits(bad_ref, (512, 512), _make_tan_wcs_header((512, 512), scale_arcsec=0.64))
        self.run_cfg["plate_solve"]["astrometry_ref_image"] = str(bad_ref)
        with self.assertRaises(RuntimeError) as ctx:
            astro_mod.plate_solve_image(in_fits, self.tmp / "out2.fits", self.run_cfg, self.site, self.inst)
        self.assertIn("shape mismatch", str(ctx.exception))

    def test_fallback_on_primary_failure_and_strict_hard_failure(self):
        in_fits = self.tmp / "stack.fits"
        _write_fits(in_fits, (494, 494), fits.Header({"GAIN": 4.5}))
        ref_fits = self.tmp / "ref.fits"
        _write_fits(ref_fits, (494, 494), _make_tan_wcs_header((494, 494), scale_arcsec=0.64))

        self.run_cfg["plate_solve"]["solver"] = "astap"
        self.run_cfg["plate_solve"]["fallback_order"] = ["astap", "ref_image"]
        self.run_cfg["plate_solve"]["astrometry_ref_image"] = str(ref_fits)

        with mock.patch.object(astro_mod, "_solve_astap", side_effect=RuntimeError("astap boom")):
            # Non-strict falls back to ref_image
            self.run_cfg["plate_solve"]["strict"] = False
            res = astro_mod.plate_solve_image(in_fits, self.tmp / "fb_out.fits", self.run_cfg, self.site, self.inst)
            self.assertEqual(res["solver"], "ref_image")
            self.assertEqual(res["attempts"][0]["status"], "failed")
            self.assertEqual(res["attempts"][1]["status"], "ok")

            # Strict fails immediately without calling ref_image
            self.run_cfg["plate_solve"]["strict"] = True
            with self.assertRaises(RuntimeError) as ctx:
                astro_mod.plate_solve_image(in_fits, self.tmp / "strict_out.fits", self.run_cfg, self.site, self.inst)
            self.assertIn("astap boom", str(ctx.exception))

    def test_wcs_verification_gate_and_skip_existing(self):
        # Missing WCS rejected
        v_none = astro_mod.verify_wcs(fits.Header(), (494, 494), expected_scale_arcsec=0.64)
        self.assertFalse(v_none["valid"])
        self.assertEqual(v_none["reason"], "no_celestial_wcs")

        # Bad pixel scale (>2x off) rejected
        bad_scale_hdr = _make_tan_wcs_header((494, 494), scale_arcsec=5.0)
        v_bad = astro_mod.verify_wcs(bad_scale_hdr, (494, 494), expected_scale_arcsec=0.64)
        self.assertFalse(v_bad["valid"])
        self.assertIn("scale_out_of_bounds", v_bad["reason"])

        # Already-solved FITS skipped unless force=True
        solved_in = self.tmp / "already_wcs.fits"
        _write_fits(solved_in, (494, 494), _make_tan_wcs_header((494, 494), scale_arcsec=0.64))
        self.run_cfg["plate_solve"]["solver"] = "astap"
        self.run_cfg["plate_solve"]["strict"] = True

        with mock.patch.object(astro_mod, "_solve_astap", side_effect=AssertionError("should not run")):
            res_skip = astro_mod.plate_solve_image(solved_in, self.tmp / "skip_out.fits", self.run_cfg, self.site, self.inst, force=False)
            self.assertEqual(res_skip["solver"], "existing")

        with mock.patch.object(astro_mod, "_solve_astap", side_effect=RuntimeError("forced_called")):
            with self.assertRaises(RuntimeError) as ctx:
                astro_mod.plate_solve_image(solved_in, self.tmp / "force_out.fits", self.run_cfg, self.site, self.inst, force=True)
            self.assertIn("forced_called", str(ctx.exception))

    def test_online_solver_skips_without_key_and_handles_outcomes(self):
        import types
        from astropy import log as astropy_log

        in_fits = self.tmp / "stack_online.fits"
        _write_fits(in_fits, (494, 494))
        tmp_dir = self.tmp / "online_tmp"
        tmp_dir.mkdir()

        # 1. Missing key -> returns None cleanly (skipped, no exception)
        with mock.patch("photpipe.runtime.resolve_astrometry_api_key", return_value=(None, "missing")):
            out_none = astro_mod._solve_astrometry_online(in_fits, tmp_dir, {}, 0.64, 0.15, 248.7, 26.5, 2.0, 60)
        self.assertIsNone(out_none)

        # 2. Valid key -> passes force_image_upload=False, publicly_visible='n', restores astropy.log level
        seen_kwargs = {}
        orig_level = astropy_log.level

        class _FakeANet:
            api_key = None

            def solve_from_image(self, path, **kw):
                seen_kwargs.update(kw)
                return _make_tan_wcs_header((494, 494), scale_arcsec=0.64)

        fake_mod = types.SimpleNamespace(AstrometryNet=_FakeANet)
        with mock.patch("photpipe.runtime.resolve_astrometry_api_key", return_value=("FAKE_KEY", "keyring")), \
             mock.patch.dict(sys.modules, {"astroquery.astrometry_net": fake_mod}):
            out_ok = astro_mod._solve_astrometry_online(in_fits, tmp_dir, {}, 0.64, 0.15, 248.7, 26.5, 2.0, 60)
        self.assertTrue(out_ok is not None and out_ok.is_file())
        self.assertIs(seen_kwargs.get("force_image_upload"), False)
        self.assertEqual(seen_kwargs.get("publicly_visible"), "n")
        self.assertEqual(astropy_log.level, orig_level)

        # 3. Empty dict -> RuntimeError; TimeoutError -> TimeoutError
        class _EmptyANet:
            api_key = None

            def solve_from_image(self, path, **kw):
                return {}

        class _TimeoutANet:
            api_key = None

            def solve_from_image(self, path, **kw):
                raise TimeoutError("timed out")

        with mock.patch("photpipe.runtime.resolve_astrometry_api_key", return_value=("FAKE_KEY", "keyring")), \
             mock.patch.dict(sys.modules, {"astroquery.astrometry_net": types.SimpleNamespace(AstrometryNet=_EmptyANet)}):
            with self.assertRaises(RuntimeError):
                astro_mod._solve_astrometry_online(in_fits, tmp_dir, {}, 0.64, 0.15, 248.7, 26.5, 2.0, 60)

        with mock.patch("photpipe.runtime.resolve_astrometry_api_key", return_value=("FAKE_KEY", "keyring")), \
             mock.patch.dict(sys.modules, {"astroquery.astrometry_net": types.SimpleNamespace(AstrometryNet=_TimeoutANet)}):
            with self.assertRaises(TimeoutError):
                astro_mod._solve_astrometry_online(in_fits, tmp_dir, {}, 0.64, 0.15, 248.7, 26.5, 2.0, 60)


if __name__ == "__main__":
    unittest.main()
