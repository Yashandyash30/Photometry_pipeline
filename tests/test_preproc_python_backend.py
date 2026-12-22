"""Unit & end-to-end tests for pure-Python Stage 1 & Stage 3 backend (Phase 1B).

Runs completely inside `astro_photometry` with zero PyRAF or /home/void dependency.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.io import fits

from photpipe import config as cfg_mod
from photpipe import preproc_py
from photpipe import runner as run_mod
from photpipe import runtime as rt


def _write_2d_fits(path: Path, data: np.ndarray, header_cards: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = fits.Header()
    if header_cards:
        for k, v in header_cards.items():
            hdr[k] = v
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(path, overwrite=True)
    return path


def _make_star_field(shape=(128, 128), shift=(0.0, 0.0), sky=500.0, seed=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full(shape, sky, dtype=np.float64) + rng.normal(0.0, 2.0, size=shape)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    stars = [
        (25.0, 30.0, 4000.0), (95.0, 28.0, 3500.0), (60.0, 64.0, 5000.0),
        (32.0, 92.0, 4200.0), (100.0, 96.0, 3800.0), (75.0, 40.0, 3000.0),
        (45.0, 55.0, 3200.0), (82.0, 78.0, 4500.0),
    ]
    dx, dy = shift
    for sx, sy, amp in stars:
        img += amp * np.exp(-0.5 * (((xx - (sx + dx)) ** 2 + (yy - (sy + dy)) ** 2) / (1.8 ** 2)))
    return img


class TestPreprocPythonBackend(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_slice_fits_cube(self):
        cube = np.zeros((3, 32, 40), dtype=np.float32)
        for i in range(3):
            cube[i] = float(100 + i * 10)
        cpath = self.root / "sci_cube.fits"
        fits.PrimaryHDU(data=cube, header=fits.Header({"OBJECT": "TEST", "EXPTIME": 30.0})).writeto(cpath)

        slices = preproc_py.slice_fits_cube(cpath, self.root / "out" / "sci_cube_slice", slice_dimension=3)
        self.assertEqual(len(slices), 3)
        for idx, sp in enumerate(slices, start=1):
            with fits.open(sp) as hdul:
                self.assertEqual(hdul[0].data.shape, (32, 40))
                self.assertEqual(hdul[0].header["SLICEIDX"], idx)
                self.assertEqual(hdul[0].header["NSLICES"], 3)
                self.assertAlmostEqual(float(np.median(hdul[0].data)), 100.0 + (idx - 1) * 10.0, places=3)

    def test_combine_bias_rejects_hot_pixel(self):
        bfiles = []
        for i in range(5):
            arr = np.full((32, 32), 100.0, dtype=np.float32)
            if i == 2:
                arr[10, 12] = 5000.0  # injected cosmic ray / hot pixel
            bfiles.append(_write_2d_fits(self.root / f"bias_{i}.fits", arr, {"IMAGETYP": "BIAS"}))

        mb = preproc_py.combine_bias_frames(bfiles, self.root / "MasterBias.fits", combine="average", reject="sigclip")
        with fits.open(mb) as hdul:
            self.assertEqual(hdul[0].header["NCOMBINE"], 5)
            self.assertEqual(hdul[0].header["IMCMB001"], "bias_0.fits")
            self.assertAlmostEqual(float(hdul[0].data[10, 12]), 100.0, delta=1.0)

    def test_combine_flat_scaling_normalization_and_floor_protection(self):
        bias_p = _write_2d_fits(self.root / "MasterBias.fits", np.full((32, 32), 100.0))
        ffiles = []
        for idx, lvl in enumerate((10000.0, 20000.0, 15000.0)):
            arr = np.full((32, 32), lvl + 100.0, dtype=np.float32)
            arr[:, :16] = 0.8 * lvl + 100.0  # illumination pattern
            arr[0, 0] = 100.0  # zero after bias subtraction -> tests floor protection
            ffiles.append(_write_2d_fits(self.root / f"flat_{idx}.fits", arr, {"IMAGETYP": "FLAT"}))

        nf = preproc_py.combine_flat_frames(
            ffiles,
            self.root / "NormMasterFlat.fits",
            combine="median",
            reject="avsigclip",
            scale="mode",
            master_bias_path=bias_p,
            normalize=True,
            floor=0.05,
        )
        with fits.open(nf) as hdul:
            data = hdul[0].data
            self.assertTrue(np.all(np.isfinite(data)))
            self.assertAlmostEqual(float(np.median(data)), 1.0, delta=0.15)
            # Zero pixel replaced safely with 1.0
            self.assertAlmostEqual(float(data[0, 0]), 1.0, places=4)

        # Calibrating a science frame produces zero NaN/Inf and stamps provenance headers
        sci_p = _write_2d_fits(
            self.root / "sci_raw.fits",
            np.full((32, 32), 1100.0),
            {"GAIN": 5.0, "RDNOISE": 10.0, "EXPTIME": 60.0, "FILTER": "r", "DATE-OBS": "2026-10-20T18:00:00"},
        )
        cal_p = preproc_py.calibrate_science_frame(sci_p, self.root / "fb_sci.fits", master_bias_path=bias_p, norm_flat_path=nf)
        with fits.open(cal_p) as hdul:
            self.assertTrue(np.all(np.isfinite(hdul[0].data)))
            self.assertIn("BIASCOR", hdul[0].header)
            self.assertIn("FLATCOR", hdul[0].header)
            self.assertEqual(hdul[0].header["GAIN"], 5.0)
            self.assertEqual(hdul[0].header["EXPTIME"], 60.0)

    def test_stack_frames_single_and_multi_with_ccdclip_and_midpoint_time(self):
        # Single frame pass-through
        f1 = _write_2d_fits(self.root / "al_1.fits", np.full((32, 32), 500.0), {"EXPTIME": 120.0, "DATE-OBS": "2026-10-20T18:00:00"})
        out1 = preproc_py.stack_frames([f1], self.root / "stack1.fits", detector_gain=5.0, detector_rdnoise=10.0, filter_band="r")
        with fits.open(out1) as hdul:
            self.assertEqual(hdul[0].header["NCOMBINE"], 1)
            self.assertEqual(hdul[0].header["COMBINE"], "single")

        # 3-frame stack with cosmic ray in frame 2
        files = []
        times = ["2026-10-20T18:00:00", "2026-10-20T18:10:00", "2026-10-20T18:20:00"]
        for i, t_iso in enumerate(times):
            arr = np.full((32, 32), 500.0 + i * 20.0, dtype=np.float32)  # slight sky offset
            if i == 1:
                arr[15, 15] = 9000.0  # cosmic ray
            files.append(_write_2d_fits(self.root / f"al_m_{i}.fits", arr, {"EXPTIME": 120.0, "DATE-OBS": t_iso}))

        out3 = preproc_py.stack_frames(
            files,
            self.root / "stack3.fits",
            combine="average",
            reject="ccdclip",
            detector_gain=5.0,
            detector_rdnoise=10.0,
            filter_band="r",
        )
        with fits.open(out3) as hdul:
            hdr = hdul[0].header
            self.assertEqual(hdr["NCOMBINE"], 3)
            self.assertEqual(hdr["COMBINE"], "average")
            self.assertAlmostEqual(float(hdr["GAIN"]), 15.0, places=3)
            self.assertAlmostEqual(float(hdr["RDNOISE"]), 10.0 / np.sqrt(3.0), places=3)
            self.assertAlmostEqual(float(hdr["EXPTIME"]), 120.0, places=2)
            self.assertTrue(str(hdr["DATE-OBS"]).startswith("2026-10-20T18:10:00"))
            self.assertEqual(hdr["IMCMB001"], "al_m_0.fits")
            # Cosmic ray clipped cleanly
            self.assertLess(float(hdul[0].data[15, 15]), 600.0)

    def test_resolve_preproc_backend_and_runner_routing(self):
        rcfg = cfg_mod.default_run_config("grb")
        rcfg["work_dir"] = str(self.root / "runs" / "T1")
        rcfg["raw_dir"] = str(self.root / "raw")
        rcfg["filter"] = "r"

        no_pyraf_env = rt.ResolvedEnv(["conda", "run", "-n", "pyraf", "python"], None, None, "pyraf", "conda_run", False)
        has_pyraf_env = rt.ResolvedEnv(["/fake/pyraf/bin/python"], Path("/fake/pyraf"), Path("/fake/pyraf/bin"), "pyraf", "direct_python", True)
        astro_env = rt.ResolvedEnv([sys.executable], Path(sys.executable).parent.parent, Path(sys.executable).parent, "astro_photometry", "active_python", True)

        # Explicit python always routes to astro
        rcfg["preproc"]["backend"] = "python"
        self.assertEqual(rt.resolve_preproc_backend(rcfg, {}), ("python", "astro"))

        # Auto falls back to python when pyraf missing
        rcfg["preproc"]["backend"] = "auto"
        with mock.patch.object(rt, "resolve_python_env", return_value=no_pyraf_env):
            self.assertEqual(rt.resolve_preproc_backend(rcfg, {}), ("python", "astro"))

        # Auto keeps pyraf when pyraf present
        with mock.patch.object(rt, "resolve_python_env", return_value=has_pyraf_env):
            self.assertEqual(rt.resolve_preproc_backend(rcfg, {}), ("pyraf", "pyraf"))

        # Explicit pyraf fails fast when missing
        rcfg["preproc"]["backend"] = "pyraf"
        with mock.patch.object(rt, "resolve_python_env", return_value=no_pyraf_env):
            with self.assertRaises(RuntimeError) as ctx:
                rt.resolve_preproc_backend(rcfg, {})
            self.assertIn("--preproc-backend python", str(ctx.exception))

        # Runner build_execution_plan routes Stages 1 & 3 to astro_photometry with backend='python'
        rcfg["preproc"]["backend"] = "python"
        cfg_p = self.root / "run_config.yaml"
        cfg_mod.save_run_config(rcfg, cfg_p)
        with mock.patch.object(rt, "resolve_python_env", return_value=astro_env):
            plan = run_mod.build_execution_plan(rcfg, {}, cfg_p, ["preproc", "stack"], force=True)
        self.assertEqual(plan[0]["env_role"], "astro")
        self.assertEqual(plan[0]["backend"], "python")
        self.assertEqual(plan[1]["env_role"], "astro")
        self.assertEqual(plan[1]["backend"], "python")

    def test_end_to_end_stage1_and_stage3_subprocess_pure_python(self):
        raw_dir = self.root / "raw"
        work_dir = self.root / "runs" / "SynthGRB"
        raw_dir.mkdir(parents=True)

        # Synthetic 3 bias, 3 flat, 3 shifted starry science frames
        for i in range(3):
            _write_2d_fits(raw_dir / f"Bias_{i:02d}.fits", np.full((128, 128), 100.0), {"IMAGETYP": "BIAS", "EXPTIME": 0.0})
            _write_2d_fits(raw_dir / f"flat_r_{i:02d}.fits", np.full((128, 128), 15100.0), {"IMAGETYP": "FLAT", "FILTER": "r", "EXPTIME": 2.0})

        shifts = [(0.0, 0.0), (1.5, -1.0), (-1.0, 2.0)]
        for i, sh in enumerate(shifts):
            sci = _make_star_field((128, 128), shift=sh, sky=500.0, seed=10 + i) + 100.0
            _write_2d_fits(
                raw_dir / f"SynthGRB_r_{i:02d}.fits",
                sci,
                {"IMAGETYP": "OBJECT", "OBJECT": "SynthGRB", "FILTER": "r", "EXPTIME": 60.0, "GAIN": 5.0, "RDNOISE": 10.0, "DATE-OBS": f"2026-10-20T18:0{i}:00"},
            )

        rcfg = cfg_mod.default_run_config("grb")
        rcfg["raw_dir"] = str(raw_dir)
        rcfg["work_dir"] = str(work_dir)
        rcfg["layout"] = "per_filter"
        rcfg["mode"] = "auto"
        rcfg["filter"] = "r"
        rcfg["target"]["name"] = "SynthGRB"
        rcfg["instrument"]["preset"] = "dfot_512"
        rcfg["instrument"]["readout_mode"] = "1x1_default"
        rcfg["preproc"]["backend"] = "python"
        rcfg["preproc"]["science_pattern"] = "SynthGRB_{filter}_*.fit*"
        rcfg["preproc"]["apply_illum_flatten"] = False
        rcfg["preproc"]["auto_detect_donuts"] = False

        dirs = cfg_mod.resolve_stage_dirs(rcfg, filter_band="r")
        cfg_p = dirs["run_config"]
        cfg_mod.save_run_config(rcfg, cfg_p)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(rt.REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PHOTPIPE_PREPROC_BACKEND"] = "python"

        # Run Stage 1 directly in current Python (no PyRAF!)
        p1 = subprocess.run(
            [sys.executable, str(rt.REPO_ROOT / "stages" / "stage1_preproc.py"), "--config", str(cfg_p)],
            cwd=str(cfg_p.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(p1.returncode, 0, f"Stage 1 failed:\n{p1.stdout}\n{p1.stderr}")
        fb_files = sorted((dirs["preproc"] / "science").glob("fb_*.fit*"))
        self.assertEqual(len(fb_files), 3)

        # Stage 3 reads cfb_*.fit* from 02_cosmic_ray -> copy fb_* as cfb_* to test Stage 3 standalone
        dirs["cosmic_ray"].mkdir(parents=True, exist_ok=True)
        for fb in fb_files:
            (dirs["cosmic_ray"] / f"c{fb.name}").write_bytes(fb.read_bytes())

        p3 = subprocess.run(
            [sys.executable, str(rt.REPO_ROOT / "stages" / "stage3_align_stack.py"), "--config", str(cfg_p)],
            cwd=str(cfg_p.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(p3.returncode, 0, f"Stage 3 failed:\n{p3.stdout}\n{p3.stderr}")
        stk = dirs["stack"] / "SynthGRB_r_stack.fits"
        self.assertTrue(stk.is_file(), f"Missing stack output: {stk}")
        with fits.open(stk) as hdul:
            self.assertTrue(np.all(np.isfinite(hdul[0].data)))
            self.assertEqual(hdul[0].header["NCOMBINE"], 3)
            self.assertEqual(hdul[0].header["COMBINE"], "average")
            self.assertGreater(float(hdul[0].header["GAIN"]), 0.0)


if __name__ == "__main__":
    unittest.main()
