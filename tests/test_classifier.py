"""Unit tests for photpipe.classifier (M2).

Uses unittest so it runs directly inside `astro_photometry` (and under pytest).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.io import fits

from photpipe import classifier as cls_mod
from photpipe import config as cfg_mod


def _write_fits(path: Path, shape=(512, 512), value=1000.0, header_cards=None):
    data = np.full(shape, value, dtype=np.float32)
    hdr = fits.Header()
    if header_cards:
        for k, v in header_cards.items():
            hdr[k] = v
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)


class TestFrameClassifier(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmpdir.name) / "raw"
        self.raw.mkdir()
        self.inst = cfg_mod.load_instrument_preset("dfot_512")
        self.run_cfg = cfg_mod.default_run_config("grb")
        self.run_cfg["raw_dir"] = str(self.raw)
        self.run_cfg["layout"] = "mixed_night"

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_no_cli_deps_imported(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, photpipe.classifier; assert not any(m in sys.modules for m in ('typer','rich','questionary'))"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_mixed_night_full_classification(self):
        # 1. Biases (3 matching 512x512, 1 subframe 256x256)
        for i in range(3):
            _write_fits(self.raw / f"Bias_{i:02d}.fits", (512, 512), 100.0, {"IMAGETYP": "BIAS", "EXPTIME": 0.0})
        _write_fits(self.raw / "Bias_sub_01.fits", (256, 256), 100.0, {"IMAGETYP": "BIAS", "EXPTIME": 0.0})

        # 2. Flats: good r & g, underexposed r, saturated r
        for i in range(2):
            _write_fits(self.raw / f"flat_r_{i:02d}.fits", (512, 512), 20000.0, {"IMAGETYP": "FLAT", "FILTER": "SDSS-r", "EXPTIME": 2.0})
        _write_fits(self.raw / "flat_g_01.fits", (512, 512), 18000.0, {"IMAGETYP": "SKYFLAT", "FILTER": "SDSS-g", "EXPTIME": 3.0})
        _write_fits(self.raw / "flat_r_faint.fits", (512, 512), 500.0, {"IMAGETYP": "FLAT", "FILTER": "SDSS-r", "EXPTIME": 0.5})
        _write_fits(self.raw / "flat_r_sat.fits", (512, 512), 60000.0, {"IMAGETYP": "FLAT", "FILTER": "SDSS-r", "EXPTIME": 5.0})

        # 3. Science: r & g for target GRB261010A, plus mismatched shape subframe
        for i in range(3):
            _write_fits(
                self.raw / f"GRB261010A_r_{i:02d}.fits",
                (512, 512),
                1200.0,
                {"IMAGETYP": "OBJECT", "OBJECT": "GRB261010A", "FILTER": "SDSS-r", "EXPTIME": 120.0, "RA": 248.747, "DEC": 26.582},
            )
        _write_fits(
            self.raw / "GRB261010A_g_01.fits",
            (512, 512),
            1100.0,
            {"IMAGETYP": "OBJECT", "OBJECT": "GRB261010A", "FILTER": "SDSS-g", "EXPTIME": 120.0, "RA": 248.747, "DEC": 26.582},
        )
        _write_fits(
            self.raw / "GRB261010A_r_subframe.fits",
            (256, 256),
            1200.0,
            {"IMAGETYP": "OBJECT", "OBJECT": "GRB261010A", "FILTER": "SDSS-r", "EXPTIME": 60.0},
        )

        # 4. Excluded junk: test, focus, pointing, corrupt, non-positive exptime
        _write_fits(self.raw / "focus_run_01.fits", (512, 512), 1000.0, {"IMAGETYP": "OBJECT", "FILTER": "r", "EXPTIME": 10.0})
        _write_fits(self.raw / "pointing_check.fits", (512, 512), 1000.0, {"IMAGETYP": "OBJECT", "FILTER": "r", "EXPTIME": 10.0})
        _write_fits(self.raw / "sci_01.fits", (512, 512), 1000.0, {"IMAGETYP": "TEST", "FILTER": "r", "EXPTIME": 10.0})
        (self.raw / "corrupt_frame.fits").write_bytes(b"NOT A FITS FILE")
        _write_fits(self.raw / "neg_exp_r.fits", (512, 512), 1000.0, {"IMAGETYP": "OBJECT", "FILTER": "r", "EXPTIME": -1.0})

        manifest = cls_mod.classify_raw_directory(self.raw, self.run_cfg, self.inst)

        self.assertEqual(manifest["dominant_shape"], "512x512")
        self.assertEqual(len(manifest["bias"]["512x512"]), 3)
        self.assertEqual(len(manifest["bias"]["256x256"]), 1)
        self.assertEqual(len(manifest["flats"]["r"]), 2)
        self.assertEqual(len(manifest["flats"]["g"]), 1)
        self.assertEqual(len(manifest["science"]["r"]), 3)
        self.assertEqual(len(manifest["science"]["g"]), 1)

        excl_map = {e["name"]: e["reason"] for e in manifest["excluded"]}
        self.assertIn("flat_underexposed", excl_map["flat_r_faint.fits"])
        self.assertIn("flat_saturated", excl_map["flat_r_sat.fits"])
        self.assertIn("shape_mismatch", excl_map["GRB261010A_r_subframe.fits"])
        self.assertIn("exclude_pattern:focus", excl_map["focus_run_01.fits"])
        self.assertIn("exclude_pattern:pointing", excl_map["pointing_check.fits"])
        self.assertIn("header_exclude_pattern:test", excl_map["sci_01.fits"])
        self.assertIn("unreadable_fits", excl_map["corrupt_frame.fits"])
        self.assertIn("non_positive_exptime", excl_map["neg_exp_r.fits"])

        # Manifest YAML roundtrip & summary formatting
        mpath = Path(self.tmpdir.name) / "frames_manifest.yaml"
        cls_mod.write_frames_manifest(manifest, mpath)
        reloaded = cls_mod.load_frames_manifest(mpath)
        self.assertEqual(reloaded["science"]["r"], manifest["science"]["r"])
        summary = cls_mod.format_manifest_summary(reloaded)
        self.assertIn("Dominant shape : 512x512", summary)
        self.assertIn("flat_r_sat.fits", summary)

    def test_multi_target_separation_object_and_coords(self):
        _write_fits(
            self.raw / "targetA_r_01.fits",
            (512, 512),
            1200.0,
            {"IMAGETYP": "OBJECT", "OBJECT": "GRB261010A", "FILTER": "r", "EXPTIME": 60.0, "RA": 248.747, "DEC": 26.582},
        )
        _write_fits(
            self.raw / "targetB_r_01.fits",
            (512, 512),
            1200.0,
            {"IMAGETYP": "OBJECT", "OBJECT": "M101", "FILTER": "r", "EXPTIME": 60.0, "RA": 210.802, "DEC": 54.349},
        )
        _write_fits(
            self.raw / "targetA_far_r_02.fits",
            (512, 512),
            1200.0,
            {"IMAGETYP": "OBJECT", "OBJECT": "GRB261010A", "FILTER": "r", "EXPTIME": 60.0, "RA": 250.000, "DEC": 27.500},
        )

        self.run_cfg["target"]["ra"] = 248.747
        self.run_cfg["target"]["dec"] = 26.582
        self.run_cfg["classifier"]["target_match_object"] = "GRB261010A"
        self.run_cfg["classifier"]["target_match_radius_arcmin"] = 10.0

        manifest = cls_mod.classify_raw_directory(self.raw, self.run_cfg, self.inst)
        self.assertEqual(len(manifest["science"]["r"]), 1)
        self.assertTrue(manifest["science"]["r"][0].endswith("targetA_r_01.fits"))

        excl_map = {e["name"]: e["reason"] for e in manifest["excluded"]}
        self.assertIn("target_object_mismatch", excl_map["targetB_r_01.fits"])
        self.assertIn("target_coord_mismatch", excl_map["targetA_far_r_02.fits"])

    def test_case_insensitive_typo_forgiving_and_cube_detection(self):
        # Uppercase & typo variants: BIAS_01.FITS, bais_02.fit, Falt_r_01.FIT
        _write_fits(self.raw / "BIAS_01.FITS", (128, 128), 100.0, {"EXPTIME": 0.0})
        _write_fits(self.raw / "bais_02.fit", (128, 128), 100.0, {})
        _write_fits(self.raw / "Falt_r_01.FIT", (128, 128), 15000.0, {"EXPTIME": 2.0})
        # 3-D FITS cube (NAXIS=3, NAXIS3=4)
        cube_data = np.full((4, 128, 128), 500.0, dtype=np.float32)
        fits.PrimaryHDU(cube_data, fits.Header({"FILTER": "i", "EXPTIME": 30.0})).writeto(
            self.raw / "GRB_cube_i_01.fits", overwrite=True
        )

        # Case-insensitive direct glob matches BIAS_01.FITS
        ci_hits = cls_mod.find_files_ci(self.raw, "bias_*.fit*")
        self.assertEqual([Path(p).name for p in ci_hits], ["BIAS_01.FITS"])

        # Forgiving bias fallback when pattern has 0 hits catches BOTH BIAS_01.FITS and bais_02.fit
        fb_bias = cls_mod.find_files_ci(self.raw, "Zero_*.fit*", fallback_kind="bias", instrument_cfg=self.inst)
        self.assertEqual(sorted(Path(p).name for p in fb_bias), ["BIAS_01.FITS", "bais_02.fit"])

        # Forgiving flat fallback catches Falt_r_01.FIT for r-band
        fb_flat = cls_mod.find_files_ci(self.raw, "flat_r_*.fit*", fallback_kind="flat", filter_band="r", instrument_cfg=self.inst)
        self.assertEqual([Path(p).name for p in fb_flat], ["Falt_r_01.FIT"])

        # Lightweight scan detects both filters (r, i) and 3-D cube (NAXIS=3)
        scan = cls_mod.scan_raw_dir_filters_and_cubes(self.raw, self.inst)
        self.assertTrue(scan["has_cubes"])
        self.assertEqual(len(scan["cube_files"]), 1)
        self.assertIn("i", scan["filters"])
        self.assertIn("r", scan["flat_only_filters"])

    def test_unquoted_nonstandard_fits_cards_handled(self):
        # Simulate DOT Imager 4K non-standard unquoted string cards (e.g. FILTER = I / comment)
        fp = self.raw / "GRB230328B_I_01.fits"
        _write_fits(fp, (64, 64), 1000.0, {"IMAGETYP": "OBJECT", "EXPTIME": 300.0})
        raw_bytes = bytearray(fp.read_bytes())
        # Inject an unquoted FILTER card before END
        end_idx = raw_bytes.index(b"END" + b" " * 77)
        bad_card = b"FILTER  = I / Name of selected filter" + b" " * 43
        raw_bytes[end_idx:end_idx + 80] = bad_card
        raw_bytes[end_idx + 80:end_idx + 160] = b"END" + b" " * 77
        fp.write_bytes(bytes(raw_bytes))

        scan = cls_mod.scan_raw_dir_filters_and_cubes(self.raw, self.inst)
        self.assertEqual(scan["filters"], ["I"])
        self.assertEqual(scan["science_counts"], {"I": 1})

        manifest = cls_mod.classify_raw_directory(self.raw, self.run_cfg, self.inst)
        self.assertEqual(len(manifest["science"].get("I", [])), 1)


if __name__ == "__main__":
    unittest.main()
