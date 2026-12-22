"""Unit tests for photpipe.catalogs (M4)."""

from __future__ import annotations

import sys
import unittest
import warnings

import numpy as np
from astropy.table import Table

from photpipe import catalogs as cat_mod


class TestCatalogs(unittest.TestCase):
    def test_no_cli_deps_imported(self):
        import subprocess
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, photpipe.catalogs; assert not any(m in sys.modules for m in ('typer','rich','questionary'))"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_dec_and_filter_aware_routing(self):
        # u-band -> SDSS -> Landolt
        self.assertEqual(
            cat_mod.route_catalog_chain("u", dec_deg=25.0, calibration_system="auto"),
            [("SDSS", None), ("DIRECT_VEGA", "Landolt")],
        )
        # z-band north vs south of Dec=-30
        self.assertEqual(
            cat_mod.route_catalog_chain("z", dec_deg=25.0, calibration_system="auto"),
            [("Pan-STARRS", None), ("SDSS", None)],
        )
        self.assertEqual(
            cat_mod.route_catalog_chain("z", dec_deg=-45.0, calibration_system="auto"),
            [("SDSS", None)],
        )
        # r-band south skips Pan-STARRS
        r_south = cat_mod.route_catalog_chain("r", dec_deg=-40.0, calibration_system="auto")
        self.assertNotIn(("Pan-STARRS", None), r_south)
        self.assertEqual(r_south[0], ("SDSS", None))
        self.assertIn(("Gaia", None), r_south)

        # B/V/R/I: resolved_galaxy prefers Gaia first; grb prefers Pan-STARRS first (north)
        gal_R = cat_mod.route_catalog_chain("R", dec_deg=54.0, calibration_system="auto", science_mode="resolved_galaxy")
        grb_R = cat_mod.route_catalog_chain("R", dec_deg=26.0, calibration_system="auto", science_mode="grb")
        self.assertEqual(gal_R[0], ("Gaia", None))
        self.assertEqual(grb_R[0], ("Pan-STARRS", None))

    def test_lupton_and_native_ab_u_z(self):
        u_arr = np.array([17.5, 18.2])
        eu_arr = np.array([0.03, 0.04])
        z_arr = np.array([16.8, 17.4])
        ez_arr = np.array([0.02, 0.03])

        mu, meu = cat_mod.lupton_transform(None, None, None, None, None, None, "u", u=u_arr, e_u=eu_arr)
        np.testing.assert_allclose(mu, u_arr)
        np.testing.assert_allclose(meu, eu_arr)

        mz, mez = cat_mod.lupton_transform(None, None, None, None, None, None, "z", z=z_arr, e_z=ez_arr)
        np.testing.assert_allclose(mz, z_arr)
        np.testing.assert_allclose(mez, ez_arr)

        g = np.array([17.0])
        r = np.array([16.5])
        i = np.array([16.3])
        e = np.array([0.02])
        for band in ("g", "r", "i", "B", "V", "R", "I"):
            m, me = cat_mod.lupton_transform(g, r, i, e, e, e, band)
            self.assertTrue(np.all(np.isfinite(m)))
            self.assertTrue(np.all(me > 0))

    def test_gaia_warns_on_u_and_z_no_silent_nan(self):
        G = np.array([16.0, 17.0])
        bp = np.array([16.4, 17.5])
        rp = np.array([15.4, 16.4])

        for band in ("u", "z"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m, me = cat_mod.riello_gaia_transform(G, bp, rp, band)
                self.assertIsNone(m)
                self.assertIsNone(me)
                self.assertTrue(any("no reliable Riello+2021" in str(w.message) for w in caught))

        for band in ("B", "V", "R", "I", "g", "r", "i", "G", "BP", "RP"):
            m, me = cat_mod.riello_gaia_transform(G, bp, rp, band)
            self.assertIsNotNone(m)
            self.assertTrue(np.all(np.isfinite(m)))

    def test_landolt_reconstruct_ubvri(self):
        tbl = Table({
            "Vmag": [12.00], "e_Vmag": [0.01],
            "B-V": [0.65], "e_B-V": [0.02],
            "U-B": [0.15], "e_U-B": [0.03],
            "V-R": [0.35], "e_V-R": [0.02],
            "R-I": [0.30], "e_R-I": [0.02],
        })
        V, eV = cat_mod.landolt_reconstruct_band(tbl, "V")
        B, eB = cat_mod.landolt_reconstruct_band(tbl, "B")
        U, eU = cat_mod.landolt_reconstruct_band(tbl, "U")
        R, eR = cat_mod.landolt_reconstruct_band(tbl, "R")
        I, eI = cat_mod.landolt_reconstruct_band(tbl, "I")

        self.assertAlmostEqual(V[0], 12.00, places=5)
        self.assertAlmostEqual(B[0], 12.65, places=5)
        self.assertAlmostEqual(U[0], 12.80, places=5)
        self.assertAlmostEqual(R[0], 11.65, places=5)
        self.assertAlmostEqual(I[0], 11.35, places=5)
        self.assertAlmostEqual(eB[0], np.hypot(0.01, 0.02), places=5)
        self.assertAlmostEqual(eI[0], np.sqrt(0.01**2 + 0.02**2 + 0.02**2), places=5)

    def test_get_catalog_columns_u_z(self):
        cid, cols, _, _ = cat_mod.get_catalog_columns("Pan-STARRS", None, "z")
        self.assertEqual(cid, "II/349/ps1")
        self.assertIn("zmag", cols)

        cid_s, cols_s, _, _ = cat_mod.get_catalog_columns("SDSS", None, "u")
        self.assertEqual(cid_s, "V/154/sdss16")
        self.assertIn("umag", cols_s)


if __name__ == "__main__":
    unittest.main()
