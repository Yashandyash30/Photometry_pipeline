"""Phase B unit tests: gated color term, empirical virtual-PSF limits, and diagnostic plots."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.table import Table

from photpipe.config import default_run_config
from photpipe.photometry import (
    build_empirical_psf_stamp,
    empirical_sky_forced_psf_limits,
    fit_gated_color_term,
    forced_virtual_psf_photometry,
    plot_target_psf_residual,
    plot_zp_color_diagnostics,
    propagate_zp_uncertainty,
)


def _add_gaussian_star(img: np.ndarray, x0: float, y0: float, flux: float, sigma: float) -> None:
    ny, nx = img.shape
    yy, xx = np.ogrid[:ny, :nx]
    g = np.exp(-0.5 * (((xx - x0) ** 2 + (yy - y0) ** 2) / (sigma ** 2)))
    g /= np.sum(g)
    img += flux * g


class TestPhaseBPhotometry(unittest.TestCase):
    def test_config_phase_b_defaults(self):
        cfg = default_run_config()
        zp = cfg["photometry"]["zp"]
        self.assertEqual(zp["enable_color_term"], "auto")
        self.assertAlmostEqual(zp["zp_sys_floor"], 0.001)
        self.assertEqual(cfg["photometry"]["ul_n_sky_sites"], 80)

    def test_gated_color_term_centered_accept_and_reject(self):
        rng = np.random.default_rng(7)
        n = 16
        colors = np.linspace(0.2, 1.4, n)
        c_med = float(np.median(colors))
        m_inst = np.linspace(11.0, 14.0, n)
        true_zp_ref = 25.10
        true_c = 0.08
        zp_i = true_zp_ref + true_c * (colors - c_med) + rng.normal(0.0, 0.005, n)
        m_ref = m_inst + zp_i
        emi = np.full(n, 0.005)
        emr = np.full(n, 0.005)

        fit = fit_gated_color_term(m_inst, m_ref, colors, emi, emr, color_err=np.full(n, 0.01), color_name="r-i")
        self.assertTrue(fit["used_color_term"])
        self.assertAlmostEqual(fit["color_term"], true_c, delta=0.015)
        self.assertAlmostEqual(fit["zp_ref"], true_zp_ref, delta=0.015)

        # Unknown target color uses zp_ref (at color_med), not zp0 (at color=0), and adds |C|*scatter
        zp_v, zp_e, unk_e = propagate_zp_uncertainty(fit, target_color=None)
        self.assertAlmostEqual(zp_v, fit["zp_ref"], places=6)
        self.assertGreater(unk_e, 0.01)
        self.assertGreater(zp_e, fit["zp_ref_err"])

        # Gate rejection when N < 10
        fit_small = fit_gated_color_term(m_inst[:6], m_ref[:6], colors[:6], emi[:6], emr[:6])
        self.assertFalse(fit_small["used_color_term"])
        self.assertEqual(fit_small["color_term"], 0.0)

    def test_empirical_psf_forced_and_high_sky_limits(self):
        rng = np.random.default_rng(123)
        ny, nx = 220, 220
        sky_level = 25000.0
        sky_noise = 120.0
        img = rng.normal(sky_level, sky_noise, size=(ny, nx))

        fwhm = 4.0
        sigma = fwhm / 2.35482
        # 5 bright PSF stars in 0-based coords, pass as 1-based DAOPHOT coords
        stars_0b = [(45.3, 50.7), (170.2, 48.4), (52.8, 165.1), (168.6, 172.9), (110.4, 155.2)]
        for sx, sy in stars_0b:
            _add_gaussian_star(img, sx, sy, 80000.0, sigma)

        # Faint target at (110.25, 105.75)
        tx, ty = 110.25, 105.75
        _add_gaussian_star(img, tx, ty, 3500.0, sigma)

        stars_1b = [(sx + 1.0, sy + 1.0) for sx, sy in stars_0b]
        psf_stamp = build_empirical_psf_stamp(img, stars_1b, fwhm=fwhm, coords_1based=True)
        self.assertIsNotNone(psf_stamp)
        self.assertAlmostEqual(float(np.sum(psf_stamp)), 1.0, places=2)

        forced = forced_virtual_psf_photometry(img, psf_stamp, tx, ty, fwhm=fwhm)
        self.assertTrue(math.isfinite(forced["flux"]))
        self.assertAlmostEqual(forced["flux"], 3500.0, delta=600.0)
        self.assertGreater(forced["snr"], 4.0)

        src_mask = np.zeros((ny, nx), dtype=bool)
        for sx, sy in stars_0b + [(tx, ty)]:
            ix, iy = int(round(sx)), int(round(sy))
            src_mask[iy - 6 : iy + 7, ix - 6 : ix + 7] = True

        lim = empirical_sky_forced_psf_limits(
            img, psf_stamp, tx, ty, source_mask=src_mask, n_sites=60, fwhm=fwhm, zp_vpsf=25.0
        )
        self.assertGreaterEqual(lim["n_sky_sites_used"], 30)
        self.assertTrue(math.isfinite(lim["ul_3sig_cal"]))
        self.assertTrue(math.isfinite(lim["ul_5sig_cal"]))
        self.assertGreater(lim["ul_3sig_cal"], lim["ul_5sig_cal"])

        with tempfile.TemporaryDirectory() as tmp:
            p_res = Path(tmp) / "target_psf_res.png"
            out_p = plot_target_psf_residual(forced, p_res, fitted_dx=0.1, fitted_dy=-0.1, target_name="GRB", filter_band="z")
            self.assertIsNotNone(out_p)
            self.assertTrue(out_p.is_file() and out_p.stat().st_size > 5000)

            # Negative forced flux clamping in plot should also succeed cleanly
            neg_forced = dict(forced, flux=-120.0, snr=-0.4, cutout_psf=-0.1 * forced["cutout_psf"])
            p_neg = Path(tmp) / "target_psf_neg.png"
            out_neg = plot_target_psf_residual(neg_forced, p_neg, target_name="GRB", filter_band="z")
            self.assertTrue(out_neg.is_file() and out_neg.stat().st_size > 5000)

    def test_plot_zp_color_diagnostics_with_and_without_color(self):
        tbl = Table({
            "m_ref": [15.0, 16.0, 17.0, 18.0],
            "zp_star": [25.00, 25.02, 24.99, 25.01],
            "cat_color": [0.3, 0.6, 0.9, 1.2],
            "auto_reject": ["", "", "", ""],
            "clipped": [False, False, False, False],
            "manual_reject": [False, False, False, False],
        })
        zp_fit = {"zp_ref": 25.005, "mad_const": 0.015, "used_color_term": False, "gate_reason": "n<10", "color_name": "r-i", "color_med": 0.75}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = plot_zp_color_diagnostics(tbl, zp_fit, Path(tmp) / "zp_col.png", target_name="T", filter_band="i")
            self.assertTrue(p1.is_file() and p1.stat().st_size > 5000)

            tbl["cat_color"] = [np.nan, np.nan, np.nan, np.nan]
            p2 = plot_zp_color_diagnostics(tbl, zp_fit, Path(tmp) / "zp_nocol.png", target_name="T", filter_band="z")
            self.assertTrue(p2.is_file() and p2.stat().st_size > 5000)


if __name__ == "__main__":
    unittest.main()
