"""Cross-module detection reliability auditor for DAOPHOT (5a) and AutoPhOT (5b).

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import math
from typing import Any, Mapping


def _f(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def evaluate_detection_reliability(
    metrics: Mapping[str, Any],
    mode: str = "grb",
    engine: str = "daophot",
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Audit photometry metrics and return structured verdict, guidance, and checks."""
    th = {
        "min_centroid_walk_as": 1.0,
        "fwhm_walk_frac": 0.5,
        "min_forced_snr": 3.0,
        "max_res_rms_ratio": 2.0,
        "max_chi": 3.5,
        "max_sharp_abs": 0.5,
        "ul_margin_mag": 0.3,
        "max_radial_excess_mag": 0.35,
        "min_core_snr_for_radial": 5.0,
        "min_neg_bleed_px": 5,
        "severe_neg_bleed_px": 50,
        "min_psf_stars_crit": 5,
        "min_psf_stars_warn": 8,
        "min_ul_sky_sites": 15,
        "high_sky_sat_frac": 0.75,
        "min_zp_stars": 5,
        "max_zp_err": 0.10,
    }
    if thresholds:
        th.update(thresholds)

    mode_l = str(mode or "grb").strip().lower()
    engine_l = str(engine or "daophot").strip().lower()
    checks: list[dict[str, Any]] = []

    detected = bool(metrics.get("detected", False))
    free_detected = bool(metrics.get("free_detected", detected))
    subtract_req = bool(metrics.get("subtract_requested", False))
    subtract_ok = bool(metrics.get("subtraction_applied", False))
    is_point_mode = mode_l in ("grb", "star")

    fwhm_as = _f(metrics.get("fwhm_arcsec"))
    delta_pos_as = _f(metrics.get("delta_pos_arcsec"))
    forced_snr = _f(metrics.get("forced_snr"))
    res_ratio = _f(metrics.get("cutout_res_rms_ratio"))
    chi_v = _f(metrics.get("chi"))
    sharp_v = _f(metrics.get("sharp"))
    cal_mag = _f(metrics.get("cal_mag"))
    ul_3sig = _f(metrics.get("ul_3sig_cal"))
    radial_exc = _f(metrics.get("radial_excess_mag"))
    core_snr = _f(metrics.get("core_1fwhm_snr"))
    nearby_dist = _f(metrics.get("nearby_source_dist_arcsec"))
    n_neg_bleed = int(metrics.get("n_neg_bleed_px") or 0)
    n_psf_stars = metrics.get("n_psf_stars")
    n_sky_sites = metrics.get("n_sky_sites_used")
    ul_fallback = bool(metrics.get("ul_used_analytical_fallback", False))
    sky_med = _f(metrics.get("sky_med"))
    sat_val = _f(metrics.get("sat_val"))
    n_zp = metrics.get("n_zp_stars")
    zp_err = _f(metrics.get("zp_err"))
    flags = [str(x) for x in (metrics.get("flags") or [])]

    def _add(code: str, severity: str, value: Any, threshold: Any, message: str) -> None:
        checks.append({
            "code": code,
            "severity": severity,
            "value": value,
            "threshold": threshold,
            "message": message,
        })

    # 1. Subtraction integrity
    if subtract_req and not subtract_ok:
        _add(
            "SUBTRACTION_NOT_APPLIED",
            "CRITICAL" if (detected or free_detected) else "WARN",
            False,
            True,
            "Template subtraction was requested but measurement ran on an unsubtracted image.",
        )

    # 2. Centroid walk (GRB mode)
    walk_lim = max(th["min_centroid_walk_as"], th["fwhm_walk_frac"] * fwhm_as) if math.isfinite(fwhm_as) else th["min_centroid_walk_as"]
    if mode_l == "grb" and math.isfinite(delta_pos_as) and delta_pos_as > walk_lim:
        _add(
            "CENTROID_WALK",
            "CRITICAL" if (detected or free_detected) else "WARN",
            round(delta_pos_as, 3),
            round(walk_lim, 3),
            f"Fitted centroid shifted {delta_pos_as:.2f}\" from input GRB coords (limit {walk_lim:.2f}\").",
        )

    # 3. Nearby source contamination (unsubtracted point-source modes)
    if is_point_mode and not subtract_ok and math.isfinite(nearby_dist):
        _add(
            "NEARBY_SOURCE_CONTAMINATION",
            "CRITICAL" if (detected or free_detected) else "WARN",
            round(nearby_dist, 3),
            round(3.0 * fwhm_as, 3) if math.isfinite(fwhm_as) else None,
            f"Separate bright source lies {nearby_dist:.2f}\" from target in unsubtracted {mode_l} frame; host/neighbor wing may bias flux.",
        )

    # 4. Forced-vs-free mismatch
    if free_detected and math.isfinite(forced_snr) and forced_snr < th["min_forced_snr"]:
        _add(
            "FORCED_VS_FREE_MISMATCH",
            "CRITICAL",
            round(forced_snr, 2),
            th["min_forced_snr"],
            f"Free/PSF detection claimed while fixed-coordinate forced PSF S/N is {forced_snr:.2f}σ (< {th['min_forced_snr']:.1f}σ).",
        )

    # 5. Negative bleed pixel contamination
    if n_neg_bleed >= int(th["min_neg_bleed_px"]):
        _add(
            "NEGATIVE_BLEED_CONTAMINATION",
            "WARN",
            n_neg_bleed,
            int(th["min_neg_bleed_px"]),
            f"Target cutout contains {n_neg_bleed} dark bleed pixels (< global_sky - 5σ); local flux/UL may be biased.",
        )

    # 6. PSF residual & CHI / SHARP
    if math.isfinite(res_ratio) and res_ratio > th["max_res_rms_ratio"]:
        _add(
            "HIGH_PSF_RESIDUAL",
            "WARN",
            round(res_ratio, 2),
            th["max_res_rms_ratio"],
            f"Target cutout residual RMS / sky_std = {res_ratio:.2f} (> {th['max_res_rms_ratio']:.1f}).",
        )
    if (math.isfinite(chi_v) and chi_v > th["max_chi"]) or (math.isfinite(sharp_v) and abs(sharp_v) > th["max_sharp_abs"]):
        _add(
            "EXTREME_CHI_SHARP",
            "WARN",
            {"chi": round(chi_v, 2) if math.isfinite(chi_v) else None, "sharp": round(sharp_v, 3) if math.isfinite(sharp_v) else None},
            {"max_chi": th["max_chi"], "max_sharp_abs": th["max_sharp_abs"]},
            f"PSF goodness-of-fit outside nominal point-source locus (CHI={chi_v:.2f}, SHARP={sharp_v:+.3f}).",
        )

    # 7. Detection near or fainter than empirical 3σ UL
    if detected and math.isfinite(cal_mag) and math.isfinite(ul_3sig):
        if cal_mag > ul_3sig:
            _add(
                "BELOW_3SIG_UL",
                "CRITICAL",
                round(cal_mag, 3),
                round(ul_3sig, 3),
                f"Reported mag ({cal_mag:.3f}) is fainter than empirical 3σ upper limit ({ul_3sig:.3f}).",
            )
        elif cal_mag >= ul_3sig - th["ul_margin_mag"]:
            _add(
                "NEAR_3SIG_UL",
                "WARN",
                round(cal_mag, 3),
                round(ul_3sig - th["ul_margin_mag"], 3),
                f"Reported mag ({cal_mag:.3f}) is within {th['ul_margin_mag']:.1f} mag of empirical 3σ UL ({ul_3sig:.3f}).",
            )

    # 8. Radial growth excess (gated on core 1*FWHM S/N >= 5)
    if math.isfinite(core_snr) and core_snr >= th["min_core_snr_for_radial"] and math.isfinite(radial_exc):
        if radial_exc > th["max_radial_excess_mag"]:
            sev = "CRITICAL" if (is_point_mode and not subtract_ok) else "WARN"
            _add(
                "RADIAL_GROWTH_EXCESS",
                sev,
                round(radial_exc, 3),
                th["max_radial_excess_mag"],
                f"Enclosed flux brightens by {radial_exc:.2f} mag past 2×FWHM vs. empirical PSF (host wing or sky pedestal).",
            )

    # 9. Unresolved galaxy flags
    if "COG_SKY_PEDESTAL" in flags or "LOW_SNR_FALLBACK_PSF" in flags:
        _add(
            "GALAXY_MODE_FLAGS",
            "WARN",
            flags,
            None,
            "Unresolved galaxy flags triggered; prefer PSF mag if compact or inspect CoG sky plane.",
        )

    # 10. ZP calibration health
    if (n_zp is not None and int(n_zp) < int(th["min_zp_stars"])) or (math.isfinite(zp_err) and zp_err > th["max_zp_err"]):
        _add(
            "ZP_HEALTH",
            "WARN",
            {"n_zp_stars": n_zp, "zp_err": round(zp_err, 4) if math.isfinite(zp_err) else None},
            {"min_zp_stars": int(th["min_zp_stars"]), "max_zp_err": th["max_zp_err"]},
            f"Zero-point calibration weak (N={n_zp}, ZP_err={zp_err:.4f}).",
        )

    # 11. PSF model quality
    if n_psf_stars is not None:
        nps = int(n_psf_stars)
        if nps < int(th["min_psf_stars_crit"]):
            _add("POOR_PSF_MODEL", "CRITICAL", nps, int(th["min_psf_stars_crit"]), f"Only {nps} PSF stars used (< {int(th['min_psf_stars_crit'])}); PSF model unreliable.")
        elif nps < int(th["min_psf_stars_warn"]):
            _add("POOR_PSF_MODEL", "WARN", nps, int(th["min_psf_stars_warn"]), f"Low PSF star count ({nps} < {int(th['min_psf_stars_warn'])}); verify PSF residuals.")

    # 12. Empirical UL sky-site sufficiency
    if ul_fallback or (n_sky_sites is not None and int(n_sky_sites) < int(th["min_ul_sky_sites"])):
        _add(
            "LOW_UL_SKY_SITES",
            "CRITICAL",
            n_sky_sites,
            int(th["min_ul_sky_sites"]),
            f"Blank-sky UL used only {n_sky_sites} sites (< {int(th['min_ul_sky_sites'])}; analytical_fallback={ul_fallback}).",
        )

    # 13. High sky near saturation
    if math.isfinite(sky_med) and math.isfinite(sat_val) and sat_val > 0 and sky_med > th["high_sky_sat_frac"] * sat_val:
        _add(
            "HIGH_SKY_NEAR_SATURATION",
            "WARN",
            round(sky_med / sat_val, 3),
            th["high_sky_sat_frac"],
            f"Sky background ({sky_med:.0f} ADU) exceeds {th['high_sky_sat_frac']*100:.0f}% of SATURATE ({sat_val:.0f} ADU); dynamic range is compressed.",
        )

    # Verdict precedence (Guard 4)
    has_crit = any(c["severity"] == "CRITICAL" for c in checks)
    has_warn = any(c["severity"] == "WARN" for c in checks)
    severe_bleed = n_neg_bleed >= int(th["severe_neg_bleed_px"])

    if not detected and not free_detected:
        verdict = "NON_DETECTION_UPPER_LIMIT"
        if has_crit or severe_bleed:
            recommended = "Upper limit unreliable / manual review required — verify local bleed/PSF before publishing."
        elif math.isfinite(ul_3sig):
            recommended = f"Adopt empirical 3σ upper limit: > {ul_3sig:.2f} mag ({engine_l}, {mode_l})."
        else:
            recommended = f"Non-detection ({engine_l}, {mode_l}); report upper limit."
    elif has_crit:
        verdict = "SUSPECT_FALSE_DETECTION"
        if math.isfinite(ul_3sig):
            recommended = f"Do NOT trust unsubtracted/walked detection; adopt empirical 3σ UL (> {ul_3sig:.2f} mag) or run template subtraction."
        else:
            recommended = "Do NOT trust detection; inspect subtraction/residuals or report upper limit."
    elif has_warn or (math.isfinite(forced_snr) and forced_snr < 5.0):
        verdict = "MARGINAL"
        if "GALAXY_MODE_FLAGS" in [c["code"] for c in checks]:
            recommended = "Marginal/flagged galaxy photometry; prefer PSF magnitude if compact and verify CoG diagnostic."
        elif math.isfinite(cal_mag):
            recommended = f"Marginal detection (~{cal_mag:.2f} mag); verify target cutout residual and radial profile."
        else:
            recommended = "Marginal measurement; inspect diagnostics."
    else:
        verdict = "RELIABLE"
        recommended = f"Adopt calibrated {mode_l} magnitude ({cal_mag:.3f} mag)." if math.isfinite(cal_mag) else "Detection passed all reliability checks."

    return {
        "verdict": verdict,
        "recommended_result": recommended,
        "checks": checks,
    }
