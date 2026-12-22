"""Photometry utilities for Stage 5: OPT patching, noise scaling, and unresolved_galaxy mode.

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from astropy.stats import sigma_clipped_stats


def compute_adaptive_zp_max_chi(
    base_max_chi: float,
    median_psf_chi: float | None,
    adaptive: bool = True,
    cap: float = 3.5,
) -> tuple[float, bool]:
    """Relax ZP CHI ceiling when empirical PSF fit median CHI > 1.5, capped at `cap`."""
    base = float(base_max_chi)
    if not adaptive or median_psf_chi is None or not math.isfinite(float(median_psf_chi)):
        return base, False
    m_chi = float(median_psf_chi)
    if m_chi > 1.5:
        eff = max(base, min(float(cap), 1.5 * m_chi))
        return eff, (eff > base + 1e-9)
    return base, False


def select_target_search_coords(
    init_ra: float | None,
    init_dec: float | None,
    ref_ra: float | None,
    ref_dec: float | None,
    adopt_refined_coords: bool = False,
) -> tuple[float | None, float | None]:
    """Return exact initial coords unless adopt_refined_coords is explicitly True."""
    if adopt_refined_coords and ref_ra is not None and ref_dec is not None:
        return ref_ra, ref_dec
    return init_ra, init_dec


def compute_effective_detector_params(
    gain: float,
    rdnoise: float,
    n_combine: int = 1,
    combine: str = "average",
    header_already_effective: bool = False,
) -> dict[str, Any]:
    """Compute effective GAIN/RDNOISE and DAOPHOT FIND frame string without double-scaling.

    If `header_already_effective=True` (Stage 3 already wrote effective GAIN/RDNOISE
    alongside NCOMBINE + COMBINE), returns 1:1 values and FIND string "1,1".
    """
    g = float(gain)
    rn = float(rdnoise)
    n = max(1, int(n_combine))
    comb = str(combine or "average").strip().lower()

    if header_already_effective or n == 1 or comb == "single":
        return {
            "raw_gain": g,
            "raw_rdnoise": rn,
            "eff_gain": g,
            "eff_rdnoise": rn,
            "n_combine": n,
            "combine": comb,
            "find_frames_str": "1,1",
            "rescaled": False,
        }

    if comb == "average":
        eff_g = g * n
        eff_rn = rn / math.sqrt(n)
        find_str = f"{n},1"
    elif comb == "sum":
        eff_g = g
        eff_rn = rn * math.sqrt(n)
        find_str = f"1,{n}"
    elif comb == "median":
        n_eff = (2.0 / 3.0) * n
        eff_g = g * n_eff
        eff_rn = rn / math.sqrt(n_eff)
        find_str = f"{max(1, int(round(n_eff)))},1"
    else:
        eff_g = g
        eff_rn = rn
        find_str = "1,1"

    return {
        "raw_gain": g,
        "raw_rdnoise": rn,
        "eff_gain": float(eff_g),
        "eff_rdnoise": float(eff_rn),
        "n_combine": n,
        "combine": comb,
        "find_frames_str": find_str,
        "rescaled": True,
    }


def patch_daophot_opt(
    opt_path: str | Path,
    fwhm: float,
    ga: float,
    re: float,
    fi_mult: float = 1.0,
    ps_mult: float = 3.0,
    detect_sigma: float = 3.0,
    saturation: float = 65535.0,
    watch_progress: int = -2,
) -> Path:
    """Patch FW, FI, PS, GA, RE, TH, HI, and WA in daophot.opt (creating it if absent)."""
    p = Path(opt_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fi_val = float(fwhm) * float(fi_mult)
    ps_val = fi_val * float(ps_mult)

    replacements = {
        "RE": f"RE = {float(re):.3f}\n",
        "GA": f"GA = {float(ga):.3f}\n",
        "FW": f"FW = {float(fwhm):.3f}\n",
        "FI": f"FI = {fi_val:.3f}\n",
        "PS": f"PS = {ps_val:.3f}\n",
        "TH": f"TH = {float(detect_sigma):.3f}\n",
        "HI": f"HI = {float(saturation):.1f}\n",
        "WA": f"WA = {int(watch_progress)}\n",
    }

    if not p.exists():
        p.write_text("".join(replacements.values()), encoding="utf-8")
        return p

    lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
    updated: set[str] = set()
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip().upper()[:2]
        if key in replacements:
            new_lines.append(replacements[key])
            updated.add(key)
        else:
            new_lines.append(line)

    for key, formatted in replacements.items():
        if key not in updated:
            new_lines.append(formatted)

    p.write_text("".join(new_lines), encoding="utf-8")
    return p


def filter_substar_exclusions(
    als_table: Any,
    target_x: float,
    target_y: float,
    fwhm: float,
    exclude_radius_fwhm: float = 2.5,
) -> tuple[list[int], list[int]]:
    """Split ALLSTAR table IDs into (subtract_ids, excluded_ids) around target_x, target_y.

    ALL detections within `exclude_radius_fwhm * fwhm` of the target are excluded from
    SUBSTAR so extended or multi-knot host galaxies are never partially subtracted.
    """
    if als_table is None or len(als_table) == 0:
        return [], []
    excl_r = float(exclude_radius_fwhm) * float(fwhm)
    subtract_ids: list[int] = []
    excluded_ids: list[int] = []
    for row in als_table:
        dist = math.hypot(float(row["XCENTER"]) - float(target_x), float(row["YCENTER"]) - float(target_y))
        sid = int(row["ID"])
        if dist <= excl_r:
            excluded_ids.append(sid)
        else:
            subtract_ids.append(sid)
    return subtract_ids, excluded_ids


def _circular_aperture_sum(data: np.ndarray, x: float, y: float, r: float) -> tuple[float, float]:
    """Exact photutils CircularAperture sum (returns sum, area)."""
    from photutils.aperture import CircularAperture, aperture_photometry

    ap = CircularAperture((float(x), float(y)), r=float(r))
    tbl = aperture_photometry(data, ap)
    return float(tbl["aperture_sum"][0]), float(ap.area)


def _local_sky_stats(data: np.ndarray, x: float, y: float, r_in: float, r_out: float) -> tuple[float, float, int]:
    """Sigma-clipped median and std inside circular annulus [r_in, r_out]."""
    ny, nx = data.shape
    pad = int(math.ceil(r_out)) + 2
    x0, x1 = max(0, int(round(x)) - pad), min(nx, int(round(x)) + pad + 1)
    y0, y1 = max(0, int(round(y)) - pad), min(ny, int(round(y)) + pad + 1)
    sub = data[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    rr = np.hypot(xx - x, yy - y)
    vals = sub[(rr >= r_in) & (rr <= r_out)]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0, maxiters=5)
        return float(med), float(std), int(len(vals))
    _, med, std = sigma_clipped_stats(vals, sigma=3.0, maxiters=5)
    return float(med), float(std), int(len(vals))


def _flux_to_inst_mag_err(
    net_flux: float,
    area_px: float,
    sky_std: float,
    n_sky_px: int,
    gain: float,
    rdnoise: float,
    mag_zeropoint: float = 25.0,
) -> tuple[float, float]:
    if not math.isfinite(net_flux) or net_flux <= 0.0:
        return float("nan"), float("nan")
    g = max(1e-6, float(gain))
    rn = max(0.0, float(rdnoise))
    sky_var = float(sky_std) ** 2
    n_sky = max(1, int(n_sky_px))
    var_adu = (
        max(0.0, net_flux) / g
        + float(area_px) * (sky_var + (rn / g) ** 2)
        + (float(area_px) ** 2 / n_sky) * sky_var
    )
    flux_err = math.sqrt(max(0.0, var_adu))
    mag = -2.5 * math.log10(net_flux) + mag_zeropoint
    merr = (2.5 / math.log(10.0)) * (flux_err / net_flux)
    return float(mag), float(merr)


def _fit_local_sky_plane(
    img: np.ndarray,
    x: float,
    y: float,
    r_in: float,
    r_out: float,
) -> tuple[tuple[float, float, float], float, int, str]:
    """Fit a sigma-clipped 2D linear sky plane a + b*(xx-x) + c*(yy-y) in an annulus.

    Falls back to sigma-clipped median (b=c=0) if fewer than 50 valid pixels remain.
    Returns ((a, b, c), sky_std, n_sky, method).
    """
    ny, nx = img.shape
    pad = int(math.ceil(r_out)) + 2
    x0, x1 = max(0, int(round(x)) - pad), min(nx, int(round(x)) + pad + 1)
    y0, y1 = max(0, int(round(y)) - pad), min(ny, int(round(y)) + pad + 1)
    cut = img[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - float(x)
    dy = yy - float(y)
    rr = np.hypot(dx, dy)
    mask = (rr >= r_in) & (rr <= r_out) & np.isfinite(cut)

    if int(np.sum(mask)) < 50:
        med, std, n = _local_sky_stats(img, x, y, r_in, r_out)
        return (float(med), 0.0, 0.0), float(std), int(n), "median"

    xv = dx[mask].ravel()
    yv = dy[mask].ravel()
    zv = cut[mask].ravel()

    keep = np.ones(zv.size, dtype=bool)
    a, b, c = float(np.median(zv)), 0.0, 0.0
    for _ in range(3):
        if int(np.sum(keep)) < 50:
            med, std, n = _local_sky_stats(img, x, y, r_in, r_out)
            return (float(med), 0.0, 0.0), float(std), int(n), "median"
        A = np.column_stack([np.ones(int(np.sum(keep))), xv[keep], yv[keep]])
        coef, _, _, _ = np.linalg.lstsq(A, zv[keep], rcond=None)
        a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
        resid = zv - (a + b * xv + c * yv)
        r_med = float(np.median(resid[keep]))
        r_std = float(1.4826 * np.median(np.abs(resid[keep] - r_med)))
        if r_std <= 0:
            break
        keep = np.abs(resid - r_med) < 3.0 * r_std

    n_used = int(np.sum(keep))
    if n_used < 50:
        med, std, n = _local_sky_stats(img, x, y, r_in, r_out)
        return (float(med), 0.0, 0.0), float(std), int(n), "median"

    resid_final = zv[keep] - (a + b * xv[keep] + c * yv[keep])
    sky_std = float(1.4826 * np.median(np.abs(resid_final - np.median(resid_final))))
    if sky_std <= 0:
        sky_std = float(np.std(resid_final))
    return (a, b, c), max(1e-6, sky_std), n_used, "plane"


def measure_unresolved_galaxy_photometry(
    data: np.ndarray,
    target_x: float,
    target_y: float,
    fwhm: float,
    gain: float,
    rdnoise: float,
    kron_scale: float = 2.5,
    cog_max_fwhm: float = 6.0,
    use_sky_plane: bool = True,
) -> dict[str, Any]:
    """Measure Curve-of-Growth and Kron elliptical aperture photometry on a compact galaxy."""
    from photutils.aperture import EllipticalAperture, aperture_photometry

    img = np.asarray(data, dtype=float)
    r_sky_in = (float(cog_max_fwhm) + 1.5) * float(fwhm)
    r_sky_out = (float(cog_max_fwhm) + 3.5) * float(fwhm)
    if use_sky_plane:
        (sky_a, sky_b, sky_c), sky_std, n_sky, sky_method = _fit_local_sky_plane(
            img, target_x, target_y, r_sky_in, r_sky_out
        )
    else:
        sky_a, sky_std, n_sky = _local_sky_stats(img, target_x, target_y, r_sky_in, r_sky_out)
        sky_b, sky_c, sky_method = 0.0, 0.0, "median"

    sky_med = float(sky_a)
    sky_grad = float(math.hypot(sky_b, sky_c))
    ny, nx = img.shape
    if sky_method == "plane" and (sky_b != 0.0 or sky_c != 0.0):
        yy_all, xx_all = np.mgrid[0:ny, 0:nx]
        img_sub = img - (sky_a + sky_b * (xx_all - float(target_x)) + sky_c * (yy_all - float(target_y)))
    else:
        img_sub = img - sky_med

    # Target core S/N at r = 1.5 * FWHM for low-S/N guardrail
    core_flux, core_area = _circular_aperture_sum(img_sub, target_x, target_y, 1.5 * float(fwhm))
    _, core_merr = _flux_to_inst_mag_err(core_flux, core_area, sky_std, n_sky, gain, rdnoise)
    core_snr = (1.085736 / core_merr) if (math.isfinite(core_merr) and core_merr > 0 and core_flux > 0) else 0.0

    flags: list[str] = []
    warnings: list[str] = []
    if core_snr < 10.0:
        flags.append("LOW_SNR_FALLBACK_PSF")
        warnings.append(
            f"WARNING: Low target core S/N ({core_snr:.1f} < 10); capping Kron radius at 3.0*FWHM (prefer PSF mag)."
        )

    # 1. Curve of Growth (1.0 .. cog_max_fwhm * FWHM)
    radii_fwhm = np.linspace(1.0, float(cog_max_fwhm), 11)
    radii_px = radii_fwhm * float(fwhm)
    cog_fluxes: list[float] = []
    cog_mags: list[float] = []
    cog_merrs: list[float] = []

    for r in radii_px:
        fsum, area = _circular_aperture_sum(img_sub, target_x, target_y, float(r))
        m, me = _flux_to_inst_mag_err(fsum, area, sky_std, n_sky, gain, rdnoise)
        cog_fluxes.append(fsum)
        cog_mags.append(m)
        cog_merrs.append(me)

    # Pick asymptotic CoG radius where fractional flux increment drops < 2% (or max radius)
    cog_idx = len(radii_px) - 1
    for idx in range(2, len(cog_fluxes)):
        prev_f, cur_f = cog_fluxes[idx - 1], cog_fluxes[idx]
        if prev_f > 0 and cur_f > 0 and (cur_f - prev_f) / cur_f < 0.02:
            cog_idx = idx
            break

    # CoG non-monotonic / sky-pedestal warning
    finite_cog = [(i, m) for i, m in enumerate(cog_mags) if math.isfinite(m)]
    if len(finite_cog) >= 4:
        # Closest index to 2.5 * FWHM
        idx_25 = int(np.argmin(np.abs(radii_fwhm - 2.5)))
        m_25 = cog_mags[idx_25]
        outer_mags = [m for i, m in finite_cog if radii_fwhm[i] > 2.5]
        bright_drop = (m_25 - min(outer_mags)) if (math.isfinite(m_25) and outer_mags) else 0.0
        min_i, min_m = min(finite_cog, key=lambda kv: kv[1])
        after_peak = [m for i, m in finite_cog if i > min_i]
        post_peak_faint = (max(after_peak) - min_m) if after_peak else 0.0
        if bright_drop > 0.15 or post_peak_faint > 0.25:
            flags.append("COG_SKY_PEDESTAL")
            warnings.append(
                "WARNING: CoG shows possible local sky pedestal / background gradient; "
                "inspect diag plot or prefer PSF mag"
            )

    # 2. Kron elliptical aperture from flux-weighted 2nd moments inside 3.5 * FWHM
    mom_r = max(4.0, 3.5 * float(fwhm))
    pad = int(math.ceil(mom_r)) + 2
    x0, x1 = max(0, int(round(target_x)) - pad), min(nx, int(round(target_x)) + pad + 1)
    y0, y1 = max(0, int(round(target_y)) - pad), min(ny, int(round(target_y)) + pad + 1)
    cut = img_sub[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = xx - float(target_x)
    dy = yy - float(target_y)
    rr = np.hypot(dx, dy)
    pos_mask = (rr <= mom_r) & (cut > 1.5 * sky_std) & np.isfinite(cut)

    if np.sum(pos_mask) >= 5:
        w = cut[pos_mask]
        w_sum = float(np.sum(w))
        r_kron = float(np.sum(w * rr[pos_mask]) / w_sum)
        # Second central moments for ellipse axis ratio & orientation
        mxx = float(np.sum(w * dx[pos_mask] ** 2) / w_sum)
        myy = float(np.sum(w * dy[pos_mask] ** 2) / w_sum)
        mxy = float(np.sum(w * dx[pos_mask] * dy[pos_mask]) / w_sum)
        tr = mxx + myy
        disc = math.sqrt(max(0.0, (mxx - myy) ** 2 + 4.0 * mxy**2))
        lam1 = max(1e-3, 0.5 * (tr + disc))
        lam2 = max(1e-3, 0.5 * (tr - disc))
        q = max(0.35, min(1.0, math.sqrt(lam2 / lam1)))  # axis ratio b/a
        theta = 0.5 * math.atan2(2.0 * mxy, mxx - myy)
    else:
        r_kron = 1.2 * float(fwhm)
        q = 1.0
        theta = 0.0

    # Clamp Kron semi-major axis (cap at 3.0*FWHM for low-S/N targets to prevent runaway)
    max_kron_fwhm = 3.0 if core_snr < 10.0 else float(cog_max_fwhm)
    a_kron = max(1.5 * float(fwhm), min(max_kron_fwhm * float(fwhm), float(kron_scale) * r_kron / math.sqrt(q)))
    b_kron = max(1.0 * float(fwhm), a_kron * q)

    kron_ap = EllipticalAperture((float(target_x), float(target_y)), a=a_kron, b=b_kron, theta=theta)
    kron_tbl = aperture_photometry(img_sub, kron_ap)
    kron_flux = float(kron_tbl["aperture_sum"][0])
    kron_mag, kron_merr = _flux_to_inst_mag_err(kron_flux, float(kron_ap.area), sky_std, n_sky, gain, rdnoise)

    return {
        "kron_inst_mag": kron_mag,
        "kron_inst_merr": kron_merr,
        "kron_flux": kron_flux,
        "kron_a_px": float(a_kron),
        "kron_b_px": float(b_kron),
        "kron_theta_rad": float(theta),
        "kron_r_first_moment_px": float(r_kron),
        "cog_inst_mag": float(cog_mags[cog_idx]),
        "cog_inst_merr": float(cog_merrs[cog_idx]),
        "cog_opt_radius_px": float(radii_px[cog_idx]),
        "cog_radii_px": [float(v) for v in radii_px],
        "cog_mags": [float(v) for v in cog_mags],
        "cog_merrs": [float(v) for v in cog_merrs],
        "sky_med": float(sky_med),
        "sky_std": float(sky_std),
        "sky_method": sky_method,
        "sky_grad_adu_per_px": sky_grad,
        "r_sky_in_px": float(r_sky_in),
        "r_sky_out_px": float(r_sky_out),
        "core_snr": float(core_snr),
        "flags": flags,
        "warnings": warnings,
    }


def compute_aperture_zero_point(
    data: np.ndarray,
    zp_table: Any,
    fwhm: float,
    ap_radius_fwhm: float = 4.0,
) -> tuple[float, float, int]:
    """Compute aperture-matched zero point ZP_ap on clean foreground ZP stars."""
    if zp_table is None or len(zp_table) == 0:
        return float("nan"), float("nan"), 0

    img = np.asarray(data, dtype=float)
    r_ap = float(ap_radius_fwhm) * float(fwhm)
    r_in = (float(ap_radius_fwhm) + 1.5) * float(fwhm)
    r_out = (float(ap_radius_fwhm) + 3.5) * float(fwhm)

    has_auto = "auto_reject" in zp_table.colnames
    has_manual = "manual_reject" in zp_table.colnames
    has_clip = "clipped" in zp_table.colnames

    zps: list[float] = []
    for row in zp_table:
        if has_auto and row["auto_reject"] != "":
            continue
        if has_clip and bool(row["clipped"]):
            continue
        if has_manual and bool(row["manual_reject"]):
            continue
        x, y = float(row["xcenter"]), float(row["ycenter"])
        m_ref = float(row["m_ref"])
        if not math.isfinite(m_ref):
            continue
        sky_med, _, _ = _local_sky_stats(img, x, y, r_in, r_out)
        flux, _ = _circular_aperture_sum(img - sky_med, x, y, r_ap)
        if flux > 0.0 and math.isfinite(flux):
            m_ap_inst = -2.5 * math.log10(flux) + 25.0
            zps.append(m_ref - m_ap_inst)

    if len(zps) == 0:
        return float("nan"), float("nan"), 0
    arr = np.asarray(zps, dtype=float)
    zp_ap = float(np.median(arr))
    zp_ap_err = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.05
    return zp_ap, zp_ap_err, len(zps)


def plot_unresolved_galaxy_diagnostic(
    orig_data: np.ndarray,
    sub_data: np.ndarray,
    target_x: float,
    target_y: float,
    fwhm: float,
    gal_phot: Mapping[str, Any],
    out_png: str | Path,
    target_name: str = "Target",
) -> Path:
    """Save 3-panel diagnostic PNG: (1) original, (2) neighbor-subtracted + apertures, (3) CoG."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse
    from astropy.visualization import ZScaleInterval

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ny, nx = orig_data.shape
    r_sky_out = float(gal_phot.get("r_sky_out_px", 9.5 * float(fwhm)))
    half = max(25, int(round(max(8.0 * float(fwhm), r_sky_out + 2.0))))
    x0, x1 = max(0, int(round(target_x)) - half), min(nx, int(round(target_x)) + half + 1)
    y0, y1 = max(0, int(round(target_y)) - half), min(ny, int(round(target_y)) + half + 1)

    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(orig_data[y0:y1, x0:x1])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))

    ax1.imshow(orig_data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax1.set_xlim(x0, x1)
    ax1.set_ylim(y0, y1)
    ax1.set_title(f"{target_name}: Original Frame")
    ax1.set_xlabel("X (px)")
    ax1.set_ylabel("Y (px)")

    ax2.imshow(sub_data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax2.set_xlim(x0, x1)
    ax2.set_ylim(y0, y1)
    ax2.add_patch(
        Ellipse(
            (target_x, target_y),
            width=2.0 * gal_phot["kron_a_px"],
            height=2.0 * gal_phot["kron_b_px"],
            angle=math.degrees(gal_phot["kron_theta_rad"]),
            edgecolor="cyan",
            facecolor="none",
            lw=2.0,
            label="Kron ellipse",
        )
    )
    ax2.add_patch(
        Circle(
            (target_x, target_y),
            radius=gal_phot["cog_opt_radius_px"],
            edgecolor="lime",
            facecolor="none",
            lw=1.5,
            ls="--",
            label=f"CoG opt ({gal_phot['cog_opt_radius_px']:.1f}px)",
        )
    )
    if "r_sky_in_px" in gal_phot and "r_sky_out_px" in gal_phot:
        ax2.add_patch(
            Circle(
                (target_x, target_y),
                radius=gal_phot["r_sky_in_px"],
                edgecolor="gold",
                facecolor="none",
                lw=1.2,
                ls=":",
                label=f"Sky annulus ({gal_phot['r_sky_in_px']:.0f}-{gal_phot['r_sky_out_px']:.0f}px)",
            )
        )
        ax2.add_patch(
            Circle(
                (target_x, target_y),
                radius=gal_phot["r_sky_out_px"],
                edgecolor="gold",
                facecolor="none",
                lw=1.2,
                ls=":",
            )
        )
    ax2.set_title("Neighbor-Subtracted + Apertures")
    ax2.set_xlabel("X (px)")
    ax2.legend(loc="upper right", fontsize=9)

    radii = gal_phot["cog_radii_px"]
    mags = gal_phot["cog_mags"]
    merrs = gal_phot["cog_merrs"]
    ax3.errorbar(radii, mags, yerr=merrs, fmt="o-", color="navy", capsize=3, label="Curve of Growth")
    if math.isfinite(gal_phot["kron_inst_mag"]):
        ax3.axhline(gal_phot["kron_inst_mag"], color="crimson", ls="--", lw=1.5, label=f"Kron m_inst={gal_phot['kron_inst_mag']:.3f}")
    ax3.invert_yaxis()
    ax3.set_xlabel("Aperture Radius (px)")
    ax3.set_ylabel("Instrumental Magnitude")
    ax3.set_title("Curve of Growth")
    ax3.grid(True, ls=":", alpha=0.5)
    ax3.legend(loc="best", fontsize=9)

    plt.tight_layout()
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def fit_gated_color_term(
    m_inst: Any,
    m_ref: Any,
    color: Any,
    m_inst_err: Any,
    m_ref_err: Any,
    color_err: Any = None,
    color_name: str = "",
    enable: bool | str = "auto",
    sys_floor: float = 0.001,
    min_inliers: int = 10,
    min_color_ptp: float = 0.05,
    min_sigma_c: float = 3.0,
    min_abs_c: float = 0.01,
    max_abs_c: float = 1.0,
    clip_sigma: float = 2.5,
    clip_iters: int = 5,
) -> dict[str, Any]:
    """Fit centered linear color term ZP = ZP_ref + C * (color - color_med) with strict gates.

    Falls back cleanly to C = 0 (constant ZP) whenever color data is missing or any gate fails.
    """
    mi = np.asarray(m_inst, dtype=float)
    mr = np.asarray(m_ref, dtype=float)
    col = np.asarray(color, dtype=float) if color is not None else np.full_like(mi, np.nan)
    emi = np.asarray(m_inst_err, dtype=float)
    emr = np.asarray(m_ref_err, dtype=float)
    ecol = np.asarray(color_err, dtype=float) if color_err is not None else np.full_like(mi, np.nan)

    valid = np.isfinite(mi) & np.isfinite(mr) & np.isfinite(emi) & np.isfinite(emr)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return {
            "zp_const": float("nan"), "zp_const_err": float("nan"),
            "zp_ref": float("nan"), "zp_ref_err": float("nan"),
            "zp0": float("nan"), "zp0_err": float("nan"),
            "color_term": 0.0, "color_term_err": 0.0,
            "color_name": color_name, "color_med": float("nan"), "color_scatter": 0.0,
            "used_color_term": False, "gate_reason": "no_valid_stars",
            "mad_const": float("nan"), "mad_cterm": float("nan"),
            "n_inliers": 0, "sys_floor": float(sys_floor),
        }

    zp_star = mr[valid] - mi[valid]
    zp_err_i = np.sqrt(np.maximum(emi[valid] ** 2 + emr[valid] ** 2, 1e-8))
    zp_const = float(np.median(zp_star))
    zp_const_err = float(np.std(zp_star, ddof=1) / math.sqrt(n_valid)) if n_valid > 1 else 0.05
    mad_const = float(1.4826 * np.median(np.abs(zp_star - zp_const))) if n_valid > 1 else 0.0

    en_flag = str(enable).strip().lower() if isinstance(enable, str) else enable
    if en_flag in (False, "false", "off", "no"):
        return {
            "zp_const": zp_const, "zp_const_err": zp_const_err,
            "zp_ref": zp_const, "zp_ref_err": zp_const_err,
            "zp0": zp_const, "zp0_err": zp_const_err,
            "color_term": 0.0, "color_term_err": 0.0,
            "color_name": color_name, "color_med": float("nan"), "color_scatter": 0.0,
            "used_color_term": False, "gate_reason": "disabled",
            "mad_const": mad_const, "mad_cterm": mad_const,
            "n_inliers": n_valid, "sys_floor": float(sys_floor),
        }

    col_v = col[valid]
    ecol_v = ecol[valid]
    has_col = np.isfinite(col_v)
    n_col = int(np.sum(has_col))
    if n_col < min_inliers:
        return {
            "zp_const": zp_const, "zp_const_err": zp_const_err,
            "zp_ref": zp_const, "zp_ref_err": zp_const_err,
            "zp0": zp_const, "zp0_err": zp_const_err,
            "color_term": 0.0, "color_term_err": 0.0,
            "color_name": color_name,
            "color_med": float(np.median(col_v[has_col])) if n_col > 0 else float("nan"),
            "color_scatter": 0.0,
            "used_color_term": False, "gate_reason": f"n_col={n_col}<{min_inliers}",
            "mad_const": mad_const, "mad_cterm": mad_const,
            "n_inliers": n_col, "sys_floor": float(sys_floor),
        }

    x_all = col_v[has_col]
    y_all = zp_star[has_col]
    sy_all = zp_err_i[has_col]
    sx_all = ecol_v[has_col]

    color_med = float(np.median(x_all))
    mad_col = float(1.4826 * np.median(np.abs(x_all - color_med)))
    color_scatter = mad_col if mad_col > 0 else (float(np.std(x_all, ddof=1)) if len(x_all) > 1 else 0.0)

    # Iterative sigma-clipped WLS on centered color: y = zp_ref + C * (x - color_med)
    xc_all = x_all - color_med
    inliers = np.ones(len(x_all), dtype=bool)
    zp_ref, zp_ref_err, slope, slope_err = zp_const, zp_const_err, 0.0, 0.0

    for _ in range(max(1, int(clip_iters))):
        if int(np.sum(inliers)) < 3:
            break
        xi = xc_all[inliers]
        yi = y_all[inliers]
        wi = 1.0 / np.maximum(sy_all[inliers] ** 2, 1e-6)
        if np.ptp(xi) < 1e-6:
            break
        W = np.sum(wi)
        xm = np.sum(wi * xi) / W
        ym = np.sum(wi * yi) / W
        sxx = np.sum(wi * (xi - xm) ** 2)
        if sxx <= 1e-12:
            break
        slope = float(np.sum(wi * (xi - xm) * (yi - ym)) / sxx)
        zp_ref = float(ym - slope * xm)
        resid_all = y_all - (zp_ref + slope * xc_all)
        r_in = resid_all[inliers]
        r_med = float(np.median(r_in))
        r_mad = max(1e-4, float(1.4826 * np.median(np.abs(r_in - r_med))))
        new_inliers = np.abs(resid_all - r_med) <= float(clip_sigma) * r_mad
        if np.array_equal(new_inliers, inliers):
            break
        if int(np.sum(new_inliers)) < 3:
            break
        inliers = new_inliers

    n_in = int(np.sum(inliers))
    xi = xc_all[inliers]
    yi = y_all[inliers]
    syi = sy_all[inliers]
    sxi = sx_all[inliers]

    # Final WLS covariance (or ODR if valid color errors exist)
    used_odr = False
    if np.all(np.isfinite(sxi) & (sxi > 0)) and n_in >= 4 and np.ptp(xi) >= 1e-6:
        try:
            from scipy.odr import ODR, Model, RealData

            def _lin_fn(beta, x):
                return beta[0] + beta[1] * x

            odr_res = ODR(RealData(xi, yi, sx=sxi, sy=syi), Model(_lin_fn), beta0=[zp_ref, slope]).run()
            zp_ref = float(odr_res.beta[0])
            slope = float(odr_res.beta[1])
            zp_ref_err = float(odr_res.sd_beta[0])
            slope_err = float(odr_res.sd_beta[1])
            used_odr = True
        except Exception:
            used_odr = False

    if not used_odr and n_in >= 3 and np.ptp(xi) >= 1e-6:
        wi = 1.0 / np.maximum(syi ** 2, 1e-6)
        W = np.sum(wi)
        xm = np.sum(wi * xi) / W
        ym = np.sum(wi * yi) / W
        sxx = np.sum(wi * (xi - xm) ** 2)
        if sxx > 1e-12:
            slope = float(np.sum(wi * (xi - xm) * (yi - ym)) / sxx)
            zp_ref = float(ym - slope * xm)
            chi2_red = float(np.sum(wi * (yi - (zp_ref + slope * xi)) ** 2) / max(1, n_in - 2))
            scale = math.sqrt(max(1.0, chi2_red))
            slope_err = float(scale / math.sqrt(sxx))
            zp_ref_err = float(scale * math.sqrt(1.0 / W + (xm ** 2) / sxx))

    resid_ct = yi - (zp_ref + slope * xi)
    mad_cterm = float(1.4826 * np.median(np.abs(resid_ct - np.median(resid_ct)))) if n_in > 1 else mad_const
    mad_const_in = float(1.4826 * np.median(np.abs(yi - np.median(yi)))) if n_in > 1 else mad_const
    col_ptp = float(np.ptp(xi)) if n_in > 1 else 0.0

    gate_reason = "accepted"
    if n_in < min_inliers:
        gate_reason = f"n_inliers={n_in}<{min_inliers}"
    elif col_ptp < min_color_ptp:
        gate_reason = f"ptp={col_ptp:.3f}<{min_color_ptp}"
    elif not math.isfinite(slope_err) or slope_err <= 0 or abs(slope) < min_sigma_c * slope_err:
        gate_reason = f"|C|={abs(slope):.4f}<{min_sigma_c}*sig({slope_err:.4f})"
    elif abs(slope) < min_abs_c or abs(slope) > max_abs_c:
        gate_reason = f"|C|={abs(slope):.4f} outside [{min_abs_c},{max_abs_c}]"
    elif mad_cterm >= mad_const_in:
        gate_reason = f"mad_cterm={mad_cterm:.4f}>=mad_const={mad_const_in:.4f}"

    if gate_reason == "accepted":
        zp0 = float(zp_ref - slope * color_med)
        zp0_err = float(math.hypot(zp_ref_err, abs(color_med) * slope_err))
        return {
            "zp_const": zp_const, "zp_const_err": zp_const_err,
            "zp_ref": float(zp_ref), "zp_ref_err": float(zp_ref_err),
            "zp0": zp0, "zp0_err": zp0_err,
            "color_term": float(slope), "color_term_err": float(slope_err),
            "color_name": color_name, "color_med": color_med, "color_scatter": color_scatter,
            "used_color_term": True, "gate_reason": "accepted",
            "mad_const": mad_const_in, "mad_cterm": mad_cterm,
            "n_inliers": n_in, "sys_floor": float(sys_floor),
        }

    return {
        "zp_const": zp_const, "zp_const_err": zp_const_err,
        "zp_ref": zp_const, "zp_ref_err": zp_const_err,
        "zp0": zp_const, "zp0_err": zp_const_err,
        "color_term": 0.0, "color_term_err": 0.0,
        "color_name": color_name, "color_med": color_med, "color_scatter": color_scatter,
        "used_color_term": False, "gate_reason": gate_reason,
        "mad_const": mad_const_in, "mad_cterm": mad_cterm,
        "n_inliers": n_in, "sys_floor": float(sys_floor),
    }


def propagate_zp_uncertainty(
    zp_fit: Mapping[str, Any],
    target_color: float | None = None,
    target_color_err: float | None = None,
) -> tuple[float, float, float]:
    """Return (effective_zp, total_zp_err, unknown_color_sys_err) from centered color-term fit."""
    sys_floor = float(zp_fit.get("sys_floor", 0.001))
    used_ct = bool(zp_fit.get("used_color_term", False))
    if not used_ct:
        zp_v = float(zp_fit.get("zp_const", float("nan")))
        zp_e = float(zp_fit.get("zp_const_err", 0.05))
        tot_e = math.sqrt(zp_e ** 2 + sys_floor ** 2) if math.isfinite(zp_e) else float("nan")
        return zp_v, tot_e, 0.0

    zp_ref = float(zp_fit["zp_ref"])
    zp_ref_err = float(zp_fit["zp_ref_err"])
    c_val = float(zp_fit["color_term"])
    c_err = float(zp_fit.get("color_term_err", 0.0))
    c_med = float(zp_fit["color_med"])
    c_scat = float(zp_fit.get("color_scatter", 0.0))

    if target_color is None or not math.isfinite(float(target_color)):
        unk_err = abs(c_val) * c_scat
        tot_e = math.sqrt(zp_ref_err ** 2 + sys_floor ** 2 + unk_err ** 2)
        return zp_ref, tot_e, unk_err

    dc = float(target_color) - c_med
    zp_v = zp_ref + c_val * dc
    col_e = abs(c_val) * float(target_color_err or 0.0)
    slope_e = abs(dc) * c_err
    tot_e = math.sqrt(zp_ref_err ** 2 + sys_floor ** 2 + col_e ** 2 + slope_e ** 2)
    return zp_v, tot_e, 0.0


def compute_linearity_ceiling(sat_val: float, sky_med: float) -> float:
    """Headroom-aware non-saturation ceiling for high-sky and low-sky frames."""
    sat = float(sat_val)
    sky = float(sky_med) if math.isfinite(float(sky_med)) else 0.0
    return float(min(0.97 * sat, max(0.85 * sat, sky + 0.85 * max(sat - sky, 0.0))))


def build_empirical_psf_stamp(
    clean_data: np.ndarray,
    star_xy: Any,
    fwhm: float,
    radius_fwhm: float = 3.0,
    coords_1based: bool = True,
    min_stars: int = 3,
) -> np.ndarray | None:
    """Build normalized empirical PSF stamp by centering & median-stacking clean PSF stars."""
    from scipy.ndimage import shift as nd_shift

    img = np.asarray(clean_data, dtype=float)
    ny, nx = img.shape
    half = max(5, int(math.ceil(float(radius_fwhm) * float(fwhm))))
    r_flux = max(3.0, 2.5 * float(fwhm))
    r_in = float(radius_fwhm + 0.5) * float(fwhm)
    r_out = float(radius_fwhm + 2.0) * float(fwhm)

    stamps: list[np.ndarray] = []
    peaks: list[float] = []
    yy, xx = np.ogrid[-half : half + 1, -half : half + 1]
    flux_mask = (xx ** 2 + yy ** 2) <= (r_flux ** 2)

    for pt in star_xy:
        x_raw, y_raw = float(pt[0]), float(pt[1])
        x0 = x_raw - 1.0 if coords_1based else x_raw
        y0 = y_raw - 1.0 if coords_1based else y_raw
        if not (math.isfinite(x0) and math.isfinite(y0)):
            continue
        ix, iy = int(round(x0)), int(round(y0))
        if ix - half - 2 < 0 or ix + half + 3 > nx or iy - half - 2 < 0 or iy + half + 3 > ny:
            continue

        sky_med, _, _ = _local_sky_stats(img, x0, y0, r_in, r_out)
        sub = img[iy - half - 2 : iy + half + 3, ix - half - 2 : ix + half + 3] - sky_med
        if not np.all(np.isfinite(sub)):
            continue

        dx, dy = x0 - ix, y0 - iy
        shifted = nd_shift(sub, shift=(-dy, -dx), order=3, mode="nearest")
        stamp = shifted[2:-2, 2:-2]
        if stamp.shape != (2 * half + 1, 2 * half + 1):
            continue

        tot_flux = float(np.sum(stamp[flux_mask]))
        if not math.isfinite(tot_flux) or tot_flux <= 0.0:
            continue
        norm_stamp = stamp / tot_flux
        stamps.append(norm_stamp)
        peaks.append(float(norm_stamp[half, half]))

    if len(stamps) < min_stars:
        return None

    pk_arr = np.asarray(peaks, dtype=float)
    pk_med = float(np.median(pk_arr))
    pk_mad = max(1e-4, float(1.4826 * np.median(np.abs(pk_arr - pk_med))))
    keep = np.abs(pk_arr - pk_med) <= 3.0 * pk_mad
    kept_stamps = [stamps[i] for i in range(len(stamps)) if keep[i]]
    if len(kept_stamps) < min_stars:
        kept_stamps = stamps

    psf = np.median(np.stack(kept_stamps, axis=0), axis=0)
    psf = np.where(flux_mask, np.maximum(psf, 0.0), 0.0)
    psf_sum = float(np.sum(psf))
    if not math.isfinite(psf_sum) or psf_sum <= 0.0:
        return None
    return psf / psf_sum


def forced_virtual_psf_photometry(
    data: np.ndarray,
    psf_stamp: np.ndarray,
    x: float,
    y: float,
    fwhm: float,
    global_sky_med: float | None = None,
    global_sky_std: float | None = None,
) -> dict[str, Any]:
    """Fixed-coordinate WLS / matched-filter forced photometry using sub-pixel shifted PSF stamp."""
    from photutils.aperture import CircularAnnulus
    from scipy.ndimage import shift as nd_shift

    img = np.asarray(data, dtype=float)
    ny, nx = img.shape
    sh = psf_stamp.shape
    half_y, half_x = sh[0] // 2, sh[1] // 2

    if not (math.isfinite(x) and math.isfinite(y)):
        return {"flux": float("nan"), "flux_err": float("nan"), "snr": float("nan"), "m_inst": float("nan"), "m_err": float("nan")}

    ix, iy = int(round(x)), int(round(y))
    if ix - half_x < 0 or ix + half_x + 1 > nx or iy - half_y < 0 or iy + half_y + 1 > ny:
        return {"flux": float("nan"), "flux_err": float("nan"), "snr": float("nan"), "m_inst": float("nan"), "m_err": float("nan")}

    dx, dy = float(x) - ix, float(y) - iy
    p_shifted = nd_shift(psf_stamp, shift=(dy, dx), order=3, mode="nearest")
    p_sum = float(np.sum(p_shifted))
    if p_sum > 0:
        p_shifted = p_shifted / p_sum

    if global_sky_med is None or global_sky_std is None:
        _, g_med, g_std = sigma_clipped_stats(img, sigma=3.0, maxiters=3)
        global_sky_med, global_sky_std = float(g_med), float(g_std)
    bleed_thresh = float(global_sky_med) - 5.0 * float(global_sky_std)

    r_in = max(float(max(half_x, half_y)) + 1.0, 2.5 * float(fwhm))
    r_out = r_in + max(6.0, 1.5 * float(fwhm))
    ann_mask = CircularAnnulus((float(x), float(y)), r_in=r_in, r_out=r_out).to_mask(method="center")
    ann_vals = ann_mask.get_values(img)
    if ann_vals is not None:
        ann_vals = ann_vals[np.isfinite(ann_vals) & (ann_vals >= bleed_thresh)]
    if ann_vals is not None and len(ann_vals) >= 10:
        _, sky_med_f, sky_std_f = sigma_clipped_stats(ann_vals, sigma=3.0, maxiters=5)
        sky_med, sky_std = float(sky_med_f), float(sky_std_f)
    else:
        sky_med, sky_std, _ = _local_sky_stats(img, float(x), float(y), r_in, r_out)

    cut_sci = img[iy - half_y : iy + half_y + 1, ix - half_x : ix + half_x + 1]
    n_neg_bleed_px = int(np.sum(np.isfinite(cut_sci) & (cut_sci < bleed_thresh)))
    y_sub = cut_sci - sky_med

    yy, xx = np.ogrid[-half_y : half_y + 1, -half_x : half_x + 1]
    fit_mask = ((xx - dx) ** 2 + (yy - dy) ** 2 <= max(3.0, 2.0 * float(fwhm)) ** 2) & np.isfinite(y_sub)
    p_fit = p_shifted[fit_mask]
    y_fit = y_sub[fit_mask]
    denom = float(np.sum(p_fit ** 2))
    if denom <= 0 or not math.isfinite(sky_std) or sky_std <= 0:
        return {"flux": float("nan"), "flux_err": float("nan"), "snr": float("nan"), "m_inst": float("nan"), "m_err": float("nan")}

    flux = float(np.sum(p_fit * y_fit) / denom)
    flux_err = float(sky_std / math.sqrt(denom))
    snr = float(flux / flux_err) if flux_err > 0 else float("nan")
    m_inst = float(25.0 - 2.5 * math.log10(flux)) if flux > 0 else float("nan")
    m_err = float(1.0857 * (flux_err / flux)) if flux > 0 else float("nan")

    cut_model = flux * p_shifted
    cut_resid = y_sub - cut_model
    res_rms = float(np.sqrt(np.nanmean(cut_resid ** 2)))
    res_rms_ratio = float(res_rms / sky_std) if sky_std > 0 else float("nan")
    return {
        "flux": flux,
        "flux_err": flux_err,
        "snr": snr,
        "m_inst": m_inst,
        "m_err": m_err,
        "sky_med": float(sky_med),
        "sky_std": float(sky_std),
        "n_neg_bleed_px": n_neg_bleed_px,
        "cutout_res_rms": res_rms,
        "cutout_res_rms_ratio": res_rms_ratio,
        "cutout_sci": y_sub,
        "cutout_psf": cut_model,
        "cutout_resid": cut_resid,
        "x0_cut": float(x - (ix - half_x)),
        "y0_cut": float(y - (iy - half_y)),
    }


def empirical_sky_forced_psf_limits(
    data: np.ndarray,
    psf_stamp: np.ndarray,
    target_x: float,
    target_y: float,
    source_mask: np.ndarray | None = None,
    n_sites: int = 80,
    fwhm: float = 4.0,
    zp_vpsf: float = float("nan"),
    zp_err: float = 0.0,
) -> dict[str, Any]:
    """Measure empirical blank-sky forced-PSF scatter around target for 3σ/5σ upper limits."""
    img = np.asarray(data, dtype=float)
    ny, nx = img.shape
    half = max(psf_stamp.shape) // 2
    margin = half + 3

    r_min = max(4.0 * float(fwhm), 20.0)
    r_max = min(max(14.0 * float(fwhm), 90.0), 0.45 * min(ny, nx))
    if r_max <= r_min + 2.0:
        r_min = max(2.5 * float(fwhm), 8.0)
        r_max = max(r_min + 10.0, 0.4 * min(ny, nx))

    _, g_med_f, g_std_f = sigma_clipped_stats(img, sigma=3.0, maxiters=3)
    g_med_f, g_std_f = float(g_med_f), float(g_std_f)
    bleed_thresh = g_med_f - 5.0 * g_std_f

    excl_r = max(2, int(round(1.5 * float(fwhm))))
    rng = np.random.default_rng(42)
    sky_fluxes: list[float] = []

    def _sample_annulus(r_lo: float, r_hi: float, trials: int) -> None:
        for _ in range(trials):
            if len(sky_fluxes) >= int(n_sites):
                break
            rad = float(rng.uniform(r_lo, r_hi))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sx = float(target_x + rad * math.cos(ang))
            sy = float(target_y + rad * math.sin(ang))
            ix, iy = int(round(sx)), int(round(sy))
            if ix < margin or ix >= nx - margin or iy < margin or iy >= ny - margin:
                continue
            if source_mask is not None:
                patch = source_mask[max(0, iy - excl_r) : min(ny, iy + excl_r + 1), max(0, ix - excl_r) : min(nx, ix + excl_r + 1)]
                if np.any(patch):
                    continue
            bleed_patch = img[max(0, iy - excl_r) : min(ny, iy + excl_r + 1), max(0, ix - excl_r) : min(nx, ix + excl_r + 1)]
            if np.any(bleed_patch < bleed_thresh):
                continue
            res = forced_virtual_psf_photometry(
                img, psf_stamp, sx, sy, fwhm, global_sky_med=g_med_f, global_sky_std=g_std_f
            )
            if math.isfinite(res["flux"]):
                sky_fluxes.append(float(res["flux"]))

    # Phase 1: local annulus around target
    _sample_annulus(r_min, r_max, max(200, int(n_sites) * 8))

    # Phase 2: progressively expand outer radius up to frame-wide clean sky if < 20 sites found
    if len(sky_fluxes) < min(20, int(n_sites)):
        r_frame = float(math.hypot(nx, ny))
        for mult in (2.0, 4.0):
            if len(sky_fluxes) >= int(n_sites):
                break
            r_exp = min(r_frame, r_max * mult)
            if r_exp > r_max + 2.0:
                _sample_annulus(r_max, r_exp, max(250, int(n_sites) * 8))
        # Frame-wide uniform fallback if still < 20
        for _ in range(max(300, int(n_sites) * 10)):
            if len(sky_fluxes) >= int(n_sites):
                break
            sx = float(rng.uniform(margin, nx - margin - 1))
            sy = float(rng.uniform(margin, ny - margin - 1))
            ix, iy = int(round(sx)), int(round(sy))
            if math.hypot(sx - target_x, sy - target_y) < r_min:
                continue
            if source_mask is not None:
                patch = source_mask[max(0, iy - excl_r) : min(ny, iy + excl_r + 1), max(0, ix - excl_r) : min(nx, ix + excl_r + 1)]
                if np.any(patch):
                    continue
            bleed_patch = img[max(0, iy - excl_r) : min(ny, iy + excl_r + 1), max(0, ix - excl_r) : min(nx, ix + excl_r + 1)]
            if np.any(bleed_patch < bleed_thresh):
                continue
            res = forced_virtual_psf_photometry(
                img, psf_stamp, sx, sy, fwhm, global_sky_med=g_med_f, global_sky_std=g_std_f
            )
            if math.isfinite(res["flux"]):
                sky_fluxes.append(float(res["flux"]))

    n_used = len(sky_fluxes)
    used_analytical_fb = False
    if n_used >= 15:
        arr = np.asarray(sky_fluxes, dtype=float)
        med_f = float(np.median(arr))
        sigma_emp = float(1.4826 * np.median(np.abs(arr - med_f)))
        method = "empirical_sky_forced_psf"
    else:
        med_f = 0.0
        tgt = forced_virtual_psf_photometry(
            img, psf_stamp, target_x, target_y, fwhm, global_sky_med=g_med_f, global_sky_std=g_std_f
        )
        sigma_emp = float(tgt.get("flux_err", float("nan")))
        method = "analytical_forced_psf_fallback"
        used_analytical_fb = True

    if not math.isfinite(sigma_emp) or sigma_emp <= 0.0:
        return {
            "sigma_emp": float("nan"), "ul_3sig_flux": float("nan"), "ul_5sig_flux": float("nan"),
            "ul_3sig_cal": float("nan"), "ul_5sig_cal": float("nan"),
            "n_sky_sites_used": n_used, "sky_flux_med": med_f, "method": method,
            "ul_used_analytical_fallback": used_analytical_fb,
        }

    ul3_f = 3.0 * sigma_emp
    ul5_f = 5.0 * sigma_emp
    m3 = 25.0 - 2.5 * math.log10(ul3_f)
    m5 = 25.0 - 2.5 * math.log10(ul5_f)
    ul3_cal = float(m3 + zp_vpsf) if math.isfinite(zp_vpsf) else float("nan")
    ul5_cal = float(m5 + zp_vpsf) if math.isfinite(zp_vpsf) else float("nan")
    return {
        "sigma_emp": sigma_emp,
        "ul_3sig_flux": ul3_f,
        "ul_5sig_flux": ul5_f,
        "ul_3sig_cal": ul3_cal,
        "ul_5sig_cal": ul5_cal,
        "n_sky_sites_used": n_used,
        "sky_flux_med": med_f,
        "method": method,
        "ul_used_analytical_fallback": used_analytical_fb,
    }


def plot_target_psf_residual(
    forced_res: Mapping[str, Any],
    out_png: str | Path,
    fitted_dx: float | None = None,
    fitted_dy: float | None = None,
    target_name: str = "Target",
    filter_band: str = "",
) -> Path | None:
    """Widget-free 3-panel target cutout (Science | PSF Model | Residual) with 1D X/Y profiles."""
    if "cutout_sci" not in forced_res or "cutout_psf" not in forced_res or "cutout_resid" not in forced_res:
        return None

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from astropy.visualization import ZScaleInterval

    sci = np.asarray(forced_res["cutout_sci"], dtype=float)
    mod = np.asarray(forced_res["cutout_psf"], dtype=float)
    res = np.asarray(forced_res["cutout_resid"], dtype=float)
    x0 = float(forced_res.get("x0_cut", sci.shape[1] / 2.0))
    y0 = float(forced_res.get("y0_cut", sci.shape[0] / 2.0))

    flux_val = float(forced_res.get("flux", float("nan")))
    snr_val = float(forced_res.get("snr", float("nan")))
    # Clamp negative forced model flux to 0 for display so Model 1D slice stays flat at 0
    if not math.isfinite(flux_val) or flux_val <= 0.0:
        mod_disp = np.zeros_like(mod)
    else:
        psf_unit = mod / flux_val
        mod_disp = flux_val * np.maximum(psf_unit, 0.0)

    try:
        vmin, vmax = ZScaleInterval().get_limits(sci)
    except Exception:
        vmin, vmax = float(np.nanpercentile(sci, 1)), float(np.nanpercentile(sci, 99))
    if not (math.isfinite(vmin) and math.isfinite(vmax) and vmax > vmin):
        vmin, vmax = float(np.nanmin(sci)), float(np.nanmax(sci) + 1e-6)

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 5.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.1], hspace=0.25, wspace=0.22)
    panels = [
        (sci, "Science - Sky", vmin, vmax),
        (mod_disp, "PSF Model", vmin, vmax),
        (res, "Residual", vmin, vmax),
    ]
    xs = np.arange(sci.shape[1])
    ys = np.arange(sci.shape[0])
    iy_c = int(np.clip(round(y0), 0, sci.shape[0] - 1))

    for col_i, (arr, ttl, lo, hi) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col_i])
        ax.imshow(arr, cmap="viridis", origin="lower", vmin=lo, vmax=hi)
        ax.plot(x0, y0, marker="+", color="red", ms=12, mew=1.8, label="Input")
        if col_i == 0 and fitted_dx is not None and fitted_dy is not None:
            ax.plot(x0 + fitted_dx, y0 + fitted_dy, marker="o", mfc="none", mec="cyan", ms=10, mew=1.5, label="Fitted")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.set_ylabel("Y (px)" if col_i == 0 else "")

        ax_p = fig.add_subplot(gs[1, col_i], sharex=ax)
        ax_p.step(xs, arr[iy_c, :], where="mid", color="navy", lw=1.3, label="X slice")
        if col_i == 0:
            ax_p.step(ys, sci[:, int(np.clip(round(x0), 0, sci.shape[1] - 1))], where="mid", color="gray", lw=1.0, ls=":", label="Y slice")
            ax_p.plot(xs, mod_disp[iy_c, :], color="crimson", lw=1.2, ls="--", label="Model")
            ax_p.legend(loc="upper right", fontsize=7)
        ax_p.axhline(0.0, color="black", lw=0.7, ls="--")
        ax_p.set_xlabel("X (px)")
        if col_i == 0:
            ax_p.set_ylabel("Counts (ADU)")

    fig.suptitle(
        f"{target_name} ({filter_band}) — Forced Virtual-PSF: flux={flux_val:+.1f} ADU, SNR={snr_val:+.2f}σ",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_zp_color_diagnostics(
    zp_table: Any,
    zp_fit: Mapping[str, Any],
    out_png: str | Path,
    target_name: str = "",
    filter_band: str = "",
) -> Path | None:
    """Widget-free 2-panel ZP diagnostic: ΔZP vs m_ref and ΔZP vs catalog color."""
    if zp_table is None or len(zp_table) == 0:
        return None

    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    has_auto = "auto_reject" in zp_table.colnames
    has_man = "manual_reject" in zp_table.colnames
    has_clip = "clipped" in zp_table.colnames

    used = np.ones(len(zp_table), dtype=bool)
    for i, row in enumerate(zp_table):
        if (has_auto and row["auto_reject"] != "") or (has_clip and bool(row["clipped"])) or (has_man and bool(row["manual_reject"])):
            used[i] = False

    m_ref = np.asarray(zp_table["m_ref"], dtype=float)
    zp_star = np.asarray(zp_table["zp_star"], dtype=float)
    zp_ref = float(zp_fit.get("zp_ref", zp_fit.get("zp_const", np.nanmedian(zp_star))))
    dzp = zp_star - zp_ref

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    ax1.scatter(m_ref[used], dzp[used], c="navy", s=45, label=f"Used ({int(np.sum(used))})")
    if np.any(~used):
        ax1.scatter(m_ref[~used], dzp[~used], c="lightcoral", marker="x", s=40, label=f"Rejected ({int(np.sum(~used))})")
    ax1.axhline(0.0, color="crimson", ls="--", lw=1.5)
    mad_c = float(zp_fit.get("mad_const", 0.0))
    if math.isfinite(mad_c) and mad_c > 0:
        ax1.axhspan(-mad_c, mad_c, color="crimson", alpha=0.10, label=f"±MAD ({mad_c:.3f})")
    ax1.set_xlabel("Reference Magnitude (m_ref)")
    ax1.set_ylabel("ΔZP = ZP_star - ZP_ref (mag)")
    ax1.set_title("Zero Point vs Magnitude")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=9)

    has_col = "cat_color" in zp_table.colnames
    col_vals = np.asarray(zp_table["cat_color"], dtype=float) if has_col else np.full(len(zp_table), np.nan)
    col_ok_used = used & np.isfinite(col_vals)
    col_ok_rej = (~used) & np.isfinite(col_vals)

    if np.any(col_ok_used):
        ax2.scatter(col_vals[col_ok_used], dzp[col_ok_used], c="navy", s=45, label="Used")
        if np.any(col_ok_rej):
            ax2.scatter(col_vals[col_ok_rej], dzp[col_ok_rej], c="lightcoral", marker="x", s=40, label="Rejected")
        xg = np.linspace(float(np.min(col_vals[col_ok_used])), float(np.max(col_vals[col_ok_used])), 50)
        c_med = float(zp_fit.get("color_med", np.median(col_vals[col_ok_used])))
        c_val = float(zp_fit.get("color_term", 0.0))
        if zp_fit.get("used_color_term", False):
            ax2.plot(xg, c_val * (xg - c_med), color="crimson", lw=2.0, label=f"C = {c_val:+.4f}")
        else:
            ax2.axhline(0.0, color="gray", ls="--", lw=1.5, label=f"C = 0 ({zp_fit.get('gate_reason', 'fallback')})")
        cname = zp_fit.get("color_name") or "Color"
        ax2.set_xlabel(f"Catalog Color ({cname})")
        ax2.set_ylabel("ΔZP (mag)")
        ax2.set_title("Zero Point vs Color")
        ax2.grid(True, ls=":", alpha=0.5)
        ax2.legend(loc="best", fontsize=9)
    else:
        ax2.text(0.5, 0.5, "Color data unavailable for this catalog/band", ha="center", va="center", transform=ax2.transAxes, fontsize=11)
        ax2.set_title("Zero Point vs Color")
        ax2.set_axis_off()

    fig.suptitle(f"{target_name} ({filter_band}) — ZP & Color-Term Diagnostics", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def compute_radial_aperture_profile(
    data: np.ndarray,
    psf_stamp: np.ndarray | None,
    target_x: float,
    target_y: float,
    fwhm: float,
    pixel_scale: float = 0.4,
) -> dict[str, Any]:
    """Compute enclosed-flux growth curve and azimuthal annular profile around (target_x, target_y)."""
    img = np.asarray(data, dtype=float)
    fwhm_v = max(1.5, float(fwhm))
    pix_sc = float(pixel_scale) if (pixel_scale is not None and math.isfinite(float(pixel_scale)) and float(pixel_scale) > 0) else 0.4
    radii_fwhm = np.linspace(0.5, 5.0, 10)
    radii_px = radii_fwhm * fwhm_v
    radii_as = radii_px * pix_sc

    r_sky_in = 5.5 * fwhm_v
    r_sky_out = 7.5 * fwhm_v
    sky_med, sky_std, n_sky = _local_sky_stats(img, target_x, target_y, r_sky_in, r_sky_out)
    img_sub = img - sky_med

    enc_flux = np.zeros_like(radii_px)
    enc_err = np.zeros_like(radii_px)
    ann_mean = np.zeros_like(radii_px)
    prev_f, prev_a = 0.0, 0.0

    for i, r in enumerate(radii_px):
        f_r, area_r = _circular_aperture_sum(img_sub, target_x, target_y, float(r))
        enc_flux[i] = f_r
        n_s = max(1, n_sky)
        enc_err[i] = float(sky_std * math.sqrt(max(1.0, area_r) * (1.0 + area_r / n_s))) if math.isfinite(sky_std) else float("nan")
        d_area = max(1.0, area_r - prev_a)
        ann_mean[i] = (f_r - prev_f) / d_area
        prev_f, prev_a = f_r, area_r

    # Core 1.0 * FWHM S/N
    f_1f, a_1f = _circular_aperture_sum(img_sub, target_x, target_y, fwhm_v)
    err_1f = float(sky_std * math.sqrt(max(1.0, a_1f) * (1.0 + a_1f / max(1, n_sky)))) if math.isfinite(sky_std) else float("nan")
    core_1fwhm_snr = float(f_1f / err_1f) if (math.isfinite(err_1f) and err_1f > 0) else float("nan")

    psf_scaled = None
    radial_excess_mag = float("nan")
    if psf_stamp is not None and math.isfinite(core_1fwhm_snr) and core_1fwhm_snr >= 5.0 and f_1f > 0:
        sh = psf_stamp.shape
        cx, cy = sh[1] // 2, sh[0] // 2
        yy, xx = np.ogrid[: sh[0], : sh[1]]
        dist = np.hypot(xx - cx, yy - cy)
        psf_1f = float(np.sum(psf_stamp[dist <= fwhm_v]))
        if psf_1f > 0:
            psf_curve = np.array([float(np.sum(psf_stamp[dist <= r])) for r in radii_px], dtype=float)
            psf_scaled = psf_curve * (f_1f / psf_1f)
            outer = radii_fwhm >= 2.0
            if np.any(outer):
                ratios = enc_flux[outer] / np.maximum(psf_scaled[outer], 1e-6)
                max_ratio = float(np.nanmax(ratios))
                if math.isfinite(max_ratio) and max_ratio > 0:
                    radial_excess_mag = float(2.5 * math.log10(max_ratio))

    return {
        "radii_fwhm": radii_fwhm,
        "radii_px": radii_px,
        "radii_arcsec": radii_as,
        "enc_flux": enc_flux,
        "enc_err": enc_err,
        "ann_mean": ann_mean,
        "psf_scaled_flux": psf_scaled,
        "core_1fwhm_snr": core_1fwhm_snr,
        "radial_excess_mag": radial_excess_mag,
        "fwhm": fwhm_v,
        "pixel_scale": pix_sc,
        "r_sky_in_px": r_sky_in,
        "r_sky_out_px": r_sky_out,
    }


def plot_radial_aperture_profile(
    profile: Mapping[str, Any],
    out_png: str | Path,
    target_name: str = "Target",
    filter_band: str = "",
) -> Path:
    """Widget-free 2-panel radial growth & azimuthal annular profile PNG."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    r_px = np.asarray(profile["radii_px"], dtype=float)
    r_as = np.asarray(profile["radii_arcsec"], dtype=float)
    enc_f = np.asarray(profile["enc_flux"], dtype=float)
    enc_e = np.asarray(profile["enc_err"], dtype=float)
    ann_m = np.asarray(profile["ann_mean"], dtype=float)
    psf_s = profile.get("psf_scaled_flux")
    fwhm_v = float(profile["fwhm"])
    pix_sc = float(profile["pixel_scale"])
    core_snr = float(profile.get("core_1fwhm_snr", float("nan")))
    exc_mag = float(profile.get("radial_excess_mag", float("nan")))

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    ax1.errorbar(r_px, enc_f, yerr=enc_e, fmt="o-", color="navy", capsize=3, label="Target Enclosed Flux")
    if psf_s is not None:
        lbl = f"Empirical PSF (excess={exc_mag:+.2f} mag)" if math.isfinite(exc_mag) else "Empirical PSF (matched at 1×FWHM)"
        ax1.plot(r_px, psf_s, "r--", lw=1.8, label=lbl)
    ax1.axvline(fwhm_v, color="gray", ls=":", lw=1.2, label="1×FWHM / 2×FWHM")
    ax1.axvline(2.0 * fwhm_v, color="gray", ls=":", lw=1.2)
    ax1.axhline(0.0, color="black", lw=0.7, ls="--")
    ax1.set_xlabel("Aperture Radius (px)")
    ax1.set_ylabel("Enclosed Flux (ADU)")
    ax1.set_title(f"Enclosed Flux vs Radius (core 1×FWHM S/N={core_snr:.1f}σ)")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(loc="best", fontsize=8)
    ax1_t = ax1.secondary_xaxis("top", functions=(lambda x: x * pix_sc, lambda x: x / pix_sc))
    ax1_t.set_xlabel("Radius (arcsec)")

    ax2.plot(r_px, ann_m, "s-", color="teal", lw=1.6, label="Annular Mean Flux")
    ax2.axvline(fwhm_v, color="gray", ls=":", lw=1.2, label="1×FWHM")
    ax2.axvline(2.0 * fwhm_v, color="orange", ls="--", lw=1.2, label="2×FWHM")
    ax2.axhline(0.0, color="black", lw=0.7, ls="--")
    ax2.set_xlabel("Radial Distance (px)")
    ax2.set_ylabel("Mean Annular Flux (ADU/px)")
    ax2.set_title(f"Azimuthal Profile (Sky {profile['r_sky_in_px']:.0f}–{profile['r_sky_out_px']:.0f} px)")
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="best", fontsize=8)
    ax2_t = ax2.secondary_xaxis("top", functions=(lambda x: x * pix_sc, lambda x: x / pix_sc))
    ax2_t.set_xlabel("Distance (arcsec)")

    fig.suptitle(f"{target_name} ({filter_band}) — Radial & Aperture Growth Profile (scale={pix_sc:.3f}\"/px)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p


def plot_psf_model_and_map(
    clean_data: np.ndarray,
    psf_stamp: np.ndarray,
    psf_stars_xy: Any,
    pruned_stars_xy: Any = None,
    fwhm: float = 4.0,
    out_png: str | Path = "psf_model_and_map.png",
    target_xy: tuple[float, float] | None = None,
    target_name: str = "Target",
    filter_band: str = "",
    psf_star_ids: Any = None,
    coords_1based: bool = True,
) -> Path:
    """Widget-free 2-panel PSF diagnostic: (1) 2D PSF model + 1D cross-sections, (2) full-frame 4-quadrant map."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from astropy.visualization import ZScaleInterval

    img = np.asarray(clean_data, dtype=float)
    psf = np.maximum(np.asarray(psf_stamp, dtype=float), 0.0)
    ny, nx = img.shape
    sh_y, sh_x = psf.shape
    cy, cx = sh_y // 2, sh_x // 2

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], height_ratios=[2.6, 1.0], hspace=0.28, wspace=0.22)

    # Left top: 2D PSF model stamp (asinh stretch + contours)
    ax_psf = fig.add_subplot(gs[0, 0])
    pk = max(float(np.max(psf)), 1e-12)
    psf_asinh = np.arcsinh(psf / (0.05 * pk))
    ax_psf.imshow(psf_asinh, cmap="inferno", origin="lower")
    try:
        levels = [0.1 * pk, 0.25 * pk, 0.5 * pk, 0.8 * pk]
        ax_psf.contour(psf, levels=levels, colors="cyan", linewidths=0.8, alpha=0.85)
    except Exception:
        pass
    ax_psf.set_title(f"Empirical PSF Stamp ({sh_x}×{sh_y} px, FWHM={fwhm:.2f} px)", fontsize=11, fontweight="bold")
    ax_psf.set_xlabel("ΔX (px)")
    ax_psf.set_ylabel("ΔY (px)")

    # Left bottom: 1D horizontal & vertical FWHM cross-sections
    ax_prof = fig.add_subplot(gs[1, 0])
    dx_ax = np.arange(sh_x) - cx
    dy_ax = np.arange(sh_y) - cy
    ax_prof.plot(dx_ax, psf[cy, :] / pk, "o-", ms=3, lw=1.4, color="navy", label="X profile")
    ax_prof.plot(dy_ax, psf[:, cx] / pk, "s--", ms=3, lw=1.2, color="crimson", label="Y profile")
    ax_prof.axhline(0.5, color="gray", ls=":", lw=1.0, label="Half-max")
    ax_prof.set_xlabel("Offset from center (px)")
    ax_prof.set_ylabel("Normalized Flux")
    ax_prof.grid(True, ls=":", alpha=0.5)
    ax_prof.legend(loc="upper right", fontsize=8)

    # Right (spanning both rows): Full-frame 4-quadrant PSF star map
    ax_map = fig.add_subplot(gs[:, 1])
    try:
        vmin, vmax = ZScaleInterval().get_limits(img)
    except Exception:
        vmin, vmax = float(np.nanpercentile(img, 5)), float(np.nanpercentile(img, 95))
    ax_map.imshow(img, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax_map.axvline(nx / 2.0, color="white", ls="--", lw=1.0, alpha=0.6)
    ax_map.axhline(ny / 2.0, color="white", ls="--", lw=1.0, alpha=0.6)

    off = 1.0 if coords_1based else 0.0
    r_circ = max(12.0, 3.0 * float(fwhm))
    n_acc = 0
    for idx_s, pt in enumerate(psf_stars_xy or []):
        sx, sy = float(pt[0]) - off, float(pt[1]) - off
        if math.isfinite(sx) and math.isfinite(sy):
            ax_map.add_patch(Circle((sx, sy), radius=r_circ, edgecolor="lime", facecolor="none", lw=1.5))
            sid = psf_star_ids[idx_s] if (psf_star_ids is not None and idx_s < len(psf_star_ids)) else (idx_s + 1)
            ax_map.text(sx + r_circ * 0.8, sy + r_circ * 0.8, str(sid), color="lime", fontsize=8, fontweight="bold")
            n_acc += 1

    n_pru = 0
    for pt in (pruned_stars_xy or []):
        px, py = float(pt[0]) - off, float(pt[1]) - off
        if math.isfinite(px) and math.isfinite(py):
            ax_map.plot(px, py, marker="x", color="red", ms=8, mew=1.8, linestyle="none")
            n_pru += 1

    if target_xy is not None and math.isfinite(target_xy[0]) and math.isfinite(target_xy[1]):
        ax_map.plot(target_xy[0], target_xy[1], marker="*", color="cyan", ms=13, mec="black", mew=0.8, linestyle="none", label="Target")
        ax_map.legend(loc="upper right", fontsize=9, facecolor="black", labelcolor="white")

    ax_map.set_title(f"4-Quadrant PSF Star Map (kept={n_acc}, pruned={n_pru})", fontsize=11, fontweight="bold")
    ax_map.set_xlabel("X (px)")
    ax_map.set_ylabel("Y (px)")

    fig.suptitle(f"{target_name} ({filter_band}) — PSF Model & Spatial Distribution", fontsize=12, fontweight="bold")
    fig.savefig(out_p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_p
