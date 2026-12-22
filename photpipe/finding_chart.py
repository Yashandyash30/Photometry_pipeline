"""Publication-ready WCS finding chart generator for Stage 4 (04_astrometry).

Uses Matplotlib's OO Figure + FigureCanvasAgg (never mutates global pyplot backend).
Zero CLI dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.time import Time
from astropy.visualization import ZScaleInterval
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle


def _parse_skycoord(ra: Any, dec: Any) -> SkyCoord:
    try:
        return SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="icrs")
    except (TypeError, ValueError):
        return SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg), frame="icrs")


def _parse_time(val: Any) -> Time | None:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip()
    try:
        return Time(float(s), format="jd", scale="utc")
    except ValueError:
        pass
    try:
        return Time(s, scale="utc")
    except Exception:
        return None


def _build_auto_title(header: Any, target_name: str, grb_t0: Any = None) -> str:
    tel = str(header.get("TELESCOP", "")).strip()
    inst = str(header.get("INSTRUME", "")).strip()
    filt = str(header.get("FILTER", header.get("FILTER1", ""))).strip()
    band_str = f"{filt}-band" if filt else ""

    date_obs = header.get("DATE-OBS", header.get("DATE", ""))
    date_str = str(date_obs)[:10] if date_obs else ""
    dt_str = ""
    t0 = _parse_time(grb_t0)
    if date_obs and t0 is not None:
        try:
            t_obs = Time(str(date_obs), scale="utc")
            dt_days = (t_obs - t0).to_value(u.day)
            dt_str = f", Δt = {dt_days:.2f} d"
        except Exception:
            pass

    meta = ", ".join(x for x in (band_str, date_str) if x) + dt_str
    inst_str = " ".join(x for x in (tel, inst) if x)
    if inst_str and meta:
        return f"{target_name} — {inst_str} ({meta})"
    if meta:
        return f"{target_name} ({meta})"
    return target_name


def _draw_target_circle(
    ax: Any,
    x: float,
    y: float,
    px_scale: float,
    color: str = "#0066cc",
    radius_arcsec: float = 2.0,
    lw: float = 1.8,
    alpha: float = 0.65,
) -> None:
    ax.add_patch(
        Circle(
            (x, y),
            radius_arcsec / px_scale,
            facecolor="none",
            edgecolor=color,
            lw=lw,
            alpha=alpha,
            zorder=6,
        )
    )


def _draw_gapped_crosshair(
    ax: Any,
    x: float,
    y: float,
    px_scale: float,
    color: str = "#e41a1c",
    gap_arcsec: float = 1.0,
    arm_arcsec: float = 3.5,
    lw: float = 1.7,
    alpha: float = 0.65,
) -> None:
    r_in = gap_arcsec / px_scale
    r_out = arm_arcsec / px_scale
    ax.plot([x - r_out, x - r_in], [y, y], color=color, lw=lw, alpha=alpha, zorder=6)
    ax.plot([x + r_in, x + r_out], [y, y], color=color, lw=lw, alpha=alpha, zorder=6)
    ax.plot([x, x], [y - r_out, y - r_in], color=color, lw=lw, alpha=alpha, zorder=6)
    ax.plot([x, x], [y + r_in, y + r_out], color=color, lw=lw, alpha=alpha, zorder=6)


def _add_label_box(ax: Any, x: float, y: float, text: str, color: str = "#e41a1c", dx_px: float = 0.0, dy_px: float = 14.0, va: str = "bottom", ha: str = "center") -> None:
    ax.text(
        x + dx_px, y + dy_px, text,
        color=color, fontsize=10.5, fontweight="bold", ha=ha, va=va, zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.88),
    )


def _add_compass_and_scalebar(ax: Any, cutout_wcs: WCS, shape: tuple[int, int], px_scale: float, scale_arcsec: float = 20.0) -> None:
    ny, nx = shape
    center_sky = cutout_wcs.pixel_to_world(nx / 2.0, ny / 2.0)
    north_sky = SkyCoord(center_sky.ra, center_sky.dec + 2.0 * u.arcsec)
    east_sky = SkyCoord(center_sky.ra + (2.0 * u.arcsec) / np.cos(center_sky.dec.radian), center_sky.dec)

    cx, cy = cutout_wcs.world_to_pixel(center_sky)
    nx_p, ny_p = cutout_wcs.world_to_pixel(north_sky)
    ex_p, ey_p = cutout_wcs.world_to_pixel(east_sky)

    vn = np.array([nx_p - cx, ny_p - cy], dtype=float)
    ve = np.array([ex_p - cx, ey_p - cy], dtype=float)
    if np.hypot(*vn) > 0:
        vn /= np.hypot(*vn)
    if np.hypot(*ve) > 0:
        ve /= np.hypot(*ve)

    arrow_len = 0.095 * min(nx, ny)
    x0, y0 = 0.135 * nx, 0.075 * ny

    for vec, lbl, pad in ((vn, "N", 8.0), (ve, "E", 9.0)):
        tip = (x0 + arrow_len * vec[0], y0 + arrow_len * vec[1])
        ax.annotate("", xy=tip, xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.7, color="black", shrinkA=0, shrinkB=0), zorder=8)
        ax.text(x0 + (arrow_len + pad) * vec[0], y0 + (arrow_len + pad) * vec[1], lbl, color="black", fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=8)

    bar_px = scale_arcsec / px_scale
    x_end = 0.94 * nx
    x_start = x_end - bar_px
    y_bar = 0.075 * ny
    ax.plot([x_start, x_end], [y_bar, y_bar], color="black", lw=2.6, solid_capstyle="butt", zorder=8)
    ax.text(0.5 * (x_start + x_end), y_bar + 0.018 * ny, f'{int(scale_arcsec)}"', color="black", fontsize=11, fontweight="bold", ha="center", va="bottom", zorder=8)


def generate_finding_chart(
    fits_path: str | Path,
    target_ra: Any,
    target_dec: Any,
    target_name: str = "Target",
    grb_t0: Any = None,
    host_ra: Any = None,
    host_dec: Any = None,
    fov_arcsec: float = 50.0,
    contrast: float = 0.22,
    out_dir: str | Path | None = None,
    prefix: str | None = None,
    science_mode: str = "grb",
    marker_alpha: float = 0.65,
    save_pdf: bool = True,
) -> dict[str, str]:
    """Render and save publication-ready finding chart PNG & PDF beside the WCS FITS."""
    fp = Path(fits_path)
    with fits.open(fp) as hdul:
        data = np.squeeze(hdul[0].data).astype(float)
        header = hdul[0].header.copy()
    wcs = WCS(header, naxis=2)

    tgt_coord = _parse_skycoord(target_ra, target_dec)
    has_host = host_ra is not None and host_dec is not None
    host_coord = _parse_skycoord(host_ra, host_dec) if has_host else None

    if has_host and host_coord is not None:
        center = SkyCoord(0.5 * (tgt_coord.ra + host_coord.ra), 0.5 * (tgt_coord.dec + host_coord.dec), frame="icrs")
    else:
        center = tgt_coord

    cutout = Cutout2D(data, position=center, size=(fov_arcsec * u.arcsec, fov_arcsec * u.arcsec), wcs=wcs, mode="partial", fill_value=np.nan)
    cwcs = cutout.wcs
    px_scale = float(np.mean(proj_plane_pixel_scales(cwcs)) * 3600.0)

    finite = cutout.data[np.isfinite(cutout.data)]
    if finite.size >= 10:
        vmin, vmax = ZScaleInterval(contrast=contrast).get_limits(finite)
    else:
        vmin, vmax = 0.0, 1.0

    fig = Figure(figsize=(7.4, 7.4), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection=cwcs)
    ax.imshow(cutout.data, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax, interpolation="nearest")

    gx, gy = cwcs.world_to_pixel(tgt_coord)
    is_grb_mode = str(science_mode or "grb").strip().lower() == "grb"
    if has_host and host_coord is not None:
        hx, hy = cwcs.world_to_pixel(host_coord)
        sep_as = tgt_coord.separation(host_coord).arcsec
        if is_grb_mode:
            _draw_gapped_crosshair(ax, gx, gy, px_scale, gap_arcsec=1.0, arm_arcsec=3.5, alpha=marker_alpha)
        else:
            _draw_target_circle(ax, gx, gy, px_scale, color="#e41a1c", radius_arcsec=2.0, alpha=marker_alpha)
        _draw_target_circle(ax, hx, hy, px_scale, color="#0066cc", radius_arcsec=2.0, alpha=marker_alpha)
        vec = np.array([hx - gx, hy - gy], dtype=float)
        norm = np.hypot(*vec)
        u_vec = vec / norm if norm > 0 else np.array([0.0, 1.0])
        _add_label_box(ax, hx, hy, "Host Galaxy", color="#0066cc", dx_px=18.0 * u_vec[0], dy_px=18.0 * u_vec[1] + 6.0, va="bottom")
        _add_label_box(ax, gx, gy, f'{target_name} (Δ={sep_as:.2f}")', color="#e41a1c", dx_px=-18.0 * u_vec[0], dy_px=-18.0 * u_vec[1] - 8.0, va="top")
    else:
        if is_grb_mode:
            _draw_gapped_crosshair(ax, gx, gy, px_scale, gap_arcsec=1.0, arm_arcsec=3.5, alpha=marker_alpha)
            _add_label_box(ax, gx, gy, target_name, color="#e41a1c", dx_px=0.0, dy_px=15.0, va="bottom")
        else:
            _draw_target_circle(ax, gx, gy, px_scale, color="#0066cc", radius_arcsec=2.0, alpha=marker_alpha)
            _add_label_box(ax, gx, gy, target_name, color="#0066cc", dx_px=0.0, dy_px=15.0, va="bottom")

    ra_ax, dec_ax = ax.coords[0], ax.coords[1]
    ra_ax.set_axislabel("Right Ascension (J2000)", fontsize=12, minpad=0.8)
    dec_ax.set_axislabel("Declination (J2000)", fontsize=12, minpad=0.8)
    ra_ax.set_major_formatter("hh:mm:ss")
    dec_ax.set_major_formatter("dd:mm:ss")
    ra_ax.display_minor_ticks(True)
    dec_ax.display_minor_ticks(True)
    ra_ax.set_ticks_position("all")
    dec_ax.set_ticks_position("all")

    _add_compass_and_scalebar(ax, cwcs, cutout.data.shape, px_scale, scale_arcsec=20.0 if fov_arcsec >= 40 else 10.0)
    ax.set_title(_build_auto_title(header, target_name, grb_t0=grb_t0), fontsize=12.5, fontweight="bold", pad=10)

    dest_dir = Path(out_dir) if out_dir is not None else fp.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix or f"{fp.stem}_finding_chart"
    png_path = dest_dir / f"{stem}.png"
    pdf_path = dest_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    out = {"png": str(png_path)}
    if save_pdf:
        fig.savefig(pdf_path, bbox_inches="tight")
        out["pdf"] = str(pdf_path)
    return out
