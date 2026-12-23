"""Plate-solving engine for Stage 4 (ASTAP, local Astrometry.net, ref_image, online API).

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import inspect
import math
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u

from photpipe.config import DEFAULT_HEADER_MAP, stamp_instrument_headers

VALID_SOLVERS = ("astap", "astrometry_local", "ref_image", "astrometry_online")

_WCS_KEY_RE = re.compile(
    r"^(WCSAXES|RADESYS|EQUINOX|LONPOLE|LATPOLE|CUNIT\d+|CTYPE\d+|CRPIX\d+|CRVAL\d+|"
    r"CD\d+_\d+|PC\d+_\d+|CDELT\d+|CROTA\d+|PV\d+_\d+|"
    r"(A|B|AP|BP)_(ORDER|\d+_\d+)|PLTSOLVD)$",
    re.IGNORECASE,
)


def build_solver_queue(
    solver: str = "auto",
    fallback_order: list[str] | tuple[str, ...] | None = None,
    strict: bool = False,
) -> list[str]:
    """Return ordered list of plate solvers to attempt."""
    order = list(fallback_order or ["astrometry_local", "astap", "ref_image", "astrometry_online"])
    for s in order:
        if s not in VALID_SOLVERS:
            raise ValueError(f"Unknown solver '{s}' in fallback_order. Valid: {VALID_SOLVERS}")

    if solver == "auto":
        seen: list[str] = []
        for s in order:
            if s not in seen:
                seen.append(s)
        return seen

    if solver not in VALID_SOLVERS:
        raise ValueError(f"Unknown solver '{solver}'. Valid: ('auto',) + {VALID_SOLVERS}")

    if strict:
        return [solver]

    queue = [solver]
    for s in order:
        if s not in queue:
            queue.append(s)
    return queue


def _parse_ra_dec(ra_val: Any, dec_val: Any) -> tuple[float | None, float | None]:
    if ra_val is None or dec_val is None:
        return None, None
    try:
        if isinstance(ra_val, (int, float)) and isinstance(dec_val, (int, float)):
            ra_f, dec_f = float(ra_val), float(dec_val)
            if math.isfinite(ra_f) and math.isfinite(dec_f):
                return ra_f, dec_f
            return None, None
        ra_s, dec_s = str(ra_val).strip(), str(dec_val).strip()
        if not ra_s or not dec_s:
            return None, None
        try:
            ra_f, dec_f = float(ra_s), float(dec_s)
            if math.isfinite(ra_f) and math.isfinite(dec_f):
                return ra_f, dec_f
        except ValueError:
            pass
        sc = SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg))
        return float(sc.ra.deg), float(sc.dec.deg)
    except Exception:
        return None, None


def _header_has_usable_radec(
    header: Mapping[str, Any] | None,
    instrument_cfg: Mapping[str, Any],
) -> bool:
    """Return True if FITS header contains a parseable finite RA/Dec pair."""
    if header is None:
        return False
    hmap = instrument_cfg.get("header_map") or DEFAULT_HEADER_MAP
    ra_keys = list(dict.fromkeys(["OBJCTRA", "RA", *hmap.get("ra", ["RA"])]))
    dec_keys = list(dict.fromkeys(["OBJCTDEC", "DEC", *hmap.get("dec", ["DEC"])]))
    ra_val = next((header[k] for k in ra_keys if k in header and header[k] is not None), None)
    dec_val = next((header[k] for k in dec_keys if k in header and header[k] is not None), None)
    ra, dec = _parse_ra_dec(ra_val, dec_val)
    return ra is not None and dec is not None


def parse_seed_coords(
    run_cfg: Mapping[str, Any],
    instrument_cfg: Mapping[str, Any],
    header: Mapping[str, Any] | None = None,
) -> tuple[float | None, float | None, str]:
    """Extract approximate (RA, Dec) seed in degrees from target config or FITS header."""
    tcfg = run_cfg.get("target") or {}
    ra, dec = _parse_ra_dec(tcfg.get("ra"), tcfg.get("dec"))
    if ra is not None and dec is not None:
        return ra, dec, "target_config"

    if header is not None:
        hmap = instrument_cfg.get("header_map") or DEFAULT_HEADER_MAP
        ra_val = next((header[k] for k in hmap.get("ra", ["RA"]) if k in header), None)
        dec_val = next((header[k] for k in hmap.get("dec", ["DEC"]) if k in header), None)
        ra, dec = _parse_ra_dec(ra_val, dec_val)
        if ra is not None and dec is not None:
            return ra, dec, "fits_header"

    return None, None, "blind"


def compute_scale_and_fov(
    image_shape: tuple[int, int],
    instrument_cfg: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    """Return (effective_pixel_scale_arcsec, vertical_fov_deg) from actual image NAXIS2."""
    eff_scale = instrument_cfg.get("effective_pixel_scale_arcsec")
    if eff_scale is None:
        det = instrument_cfg.get("detector") or {}
        base = det.get("pixel_scale_arcsec")
        if base is not None:
            eff_scale = float(base) * int(instrument_cfg.get("binning", 1))
    if eff_scale is None or float(eff_scale) <= 0:
        return None, None
    scale = float(eff_scale)
    ny = int(image_shape[0])
    fov_height_deg = (ny * scale) / 3600.0
    return scale, fov_height_deg


def copy_wcs_cards(src_hdr: fits.Header, dst_hdr: fits.Header) -> fits.Header:
    """Copy celestial WCS (+ SIP/PV) cards from src_hdr into dst_hdr without clobbering science headers."""
    out = dst_hdr.copy()
    for key in list(out.keys()):
        if _WCS_KEY_RE.match(key):
            del out[key]
    for card in src_hdr.cards:
        if _WCS_KEY_RE.match(card.keyword):
            out[card.keyword] = (card.value, card.comment)
    return out


def verify_wcs(
    header: fits.Header,
    image_shape: tuple[int, int],
    expected_scale_arcsec: float | None = None,
    target_ra: float | None = None,
    target_dec: float | None = None,
) -> dict[str, Any]:
    """Validate that header contains a sane, invertible celestial WCS."""
    ny, nx = int(image_shape[0]), int(image_shape[1])
    try:
        wcs = WCS(header, naxis=2)
    except Exception as exc:
        return {"valid": False, "reason": f"wcs_parse_error:{exc}", "pixel_scale_arcsec": None, "target_xy": None, "target_in_bounds": None}

    if not wcs.has_celestial:
        return {"valid": False, "reason": "no_celestial_wcs", "pixel_scale_arcsec": None, "target_xy": None, "target_in_bounds": None}

    try:
        scales = proj_plane_pixel_scales(wcs) * 3600.0
        scale_as = float(np.mean(scales))
        if not (np.all(np.isfinite(scales)) and scale_as > 0.0):
            return {"valid": False, "reason": "non_finite_pixel_scale", "pixel_scale_arcsec": None, "target_xy": None, "target_in_bounds": None}
        # Reject absurdly anisotropic WCS
        if max(scales) / min(scales) > 1.5:
            return {"valid": False, "reason": f"anisotropic_scale:{scales[0]:.3f}/{scales[1]:.3f}", "pixel_scale_arcsec": scale_as, "target_xy": None, "target_in_bounds": None}
    except Exception as exc:
        return {"valid": False, "reason": f"pixel_scale_error:{exc}", "pixel_scale_arcsec": None, "target_xy": None, "target_in_bounds": None}

    if expected_scale_arcsec is not None and expected_scale_arcsec > 0:
        ratio = scale_as / float(expected_scale_arcsec)
        if ratio < 0.5 or ratio > 2.0:
            return {
                "valid": False,
                "reason": f"scale_out_of_bounds:got={scale_as:.4f},expected={expected_scale_arcsec:.4f}",
                "pixel_scale_arcsec": scale_as,
                "target_xy": None,
                "target_in_bounds": None,
            }

    # Check invertibility at image center
    try:
        cx, cy = nx / 2.0, ny / 2.0
        ra_c, dec_c = wcs.wcs_pix2world(cx, cy, 0)
        if not (np.isfinite(ra_c) and np.isfinite(dec_c)):
            return {"valid": False, "reason": "non_finite_center_sky", "pixel_scale_arcsec": scale_as, "target_xy": None, "target_in_bounds": None}
        rx, ry = wcs.wcs_world2pix(ra_c, dec_c, 0)
        if not (np.isfinite(rx) and np.isfinite(ry)) or math.hypot(float(rx) - cx, float(ry) - cy) > 2.0:
            return {"valid": False, "reason": "non_invertible_wcs", "pixel_scale_arcsec": scale_as, "target_xy": None, "target_in_bounds": None}
    except Exception as exc:
        return {"valid": False, "reason": f"wcs_roundtrip_error:{exc}", "pixel_scale_arcsec": scale_as, "target_xy": None, "target_in_bounds": None}

    target_xy = None
    in_bounds = None
    if target_ra is not None and target_dec is not None:
        try:
            tx, ty = wcs.wcs_world2pix(target_ra, target_dec, 0)
            tx, ty = float(tx), float(ty)
            if math.isfinite(tx) and math.isfinite(ty):
                target_xy = (tx, ty)
                in_bounds = (0.0 <= tx < nx) and (0.0 <= ty < ny)
        except Exception:
            pass

    return {
        "valid": True,
        "reason": "ok",
        "pixel_scale_arcsec": scale_as,
        "target_xy": target_xy,
        "target_in_bounds": in_bounds,
    }


def build_astap_command(
    astap_bin: str,
    work_fits: str | Path,
    db_dir: str | Path | None,
    fov_deg: float | None,
    search_radius_deg: float = 2.0,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    downsample: int | None = None,
) -> list[str]:
    """Build ASTAP CLI command list."""
    cmd = [str(astap_bin), "-f", str(work_fits)]
    if db_dir:
        cmd += ["-d", str(db_dir)]
    cmd += ["-r", f"{float(search_radius_deg):.2f}"]
    if fov_deg is not None and fov_deg > 0:
        cmd += ["-fov", f"{float(fov_deg):.4f}"]
    if ra_deg is not None and dec_deg is not None:
        cmd += ["-ra", f"{float(ra_deg) / 15.0:.6f}", "-spd", f"{90.0 + float(dec_deg):.6f}"]
    if downsample is not None and int(downsample) >= 0:
        cmd += ["-z", str(int(downsample))]
    cmd += ["-update"]
    return cmd


def _resolve_executable(bin_cfg: str | None, fallback_name: str) -> str | None:
    if bin_cfg:
        p = Path(bin_cfg).expanduser()
        if p.is_file():
            return str(p)
        found = shutil.which(bin_cfg)
        if found:
            return found
    # Also check sibling bin dir of current Python executable (conda env)
    env_cand = Path(sys.executable).parent / fallback_name
    if env_cand.is_file():
        return str(env_cand)
    return shutil.which(fallback_name)


def _solve_astap(
    input_fits: Path,
    tmp_dir: Path,
    site_cfg: Mapping[str, Any],
    fov_deg: float | None,
    search_radius_deg: float,
    ra_deg: float | None,
    dec_deg: float | None,
    timeout_sec: int,
    downsample: int | None = None,
) -> Path:
    from photpipe.runtime import resolve_astap

    astap_info = resolve_astap(site_cfg)
    astap_bin = str(astap_info["bin_path"]) if astap_info["bin_path"] is not None else None
    if not astap_bin:
        astro_site = site_cfg.get("astrometry") or {}
        raise FileNotFoundError(f"ASTAP binary not found (checked astap_cli/astap, configured={astro_site.get('astap_bin')})")

    db_dir = str(astap_info["db_dir"]) if astap_info["db_dir"] is not None else None
    work_copy = tmp_dir / "astap_work.fits"
    astap_env = os.environ.copy()
    if not (astap_env.get("DISPLAY") or astap_env.get("WAYLAND_DISPLAY")):
        astap_env.setdefault("QT_QPA_PLATFORM", "offscreen")

    z_candidates = (int(downsample),) if downsample is not None else (0, 2, 1)
    last_err = ""
    solved_ok = False
    for z_val in z_candidates:
        shutil.copy2(input_fits, work_copy)
        for ext in (".wcs", ".ini"):
            side = work_copy.with_suffix(ext)
            if side.exists():
                side.unlink()
        cmd = build_astap_command(
            astap_bin=astap_bin,
            work_fits=work_copy,
            db_dir=db_dir,
            fov_deg=fov_deg,
            search_radius_deg=search_radius_deg,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            downsample=z_val,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, env=astap_env)
        if proc.returncode == 0:
            solved_ok = True
            break
        detail = (proc.stderr or proc.stdout or "").strip()[-400:]
        m_glibc = re.search(r"(GLIBC_\d+\.\d+)'?\s+not found", detail)
        if m_glibc:
            raise RuntimeError(
                f"ASTAP skipped: binary incompatible with host glibc ({m_glibc.group(1)} not found); "
                "falling back to next solver"
            )
        last_err = f"ASTAP failed (rc={proc.returncode}, -z {z_val}): {detail}"

    if not solved_ok:
        raise RuntimeError(last_err)

    # If ASTAP wrote a .wcs sidecar instead of updating in place, merge it
    wcs_sidecar = work_copy.with_suffix(".wcs")
    if wcs_sidecar.is_file():
        with fits.open(work_copy, mode="update") as hdul:
            if not WCS(hdul[0].header, naxis=2).has_celestial:
                wcs_hdr = fits.Header.fromtextfile(str(wcs_sidecar))
                hdul[0].header = copy_wcs_cards(wcs_hdr, hdul[0].header)
                hdul.flush()

    return work_copy


def build_solve_field_command(
    solve_field_bin: str,
    input_fits: str | Path,
    out_fits: str | Path,
    tmp_dir: str | Path,
    backend_cfg: str | Path,
    scale_arcsec: float | None = None,
    scale_tolerance: float = 0.15,
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    search_radius_deg: float = 2.0,
    timeout_sec: int = 180,
    downsample: int | None = None,
    tweak_order: int | None = None,
    max_objs: int | None = 200,
    depth: str | None = "10,20,30,40,60,80",
) -> list[str]:
    """Build local Astrometry.net `solve-field` command list."""
    cmd = [
        str(solve_field_bin),
        "--backend-config", str(backend_cfg),
        "--no-plots",
        "--overwrite",
        "--dir", str(tmp_dir),
        "--new-fits", str(out_fits),
        "--cpulimit", str(int(timeout_sec)),
    ]
    if max_objs is not None and int(max_objs) > 0:
        cmd += ["--objs", str(int(max_objs))]
    if depth:
        cmd += ["--depth", str(depth)]
    if downsample is not None and int(downsample) > 0:
        cmd += ["--downsample", str(int(downsample))]
    if tweak_order is not None and int(tweak_order) >= 1:
        cmd += ["--tweak-order", str(int(tweak_order))]
    if scale_arcsec is not None and scale_arcsec > 0:
        low = float(scale_arcsec) * (1.0 - float(scale_tolerance))
        high = float(scale_arcsec) * (1.0 + float(scale_tolerance))
        cmd += ["--scale-units", "arcsecperpix", "--scale-low", f"{low:.4f}", "--scale-high", f"{high:.4f}"]
    if ra_deg is not None and dec_deg is not None:
        cmd += ["--ra", f"{float(ra_deg):.6f}", "--dec", f"{float(dec_deg):.6f}", "--radius", f"{float(search_radius_deg):.2f}"]
    cmd.append(str(input_fits))
    return cmd


def _solve_astrometry_local(
    input_fits: Path,
    tmp_dir: Path,
    site_cfg: Mapping[str, Any],
    scale_arcsec: float | None,
    scale_tolerance: float,
    search_radius_deg: float,
    ra_deg: float | None,
    dec_deg: float | None,
    timeout_sec: int,
    downsample: int | None = None,
    tweak_order: int | None = None,
    max_objs: int | None = 200,
    depth: str | None = "10,20,30,40,60,80",
) -> Path:
    from photpipe.runtime import build_solve_field_env, resolve_binary, resolve_data_dir

    astro_site = site_cfg.get("astrometry") or {}
    sf_path = resolve_binary(
        "solve-field",
        configured=astro_site.get("solve_field_bin"),
        env_role="astro",
        cfg=site_cfg,
    )
    sf_bin = str(sf_path) if sf_path is not None else None
    if not sf_bin:
        raise FileNotFoundError(f"solve-field binary not found: {astro_site.get('solve_field_bin')}")

    index_dir = resolve_data_dir("astrometry_indices", site_cfg)
    if not index_dir or not Path(index_dir).is_dir():
        raise FileNotFoundError(f"Astrometry.net index directory not found: {astro_site.get('astrometry_index_dir')}")

    cfg_path = tmp_dir / "astrometry.cfg"
    cfg_path.write_text(f"inparallel\nadd_path {Path(index_dir).resolve()}\nautoindex\n", encoding="utf-8")

    work_in = tmp_dir / "sf_input.fits"
    sf_out = tmp_dir / "sf_solved.fits"
    shutil.copy2(input_fits, work_in)

    import time

    sf_env = build_solve_field_env(sf_bin)
    idx_count = len(list(Path(index_dir).glob("index-*.fits")))
    t0 = time.monotonic()

    def _run_once(radius_deg: float, cpu_budget: int) -> tuple[subprocess.CompletedProcess[str], str]:
        cmd = build_solve_field_command(
            solve_field_bin=sf_bin,
            input_fits=work_in,
            out_fits=sf_out,
            tmp_dir=tmp_dir,
            backend_cfg=cfg_path,
            scale_arcsec=scale_arcsec,
            scale_tolerance=scale_tolerance,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            search_radius_deg=radius_deg,
            timeout_sec=cpu_budget,
            downsample=downsample,
            tweak_order=tweak_order,
            max_objs=max_objs,
            depth=depth,
        )
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=cpu_budget + 30, env=sf_env)
        comb = ((p.stderr or "") + "\n" + (p.stdout or "")).strip()
        return p, comb

    eff_radius = float(search_radius_deg)
    proc, combined = _run_once(eff_radius, int(timeout_sec))

    # Single wider-radius retry (5.0 deg) on clean "Did not solve" when budget remains
    if (
        (proc.returncode != 0 or not sf_out.is_file())
        and ra_deg is not None
        and dec_deg is not None
        and eff_radius <= 2.0
        and idx_count > 0
        and "Did not solve" in combined
        and "CPU time limit reached" not in combined
    ):
        rem_sec = int(timeout_sec - (time.monotonic() - t0))
        if rem_sec >= 15:
            eff_radius = 5.0
            print(
                f"[Stage 4] INFO: solve-field did not solve within {search_radius_deg:.1f} deg; "
                f"retrying once with wider {eff_radius:.1f} deg radius (remaining cpulimit={rem_sec}s)..."
            )
            proc, combined = _run_once(eff_radius, rem_sec)

    if proc.returncode != 0 or not sf_out.is_file():
        detail = combined[-400:]
        hints: list[str] = []
        if idx_count == 0:
            hints.append(f"0 index-*.fits files in {index_dir}")
        else:
            hints.append(f"indices={idx_count}")
        m_src = re.search(r"found\s+(\d+)\s+sources", combined)
        if m_src:
            hints.append(f"sources={m_src.group(1)}")
        hints.append(f"radius={eff_radius:.2f}deg")
        if scale_arcsec is not None and scale_arcsec > 0:
            low = float(scale_arcsec) * (1.0 - float(scale_tolerance))
            high = float(scale_arcsec) * (1.0 + float(scale_tolerance))
            hints.append(f"scale={low:.3f}-{high:.3f}\"/px")
        if "CPU time limit reached" in combined:
            hints.append("hint: increase plate_solve.timeout_sec, lower plate_solve.max_objs, or verify RA/Dec seed & FOV index tiles")
        raise RuntimeError(f"solve-field failed (rc={proc.returncode}; {', '.join(hints)}): {detail}")

    # Copy WCS cards back onto a pristine copy of input_fits to preserve all Stage 3 headers
    merged_out = tmp_dir / "sf_merged.fits"
    with fits.open(input_fits) as h_in, fits.open(sf_out) as h_wcs:
        merged_hdr = copy_wcs_cards(h_wcs[0].header, h_in[0].header)
        fits.PrimaryHDU(data=h_in[0].data, header=merged_hdr).writeto(merged_out, overwrite=True)
    return merged_out


def _solve_ref_image(
    input_fits: Path,
    tmp_dir: Path,
    ref_image_path: str | Path | None,
) -> Path:
    if not ref_image_path:
        raise ValueError("plate_solve.astrometry_ref_image is not configured.")
    ref_p = Path(ref_image_path).expanduser().resolve()
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference WCS image not found: {ref_p}")

    with fits.open(input_fits) as h_in, fits.open(ref_p) as h_ref:
        in_shape = np.squeeze(h_in[0].data).shape
        ref_shape = np.squeeze(h_ref[0].data).shape if h_ref[0].data is not None else (
            int(h_ref[0].header.get("NAXIS2", -1)),
            int(h_ref[0].header.get("NAXIS1", -1)),
        )
        if in_shape != ref_shape:
            raise ValueError(f"ref_image shape mismatch: input={in_shape}, ref={ref_shape}")
        if not WCS(h_ref[0].header, naxis=2).has_celestial:
            raise ValueError(f"Reference image has no valid celestial WCS: {ref_p}")
        merged_hdr = copy_wcs_cards(h_ref[0].header, h_in[0].header)
        out_p = tmp_dir / "ref_merged.fits"
        fits.PrimaryHDU(data=h_in[0].data, header=merged_hdr).writeto(out_p, overwrite=True)
    return out_p


def _redact_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return str(text).replace(str(secret), "[REDACTED]")


def _extract_online_sources(
    input_fits: Path,
    max_objs: int = 150,
    border_margin: int = 8,
    fwhm: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Extract sorted 1-based `(x, y)` star coordinates locally for `solve_from_source_list`.

    Version-safe across `photutils` 2.x (`xcentroid`/`ycentroid`) and 3.x (`x_centroid`/`y_centroid`).
    Never falls back to uploading raw FITS images.
    """
    from astropy.stats import sigma_clipped_stats
    try:
        from photutils.detection import DAOStarFinder
    except ImportError as exc:
        raise ImportError("photutils is required for online source-list plate solving.") from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(str(input_fits), ignore_missing_end=True) as hdul:
            if hdul[0].data is None:
                raise ValueError(f"Input FITS has no image data: {input_fits}")
            hdr = hdul[0].header
            for card in hdr.cards:
                try:
                    card.verify("silentfix")
                except Exception:
                    pass
            raw = np.squeeze(hdul[0].data)

    if raw.ndim != 2 or raw.size == 0:
        raise ValueError(f"Expected non-empty 2-D FITS image for online solve, got shape={raw.shape}")

    data = np.asarray(raw, dtype=np.float64)
    img_h, img_w = int(data.shape[0]), int(data.shape[1])
    bad_mask = ~np.isfinite(data)
    if bool(np.all(bad_mask)):
        raise ValueError(f"Input FITS image is all-NaN/non-finite: {input_fits}")

    _, bkg_med, bkg_std = sigma_clipped_stats(data, mask=bad_mask, sigma=3.0, maxiters=5)
    if not (np.isfinite(bkg_med) and np.isfinite(bkg_std)) or bkg_std <= 0.0:
        raise RuntimeError("Insufficient stars detected for online plate solve (flat/invalid sky background).")

    sub = np.where(bad_mask, 0.0, data - float(bkg_med))
    fwhm_eff = max(1.5, float(fwhm))
    dao_params = inspect.signature(DAOStarFinder.__init__).parameters
    extra_dao: dict[str, Any] = {}
    if "exclude_border" in dao_params:
        extra_dao["exclude_border"] = True
    if "min_separation" in dao_params:
        extra_dao["min_separation"] = 2.5 * fwhm_eff

    margin = min(int(border_margin), max(0, min(img_w, img_h) // 8))

    def _find_and_filter(nsigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        finder = DAOStarFinder(threshold=float(nsigma) * float(bkg_std), fwhm=fwhm_eff, **extra_dao)
        tbl = finder(sub, mask=bad_mask) if "mask" in inspect.signature(finder.__call__).parameters else finder(sub)
        if tbl is None or len(tbl) == 0:
            return np.array([]), np.array([]), np.array([])

        cols = set(tbl.colnames)
        x_col = "xcentroid" if "xcentroid" in cols else ("x_centroid" if "x_centroid" in cols else None)
        y_col = "ycentroid" if "ycentroid" in cols else ("y_centroid" if "y_centroid" in cols else None)
        if x_col is None or y_col is None or "flux" not in cols:
            raise RuntimeError(f"Unexpected DAOStarFinder table columns: {sorted(cols)}")

        xv = np.asarray(tbl[x_col], dtype=np.float64)
        yv = np.asarray(tbl[y_col], dtype=np.float64)
        fv = np.asarray(tbl["flux"], dtype=np.float64)

        keep = (
            np.isfinite(xv)
            & np.isfinite(yv)
            & np.isfinite(fv)
            & (fv > 0.0)
            & (xv >= margin)
            & (xv <= (img_w - 1 - margin))
            & (yv >= margin)
            & (yv <= (img_h - 1 - margin))
        )

        # Mild sharpness / roundness filter if columns exist and >= 4 stars survive
        morph = keep.copy()
        if "sharpness" in cols:
            sh = np.asarray(tbl["sharpness"], dtype=np.float64)
            morph &= np.isfinite(sh) & (sh >= 0.15) & (sh <= 1.2)
        for rcol in ("roundness1", "roundness2"):
            if rcol in cols:
                rv = np.asarray(tbl[rcol], dtype=np.float64)
                morph &= np.isfinite(rv) & (np.abs(rv) <= 1.5)
        if int(np.sum(morph)) >= 4:
            keep = morph

        return xv[keep], yv[keep], fv[keep]

    xs, ys, fluxes = _find_and_filter(5.0)
    if xs.size < 6:
        xs3, ys3, fluxes3 = _find_and_filter(3.0)
        if xs3.size > xs.size:
            xs, ys, fluxes = xs3, ys3, fluxes3

    if xs.size < 4:
        raise RuntimeError(
            f"Insufficient stars detected for online plate solve (found {int(xs.size)}, need >= 4)."
        )

    order = np.argsort(fluxes)[::-1]
    cap = max(4, int(max_objs)) if max_objs is not None else 150
    order = order[:cap]
    # Convert 0-based NumPy centroids -> 1-based FITS pixel coordinates
    return xs[order] + 1.0, ys[order] + 1.0, img_w, img_h


def _is_permanent_auth_error(exc: Exception) -> bool:
    if isinstance(exc, ImportError):
        return True
    msg = (repr(exc) + " " + str(exc)).lower()
    return any(tok in msg for tok in (
        "401", "403", "unauthorized", "forbidden", "invalid api key",
        "bad apikey", "login failed", "apikey is required", "not authorized",
    ))


def _is_transient_network_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, OSError)):
        return True
    cls_name = type(exc).__name__.lower()
    msg = (repr(exc) + " " + str(exc)).lower()
    return any(tok in cls_name or tok in msg for tok in (
        "remotedisconnected", "chunkedencodingerror", "protocolerror",
        "readtimeout", "connecttimeout", "connectionerror", "connectionreset",
        "429", "502", "503", "504", "bad gateway", "service unavailable", "gateway timeout",
    ))


def _unwrap_online_result(raw_res: Any) -> tuple[Any, Any]:
    if isinstance(raw_res, tuple) and len(raw_res) == 2:
        return raw_res[0], raw_res[1]
    return raw_res, None


def _solve_astrometry_online(
    input_fits: Path,
    tmp_dir: Path,
    site_cfg: Mapping[str, Any],
    scale_arcsec: float | None,
    scale_tolerance: float,
    ra_deg: float | None,
    dec_deg: float | None,
    search_radius_deg: float,
    timeout_sec: int,
    max_objs: int | None = 150,
    fwhm: float = 3.0,
) -> Path | None:
    from astropy import log as astropy_log
    from photpipe.runtime import resolve_astrometry_api_key

    api_key, key_source = resolve_astrometry_api_key()
    if not api_key:
        print(
            "[Stage 4] INFO: Astrometry.net online fallback skipped "
            "(no API key configured; run 'photpipe configure-astrometry-key' to enable)."
        )
        return None

    prev_level = astropy_log.level
    try:
        astropy_log.setLevel("ERROR")
        try:
            from astroquery.astrometry_net import AstrometryNet
        except ImportError as exc:
            raise ImportError("astroquery.astrometry_net is not installed.") from exc
    finally:
        astropy_log.setLevel(prev_level)

    x_1based, y_1based, img_w, img_h = _extract_online_sources(
        input_fits,
        max_objs=int(max_objs) if max_objs is not None else 150,
        fwhm=fwhm,
    )

    print(
        f"[Stage 4] INFO: Submitting source list ({len(x_1based)} stars) to nova.astrometry.net "
        f"(key source={key_source}, publicly_visible='n'; note that job logs "
        "including solved RA/Dec remain accessible to anyone who knows the job ID)."
    )

    solve_timeout = max(10, int(timeout_sec))
    http_timeout = min(solve_timeout, 60)

    base_kwargs: dict[str, Any] = {"publicly_visible": "n"}
    if scale_arcsec is not None and math.isfinite(float(scale_arcsec)) and float(scale_arcsec) > 0:
        tol = max(0.01, min(0.95, float(scale_tolerance)))
        s_lo = float(scale_arcsec) * (1.0 - tol)
        s_hi = float(scale_arcsec) * (1.0 + tol)
        if s_lo > 0 and s_lo < s_hi:
            base_kwargs["scale_units"] = "arcsecperpix"
            base_kwargs["scale_type"] = "ul"
            base_kwargs["scale_lower"] = s_lo
            base_kwargs["scale_upper"] = s_hi

    has_radec_seed = False
    if ra_deg is not None and dec_deg is not None:
        ra_f, dec_f = float(ra_deg), float(dec_deg)
        rad_f = float(search_radius_deg)
        if math.isfinite(ra_f) and math.isfinite(dec_f) and -90.0 <= dec_f <= 90.0 and math.isfinite(rad_f) and rad_f > 0:
            base_kwargs["center_ra"] = ra_f % 360.0
            base_kwargs["center_dec"] = dec_f
            base_kwargs["radius"] = rad_f
            has_radec_seed = True

    base_kwargs = {k: v for k, v in base_kwargs.items() if v is not None}

    def _new_client() -> Any:
        client = AstrometryNet()
        client.api_key = api_key
        if hasattr(client, "TIMEOUT"):
            try:
                client.TIMEOUT = http_timeout
            except Exception:
                pass
        return client

    def _submit_with_retries(run_kwargs: dict[str, Any]) -> Any:
        backoffs = (3.0, 8.0)
        for attempt_idx in range(3):
            ast = _new_client()
            sig_params = inspect.signature(ast.solve_from_source_list).parameters
            call_kw = dict(run_kwargs)
            call_kw["solve_timeout"] = solve_timeout
            if "verbose" in sig_params:
                call_kw["verbose"] = False
            if "return_submission_id" in sig_params:
                call_kw["return_submission_id"] = True
            try:
                raw_res = ast.solve_from_source_list(
                    x_1based, y_1based, img_w, img_h, **call_kw
                )
                hdr_out, _ = _unwrap_online_result(raw_res)
                return hdr_out
            except TimeoutError as exc:
                sub_id = exc.args[1] if len(exc.args) >= 2 and exc.args[1] is not None else None
                if sub_id is not None and hasattr(ast, "monitor_submission"):
                    print(
                        f"[Stage 4] INFO: nova.astrometry.net polling timed out on submission {sub_id}; "
                        "resuming once via monitor_submission without re-submitting..."
                    )
                    mon_ast = _new_client()
                    mon_params = inspect.signature(mon_ast.monitor_submission).parameters
                    mon_kw: dict[str, Any] = {"solve_timeout": min(solve_timeout, 120)}
                    if "verbose" in mon_params:
                        mon_kw["verbose"] = False
                    if "return_submission_id" in mon_params:
                        mon_kw["return_submission_id"] = True
                    try:
                        mon_res = mon_ast.monitor_submission(sub_id, **mon_kw)
                        hdr_mon, _ = _unwrap_online_result(mon_res)
                        return hdr_mon
                    except TimeoutError as exc2:
                        raise TimeoutError(
                            f"Astrometry.net online solve timed out while resuming submission {sub_id}."
                        ) from exc2
                raise TimeoutError(
                    f"Astrometry.net online solve timed out after {solve_timeout}s."
                ) from exc
            except Exception as exc:
                safe_msg = _redact_secret(str(exc), api_key)
                if _is_permanent_auth_error(exc):
                    raise RuntimeError(
                        f"Astrometry.net online authentication/API error ({type(exc).__name__}): {safe_msg}"
                    ) from None
                if _is_transient_network_error(exc) and attempt_idx < len(backoffs):
                    delay = backoffs[attempt_idx]
                    print(
                        f"[Stage 4] INFO: Transient nova.astrometry.net error "
                        f"({type(exc).__name__}: {safe_msg}); retrying in {delay:.0f}s "
                        f"(attempt {attempt_idx + 2}/3)..."
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"Astrometry.net online solve failed ({type(exc).__name__}): {safe_msg}"
                ) from None
        return None

    wcs_hdr = _submit_with_retries(base_kwargs)

    # Clean empty result with tight radius (< 5 deg) -> widen radius once (keeping scale bounds)
    is_empty = (not isinstance(wcs_hdr, fits.Header)) or len(wcs_hdr) == 0
    if is_empty and has_radec_seed and float(base_kwargs["radius"]) < 5.0:
        wider_rad = max(float(base_kwargs["radius"]) * 2.0, 5.0)
        print(
            f"[Stage 4] INFO: nova.astrometry.net returned no solution within {base_kwargs['radius']:.1f} deg; "
            f"retrying once with wider {wider_rad:.1f} deg radius..."
        )
        wider_kwargs = dict(base_kwargs)
        wider_kwargs["radius"] = wider_rad
        wcs_hdr = _submit_with_retries(wider_kwargs)

    if not isinstance(wcs_hdr, fits.Header) or len(wcs_hdr) == 0:
        raise RuntimeError("Astrometry.net online API returned no WCS solution.")

    out_p = tmp_dir / "online_merged.fits"
    with fits.open(str(input_fits), ignore_missing_end=True) as h_in:
        merged_hdr = copy_wcs_cards(wcs_hdr, h_in[0].header)
        if not WCS(merged_hdr, naxis=2).has_celestial:
            raise RuntimeError("Astrometry.net online API returned a non-celestial WCS header.")
        fits.PrimaryHDU(data=h_in[0].data, header=merged_hdr).writeto(
            str(out_p), overwrite=True, output_verify="silentfix"
        )
    return out_p


def plate_solve_image(
    input_fits: str | Path,
    output_fits: str | Path,
    run_cfg: Mapping[str, Any],
    site_cfg: Mapping[str, Any],
    instrument_cfg: Mapping[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Plate-solve input_fits into output_fits using configured solver + fallback chain."""
    in_p = Path(input_fits).expanduser().resolve()
    out_p = Path(output_fits).expanduser().resolve()
    if not in_p.is_file():
        raise FileNotFoundError(f"Input stacked FITS not found: {in_p}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_p.parent / "solver_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with fits.open(in_p) as hdul:
        in_shape = np.squeeze(hdul[0].data).shape
        in_hdr = hdul[0].header.copy()

    scale_as, fov_deg = compute_scale_and_fov(in_shape, instrument_cfg)
    ra_seed, dec_seed, seed_src = parse_seed_coords(run_cfg, instrument_cfg, in_hdr)
    if seed_src == "target_config" and not _header_has_usable_radec(in_hdr, instrument_cfg):
        print(
            "[Stage 4] WARNING: FITS header has no usable RA/Dec coordinates; "
            "relying solely on run_config.yaml target seed."
        )

    # Skip solving if input already has valid celestial WCS (unless force=True)
    if not force:
        existing_check = verify_wcs(in_hdr, in_shape, expected_scale_arcsec=scale_as, target_ra=ra_seed, target_dec=dec_seed)
        if existing_check["valid"]:
            shutil.copy2(in_p, out_p)
            with fits.open(out_p, mode="update") as hdul:
                hdul[0].header["WCS_SOLV"] = ("EXISTING", "WCS already present and verified")
                stamp_instrument_headers(hdul[0].header, instrument_cfg, filter_band=run_cfg.get("filter"))
                hdul.flush()
            return {
                "solved": True,
                "solver": "existing",
                "output_fits": str(out_p),
                "verification": existing_check,
                "attempts": [],
            }

    ps_cfg = run_cfg.get("plate_solve") or {}
    queue = build_solver_queue(
        solver=str(ps_cfg.get("solver", "auto")),
        fallback_order=ps_cfg.get("fallback_order"),
        strict=bool(ps_cfg.get("strict", False)),
    )
    search_rad = float(ps_cfg.get("search_radius_deg", 2.0))
    scale_tol = float(ps_cfg.get("scale_tolerance", 0.15))
    timeout_sec = int(ps_cfg.get("timeout_sec", 180))
    downsample = ps_cfg.get("downsample")
    tweak_order = ps_cfg.get("tweak_order")
    max_objs = ps_cfg.get("max_objs", 200)
    depth = ps_cfg.get("depth", "10,20,30,40,60,80")
    ref_img = ps_cfg.get("astrometry_ref_image")

    attempts: list[dict[str, str]] = []
    for solver_name in queue:
        try:
            if solver_name == "astap":
                cand_fits = _solve_astap(
                    in_p, tmp_dir, site_cfg, fov_deg, search_rad, ra_seed, dec_seed, timeout_sec,
                    downsample=int(downsample) if downsample is not None else None,
                )
            elif solver_name == "astrometry_local":
                cand_fits = _solve_astrometry_local(
                    in_p, tmp_dir, site_cfg, scale_as, scale_tol, search_rad, ra_seed, dec_seed, timeout_sec,
                    downsample=int(downsample) if downsample is not None else None,
                    tweak_order=int(tweak_order) if tweak_order is not None else None,
                    max_objs=int(max_objs) if max_objs is not None else None,
                    depth=str(depth) if depth else None,
                )
            elif solver_name == "ref_image":
                cand_fits = _solve_ref_image(in_p, tmp_dir, ref_img)
            elif solver_name == "astrometry_online":
                cand_fits = _solve_astrometry_online(
                    in_p, tmp_dir, site_cfg, scale_as, scale_tol, ra_seed, dec_seed, search_rad, timeout_sec,
                    max_objs=int(max_objs) if max_objs is not None else 150,
                )
                if cand_fits is None:
                    attempts.append({"solver": solver_name, "status": "skipped", "detail": "no API key configured"})
                    continue
            else:
                raise ValueError(f"Unsupported solver: {solver_name}")

            with fits.open(cand_fits) as h_cand:
                cand_hdr = h_cand[0].header.copy()
                cand_data = h_cand[0].data

            ver = verify_wcs(cand_hdr, in_shape, expected_scale_arcsec=scale_as, target_ra=ra_seed, target_dec=dec_seed)
            if not ver["valid"]:
                raise RuntimeError(f"WCS verification failed: {ver['reason']}")

            cand_hdr["WCS_SOLV"] = (solver_name.upper(), "Plate solver used by photpipe Stage 4")
            stamp_instrument_headers(cand_hdr, instrument_cfg, filter_band=run_cfg.get("filter"))
            cand_hdr["HISTORY"] = (
                f"Plate-solved via {solver_name} (seed={seed_src}, scale={ver['pixel_scale_arcsec']:.4f}\"/px)"
            )
            fits.PrimaryHDU(data=cand_data, header=cand_hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
            attempts.append({"solver": solver_name, "status": "ok", "detail": f"scale={ver['pixel_scale_arcsec']:.4f}\"/px"})
            return {
                "solved": True,
                "solver": solver_name,
                "output_fits": str(out_p),
                "verification": ver,
                "attempts": attempts,
            }
        except Exception as exc:
            attempts.append({"solver": solver_name, "status": "failed", "detail": str(exc)})

    summary = "; ".join(f"{a['solver']}: {a['detail']}" for a in attempts)
    raise RuntimeError(f"All plate solvers failed ({len(attempts)} attempted): {summary}")
