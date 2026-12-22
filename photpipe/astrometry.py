"""Plate-solving engine for Stage 4 (ASTAP, local Astrometry.net, ref_image, online API).

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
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

    print(
        f"[Stage 4] INFO: Submitting source list to nova.astrometry.net "
        f"(key source={key_source}, publicly_visible='n'; note that job logs "
        "including solved RA/Dec remain accessible to anyone who knows the job ID)."
    )

    ast = AstrometryNet()
    ast.api_key = api_key
    kwargs: dict[str, Any] = {
        "solve_timeout": int(timeout_sec),
        "force_image_upload": False,
        "publicly_visible": "n",
    }
    if scale_arcsec is not None and scale_arcsec > 0:
        kwargs["scale_units"] = "arcsecperpix"
        kwargs["scale_type"] = "ul"
        kwargs["scale_lower"] = float(scale_arcsec) * (1.0 - float(scale_tolerance))
        kwargs["scale_upper"] = float(scale_arcsec) * (1.0 + float(scale_tolerance))
    if ra_deg is not None and dec_deg is not None:
        kwargs["center_ra"] = float(ra_deg)
        kwargs["center_dec"] = float(dec_deg)
        kwargs["radius"] = float(search_radius_deg)

    import time

    wcs_hdr = None
    for attempt_idx in range(2):
        try:
            wcs_hdr = ast.solve_from_image(str(input_fits), **kwargs)
            break
        except TimeoutError as exc:
            raise TimeoutError(f"Astrometry.net online solve timed out after {int(timeout_sec)}s.") from exc
        except Exception as exc:
            is_transient = isinstance(exc, (ConnectionError, OSError)) or "RemoteDisconnected" in repr(exc)
            if is_transient and attempt_idx == 0:
                print("[Stage 4] INFO: Transient nova.astrometry.net connection reset; retrying once after 2s...")
                time.sleep(2.0)
                continue
            raise

    if not isinstance(wcs_hdr, fits.Header) or len(wcs_hdr) == 0:
        raise RuntimeError("Astrometry.net online API returned no WCS solution.")

    out_p = tmp_dir / "online_merged.fits"
    with fits.open(input_fits) as h_in:
        merged_hdr = copy_wcs_cards(wcs_hdr, h_in[0].header)
        fits.PrimaryHDU(data=h_in[0].data, header=merged_hdr).writeto(out_p, overwrite=True)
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
                cand_fits = _solve_astrometry_online(in_p, tmp_dir, site_cfg, scale_as, scale_tol, ra_seed, dec_seed, search_rad, timeout_sec)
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
