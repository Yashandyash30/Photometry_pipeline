"""Automatic FITS frame classifier for mixed raw-night folders.

Uses only stdlib + numpy + astropy + pyyaml + photpipe.config (no CLI deps)
so both `astro_photometry` and `pyraf` environments can import it directly.
"""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

from photpipe.config import (
    DEFAULT_HEADER_MAP,
    normalize_filter_name,
)

FITS_EXTENSIONS = (".fits", ".fit", ".fts")

_BIAS_TOKENS = ("bias", "biases", "bais", "biass", "zero", "zeros")
_FLAT_TOKENS = ("flat", "flats", "falt", "skyflat", "domeflat", "twilight", "dflat", "sflat")


def _verify_header_silent(header: Any) -> None:
    """Fix non-standard FITS header cards (e.g. unquoted string values) in place."""
    cards = getattr(header, "cards", None)
    if cards is not None:
        for card in cards:
            try:
                card.verify("silentfix")
            except Exception:
                pass


def _first_header_val(header: Mapping[str, Any], keys: list[str]) -> Any:
    for k in keys:
        if k in header:
            try:
                val = header[k]
            except Exception:
                _verify_header_silent(header)
                try:
                    val = header[k]
                except Exception:
                    continue
            if val is not None and str(val).strip() != "":
                return val
    return None


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_skycoord(ra_val: Any, dec_val: Any) -> SkyCoord | None:
    if ra_val is None or dec_val is None:
        return None
    try:
        if isinstance(ra_val, (int, float)) and isinstance(dec_val, (int, float)):
            return SkyCoord(float(ra_val) * u.deg, float(dec_val) * u.deg)
        ra_s = str(ra_val).strip()
        dec_s = str(dec_val).strip()
        try:
            return SkyCoord(float(ra_s) * u.deg, float(dec_s) * u.deg)
        except ValueError:
            return SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg))
    except Exception:
        return None


def _matches_any_pattern(text: str, patterns: list[str]) -> str | None:
    low = text.lower()
    for pat in patterns:
        p = str(pat).strip().lower()
        if not p:
            continue
        # Match as token or substring bounded by non-alphanumeric chars (or whole word)
        if re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", low):
            return pat
    return None


def _infer_filter_from_filename(name: str, instrument_cfg: Mapping[str, Any] | None) -> str | None:
    stem = Path(name).stem
    # Split on underscores, hyphens, spaces, dots
    tokens = [t for t in re.split(r"[_\-\s.]+", stem) if t]
    for tok in tokens:
        # Avoid confusing prefixes like 'fb', 'cfb', 'al', 'b' with filter 'B' unless exact canonical
        if tok.lower() in (
            "bias", "biases", "bais", "biass", "zero", "zeros",
            "flat", "flats", "falt", "skyflat", "domeflat", "twilight", "dflat", "sflat",
            "science", "sci", "obj", "dark",
        ):
            continue
        if len(tok) == 1 and tok in ("u", "g", "r", "i", "z", "B", "V", "R", "I"):
            return tok
        # Check aliases like SDSS-r or Bessell-V if single token
        cand = normalize_filter_name(tok, instrument_cfg)
        if cand is not None and len(tok) <= 12 and not tok.isdigit():
            # Reject arbitrary words that happen to end in a filter letter
            if tok.lower() in ("u'", "g'", "r'", "i'", "z'", "sdssu", "sdssg", "sdssr", "sdssi", "sdssz"):
                return cand
            if tok in (instrument_cfg or {}).get("filter_aliases", {}):
                return cand
    return None


def _is_bias_frame(imagetyp: str, filename: str, exptime: float | None) -> bool:
    low_t = imagetyp.lower()
    low_f = filename.lower()
    if any(tok in low_t for tok in _BIAS_TOKENS):
        return True
    if _matches_any_pattern(low_f, list(_BIAS_TOKENS)) is not None:
        return True
    if exptime is not None and exptime == 0.0 and not any(tok in low_t for tok in _FLAT_TOKENS):
        if _matches_any_pattern(low_f, list(_FLAT_TOKENS)) is None:
            return True
    return False


def _is_flat_frame(imagetyp: str, filename: str) -> bool:
    low_t = imagetyp.lower()
    low_f = filename.lower()
    if any(tok in low_t for tok in _FLAT_TOKENS):
        return True
    if _matches_any_pattern(low_f, list(_FLAT_TOKENS)) is not None:
        return True
    return False


def classify_raw_directory(
    raw_dir: str | Path,
    run_cfg: Mapping[str, Any],
    instrument_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Scan raw_dir and classify FITS files into bias, flats, science, and excluded.

    Priority order:
      1. Excluded (exclude_patterns, corrupt/unreadable, EXPTIME<=0 on non-bias, shape mismatch)
      2. Bias (grouped by shape "HxW")
      3. Flats (grouped by canonical filter; median ADU linear-range check)
      4. Science (grouped by canonical filter; optional OBJECT / RA-Dec target filter)
    """
    raw_path = Path(raw_dir).expanduser().resolve()
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {raw_path}")

    cls_cfg = run_cfg.get("classifier") or {}
    target_cfg = run_cfg.get("target") or {}
    hmap = instrument_cfg.get("header_map") or DEFAULT_HEADER_MAP
    det_cfg = instrument_cfg.get("detector") or {}

    exclude_patterns = list(cls_cfg.get("exclude_patterns") or [
        "test", "focus", "pointing", "acq", "trial", "junk", "bad"
    ])
    flat_min_adu = float(cls_cfg.get("flat_min_adu", 2000.0))
    flat_max_frac = float(cls_cfg.get("flat_max_adu_frac", 0.80))
    sat_adu = float(
        (run_cfg.get("instrument") or {}).get("manual_saturation")
        or det_cfg.get("saturation_adu", 65000.0)
    )
    flat_max_adu = flat_max_frac * sat_adu

    target_obj_sub = cls_cfg.get("target_match_object")
    target_radius_arcmin = cls_cfg.get("target_match_radius_arcmin")
    target_coord = _parse_skycoord(target_cfg.get("ra"), target_cfg.get("dec"))

    fits_files = sorted(
        p for p in raw_path.iterdir()
        if p.is_file() and p.suffix.lower() in FITS_EXTENSIONS
    )

    bias_by_shape: dict[str, list[str]] = {}
    raw_flats: list[dict[str, Any]] = []
    raw_science: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []

    def _exclude(p: Path, reason: str) -> None:
        excluded.append({"path": str(p), "name": p.name, "reason": reason})

    for fp in fits_files:
        # 1a. Filename exclude pattern check
        pat = _matches_any_pattern(fp.stem, exclude_patterns)
        if pat is not None:
            _exclude(fp, f"exclude_pattern:{pat}")
            continue

        # 1b. Read FITS header & data
        try:
            with fits.open(fp, memmap=False) as hdul:
                hdu_data = None
                hdr = hdul[0].header
                _verify_header_silent(hdr)
                if hdul[0].data is not None and hdul[0].data.ndim >= 2:
                    hdu_data = hdul[0].data
                else:
                    for ext in hdul[1:]:
                        if ext.data is not None and ext.data.ndim >= 2:
                            hdu_data = ext.data
                            hdr = hdul[0].header.copy()
                            _verify_header_silent(ext.header)
                            hdr.update(ext.header)
                            break
                if hdu_data is None:
                    _exclude(fp, "no_2d_image_data")
                    continue
                arr = np.squeeze(hdu_data)
                if arr.ndim not in (2, 3):
                    _exclude(fp, f"unsupported_ndim:{arr.ndim}")
                    continue
                ny, nx = (arr.shape[-2], arr.shape[-1])
                shape_key = f"{ny}x{nx}"
                med_adu = float(np.nanmedian(arr))
        except Exception as exc:
            _exclude(fp, f"unreadable_fits:{type(exc).__name__}")
            continue

        imagetyp = str(_first_header_val(hdr, hmap.get("imagetyp", ["IMAGETYP", "OBSTYPE"])) or "").strip()
        obj_name = str(_first_header_val(hdr, hmap.get("object", ["OBJECT"])) or "").strip()
        exptime = _parse_float(_first_header_val(hdr, hmap.get("exptime", ["EXPTIME", "EXPOSURE"])))

        # Header IMAGETYP/OBJECT exclude pattern check
        pat_hdr = _matches_any_pattern(f"{imagetyp} {obj_name}", exclude_patterns)
        if pat_hdr is not None:
            _exclude(fp, f"header_exclude_pattern:{pat_hdr}")
            continue

        # 2. Bias check (before EXPTIME <= 0 check!)
        if _is_bias_frame(imagetyp, fp.name, exptime):
            bias_by_shape.setdefault(shape_key, []).append(str(fp))
            continue

        # 1c. EXPTIME <= 0 on non-bias frames
        if exptime is not None and exptime <= 0.0:
            _exclude(fp, f"non_positive_exptime:{exptime}")
            continue

        # Resolve canonical filter
        raw_flt = _first_header_val(hdr, hmap.get("filter", ["FILTER"]))
        canon_flt = normalize_filter_name(str(raw_flt) if raw_flt is not None else None, instrument_cfg)
        if canon_flt is None:
            canon_flt = _infer_filter_from_filename(fp.name, instrument_cfg)

        # 3. Flats check
        if _is_flat_frame(imagetyp, fp.name):
            if canon_flt is None:
                _exclude(fp, "flat_unknown_filter")
                continue
            if med_adu < flat_min_adu:
                _exclude(fp, f"flat_underexposed:median={med_adu:.1f}<{flat_min_adu:.1f}")
                continue
            if med_adu > flat_max_adu:
                _exclude(fp, f"flat_saturated:median={med_adu:.1f}>{flat_max_adu:.1f}")
                continue
            raw_flats.append({"path": fp, "filter": canon_flt, "shape": shape_key, "median": med_adu})
            continue

        # 4. Science frames
        if canon_flt is None:
            _exclude(fp, "science_unknown_filter")
            continue

        if target_obj_sub:
            check_str = obj_name if obj_name else fp.stem
            if str(target_obj_sub).lower() not in check_str.lower():
                _exclude(fp, f"target_object_mismatch:{check_str}")
                continue

        if target_coord is not None and target_radius_arcmin is not None:
            f_ra = _first_header_val(hdr, hmap.get("ra", ["RA"]))
            f_dec = _first_header_val(hdr, hmap.get("dec", ["DEC"]))
            frame_coord = _parse_skycoord(f_ra, f_dec)
            if frame_coord is not None:
                sep_arcmin = float(target_coord.separation(frame_coord).arcmin)
                if sep_arcmin > float(target_radius_arcmin):
                    _exclude(fp, f"target_coord_mismatch:sep={sep_arcmin:.1f}arcmin")
                    continue

        raw_science.append({"path": fp, "filter": canon_flt, "shape": shape_key})

    # 5. Shape consistency check relative to dominant science shape
    dominant_shape: str | None = None
    if raw_science:
        shape_counts = Counter(item["shape"] for item in raw_science)
        dominant_shape = shape_counts.most_common(1)[0][0]
    elif raw_flats:
        shape_counts = Counter(item["shape"] for item in raw_flats)
        dominant_shape = shape_counts.most_common(1)[0][0]

    flats_by_filter: dict[str, list[str]] = {}
    for item in raw_flats:
        if dominant_shape is not None and item["shape"] != dominant_shape:
            _exclude(item["path"], f"shape_mismatch:got={item['shape']},expected={dominant_shape}")
        else:
            flats_by_filter.setdefault(item["filter"], []).append(str(item["path"]))

    science_by_filter: dict[str, list[str]] = {}
    for item in raw_science:
        if dominant_shape is not None and item["shape"] != dominant_shape:
            _exclude(item["path"], f"shape_mismatch:got={item['shape']},expected={dominant_shape}")
        else:
            science_by_filter.setdefault(item["filter"], []).append(str(item["path"]))

    return {
        "raw_dir": str(raw_path),
        "dominant_shape": dominant_shape,
        "bias": {k: sorted(v) for k, v in sorted(bias_by_shape.items())},
        "flats": {k: sorted(v) for k, v in sorted(flats_by_filter.items())},
        "science": {k: sorted(v) for k, v in sorted(science_by_filter.items())},
        "excluded": excluded,
    }


def write_frames_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Write classified frames manifest to YAML without touching raw files."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(manifest), fh, sort_keys=False, default_flow_style=False)
    return out


def load_frames_manifest(path: str | Path) -> dict[str, Any]:
    """Load an existing frames_manifest.yaml."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Frames manifest not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _is_cube_header(hdr: Mapping[str, Any]) -> bool:
    try:
        return int(hdr.get("NAXIS", 0)) == 3 and int(hdr.get("NAXIS3", 0)) > 1
    except (TypeError, ValueError):
        return False


def scan_raw_dir_filters_and_cubes(
    raw_dir: str | Path,
    instrument_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Lightweight header/filename scan of raw_dir for available filters and 3-D FITS cubes."""
    raw_path = Path(raw_dir).expanduser().resolve()
    if not raw_path.is_dir():
        return {"filters": [], "has_cubes": False, "cube_files": []}

    hmap = (instrument_cfg or {}).get("header_map") or DEFAULT_HEADER_MAP
    flt_keys = hmap.get("filter", ["FILTER"])
    type_keys = hmap.get("imagetyp", ["IMAGETYP", "OBSTYPE"])
    exp_keys = hmap.get("exptime", ["EXPTIME", "EXPOSURE"])

    science_counts: dict[str, int] = {}
    flat_counts: dict[str, int] = {}
    cube_files: list[str] = []

    for fp in sorted(p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in FITS_EXTENSIONS):
        try:
            hdr = fits.getheader(fp, 0)
            _verify_header_silent(hdr)
        except Exception:
            continue
        if _is_cube_header(hdr):
            cube_files.append(str(fp))

        low_name = fp.name.lower()
        if any(pat in low_name for pat in ("test", "focus", "pointing", "acq", "trial", "junk", "bad")):
            continue

        imagetyp = str(_first_header_val(hdr, type_keys) or "").strip()
        exptime = _parse_float(_first_header_val(hdr, exp_keys))
        if _is_bias_frame(imagetyp, fp.name, exptime):
            continue

        raw_flt = _first_header_val(hdr, flt_keys)
        canon = normalize_filter_name(str(raw_flt) if raw_flt is not None else None, instrument_cfg)
        if canon is None:
            canon = _infer_filter_from_filename(fp.name, instrument_cfg)
        if canon is None:
            continue

        if _is_flat_frame(imagetyp, fp.name):
            flat_counts[canon] = flat_counts.get(canon, 0) + 1
        else:
            science_counts[canon] = science_counts.get(canon, 0) + 1

    flat_only = sorted(f for f in flat_counts if f not in science_counts)
    return {
        "filters": sorted(science_counts.keys()),
        "science_counts": dict(sorted(science_counts.items())),
        "flat_only_filters": flat_only,
        "has_cubes": len(cube_files) > 0,
        "cube_files": cube_files,
    }


def find_files_ci(
    directory: str | Path,
    pattern: str,
    fallback_kind: str | None = None,
    filter_band: str | None = None,
    instrument_cfg: Mapping[str, Any] | None = None,
) -> list[str]:
    """Case-insensitive glob for FITS files with optional typo-forgiving bias/flat fallback."""
    base = Path(directory).expanduser().resolve()
    if not base.is_dir():
        return []

    all_files = sorted(p for p in base.iterdir() if p.is_file())
    pat_low = str(pattern).lower()
    patterns = [pat_low]
    if pat_low.endswith(".fit") or pat_low.endswith(".fits"):
        stem_pat = pat_low.rsplit(".", 1)[0]
        patterns.extend([f"{stem_pat}.fit", f"{stem_pat}.fits", f"{stem_pat}.fts"])

    matched = [
        str(p) for p in all_files
        if any(fnmatch.fnmatchcase(p.name.lower(), pat) for pat in patterns)
    ]
    if matched or fallback_kind not in ("bias", "flat"):
        return matched

    # Forgiving fallback: check FITS headers first, then case-insensitive / typo-forgiving tokens
    hmap = (instrument_cfg or {}).get("header_map") or DEFAULT_HEADER_MAP
    type_keys = hmap.get("imagetyp", ["IMAGETYP", "OBSTYPE"])
    exp_keys = hmap.get("exptime", ["EXPTIME", "EXPOSURE"])
    flt_keys = hmap.get("filter", ["FILTER"])

    fb_matches: list[str] = []
    for p in all_files:
        if p.suffix.lower() not in FITS_EXTENSIONS:
            continue
        try:
            hdr = fits.getheader(p, 0)
            _verify_header_silent(hdr)
        except Exception:
            continue
        imagetyp = str(_first_header_val(hdr, type_keys) or "").strip()
        exptime = _parse_float(_first_header_val(hdr, exp_keys))

        if fallback_kind == "bias":
            if _is_bias_frame(imagetyp, p.name, exptime):
                fb_matches.append(str(p))
        elif fallback_kind == "flat":
            if _is_flat_frame(imagetyp, p.name):
                if filter_band:
                    raw_flt = _first_header_val(hdr, flt_keys)
                    canon = normalize_filter_name(str(raw_flt) if raw_flt is not None else None, instrument_cfg)
                    if canon is None:
                        canon = _infer_filter_from_filename(p.name, instrument_cfg)
                    if canon != filter_band:
                        continue
                fb_matches.append(str(p))

    if fb_matches:
        sample = ", ".join(Path(x).name for x in fb_matches[:4]) + (" ..." if len(fb_matches) > 4 else "")
        print(
            f"  ℹ️  Forgiving {fallback_kind} match (pattern '{pattern}' had 0 hits): "
            f"found {len(fb_matches)} file(s) [{sample}]"
        )
    return fb_matches


def format_manifest_summary(manifest: Mapping[str, Any]) -> str:
    """Format a concise plain-text summary of classified buckets and discards."""
    lines = [
        f"Raw dir        : {manifest.get('raw_dir', 'N/A')}",
        f"Dominant shape : {manifest.get('dominant_shape', 'N/A')}",
    ]
    bias = manifest.get("bias") or {}
    lines.append("Bias frames    :")
    if bias:
        for shp, files in bias.items():
            lines.append(f"  [{shp}] {len(files)} frame(s)")
    else:
        lines.append("  (none)")

    flats = manifest.get("flats") or {}
    lines.append("Flat frames    :")
    if flats:
        for flt, files in flats.items():
            lines.append(f"  [{flt}] {len(files)} frame(s)")
    else:
        lines.append("  (none)")

    sci = manifest.get("science") or {}
    lines.append("Science frames :")
    if sci:
        for flt, files in sci.items():
            lines.append(f"  [{flt}] {len(files)} frame(s)")
    else:
        lines.append("  (none)")

    excl = manifest.get("excluded") or []
    lines.append(f"Excluded       : {len(excl)} file(s)")
    for item in excl:
        lines.append(f"  - {item.get('name')}: {item.get('reason')}")
    return "\n".join(lines)
