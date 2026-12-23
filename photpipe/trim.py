"""CCD overscan & black-border auto-trim detector and FITS frame trimmer.

Geometry trimming only (never subtracts BIASSEC pedestal levels so bias is never
double-subtracted). Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from astropy.io import fits

_SECTION_RE = re.compile(r"^\s*\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]\s*$")
VALID_TRIM_MODES = ("auto", "header", "manual")
DEFAULT_TRIM_MAX_PX = 220


def normalize_trim_dict(trim_cfg: Mapping[str, Any] | None) -> dict[str, int]:
    """Normalize a partial or None trim mapping into `{bottom, left, top, right}` ints."""
    src = trim_cfg if isinstance(trim_cfg, Mapping) else {}
    return {
        "bottom": max(0, int(src.get("bottom") or 0)),
        "left": max(0, int(src.get("left") or 0)),
        "top": max(0, int(src.get("top") or 0)),
        "right": max(0, int(src.get("right") or 0)),
    }


def has_nonzero_trim(trim_cfg: Mapping[str, Any] | None) -> bool:
    d = normalize_trim_dict(trim_cfg)
    return any(v > 0 for v in d.values())


def parse_fits_section(
    sec_str: str | None,
    shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Parse 1-based inclusive FITS `TRIMSEC`/`DATASEC` (`[x1:x2, y1:y2]`) -> `(bottom, left, top, right)`."""
    if not sec_str:
        return None
    m = _SECTION_RE.match(str(sec_str))
    if not m:
        return None
    ny, nx = int(shape[0]), int(shape[1])
    x1, x2 = int(m.group(1)), int(m.group(2))
    y1, y2 = int(m.group(3)), int(m.group(4))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x1 < 1 or y1 < 1 or x2 > nx or y2 > ny:
        return None
    left = x1 - 1
    right = nx - x2
    bottom = y1 - 1
    top = ny - y2
    if (nx - left - right) <= 0 or (ny - bottom - top) <= 0:
        return None
    return (bottom, left, top, right)


def _apply_safety_caps(
    margins: tuple[int, int, int, int],
    shape: tuple[int, int],
    max_trim_px: int = DEFAULT_TRIM_MAX_PX,
) -> tuple[tuple[int, int, int, int], bool, list[str]]:
    """Reject any edge exceeding `min(max_trim_px, 15% of axis)` to `0` (never clamp),
    and abort all margins to zeros if remaining width or height is `< 70%`.
    """
    ny, nx = int(shape[0]), int(shape[1])
    cap_px = max(1, int(max_trim_px))
    max_y = min(cap_px, int(0.15 * ny))
    max_x = min(cap_px, int(0.15 * nx))
    warns: list[str] = []

    raw = [max(0, int(margins[0])), max(0, int(margins[1])), max(0, int(margins[2])), max(0, int(margins[3]))]
    limits = [max_y, max_x, max_y, max_x]
    names = ("bottom", "left", "top", "right")
    out = list(raw)
    for idx in range(4):
        if raw[idx] > limits[idx]:
            warns.append(
                f"Auto-trim rejected oversized {names[idx]} edge ({raw[idx]} px > max {limits[idx]} px; "
                f"trim_max_px={cap_px}) -> 0 px"
            )
            out[idx] = 0

    b, l, t, r = out
    rem_y = ny - b - t
    rem_x = nx - l - r
    if rem_y < 0.70 * ny or rem_x < 0.70 * nx:
        warns.append(
            f"Auto-trim rejected: remaining frame ({rem_x}x{rem_y}) < 70% of original ({nx}x{ny}) -> (0, 0, 0, 0)"
        )
        return (0, 0, 0, 0), True, warns
    return (b, l, t, r), False, warns


def detect_edge_margin_1d(
    prof: np.ndarray,
    is_flat: bool = False,
    max_trim_px: int = DEFAULT_TRIM_MAX_PX,
) -> tuple[int, str, str | None]:
    """Detect overscan or black-border trim width from a 1-D profile oriented inward from edge 0.

    Scans up to `min(axis_len // 2 - 4, effective_max + 64)` so oversized borders/clouds
    exceeding `effective_max = min(max_trim_px, int(0.15 * axis_len))` are rejected to `0`
    rather than clamped.

    Returns `(margin_px, kind, warning_msg)`.
    """
    arr = np.asarray(prof, dtype=np.float64)
    axis_len = int(arr.size)
    if axis_len < 64:
        return 0, "none", None

    cap_px = max(1, int(max_trim_px))
    effective_max = min(cap_px, int(0.15 * axis_len))
    if effective_max < 4:
        return 0, "none", None
    scan_limit = min(max(effective_max + 64, effective_max + 1), axis_len // 2 - 4)

    mid = arr[axis_len // 4 : (3 * axis_len) // 4]
    mid_fin = mid[np.isfinite(mid)]
    if mid_fin.size < 16:
        return 0, "none", None

    p_int = float(np.median(mid_fin))
    mad_1d = float(np.median(np.abs(mid_fin - p_int)))
    sigma_1d = max(1.4826 * mad_1d, 0.5)

    def _finalize(raw_k: int, kind: str) -> tuple[int, str, str | None]:
        if raw_k > effective_max:
            w = (
                f"Auto-trim rejected oversized {kind} edge ({raw_k} px > max {effective_max} px; "
                f"trim_max_px={cap_px}) -> 0 px"
            )
            return 0, "rejected", w
        return raw_k, kind, None

    # (a) Contiguous black / zero / NaN / constant dead border from outermost pixel
    k_dead = 0
    if p_int > max(5.0 * sigma_1d, 5.0):
        while k_dead < scan_limit and ((not np.isfinite(arr[k_dead])) or arr[k_dead] <= 0.0):
            k_dead += 1
    if k_dead == 0 and np.isfinite(arr[0]) and (arr[0] - p_int) > max(6.0 * sigma_1d, 4.0):
        # Check for high/saturated constant dead strip (MAD <= 1e-6) of width >= 4;
        # depressed positive plateaus (0 < val < p_int) are handled by (b) so 1-ADU
        # quantization jitter inside an overscan strip never truncates the plateau early.
        k_const = 1
        while k_const < scan_limit and np.isfinite(arr[k_const]) and abs(arr[k_const] - arr[0]) <= 1e-6:
            k_const += 1
        if k_const >= 4:
            k_dead = k_const

    if k_dead > 0:
        act_sl = arr[k_dead + 3 : min(axis_len - 1, k_dead + 35)]
        act_fin = act_sl[np.isfinite(act_sl)]
        act_med = float(np.median(act_fin)) if act_fin.size >= 4 else p_int
        k_out = k_dead
        for _ in range(2):
            if k_out < scan_limit and ((not np.isfinite(arr[k_out])) or abs(arr[k_out] - act_med) > max(5.0 * sigma_1d, 3.0)):
                k_out += 1
            else:
                break
        return _finalize(k_out, "black_border")

    # (b) Depressed CCD overscan pedestal + sharp upward step transition
    # Tolerate up to 3 hot/outlier rim pixels at the extreme outer edge (0..2).
    best_k = 0
    best_act_med = p_int

    for skip in (0, 1, 2, 3):
        if skip > 0:
            inner_ref = arr[skip : skip + 8]
            inner_fin = inner_ref[np.isfinite(inner_ref)]
            if inner_fin.size < 4:
                continue
            inner_med = float(np.median(inner_fin))
            if not any((not np.isfinite(arr[j])) or abs(arr[j] - inner_med) > max(5.0 * sigma_1d, 3.0) for j in range(skip)):
                continue

        # Scan candidate plateau end k from scan_limit down to skip + 4 so oversized plateaus are caught
        for k in range(scan_limit, skip + 3, -1):
            plat = arr[skip:k]
            plat_fin = plat[np.isfinite(plat)]
            if plat_fin.size < max(4, int(0.85 * plat.size)):
                continue

            act_sl = arr[k + 3 : min(axis_len - 1, k + 35)]
            act_fin = act_sl[np.isfinite(act_sl)]
            if act_fin.size < 8:
                continue

            plat_med = float(np.median(plat_fin))
            act_med = float(np.median(act_fin))
            step = act_med - plat_med

            # Must sit strictly BELOW active strip
            min_step = max(6.0 * sigma_1d, 4.0)
            flat_ok = is_flat and p_int > 500.0 and plat_med < 0.5 * p_int and step >= 10.0
            if step < min_step and not flat_ok:
                continue

            # Active strip must be consistent with interior (rejects local dips/artifacts)
            if is_flat:
                if act_med < 0.4 * p_int:
                    continue
            else:
                if abs(act_med - p_int) > max(12.0 * sigma_1d, 0.25 * max(abs(p_int), 1.0)):
                    continue

            # Plateau uniformity: >= 85% below midpoint and low internal scatter
            mid_lvl = 0.5 * (plat_med + act_med)
            if float(np.mean(plat_fin < mid_lvl)) < 0.85:
                continue
            plat_sigma = 1.4826 * float(np.median(np.abs(plat_fin - plat_med)))
            if plat_sigma > max(3.5 * sigma_1d, 0.25 * step):
                continue

            # Boundary pixel k-1 must still be on the depressed plateau (not already risen)
            if not np.isfinite(arr[k - 1]) or arr[k - 1] > plat_med + 0.35 * step:
                continue

            # Sharp upward step transition within <= 5 px at boundary k
            trans = arr[k : min(axis_len, k + 5)]
            trans_fin = trans[np.isfinite(trans)]
            if trans_fin.size == 0 or not bool(np.any(trans_fin >= plat_med + 0.65 * step)):
                continue

            best_k = k
            best_act_med = act_med
            break

        if best_k > 0:
            break

    if best_k > 0:
        # (c) Seam-pixel cleanup: advance up to 2 px across transition / hot readout-seam pixels
        k_out = best_k
        for _ in range(2):
            if k_out < scan_limit and (
                (not np.isfinite(arr[k_out]))
                or abs(arr[k_out] - best_act_med) > max(5.0 * sigma_1d, 3.0)
            ):
                k_out += 1
            else:
                break
        return _finalize(k_out, "overscan")

    return 0, "none", None


def detect_overscan_trim_from_array(
    data: np.ndarray,
    is_flat: bool = False,
    max_trim_px: int = DEFAULT_TRIM_MAX_PX,
) -> dict[str, Any]:
    """Detect `(bottom, left, top, right)` margins on a single 2-D image array."""
    arr = np.squeeze(np.asarray(data, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D image for trim detection, got shape={arr.shape}")
    ny, nx = arr.shape
    x_lo, x_hi = nx // 4, (3 * nx) // 4
    y_lo, y_hi = ny // 4, (3 * ny) // 4

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row_prof = np.nanmedian(arr[:, x_lo:x_hi], axis=1)
        col_prof = np.nanmedian(arr[y_lo:y_hi, :], axis=0)

    b, b_kind, b_warn = detect_edge_margin_1d(row_prof, is_flat=is_flat, max_trim_px=max_trim_px)
    t, t_kind, t_warn = detect_edge_margin_1d(row_prof[::-1], is_flat=is_flat, max_trim_px=max_trim_px)
    l, l_kind, l_warn = detect_edge_margin_1d(col_prof, is_flat=is_flat, max_trim_px=max_trim_px)
    r, r_kind, r_warn = detect_edge_margin_1d(col_prof[::-1], is_flat=is_flat, max_trim_px=max_trim_px)

    edge_warns = [
        f"{side}: {w}"
        for side, w in (("bottom", b_warn), ("top", t_warn), ("left", l_warn), ("right", r_warn))
        if w
    ]

    (b, l, t, r), capped, cap_warns = _apply_safety_caps((b, l, t, r), (ny, nx), max_trim_px=max_trim_px)
    all_warns = edge_warns + cap_warns
    kinds = {k for k in (b_kind, l_kind, t_kind, r_kind) if k not in ("none", "rejected")}
    if capped or (b == l == t == r == 0):
        src = "none"
    elif "overscan" in kinds:
        src = "flat" if is_flat else "science_overscan"
    else:
        src = "black_border"

    return {
        "bottom": int(b),
        "left": int(l),
        "top": int(t),
        "right": int(r),
        "source": src,
        "safety_aborted": bool(capped or bool(edge_warns)),
        "warnings": all_warns,
        "shape": (int(ny), int(nx)),
    }


def _open_fits_2d(path: str | Path) -> tuple[np.ndarray, fits.Header] | None:
    """Safely load 2-D primary data + header, tolerating unpadded trailing FITS blocks."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with fits.open(str(path), ignore_missing_end=True) as hdul:
                if hdul[0].data is None:
                    return None
                arr = np.squeeze(hdul[0].data)
                if arr.ndim != 2:
                    return None
                hdr = hdul[0].header.copy()
                for card in hdr.cards:
                    try:
                        card.verify("silentfix")
                    except Exception:
                        pass
                return np.asarray(arr, dtype=np.float64), hdr
    except Exception:
        return None


def detect_overscan_trim(
    flat_files: Sequence[str | Path] | None = None,
    science_files: Sequence[str | Path] | None = None,
    trim_mode: str = "auto",
    manual_trim: Mapping[str, Any] | None = None,
    enable_trim: bool = True,
    max_samples: int = 5,
    max_trim_px: int = DEFAULT_TRIM_MAX_PX,
) -> dict[str, Any]:
    """Resolve Stage 1 trim margins `(bottom, left, top, right)` and detection source.

    Precedence:
      1. `enable_trim=False` -> zeros (`source='disabled'`).
      2. Non-zero `manual_trim` OR `trim_mode='manual'` -> `manual_trim` (`source='manual'`,
         unaffected by `max_trim_px`).
      3. `trim_mode='header'` -> FITS `TRIMSEC`/`DATASEC` only (`source='header'` or `'none'`).
      4. `trim_mode='auto'` -> Tier 1 `TRIMSEC`/`DATASEC`, then Tier 2 1-D profile detector
         (illuminated raw flats preferred; else raw science; NEVER bias frames).
    """
    if not enable_trim:
        return {"bottom": 0, "left": 0, "top": 0, "right": 0, "source": "disabled", "warnings": [], "shape": None}

    mode = str(trim_mode or "auto").strip().lower()
    if mode not in VALID_TRIM_MODES:
        raise ValueError(f"Invalid preproc.trim_mode '{trim_mode}'. Valid: {VALID_TRIM_MODES}")

    m_norm = normalize_trim_dict(manual_trim)
    if mode == "manual" or has_nonzero_trim(m_norm):
        return {**m_norm, "source": "manual" if has_nonzero_trim(m_norm) else "none", "warnings": [], "shape": None}

    flats = [Path(p) for p in (flat_files or []) if Path(p).is_file()]
    scis = [Path(p) for p in (science_files or []) if Path(p).is_file()]

    # Tier 1: Check FITS TRIMSEC / DATASEC headers on science or flat frames
    for cand in (scis[:1] + flats[:1]):
        loaded = _open_fits_2d(cand)
        if loaded is None:
            continue
        arr, hdr = loaded
        for key in ("TRIMSEC", "DATASEC"):
            sec = hdr.get(key)
            parsed = parse_fits_section(str(sec) if sec is not None else None, arr.shape)
            if parsed is not None:
                (b, l, t, r), capped, warns = _apply_safety_caps(parsed, arr.shape, max_trim_px=max_trim_px)
                if not capped and (b or l or t or r):
                    return {
                        "bottom": b, "left": l, "top": t, "right": r,
                        "source": "header",
                        "header_key": key,
                        "warnings": warns,
                        "shape": arr.shape,
                    }

    if mode == "header":
        return {"bottom": 0, "left": 0, "top": 0, "right": 0, "source": "none", "warnings": [], "shape": None}

    # Tier 2: 1-D profile step-edge & black-border detector (prefer illuminated flats, else science)
    chosen_files: list[tuple[np.ndarray, bool]] = []
    target_shape: tuple[int, int] | None = None

    flat_loaded: list[np.ndarray] = []
    for fp in flats[:max_samples]:
        res = _open_fits_2d(fp)
        if res is None:
            continue
        arr, _ = res
        ny, nx = arr.shape
        int_med = float(np.nanmedian(arr[ny // 4 : (3 * ny) // 4, nx // 4 : (3 * nx) // 4]))
        if np.isfinite(int_med) and int_med > 500.0:
            if target_shape is None:
                target_shape = arr.shape
            if arr.shape == target_shape:
                flat_loaded.append(arr)

    if flat_loaded:
        chosen_files = [(a, True) for a in flat_loaded]
    else:
        for sp in scis[:max_samples]:
            res = _open_fits_2d(sp)
            if res is None:
                continue
            arr, _ = res
            if target_shape is None:
                target_shape = arr.shape
            if arr.shape == target_shape:
                chosen_files.append((arr, False))

    if not chosen_files:
        return {"bottom": 0, "left": 0, "top": 0, "right": 0, "source": "none", "warnings": [], "shape": None}

    per_frame = [detect_overscan_trim_from_array(a, is_flat=isf, max_trim_px=max_trim_px) for a, isf in chosen_files]
    b = min(r["bottom"] for r in per_frame)
    l = min(r["left"] for r in per_frame)
    t = min(r["top"] for r in per_frame)
    r_val = min(r["right"] for r in per_frame)
    assert target_shape is not None
    (b, l, t, r_val), capped, cap_warns = _apply_safety_caps((b, l, t, r_val), target_shape, max_trim_px=max_trim_px)

    warns = list(dict.fromkeys([w for pf in per_frame for w in pf.get("warnings", [])] + cap_warns))
    if capped or (b == l == t == r_val == 0):
        src = "none"
    else:
        sources = [x["source"] for x in per_frame if x["source"] != "none"]
        src = sources[0] if sources else "none"

    return {
        "bottom": int(b),
        "left": int(l),
        "top": int(t),
        "right": int(r_val),
        "source": src,
        "safety_aborted": bool(capped or bool(warns)),
        "warnings": warns,
        "n_frames_sampled": len(per_frame),
        "shape": target_shape,
    }


def trim_fits_frame(
    src_path: str | Path,
    out_path: str | Path,
    trim_bottom: int = 0,
    trim_left: int = 0,
    trim_top: int = 0,
    trim_right: int = 0,
) -> Path:
    """Trim a single 2-D FITS frame, updating `NAXIS1`/`NAXIS2`, `CRPIX1`/`CRPIX2`, and `HISTORY`."""
    b, l, t, r = int(trim_bottom), int(trim_left), int(trim_top), int(trim_right)
    src = Path(src_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fits.open(str(src), ignore_missing_end=True) as hdul:
            data = np.squeeze(hdul[0].data)
            if data.ndim != 2:
                raise ValueError(f"Expected 2-D FITS image in {src}, got shape={data.shape}")
            header = hdul[0].header.copy()

    ny, nx = data.shape
    y_start = b
    y_end = ny - t if t > 0 else ny
    x_start = l
    x_end = nx - r if r > 0 else nx
    if y_end <= y_start or x_end <= x_start:
        raise ValueError(
            f"Trim margins (B={b}, L={l}, T={t}, R={r}) exceed image shape {(ny, nx)} for {src}"
        )

    trimmed = data[y_start:y_end, x_start:x_end]
    header["NAXIS1"] = int(trimmed.shape[1])
    header["NAXIS2"] = int(trimmed.shape[0])
    if "CRPIX1" in header and l != 0:
        try:
            header["CRPIX1"] = float(header["CRPIX1"]) - float(l)
        except (TypeError, ValueError):
            pass
    if "CRPIX2" in header and b != 0:
        try:
            header["CRPIX2"] = float(header["CRPIX2"]) - float(b)
        except (TypeError, ValueError):
            pass
    for card in header.cards:
        try:
            card.verify("silentfix")
        except Exception:
            pass
    header["HISTORY"] = f"Trimmed edges: bottom={b}, left={l}, top={t}, right={r}"
    fits.PrimaryHDU(data=trimmed.astype(np.float32), header=header).writeto(
        str(dst), overwrite=True, output_verify="silentfix"
    )
    return dst


def trim_frame_list(
    files: Sequence[str | Path],
    out_dir: str | Path,
    trim_bottom: int = 0,
    trim_left: int = 0,
    trim_top: int = 0,
    trim_right: int = 0,
    out_prefix: str = "t",
) -> list[str]:
    """Trim a list of 2-D FITS frames; fast no-op returning input paths when all margins are 0."""
    b, l, t, r = int(trim_bottom), int(trim_left), int(trim_top), int(trim_right)
    in_list = [str(f) for f in files]
    if b == 0 and l == 0 and t == 0 and r == 0:
        return in_list
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    trimmed_paths: list[str] = []
    for fpath in in_list:
        base_name = os.path.basename(fpath)
        out_path = out_root / f"{out_prefix}{base_name}"
        trim_fits_frame(fpath, out_path, trim_bottom=b, trim_left=l, trim_top=t, trim_right=r)
        trimmed_paths.append(str(out_path))
    return trimmed_paths


def save_trim_diagnostic_plot(
    out_path: str | Path,
    science_file: str | Path | None = None,
    flat_file: str | Path | None = None,
    bias_file: str | Path | None = None,
    trim_bottom: int = 0,
    trim_left: int = 0,
    trim_top: int = 0,
    trim_right: int = 0,
    source: str = "none",
    warnings_list: Sequence[str] | None = None,
) -> Path | None:
    """Save a headless-safe 1-to-3 panel Stage 1 trim diagnostic PNG with dashed red trim lines.

    Gracefully handles missing frame types, truncated/unquoted FITS headers, and headless
    environments (uses Matplotlib `Figure` / `FigureCanvasAgg` directly without modifying
    global pyplot state). Never raises on plotting errors (returns None with a warning).
    """
    panels: list[tuple[str, Path, np.ndarray]] = []
    for label, cand in (("Science", science_file), ("Flat", flat_file), ("Bias", bias_file)):
        if cand is None:
            continue
        p = Path(cand)
        if not p.is_file():
            continue
        loaded = _open_fits_2d(p)
        if loaded is not None:
            panels.append((label, p, loaded[0]))

    if not panels:
        return None

    try:
        from astropy.visualization import ZScaleInterval
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        b, l, t, r = int(trim_bottom), int(trim_left), int(trim_top), int(trim_right)
        n_pan = len(panels)
        fig = Figure(figsize=(5.0 * n_pan, 5.2), dpi=130)
        FigureCanvasAgg(fig)
        axes = [fig.add_subplot(1, n_pan, i + 1) for i in range(n_pan)]
        interval = ZScaleInterval()
        has_warn = bool(warnings_list)

        for ax, (label, p, arr) in zip(axes, panels):
            ny, nx = arr.shape
            fin = arr[np.isfinite(arr)]
            fill_val = float(np.median(fin)) if fin.size > 0 else 0.0
            clean = np.nan_to_num(arr, nan=fill_val, posinf=fill_val, neginf=fill_val)
            try:
                vmin, vmax = interval.get_limits(clean)
            except Exception:
                vmin, vmax = float(np.percentile(clean, 5)), float(np.percentile(clean, 95))
            if not (np.isfinite(vmin) and np.isfinite(vmax)) or vmax <= vmin:
                vmin, vmax = fill_val - 1.0, fill_val + 1.0

            ax.imshow(clean, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
            if b > 0:
                ax.axhline(b - 0.5, color="red", ls="--", lw=1.4)
            if t > 0:
                ax.axhline(ny - t - 0.5, color="red", ls="--", lw=1.4)
            if l > 0:
                ax.axvline(l - 0.5, color="red", ls="--", lw=1.4)
            if r > 0:
                ax.axvline(nx - r - 0.5, color="red", ls="--", lw=1.4)

            if b or l or t or r:
                shape_txt = f"{ny}x{nx} -> {ny - b - t}x{nx - l - r}"
            else:
                shape_txt = f"{ny}x{nx}"
            warn_tag = " [CAP-REJ]" if has_warn else ""
            ax.set_title(
                f"{label}: {p.name}\n({shape_txt}) T={t} R={r} B={b} L={l} [{source}]{warn_tag}",
                fontsize=8.5,
            )
            ax.set_xlabel("X (px)", fontsize=8)
            ax.set_ylabel("Y (px)", fontsize=8)

        fig.tight_layout()
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(dest), dpi=130)
        return dest
    except Exception as exc:
        print(f"[WARN] Could not save Stage 1 trim diagnostic plot: {exc}")
        return None
