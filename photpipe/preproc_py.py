"""Pure-Python CCD preprocessing and frame stacking backend (Stages 1 & 3).

Provides drop-in equivalents for IRAF/PyRAF `imslice`, `zerocombine`,
`flatcombine`, `ccdproc`, and `imcombine` using only `numpy`, `astropy`,
and `ccdproc` (all bundled in `envs/environment.yml`). Zero PyRAF or CLI deps.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time

try:
    import astropy.units as u
    from astropy.nddata import CCDData
    import ccdproc as _ccdproc
except Exception:  # pragma: no cover - optional fallback if ccdproc unavailable
    _ccdproc = None
    CCDData = None
    u = None


def _verify_header_cards(hdr: fits.Header) -> None:
    """Silently fix non-standard FITS cards (e.g. unquoted strings) in place."""
    for card in hdr.cards:
        try:
            card.verify("silentfix")
        except Exception:
            pass


def _read_fits_2d(path: str | Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        hdr = hdul[0].header.copy()
        _verify_header_cards(hdr)
        data = np.squeeze(hdul[0].data).astype(np.float64)
    return data, hdr


def _robust_mode(arr: np.ndarray) -> float:
    """Estimate robust sky/flat mode via sigma-clipped 3*median - 2*mean."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    mean, med, _ = sigma_clipped_stats(finite, sigma=3.0, maxiters=5)
    mode_est = 3.0 * float(med) - 2.0 * float(mean)
    # Guard against wild skew: fall back to median if mode diverges >20% from median
    if med != 0.0 and abs(mode_est - med) > 0.25 * abs(med):
        return float(med)
    return float(mode_est)


def _stamp_imcmb(hdr: fits.Header, files: Sequence[str | Path]) -> None:
    for idx, fp in enumerate(files, start=1):
        key = f"IMCMB{idx:03d}"
        hdr[key] = (Path(fp).name[:68], f"Combined input frame {idx}")


def _combine_stack_arrays(
    cube: np.ndarray,
    combine: str = "average",
    reject: str = "sigclip",
    lsigma: float = 3.0,
    hsigma: float = 3.0,
    nlow: int = 0,
    nhigh: int = 0,
    gain: float = 1.0,
    rdnoise: float = 0.0,
) -> np.ndarray:
    """Combine a (N, Y, X) float64 stack with configurable rejection and combine mode."""
    n_frames = cube.shape[0]
    comb = str(combine or "average").strip().lower()
    rej = str(reject or "none").strip().lower()

    if n_frames == 1:
        return cube[0].astype(np.float64, copy=True)

    mask = ~np.isfinite(cube)

    if rej == "minmax" and (nlow > 0 or nhigh > 0) and n_frames > (nlow + nhigh):
        order = np.argsort(np.where(mask, np.inf, cube), axis=0)
        # Mark lowest `nlow` and highest `nhigh` per pixel
        ny, nx = cube.shape[1], cube.shape[2]
        yy, xx = np.ogrid[:ny, :nx]
        for k in range(int(nlow)):
            mask[order[k], yy, xx] = True
        for k in range(int(nhigh)):
            mask[order[n_frames - 1 - k], yy, xx] = True
    elif rej in ("sigclip", "avsigclip", "ccdclip") and n_frames >= 3:
        # Use ccdproc.combine for sigclip/avsigclip when available, or robust iterative MAD/CCD clipping
        if rej == "ccdclip" and gain > 0:
            med = np.nanmedian(np.where(mask, np.nan, cube), axis=0)
            # Theoretical CCD noise in ADU: sqrt((rdnoise/gain)^2 + max(med, 0)/gain)
            sig = np.sqrt((float(rdnoise) / float(gain)) ** 2 + np.maximum(med, 0.0) / float(gain))
            sig = np.where(sig > 0, sig, 1e-6)
            diff = cube - med[None, :, :]
            mask |= (diff < -float(lsigma) * sig[None, :, :]) | (diff > float(hsigma) * sig[None, :, :])
        else:
            # Iterative median + MAD sigma clipping (matches mclip='yes')
            for _ in range(3):
                work = np.where(mask, np.nan, cube)
                med = np.nanmedian(work, axis=0)
                mad = np.nanmedian(np.abs(work - med[None, :, :]), axis=0)
                sig = 1.4826 * mad
                # When MAD is zero (>=50% of frames are identical at this pixel), use a tiny
                # detector-noise floor instead of unclipped std (which is inflated by the outlier).
                zero_sig = (~np.isfinite(sig)) | (sig <= 0)
                if np.any(zero_sig):
                    noise_floor = max(1e-3, float(rdnoise) / max(float(gain), 1.0))
                    sig = np.where(zero_sig, noise_floor, sig)
                sig = np.where((~np.isfinite(sig)) | (sig <= 0), np.inf, sig)
                diff = cube - med[None, :, :]
                new_mask = (diff < -float(lsigma) * sig[None, :, :]) | (diff > float(hsigma) * sig[None, :, :])
                # Keep at least 1 pixel (nkeep=1)
                cand_mask = mask | new_mask
                all_rej = np.all(cand_mask, axis=0)
                if np.any(all_rej):
                    cand_mask[:, all_rej] = mask[:, all_rej]
                if np.array_equal(cand_mask, mask):
                    break
                mask = cand_mask

    masked = np.ma.array(cube, mask=mask)
    if comb in ("average", "mean"):
        out = np.ma.mean(masked, axis=0).filled(np.nan)
    elif comb == "median":
        out = np.ma.median(masked, axis=0).filled(np.nan)
    elif comb == "sum":
        # Preserve sum scaling even when isolated pixels are clipped: mean * N
        mean_val = np.ma.mean(masked, axis=0).filled(np.nan)
        out = mean_val * float(n_frames)
    else:
        out = np.ma.mean(masked, axis=0).filled(np.nan)

    # Fallback for any all-masked pixel -> unmasked nanmedian or 0.0
    still_nan = ~np.isfinite(out)
    if np.any(still_nan):
        fb = np.nanmedian(cube, axis=0)
        out = np.where(still_nan, np.where(np.isfinite(fb), fb, 0.0), out)
    return out.astype(np.float64)


def slice_fits_cube(
    cube_path: str | Path,
    output_root: str | Path,
    slice_dimension: int = 3,
) -> list[Path]:
    """Slice a 3-D FITS cube into 2-D float32 FITS frames (`<output_root>001.fits`, ...)."""
    src = Path(cube_path)
    out_root = Path(output_root)
    out_root.parent.mkdir(parents=True, exist_ok=True)

    with fits.open(src, memmap=False) as hdul:
        data = hdul[0].data
        base_hdr = hdul[0].header.copy()
        _verify_header_cards(base_hdr)

    if data is None or data.ndim != 3:
        raise ValueError(f"Expected 3-D FITS cube for slicing, got shape={None if data is None else data.shape}: {src}")

    # FITS axis 3 is NumPy axis 0; axis 2 -> 1; axis 1 -> 2
    axis_map = {3: 0, 2: 1, 1: 2}
    np_axis = axis_map.get(int(slice_dimension), 0)
    n_slices = data.shape[np_axis]

    for k in ("NAXIS3", "CRPIX3", "CRVAL3", "CDELT3", "CTYPE3", "CUNIT3"):
        base_hdr.pop(k, None)

    written: list[Path] = []
    for idx in range(n_slices):
        plane = np.take(data, idx, axis=np_axis).astype(np.float32)
        hdr = base_hdr.copy()
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = plane.shape[1]
        hdr["NAXIS2"] = plane.shape[0]
        hdr["SLICEIDX"] = (idx + 1, "1-based slice index from 3-D cube")
        hdr["NSLICES"] = (n_slices, "Total slices in source 3-D cube")
        hdr["SLICEORG"] = (src.name[:68], "Original 3-D FITS cube filename")
        hdr["HISTORY"] = f"Sliced frame {idx + 1}/{n_slices} from {src.name} via photpipe.preproc_py"

        out_path = Path(f"{out_root}{idx + 1:03d}.fits")
        fits.PrimaryHDU(data=plane, header=hdr).writeto(out_path, overwrite=True, output_verify="silentfix")
        written.append(out_path)
    return written


def combine_bias_frames(
    bias_files: Sequence[str | Path],
    output_path: str | Path,
    combine: str = "average",
    reject: str = "minmax",
    nlow: int = 0,
    nhigh: int = 1,
    lsigma: float = 3.0,
    hsigma: float = 3.0,
    gain: float = 1.0,
    rdnoise: float = 0.0,
) -> Path:
    """Combine raw bias frames into a Master Bias FITS (float32)."""
    files = [Path(f) for f in bias_files]
    if not files:
        raise ValueError("combine_bias_frames requires at least 1 bias frame.")

    arrays: list[np.ndarray] = []
    ref_hdr: fits.Header | None = None
    for fp in files:
        arr, hdr = _read_fits_2d(fp)
        if ref_hdr is None:
            ref_hdr = hdr
        arrays.append(arr)

    cube = np.stack(arrays, axis=0)
    master = _combine_stack_arrays(
        cube,
        combine=combine,
        reject=reject,
        lsigma=lsigma,
        hsigma=hsigma,
        nlow=nlow,
        nhigh=nhigh,
        gain=gain,
        rdnoise=rdnoise,
    )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_hdr.copy()
    hdr["NCOMBINE"] = (len(files), "Number of combined bias frames")
    hdr["COMBINE"] = (str(combine), "Combination method")
    hdr["REJECT"] = (str(reject), "Rejection algorithm")
    hdr["IMAGETYP"] = ("MASTERBIAS", "Master bias frame")
    _stamp_imcmb(hdr, files)
    hdr["HISTORY"] = f"Master bias combined ({len(files)} frames, {combine}/{reject}) via photpipe.preproc_py"
    fits.PrimaryHDU(data=master.astype(np.float32), header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p


def subtract_bias(
    src_path: str | Path,
    master_bias_path: str | Path,
    output_path: str | Path,
    trim: tuple[int, int, int, int] | None = None,
) -> Path:
    """Bias-subtract a single FITS frame (optional trim=(bottom, left, top, right)) in float32."""
    sci, hdr = _read_fits_2d(src_path)
    bias, _ = _read_fits_2d(master_bias_path)

    if trim is not None:
        b, l, t, r = (int(x) for x in trim)
        y_end = sci.shape[0] - t if t > 0 else None
        x_end = sci.shape[1] - r if r > 0 else None
        sci = sci[b:y_end, l:x_end]
        if bias.shape != sci.shape:
            bias = bias[b:y_end, l:x_end]
        hdr["NAXIS1"] = sci.shape[1]
        hdr["NAXIS2"] = sci.shape[0]
        if "CRPIX1" in hdr and l > 0:
            hdr["CRPIX1"] = float(hdr["CRPIX1"]) - l
        if "CRPIX2" in hdr and b > 0:
            hdr["CRPIX2"] = float(hdr["CRPIX2"]) - b

    if sci.shape != bias.shape:
        raise ValueError(f"Shape mismatch in bias subtraction: frame={sci.shape} vs master_bias={bias.shape}")

    corrected = (sci - bias).astype(np.float32)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr["BIASCOR"] = (Path(master_bias_path).name[:68], "Master bias subtracted (photpipe.preproc_py)")
    hdr["HISTORY"] = f"Bias subtracted using {Path(master_bias_path).name} via photpipe.preproc_py"
    fits.PrimaryHDU(data=corrected, header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p


def combine_flat_frames(
    flat_files: Sequence[str | Path],
    output_path: str | Path,
    combine: str = "median",
    reject: str = "avsigclip",
    scale: str = "mode",
    lsigma: float = 3.0,
    hsigma: float = 3.0,
    nlow: int = 0,
    nhigh: int = 0,
    gain: float = 1.0,
    rdnoise: float = 0.0,
    master_bias_path: str | Path | None = None,
    normalize: bool = False,
    floor: float = 1e-3,
) -> Path:
    """Combine flat frames with per-frame scaling and optional normalization to median 1.0."""
    files = [Path(f) for f in flat_files]
    if not files:
        raise ValueError("combine_flat_frames requires at least 1 flat frame.")

    bias_arr: np.ndarray | None = None
    if master_bias_path is not None:
        bias_arr, _ = _read_fits_2d(master_bias_path)

    arrays: list[np.ndarray] = []
    levels: list[float] = []
    ref_hdr: fits.Header | None = None
    scale_mode = str(scale or "none").strip().lower()

    for fp in files:
        arr, hdr = _read_fits_2d(fp)
        if ref_hdr is None:
            ref_hdr = hdr
        if bias_arr is not None:
            arr = arr - bias_arr

        if scale_mode == "mode":
            lvl = _robust_mode(arr)
        elif scale_mode == "median":
            lvl = float(np.nanmedian(arr))
        elif scale_mode == "mean":
            lvl = float(np.nanmean(arr))
        else:
            lvl = 1.0
        levels.append(lvl if (math.isfinite(lvl) and lvl > 0) else 1.0)
        arrays.append(arr)

    target_level = float(np.median(levels)) if scale_mode != "none" else 1.0
    scaled_arrays = [
        arr * (target_level / lvl) if (scale_mode != "none" and lvl > 0) else arr
        for arr, lvl in zip(arrays, levels)
    ]

    cube = np.stack(scaled_arrays, axis=0)
    master = _combine_stack_arrays(
        cube,
        combine=combine,
        reject=reject,
        lsigma=lsigma,
        hsigma=hsigma,
        nlow=nlow,
        nhigh=nhigh,
        gain=gain,
        rdnoise=rdnoise,
    )

    if normalize:
        med = float(np.nanmedian(master))
        if not math.isfinite(med) or med <= 0:
            raise ValueError(f"Cannot normalize master flat with non-positive median ({med}).")
        master = master / med
        bad = (~np.isfinite(master)) | (master <= float(floor))
        if np.any(bad):
            master = np.where(bad, 1.0, master)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr = ref_hdr.copy()
    hdr["NCOMBINE"] = (len(files), "Number of combined flat frames")
    hdr["COMBINE"] = (str(combine), "Combination method")
    hdr["REJECT"] = (str(reject), "Rejection algorithm")
    hdr["FLATSCAL"] = (str(scale_mode), "Per-frame flat scaling mode")
    if normalize:
        hdr["CCDMEAN"] = (1.0, "Normalized master flat mean/median")
    _stamp_imcmb(hdr, files)
    hdr["HISTORY"] = f"Master flat combined ({len(files)} frames, {combine}/{reject}, scale={scale_mode}) via photpipe.preproc_py"
    fits.PrimaryHDU(data=master.astype(np.float32), header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p


def apply_flat_field(
    src_path: str | Path,
    flat_path: str | Path,
    output_path: str | Path,
    flat_floor: float = 1e-3,
) -> Path:
    """Divide a science frame by a normalized flat field with zero/NaN floor protection."""
    sci, hdr = _read_fits_2d(src_path)
    flt, _ = _read_fits_2d(flat_path)
    if sci.shape != flt.shape:
        raise ValueError(f"Shape mismatch in flat-fielding: frame={sci.shape} vs flat={flt.shape}")

    safe_flat = np.where((~np.isfinite(flt)) | (flt <= float(flat_floor)), 1.0, flt)
    corrected = (sci / safe_flat).astype(np.float32)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr["FLATCOR"] = (Path(flat_path).name[:68], "Flat-field applied (photpipe.preproc_py)")
    hdr["HISTORY"] = f"Flat-fielded using {Path(flat_path).name} via photpipe.preproc_py"
    fits.PrimaryHDU(data=corrected, header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p


def calibrate_science_frame(
    src_path: str | Path,
    output_path: str | Path,
    master_bias_path: str | Path | None = None,
    norm_flat_path: str | Path | None = None,
    trim: tuple[int, int, int, int] | None = None,
    flat_floor: float = 1e-3,
) -> Path:
    """One-step optional trim + bias subtraction + flat division preserving all headers."""
    sci, hdr = _read_fits_2d(src_path)

    if trim is not None:
        b, l, t, r = (int(x) for x in trim)
        y_end = sci.shape[0] - t if t > 0 else None
        x_end = sci.shape[1] - r if r > 0 else None
        sci = sci[b:y_end, l:x_end]
        hdr["NAXIS1"] = sci.shape[1]
        hdr["NAXIS2"] = sci.shape[0]
        if "CRPIX1" in hdr and l > 0:
            hdr["CRPIX1"] = float(hdr["CRPIX1"]) - l
        if "CRPIX2" in hdr and b > 0:
            hdr["CRPIX2"] = float(hdr["CRPIX2"]) - b

    if master_bias_path is not None:
        bias, _ = _read_fits_2d(master_bias_path)
        sci = sci - bias
        hdr["BIASCOR"] = (Path(master_bias_path).name[:68], "Master bias subtracted (photpipe.preproc_py)")

    if norm_flat_path is not None:
        flt, _ = _read_fits_2d(norm_flat_path)
        safe_flat = np.where((~np.isfinite(flt)) | (flt <= float(flat_floor)), 1.0, flt)
        sci = sci / safe_flat
        hdr["FLATCOR"] = (Path(norm_flat_path).name[:68], "Flat-field applied (photpipe.preproc_py)")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(data=sci.astype(np.float32), header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p


def _compute_midpoint_times(headers: Sequence[fits.Header]) -> tuple[str | None, float | None]:
    """Compute midpoint DATE-OBS (ISO) and MJD-OBS across stacked frames if parseable."""
    mjds: list[float] = []
    for h in headers:
        if "MJD-OBS" in h:
            try:
                v = float(h["MJD-OBS"])
                if math.isfinite(v):
                    mjds.append(v)
                    continue
            except (TypeError, ValueError):
                pass
        if "DATE-OBS" in h and h["DATE-OBS"]:
            try:
                t = Time(str(h["DATE-OBS"]).strip(), format="isot", scale="utc")
                mjds.append(float(t.mjd))
            except Exception:
                try:
                    t = Time(str(h["DATE-OBS"]).strip(), scale="utc")
                    mjds.append(float(t.mjd))
                except Exception:
                    pass
    if not mjds:
        return None, None
    mid_mjd = float(np.mean(mjds))
    mid_iso = Time(mid_mjd, format="mjd", scale="utc").isot
    return mid_iso, mid_mjd


def stack_frames(
    aligned_files: Sequence[str | Path],
    output_path: str | Path,
    combine: str = "average",
    reject: str = "ccdclip",
    detector_gain: float = 1.0,
    detector_rdnoise: float = 0.0,
    exptime_keyword: str = "EXPTIME",
    lsigma: float = 3.0,
    hsigma: float = 3.0,
    nlow: int = 1,
    nhigh: int = 1,
    filter_band: str | None = None,
    instrument_cfg: Mapping[str, Any] | None = None,
) -> Path:
    """Stack aligned 2-D science frames (pure-Python equivalent of IRAF `imcombine`)."""
    from photpipe.config import stamp_instrument_headers

    files = sorted(Path(f) for f in aligned_files)
    n_frames = len(files)
    if n_frames == 0:
        raise RuntimeError("[Stage 3] No aligned files available to stack.")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    gain_val = float(detector_gain)
    rn_val = float(detector_rdnoise)

    if n_frames == 1:
        data, hdr = _read_fits_2d(files[0])
        hdr["GAIN"] = (round(gain_val, 4), "Effective gain (e-/ADU)")
        hdr["RDNOISE"] = (round(rn_val, 4), "Effective read noise (e-)")
        hdr["NCOMBINE"] = (1, "Number of combined frames")
        hdr["COMBINE"] = ("single", "Combination mode")
        hdr["REJECT"] = ("none", "Rejection algorithm")
        _stamp_imcmb(hdr, files)
        if filter_band:
            hdr["FILTER"] = (str(filter_band), "Canonical photometric filter")
        stamp_instrument_headers(hdr, instrument_cfg, filter_band=filter_band)
        fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
        return out_p

    arrays: list[np.ndarray] = []
    headers: list[fits.Header] = []
    exptimes: list[float] = []
    for fp in files:
        arr, hdr = _read_fits_2d(fp)
        arrays.append(arr)
        headers.append(hdr)
        exp_v = None
        if exptime_keyword in hdr:
            try:
                v = float(hdr[exptime_keyword])
                if math.isfinite(v) and v > 0:
                    exp_v = v
            except (TypeError, ValueError):
                pass
        if exp_v is not None:
            exptimes.append(exp_v)

    comb = str(combine or "average").strip().lower()
    has_all_exp = len(exptimes) == n_frames
    ref_exp = float(np.mean(exptimes)) if has_all_exp else None

    # Exposure scaling (matches imcombine scale="exposure") + mode sky alignment (zero="mode")
    scaled: list[np.ndarray] = []
    for idx, arr in enumerate(arrays):
        work = arr
        if has_all_exp and ref_exp and exptimes[idx] > 0:
            work = work * (ref_exp / exptimes[idx])
        scaled.append(work)

    modes = [_robust_mode(a) for a in scaled]
    ref_mode = float(np.median(modes))
    aligned_sky = [a - (m - ref_mode) for a, m in zip(scaled, modes)]

    cube = np.stack(aligned_sky, axis=0)
    stacked = _combine_stack_arrays(
        cube,
        combine=comb,
        reject=reject,
        lsigma=lsigma,
        hsigma=hsigma,
        nlow=nlow,
        nhigh=nhigh,
        gain=gain_val,
        rdnoise=rn_val,
    )

    if comb in ("average", "mean"):
        eff_gain = n_frames * gain_val
        eff_rn = rn_val / math.sqrt(n_frames)
    elif comb == "sum":
        eff_gain = gain_val
        eff_rn = rn_val * math.sqrt(n_frames)
    elif comb == "median":
        eff_n = (2.0 / 3.0) * n_frames
        eff_gain = eff_n * gain_val
        eff_rn = rn_val / math.sqrt(eff_n)
    else:
        eff_gain = gain_val
        eff_rn = rn_val

    eff_gain = round(float(eff_gain), 4)
    eff_rn = round(float(eff_rn), 4)

    hdr = headers[0].copy()
    hdr["GAIN"] = (eff_gain, "Effective gain (e-/ADU)")
    hdr["RDNOISE"] = (eff_rn, "Effective read noise (e-)")
    hdr["NCOMBINE"] = (int(n_frames), "Number of combined frames")
    hdr["COMBINE"] = (str(comb), "Combination mode (average/sum/median)")
    hdr["REJECT"] = (str(reject), "Rejection algorithm")
    if has_all_exp:
        out_exp = float(np.sum(exptimes)) if comb == "sum" else float(np.mean(exptimes))
        hdr[exptime_keyword] = (round(out_exp, 4), "Effective exposure time (s)")

    mid_iso, mid_mjd = _compute_midpoint_times(headers)
    if mid_iso is not None:
        hdr["DATE-OBS"] = (mid_iso, "Midpoint UTC observation time")
    if mid_mjd is not None:
        hdr["MJD-OBS"] = (round(mid_mjd, 6), "Midpoint MJD observation time")

    _stamp_imcmb(hdr, files)
    if filter_band:
        hdr["FILTER"] = (str(filter_band), "Canonical photometric filter")
    stamp_instrument_headers(hdr, instrument_cfg, filter_band=filter_band)
    hdr["HISTORY"] = (
        f"Stacked {n_frames} frames via photpipe.preproc_py ({comb}/{reject}); "
        f"eff GAIN={eff_gain}, eff RDNOISE={eff_rn}"
    )

    fits.PrimaryHDU(data=stacked.astype(np.float32), header=hdr).writeto(out_p, overwrite=True, output_verify="silentfix")
    return out_p
