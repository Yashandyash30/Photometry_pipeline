# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: PyRAF
#     language: python
#     name: pyraf
# ---

# %% [markdown]
# # Stage 3 — Alignment (`astroalign`) & Coaddition (`PyRAF imcombine`)
#
# Aligns cosmic-ray-cleaned frames (`cfb_*.fit*`) to a reference frame with safe
# fractional border cropping, stacks them via PyRAF `imcombine`, and writes
# effective `GAIN`, `RDNOISE`, `NCOMBINE`, `COMBINE`, `REJECT`, and `FILTER`
# to the stacked FITS header.

# %%
import argparse
import glob
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import astroalign as aa
import numpy as np
from astropy.io import fits

# Ensure repo root is importable for photpipe.config
_REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (_REPO_ROOT / "photpipe").is_dir() and (_REPO_ROOT.parent / "photpipe").is_dir():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from photpipe.config import load_stage_context, resolve_detector_params, stamp_instrument_headers


def _resolve_stage3_backend(rcfg) -> str:
    raw = str(
        os.environ.get("PHOTPIPE_PREPROC_BACKEND")
        or ((rcfg.get("preproc") or {}).get("backend") if rcfg else None)
        or "auto"
    ).strip().lower()
    if raw == "auto":
        try:
            import importlib.util as _ilu
            return "pyraf" if _ilu.find_spec("pyraf") is not None else "python"
        except Exception:
            return "python"
    if raw in ("python", "pyraf"):
        return raw
    raise ValueError(f"Unsupported preproc.backend: {raw}")


def _iraf_safe_dir(path: str) -> str:
    abs_p = os.path.normpath(os.path.abspath(path))
    if " " not in abs_p:
        return abs_p
    tag = hashlib.md5(abs_p.encode()).hexdigest()[:10]
    link = os.path.join(tempfile.gettempdir(), f"iraf_dir_{tag}")
    if os.path.islink(link) and os.readlink(link) != abs_p:
        os.unlink(link)
    if not os.path.lexists(link):
        os.symlink(abs_p, link)
    return link


# =====================================================================
# 1. USER CONFIGURATION (Standalone defaults; overridden by run_config.yaml)
# =====================================================================
INPUT_DIR = "."
OUTPUT_DIR = "."
input_wildcard_align = "cfb_*.fit*"
output_prefix_align = "al_"
output_file_imcombine = "stacked_science.fits"

detector_gain = 5.0         # e-/ADU
detector_rdnoise = 10.0     # e-
exptime_keyword = "EXPTIME"
FILTER_BAND = "r"

align_crop_frac = 0.10      # Fractional border crop for astroalign (safe for 512x512+)
combine_option = "average"  # 'average', 'sum', or 'median'
reject_option = "ccdclip"   # 'ccdclip', 'avsigclip', or 'none'

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--config", default=None)
_parser.add_argument("--site", default=None)
_args, _ = _parser.parse_known_args()
_cfg_path = _args.config or os.environ.get("PHOTPIPE_RUN_CONFIG")
if not _cfg_path and Path("./run_config.yaml").is_file():
    _cfg_path = str(Path("./run_config.yaml").resolve())

_CTX = load_stage_context(_cfg_path, _args.site) if _cfg_path else None
if _CTX is not None:
    _rcfg = _CTX["run_cfg"]
    _icfg = _CTX["instrument_cfg"]
    _dirs = _CTX["dirs"]
    _inputs = _rcfg.get("inputs") or {}
    INPUT_DIR = str(_inputs.get("cr_cleaned_dir") or _dirs["cosmic_ray"])
    OUTPUT_DIR = str(_dirs["stack"])
    FILTER_BAND = str(_rcfg.get("filter") or FILTER_BAND)
    _tname = str((_rcfg.get("target") or {}).get("name") or "target").replace(" ", "_")
    output_file_imcombine = f"{_tname}_{FILTER_BAND}_stack.fits"
    _scfg = _rcfg.get("stack") or {}
    align_crop_frac = float(_scfg.get("align_crop_frac", align_crop_frac))
    combine_option = str(_scfg.get("combine", combine_option))
    reject_option = str(_scfg.get("reject", reject_option))
    _exptime_keys = (_icfg.get("header_map") or {}).get("exptime") or ["EXPTIME"]
    exptime_keyword = str(_exptime_keys[0])
    _det_default = resolve_detector_params(_rcfg, _icfg, header=None)
    detector_gain = float(_det_default["gain"])
    detector_rdnoise = float(_det_default["rdnoise"])
    print(f"[Stage 3] Loaded config: {_CTX['config_path']}")
else:
    _rcfg = None
    _icfg = None
    print("[Stage 3] Standalone mode (using inline configuration).")

os.makedirs(OUTPUT_DIR, exist_ok=True)
PREPROC_BACKEND = _resolve_stage3_backend(_rcfg)
SAFE_OUTPUT_DIR = _iraf_safe_dir(OUTPUT_DIR) if PREPROC_BACKEND == "pyraf" else os.path.normpath(os.path.abspath(OUTPUT_DIR))
print(f"[Stage 3] Backend: {PREPROC_BACKEND}")

# %% [markdown]
# ## 2. Functions

# %%
def safe_central_crop(data: np.ndarray, crop_frac: float = 0.10, min_size: int = 64) -> np.ndarray:
    """Safely crop image borders by crop_frac while guaranteeing >= min_size px."""
    ny, nx = data.shape
    frac = max(0.0, min(float(crop_frac), 0.40))
    dy = min(int(round(ny * frac)), max(0, (ny - min_size) // 2))
    dx = min(int(round(nx * frac)), max(0, (nx - min_size) // 2))
    y_end = ny - dy if dy > 0 else ny
    x_end = nx - dx if dx > 0 else nx
    return data[dy:y_end, dx:x_end]


def _resolve_frame_noise(header, fallback_gain, fallback_rdnoise):
    if _rcfg is not None and _icfg is not None:
        det = resolve_detector_params(_rcfg, _icfg, header=header)
        return float(det["gain"]), float(det["rdnoise"])
    return float(fallback_gain), float(fallback_rdnoise)


def align_for_imcombine(
    input_dir,
    output_dir,
    file_pattern,
    output_prefix="al_",
    detector_gain=5.0,
    detector_rdnoise=10.0,
    crop_frac=0.10,
):
    """Align FITS frames in input_dir to the first frame via astroalign and write to output_dir."""
    full_pattern = os.path.join(input_dir, file_pattern)
    image_list = sorted(glob.glob(full_pattern))
    if not image_list and (file_pattern.endswith(".fit") or file_pattern.endswith(".fits")):
        alt_pattern = os.path.join(input_dir, os.path.splitext(file_pattern)[0] + ".fit*")
        image_list = sorted(glob.glob(alt_pattern))

    if len(image_list) == 0:
        raise FileNotFoundError(f"[Alignment] No files matching '{file_pattern}' in {input_dir}")

    ref_image_path = image_list[0]
    print("\n--- Starting Alignment Pipeline ---")
    print(f"Reference image selected: {ref_image_path} ({len(image_list)} total frame(s))")

    with fits.open(ref_image_path) as hdul:
        ref_data = np.squeeze(hdul[0].data).astype(np.float64)
        ref_header = hdul[0].header.copy()

    ref_data[np.isnan(ref_data)] = np.nanmedian(ref_data)
    eff_g, eff_rn = _resolve_frame_noise(ref_header, detector_gain, detector_rdnoise)
    ref_header["GAIN"] = (round(eff_g, 4), "Detector gain (e-/ADU)")
    ref_header["RDNOISE"] = (round(eff_rn, 4), "Detector read noise (e-)")

    ref_out_path = os.path.join(output_dir, f"{output_prefix}{os.path.basename(ref_image_path)}")
    fits.writeto(ref_out_path, ref_data.astype(np.float32), ref_header, overwrite=True, output_verify="silentfix")
    print(f"[KEEP] {os.path.basename(ref_image_path)} -> {ref_out_path} (Master Reference)")

    aligned_paths = [ref_out_path]
    if len(image_list) == 1:
        print("[Alignment] Single frame — skipping astroalign transform.")
        return aligned_paths, eff_g, eff_rn

    c_ref = safe_central_crop(ref_data, crop_frac=crop_frac)

    for img_file in image_list[1:]:
        with fits.open(img_file) as hdul:
            source_data = np.squeeze(hdul[0].data).astype(np.float64)
            source_header = hdul[0].header.copy()

        source_data[np.isnan(source_data)] = np.nanmedian(source_data)
        g_i, rn_i = _resolve_frame_noise(source_header, eff_g, eff_rn)
        source_header["GAIN"] = (round(g_i, 4), "Detector gain (e-/ADU)")
        source_header["RDNOISE"] = (round(rn_i, 4), "Detector read noise (e-)")

        try:
            c_source = safe_central_crop(source_data, crop_frac=crop_frac)
            t, _ = aa.find_transform(c_source, c_ref, min_area=9, detection_sigma=2.0)
            registered_data, _ = aa.apply_transform(t, source_data, ref_data)
            out_path = os.path.join(output_dir, f"{output_prefix}{os.path.basename(img_file)}")
            fits.writeto(
                out_path,
                registered_data.astype(np.float32),
                source_header,
                overwrite=True,
                output_verify="silentfix",
            )
            aligned_paths.append(out_path)
            print(f"[KEEP] {os.path.basename(img_file)} -> {out_path} (Aligned)")
        except Exception as e:
            print(f"[REJECT] Could not align {os.path.basename(img_file)}: {e}")

    print(f"\n--- Alignment Complete: {len(aligned_paths)}/{len(image_list)} aligned ---")
    return aligned_paths, eff_g, eff_rn


def run_imcombine(
    aligned_files,
    output_path,
    combine_option,
    reject_option,
    detector_gain,
    detector_rdnoise,
    exptime_keyword,
    filter_band=None,
):
    """Stack aligned_files with PyRAF imcombine and write effective noise/stack headers."""
    file_list = sorted(aligned_files)
    N = len(file_list)
    if N == 0:
        raise RuntimeError("[Stage 3] No aligned files available to stack.")

    out_dir = os.path.dirname(output_path)
    if os.path.exists(output_path):
        os.remove(output_path)

    gain_val = float(detector_gain)
    rn_val = float(detector_rdnoise)

    if N == 1:
        with fits.open(file_list[0]) as hdul:
            data = hdul[0].data.astype(np.float32)
            hdr = hdul[0].header.copy()
        hdr["GAIN"] = (round(gain_val, 4), "Effective gain (e-/ADU)")
        hdr["RDNOISE"] = (round(rn_val, 4), "Effective read noise (e-)")
        hdr["NCOMBINE"] = (1, "Number of combined frames")
        hdr["COMBINE"] = ("single", "Combination mode")
        hdr["REJECT"] = ("none", "Rejection algorithm")
        if filter_band:
            hdr["FILTER"] = (str(filter_band), "Canonical photometric filter")
        stamp_instrument_headers(hdr, _icfg, filter_band=filter_band)
        fits.writeto(output_path, data, hdr, overwrite=True, output_verify="silentfix")
        print(f"[Stage 3] Single frame saved directly -> {output_path}")
        return output_path

    print(f"Stacking {N} frames using '{combine_option}' with '{reject_option}' rejection (backend={PREPROC_BACKEND})...")

    if PREPROC_BACKEND == "python":
        from photpipe.preproc_py import stack_frames

        stack_frames(
            aligned_files=file_list,
            output_path=output_path,
            combine=combine_option,
            reject=reject_option,
            detector_gain=gain_val,
            detector_rdnoise=rn_val,
            exptime_keyword=exptime_keyword,
            filter_band=filter_band,
            instrument_cfg=_icfg,
        )
        with fits.open(output_path) as _hs:
            _sh = _hs[0].header
            print(
                f"[Stage 3] Stack saved -> {output_path}\n"
                f"          GAIN={_sh.get('GAIN')} e-/ADU, RDNOISE={_sh.get('RDNOISE')} e-, "
                f"NCOMBINE={_sh.get('NCOMBINE')}, COMBINE={_sh.get('COMBINE')}, FILTER={filter_band}"
            )
        return output_path

    # Lazy PyRAF/IRAF import (only when PREPROC_BACKEND == "pyraf")
    if " " in os.getcwd():
        os.chdir(tempfile.gettempdir())
    from pyraf import iraf

    # Check if EXPTIME exists in reference header before enabling scale="exposure"
    with fits.open(file_list[0]) as h0:
        has_exptime = exptime_keyword in h0[0].header and float(h0[0].header[exptime_keyword] or 0) > 0
    scale_mode = "exposure" if has_exptime else "none"

    list_file = os.path.join(out_dir, "imcombine_input.list")
    with open(list_file, "w") as fh:
        for f in file_list:
            fh.write(f"{f}\n")

    iraf.immatch()
    try:
        iraf.imcombine(
            input=f"@{list_file}",
            output=output_path,
            headers="",
            bpmasks="",
            rejmasks="",
            nrejmasks="",
            expmasks="",
            sigmas="",
            imcmb="$I",
            logfile="STDOUT",
            combine=combine_option,
            reject=reject_option,
            project="no",
            outtype="real",
            outlimits="",
            offsets="none",
            masktype="none",
            maskvalue=0,
            blank=0.0,
            scale=scale_mode,
            zero="mode",
            weight="none",
            statsec="",
            expname=exptime_keyword if has_exptime else "",
            lthreshold="INDEF",
            hthreshold="INDEF",
            nlow=1,
            nhigh=1,
            nkeep=1,
            mclip="yes",
            lsigma=3.0,
            hsigma=3.0,
            rdnoise=str(rn_val),
            gain=str(gain_val),
            snoise=0.0,
            sigscale=0.1,
            pclip=-0.5,
            grow=0.0,
            mode="al",
        )
    finally:
        if os.path.exists(list_file):
            os.remove(list_file)

    if combine_option == "average":
        eff_gain = N * gain_val
        eff_rn = rn_val / np.sqrt(N)
    elif combine_option == "sum":
        eff_gain = gain_val
        eff_rn = rn_val * np.sqrt(N)
    elif combine_option == "median":
        effective_N = (2.0 / 3.0) * N
        eff_gain = effective_N * gain_val
        eff_rn = rn_val / np.sqrt(effective_N)
    else:
        print(f"Unrecognized combine option '{combine_option}'; using raw detector values.")
        eff_gain = gain_val
        eff_rn = rn_val

    eff_gain = round(float(eff_gain), 4)
    eff_rn = round(float(eff_rn), 4)

    with fits.open(output_path, mode="update") as hdul:
        hdr = hdul[0].header
        hdr["GAIN"] = (eff_gain, "Effective gain (e-/ADU)")
        hdr["RDNOISE"] = (eff_rn, "Effective read noise (e-)")
        hdr["NCOMBINE"] = (int(N), "Number of combined frames")
        hdr["COMBINE"] = (str(combine_option), "Combination mode (average/sum/median)")
        hdr["REJECT"] = (str(reject_option), "Rejection algorithm")
        if filter_band:
            hdr["FILTER"] = (str(filter_band), "Canonical photometric filter")
        stamp_instrument_headers(hdr, _icfg, filter_band=filter_band)
        hdr["HISTORY"] = (
            f"Stacked {N} frames via imcombine ({combine_option}/{reject_option}); "
            f"eff GAIN={eff_gain}, eff RDNOISE={eff_rn}"
        )
        hdul.flush()

    print(
        f"[Stage 3] Stack saved -> {output_path}\n"
        f"          GAIN={eff_gain} e-/ADU, RDNOISE={eff_rn} e-, "
        f"NCOMBINE={N}, COMBINE={combine_option}, FILTER={filter_band}"
    )
    return output_path


# %% [markdown]
# ## 3. Execute Align & Imcombine

# %%
aligned_files, resolved_gain, resolved_rdnoise = align_for_imcombine(
    input_dir=INPUT_DIR,
    output_dir=SAFE_OUTPUT_DIR,
    file_pattern=input_wildcard_align,
    output_prefix=output_prefix_align,
    detector_gain=detector_gain,
    detector_rdnoise=detector_rdnoise,
    crop_frac=align_crop_frac,
)

# %%
final_stack_path = os.path.join(SAFE_OUTPUT_DIR, output_file_imcombine)
run_imcombine(
    aligned_files=aligned_files,
    output_path=final_stack_path,
    combine_option=combine_option,
    reject_option=reject_option,
    detector_gain=resolved_gain,
    detector_rdnoise=resolved_rdnoise,
    exptime_keyword=exptime_keyword,
    filter_band=FILTER_BAND,
)
