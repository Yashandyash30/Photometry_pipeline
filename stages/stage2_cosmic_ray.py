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
#     display_name: Python (Astro Photometry)
#     language: python
#     name: astro_photometry
# ---

# %% [markdown]
# # Stage 2 — Cosmic-Ray Cleaning (`astroscrappy` / L.A.Cosmic)
#
# Cleans cosmic rays from flat-fielded science frames (`fb_*.fit*`) using
# `astroscrappy.detect_cosmics`. Supports both CLI (`--config run_config.yaml`)
# and standalone Jupyter execution.

# %%
import argparse
import glob
import os
import sys
from pathlib import Path

import astroscrappy
import numpy as np
from astropy.io import fits

# Ensure repo root is importable for photpipe.config
_REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (_REPO_ROOT / "photpipe").is_dir() and (_REPO_ROOT.parent / "photpipe").is_dir():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from photpipe.config import load_stage_context, resolve_detector_params

# =====================================================================
# 1. CONFIGURATION (Standalone defaults; overridden by run_config.yaml)
# =====================================================================
INPUT_DIR = "."
OUTPUT_DIR = "."
INPUT_PATTERN = "fb_*.fit*"
SIGCLIP = 4.5
OBJLIM = 5.0
GAIN = 5.0           # e-/ADU (single frame)
RDNOISE = 10.0       # e-     (single frame)
SATURATION = 65000.0 # ADU

# Auto-load run_config.yaml from --config, PHOTPIPE_RUN_CONFIG, or ./run_config.yaml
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
    INPUT_DIR = str(_dirs["preproc"] / "science")
    OUTPUT_DIR = str(_dirs["cosmic_ray"])
    _cr_cfg = _rcfg.get("cosmic_ray") or {}
    SIGCLIP = float(_cr_cfg.get("sigclip", SIGCLIP))
    OBJLIM = float(_cr_cfg.get("objlim", OBJLIM))
    _det_default = resolve_detector_params(_rcfg, _icfg, header=None)
    GAIN = _det_default["gain"]
    RDNOISE = _det_default["rdnoise"]
    SATURATION = _det_default["saturation"]
    print(f"[Stage 2] Loaded config: {_CTX['config_path']}")
else:
    _rcfg = None
    _icfg = None
    print("[Stage 2] Standalone mode (using inline configuration).")

# %%
# =====================================================================
# 2. EXECUTE COSMIC-RAY CLEANING
# =====================================================================
os.makedirs(OUTPUT_DIR, exist_ok=True)
flat_sci_files = sorted(glob.glob(os.path.join(INPUT_DIR, INPUT_PATTERN)))

if not flat_sci_files:
    raise FileNotFoundError(
        f"[Stage 2] No science frames found matching '{INPUT_PATTERN}' in {INPUT_DIR}"
    )

print(f"[Stage 2] Found {len(flat_sci_files)} frame(s) in {INPUT_DIR} -> {OUTPUT_DIR}")

for src_path in flat_sci_files:
    base = os.path.basename(src_path)
    out_path = os.path.join(OUTPUT_DIR, f"c{base}")
    mask_path = os.path.join(OUTPUT_DIR, f"mask_{base}")

    with fits.open(src_path) as hdul:
        data = np.squeeze(hdul[0].data).astype(np.float64)
        header = hdul[0].header.copy()

    if _rcfg is not None and _icfg is not None:
        det = resolve_detector_params(_rcfg, _icfg, header=header)
        frame_gain = det["gain"]
        frame_rn = det["rdnoise"]
        frame_sat = det["saturation"]
        src_desc = f"{det['gain_source']}/{det['rdnoise_source']}"
    else:
        frame_gain = float(GAIN)
        frame_rn = float(RDNOISE)
        frame_sat = float(SATURATION)
        src_desc = "inline"

    print(
        f"  Cleaning {base} -> c{base} "
        f"(gain={frame_gain:.3f}, rdnoise={frame_rn:.3f}, sigclip={SIGCLIP}, src={src_desc})"
    )

    crmask, clean_data = astroscrappy.detect_cosmics(
        data,
        sigclip=SIGCLIP,
        objlim=OBJLIM,
        readnoise=frame_rn,
        gain=frame_gain,
        satlevel=frame_sat,
    )

    n_cr = int(np.sum(crmask))
    header["GAIN"] = (round(frame_gain, 4), "Detector gain (e-/ADU)")
    header["RDNOISE"] = (round(frame_rn, 4), "Detector read noise (e-)")
    header["HISTORY"] = (
        f"CR cleaned via astroscrappy (sigclip={SIGCLIP}, gain={frame_gain:.3f}, "
        f"rdnoise={frame_rn:.3f}, n_pix={n_cr})"
    )

    fits.writeto(out_path, clean_data.astype(np.float32), header, overwrite=True, output_verify="silentfix")
    fits.writeto(mask_path, crmask.astype(np.uint8), header, overwrite=True, output_verify="silentfix")

print(f"[Stage 2] Complete: {len(flat_sci_files)} frame(s) cleaned -> {OUTPUT_DIR}")
