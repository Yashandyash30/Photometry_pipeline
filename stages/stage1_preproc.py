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
# # 🔭 CCD Photometric Reduction Pipeline (PyRAF / IRAF)
# ### Unified notebook — handles both 3-D FITS cubes *and* pre-unpacked science frames
#
# **Pipeline steps:**
# 1. ⚙️  Configuration  
# 2. 📦  Package setup & output-directory creation  
# 3. ✂️  Permanent Edge Trimming (Pre-Alignment)  
# 4. 🔪  (Optional) Unpack 3-D FITS cubes with `imslice`  
# 5. 🧮  Master Bias creation  
# 6. 🔧  Bias-correction → Science frames  
# 7. 🔧  Bias-correction → Flat frames  
# 8. 🎛️  Master Flat creation  
# 9. 📐  Master Flat normalisation & Bad Pixel Mask (BPM)  
# 9b. 🌌 (Optional) Night-Sky Superflat generation  
# 10. ✨  Flat-field correction & 2D illumination flattening → Science frames  
# 11. 📋  Reduction Summary  
#
# ---

# %% [markdown]
# ### Optional Pipeline Features — Guide & When to Use
#
# | Option | Default | What it does | When to set `True` | When to set `False` |
# | :--- | :---: | :--- | :--- | :--- |
# | **`APPLY_ILLUM_FLATTEN`** (Cell 10) | `True` | Fits and removes large-scale 2D sky gradients, airmass tilts, and residual corner vignetting (controlled by `ILLUM_BOX_SIZE`: 64 px standard, 32–48 px steep gradients, 128 px smooth fields) while preserving stellar flux. | Recommended for almost all optical imaging datasets, especially with twilight flats or moonlight/airmass gradients. | Fields dominated by large extended objects (e.g., nearby galaxies/nebulae filling the frame) where 2D background fitting could oversubtract real extended emission. |
# | **`ENABLE_DONUT_MASK`** (Cell 9) | `False` | Adds manually specified `(x, y, radius)` circles from `DONUT_MASK_CIRCLES` (FITS 1-based coords) to `BPM.fits` so PyRAF/DAOPHOT ignores those pixels. | Dust moved between flat and science exposures (filter-wheel shift / gravity sag) leaving known bright/dark donut rings at fixed detector coordinates. | Clean flats, or when `DONUT_MASK_CIRCLES` still holds coordinates from a different instrument/run. |
# | **`AUTO_DETECT_DONUTS`** (Cell 9) | `True` | Automatically flags strong localized ring/dust anomalies in `NormMasterFlat` exceeding `DONUT_SIGMA_THRESH` (default `4.5σ`) into `BPM.fits`. | Standard optical flats where uncatalogued dust spots or cosmetic defects may exist. | Very noisy/low-SNR flats or strong sharp vignetting where auto-detection produces false-positive masks. |
# | **`ENABLE_SUPERFLAT`** (Cell 9b) | `False` | Stacks science frames (with star rejection) to construct a night-sky superflat (`MasterSuperFlat.fits`). | You have **>= 15–30 widely dithered** (>20 px) science frames in a **sparse field** (or near-IR J/H/K where night sky dominates twilight). | Few frames (< 10), undithered/small-dither sequences, or crowded fields — stacking few frames injects Poisson noise and leaves dark "ghost star" potholes. |
# | **`USE_SUPERFLAT_FOR_SCIENCE`** (Cell 10) | `False` | Flat-fields science frames using `MasterSuperFlat.fits` instead of the twilight `NormMasterFlat.fits`. | Only when `ENABLE_SUPERFLAT = True` and you have visually verified the superflat is cleaner than the twilight flat. | Whenever using standard twilight/dome flats (most optical datasets with 2–10 frames). |

# %% [markdown]
# ##  Cell 1 — Configuration
# > **Edit only this cell.** All other cells read from these variables.

# %%
# ╔══════════════════════════════════════════════════════════════╗
# ║              USER CONFIGURATION — EDIT HERE ONLY            ║
# ╚══════════════════════════════════════════════════════════════╝

import argparse
import os
import sys
from pathlib import Path

# Ensure repo root is importable for photpipe.config / photpipe.classifier
_REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (_REPO_ROOT / "photpipe").is_dir() and (_REPO_ROOT.parent / "photpipe").is_dir():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from photpipe.config import load_stage_context, resolve_detector_params
from photpipe.classifier import (
    classify_raw_directory,
    find_files_ci,
    format_manifest_summary,
    load_frames_manifest,
    write_frames_manifest,
)

# ==============================================================
# PART A — CHANGE EVERY RUN (Paths, File Patterns & Detector)
# ==============================================================

# ── A1. Paths & Input Mode ─────────────────────────────────────
RAW_DATA_DIR       = '.'           # Folder with raw .fit/.fits files ('.' = current dir)
OUTPUT_DIR         = './reduced_z'   # Creates bias/ | flats/ | science/ inside
SCIENCE_INPUT_MODE = 'unstacked'   # 'unstacked' (2-D frames) | 'cube' (3-D cubes to imslice)
LAYOUT_MODE        = 'per_filter'  # 'per_filter' | 'mixed_night'
FILTER_BAND        = 'z'
PIPELINE_MODE      = 'semi-auto'   # 'semi-auto' | 'auto'

# ── A2. File Glob Patterns (relative to RAW_DATA_DIR) ──────────
BIAS_PATTERN       = 'Bias_*.fit*'      # raw bias frames
FLAT_PATTERN       = 'flat_z_0.5s_*.fit*'    # raw flat frames
UNSTACKED_PATTERN  = '261010A_z_*.fit*' # 2-D science frames (when mode = 'unstacked')
CUBE_PATTERN       = '261010A_z_*.fit*' # 3-D science cubes  (when mode = 'cube')

# ── A3. Detector Parameters ────────────────────────────────────
RDNOISE            = 10.0          # e⁻     — detector read noise
GAIN               = 5.0           # e⁻/ADU — detector gain


# ==============================================================
# PART B — OPTIONAL FEATURES (Set True to enable, False to skip)
# ==============================================================

ENABLE_TRIM               = True   # Cell 3  : permanent edge/overscan trimming
TRIM_MODE                 = 'auto' # 'auto' | 'header' | 'manual'
TRIM_MAX_PX               = 220    # worst-case max px per edge for auto-trim (reject-to-0)
APPLY_ILLUM_FLATTEN       = True   # Cell 10 : 2D sky-gradient & vignetting flattening
ENABLE_DONUT_MASK         = False  # Cell 9  : mask manual DONUT_MASK_CIRCLES in BPM
INTERACTIVE_DONUTS        = False  # Cell 9  : interactive Matplotlib donut picker (semi-auto)
AUTO_DETECT_DONUTS        = True   # Cell 9  : auto-detect strong dust rings in flat
ENABLE_SUPERFLAT          = False  # Cell 9b : build night-sky superflat (needs >=15 dithered frames)
USE_SUPERFLAT_FOR_SCIENCE = False  # Cell 10 : flat-field with superflat instead of twilight flat


# ==============================================================
# PART C — ADVANCED / RARELY CHANGED PARAMETERS
# ==============================================================

# ── C1. Edge Trimming (used only if ENABLE_TRIM = True) ────────
TRIM_INPUT_DIR      = RAW_DATA_DIR       # RAW_DATA_DIR or DIR_SCIENCE
TRIM_OUTPUT_DIR     = None               # None → DIR_SCIENCE (or set RAW_DATA_DIR)
TRIM_INPUT_WILDCARD = UNSTACKED_PATTERN  # e.g. '261010A_i_*.fit*' or 'fb_*.fit*'
TRIM_BOTTOM         = 0                  # px to cut from bottom (Y=0)
TRIM_LEFT           = 0                  # px to cut from left   (X=0)
TRIM_TOP            = 0                  # px to cut from top
TRIM_RIGHT          = 0                  # px to cut from right
TRIM_OUTPUT_PREFIX  = 't'

# ── C2. Bad Pixel Mask, Illumination & Donut Settings ──────────
BPM_FLAT_THRESH    = 0.35          # Normalized flat floor; pixels below are masked in BPM
ILLUM_BOX_SIZE     = 64            # Mesh size (px) for 2D background surface (32–128)
DONUT_SIGMA_THRESH = 4.5           # Sigma threshold for AUTO_DETECT_DONUTS
DONUT_MASK_CIRCLES = [             # Used only if ENABLE_DONUT_MASK = True; (x, y, r) in FITS coords
    (659, 1072, 28),
    (1534, 647, 22),
]

# ── C3. Night-Sky Superflat (used only if ENABLE_SUPERFLAT = True)
SUPERFLAT_MIN_FRAMES = 5
SUPERFLAT_NAME       = 'MasterSuperFlat.fits'

# ── C4. IRAF Combine & Cube Slicing Parameters ─────────────────
BIAS_COMBINE    = 'average'        # 'average' | 'median' | 'sum'
BIAS_REJECT     = 'minmax'         # 'minmax'  | 'sigclip' | 'avsigclip'
BIAS_NLOW       = 0
BIAS_NHIGH      = 1

FLAT_COMBINE    = 'median'         # 'median'  | 'average' | 'sum'
FLAT_REJECT     = 'avsigclip'      # 'avsigclip' | 'sigclip' | 'minmax'
FLAT_LSIGMA     = 3.0
FLAT_HSIGMA     = 3.0
FLAT_SCALE      = 'mode'           # 'mode' | 'mean' | 'median' | 'none'

SLICE_DIMENSION = 3                # Z-axis for 3-D cube imslice (cube mode only)

# ── C5. File Prefixes & Master Output Names ────────────────────
PREFIX_BIAS_CORR      = 'b_'       # bias-subtracted files
PREFIX_FLAT_CORR      = 'f'        # flat-fielded files (stacks with bias → fb_)
MASTER_BIAS_NAME      = 'MasterBias.fits'
MASTER_FLAT_NAME      = 'MasterFlat.fits'
NORM_MASTER_FLAT_NAME = 'NormMasterFlat.fits'
BPM_NAME              = 'BPM.fits'

# ╔══════════════════════════════════════════════════════════════╗
# ║                 END OF USER CONFIGURATION                    ║
# ╚══════════════════════════════════════════════════════════════╝

# ── Optional run_config.yaml override (--config / env / ./run_config.yaml) ──
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument('--config', default=None)
_parser.add_argument('--site', default=None)
_args, _ = _parser.parse_known_args()
_cfg_path = _args.config or os.environ.get('PHOTPIPE_RUN_CONFIG')
if not _cfg_path and Path('./run_config.yaml').is_file():
    _cfg_path = str(Path('./run_config.yaml').resolve())

_CTX = load_stage_context(_cfg_path, _args.site) if _cfg_path else None
_MANIFEST_PATH = None
_SHARED_BIAS_DIR = None

if _CTX is not None:
    _rcfg = _CTX['run_cfg']
    _icfg = _CTX['instrument_cfg']
    _dirs = _CTX['dirs']
    _pcfg = _rcfg.get('preproc') or {}

    RAW_DATA_DIR       = str(_rcfg.get('raw_dir', RAW_DATA_DIR))
    OUTPUT_DIR         = str(_dirs['preproc'])
    LAYOUT_MODE        = str(_rcfg.get('layout', 'per_filter'))
    FILTER_BAND        = str(_rcfg.get('filter', FILTER_BAND))
    PIPELINE_MODE      = str(_rcfg.get('mode', PIPELINE_MODE))
    SCIENCE_INPUT_MODE = str(_pcfg.get('science_input_mode', SCIENCE_INPUT_MODE))

    BIAS_PATTERN       = str(_pcfg.get('bias_pattern', BIAS_PATTERN)).format(filter=FILTER_BAND)
    FLAT_PATTERN       = str(_pcfg.get('flat_pattern', FLAT_PATTERN)).format(filter=FILTER_BAND)
    _sci_pat           = _pcfg.get('science_pattern') or UNSTACKED_PATTERN
    UNSTACKED_PATTERN  = str(_sci_pat).format(filter=FILTER_BAND)
    CUBE_PATTERN       = str(_pcfg.get('cube_pattern') or _sci_pat).format(filter=FILTER_BAND)

    ENABLE_TRIM               = bool(_pcfg.get('enable_trim', ENABLE_TRIM))
    TRIM_MODE                 = str(_pcfg.get('trim_mode', TRIM_MODE) or 'auto').strip().lower()
    TRIM_MAX_PX               = int(_pcfg.get('trim_max_px', TRIM_MAX_PX) or 220)
    _trim_cfg                 = _pcfg.get('trim') or (_icfg.get('mode_config') or {}).get('trim') or {}
    TRIM_BOTTOM               = int(_trim_cfg.get('bottom', TRIM_BOTTOM) or 0)
    TRIM_LEFT                 = int(_trim_cfg.get('left', TRIM_LEFT) or 0)
    TRIM_TOP                  = int(_trim_cfg.get('top', TRIM_TOP) or 0)
    TRIM_RIGHT                = int(_trim_cfg.get('right', TRIM_RIGHT) or 0)

    APPLY_ILLUM_FLATTEN       = bool(_pcfg.get('apply_illum_flatten', APPLY_ILLUM_FLATTEN))
    ILLUM_BOX_SIZE            = int(_pcfg.get('illum_box_size', ILLUM_BOX_SIZE))
    AUTO_DETECT_DONUTS        = bool(_pcfg.get('auto_detect_donuts', AUTO_DETECT_DONUTS))
    DONUT_SIGMA_THRESH        = float(_pcfg.get('donut_sigma_thresh', DONUT_SIGMA_THRESH))
    ENABLE_DONUT_MASK         = bool(_pcfg.get('enable_donut_mask', ENABLE_DONUT_MASK))
    INTERACTIVE_DONUTS        = bool(_pcfg.get('interactive_donuts', INTERACTIVE_DONUTS))
    DONUT_MASK_CIRCLES        = [tuple(c) for c in (_pcfg.get('donut_mask_circles') or [])]
    ENABLE_SUPERFLAT          = bool(_pcfg.get('enable_superflat', ENABLE_SUPERFLAT))
    USE_SUPERFLAT_FOR_SCIENCE = bool(_pcfg.get('use_superflat_for_science', USE_SUPERFLAT_FOR_SCIENCE))
    BPM_FLAT_THRESH           = float(_pcfg.get('bpm_flat_thresh', BPM_FLAT_THRESH))
    BIAS_COMBINE              = str(_pcfg.get('bias_combine', BIAS_COMBINE))
    BIAS_REJECT               = str(_pcfg.get('bias_reject', BIAS_REJECT))
    BIAS_NLOW                 = int(_pcfg.get('bias_nlow', BIAS_NLOW))
    BIAS_NHIGH                = int(_pcfg.get('bias_nhigh', BIAS_NHIGH))
    FLAT_COMBINE              = str(_pcfg.get('flat_combine', FLAT_COMBINE))
    FLAT_REJECT               = str(_pcfg.get('flat_reject', FLAT_REJECT))
    FLAT_LSIGMA               = float(_pcfg.get('flat_lsigma', FLAT_LSIGMA))
    FLAT_HSIGMA               = float(_pcfg.get('flat_hsigma', FLAT_HSIGMA))
    FLAT_SCALE                = str(_pcfg.get('flat_scale', FLAT_SCALE))
    SUPERFLAT_MIN_FRAMES      = int(_pcfg.get('superflat_min_frames', SUPERFLAT_MIN_FRAMES))
    SLICE_DIMENSION           = int(_pcfg.get('slice_dimension', SLICE_DIMENSION))

    _det_default = resolve_detector_params(_rcfg, _icfg, header=None)
    GAIN         = float(_det_default['gain'])
    RDNOISE      = float(_det_default['rdnoise'])

    _cls_cfg = _rcfg.get('classifier') or {}
    _MANIFEST_PATH = Path(_cls_cfg['frames_manifest']) if _cls_cfg.get('frames_manifest') else _dirs['frames_manifest']
    _SHARED_BIAS_DIR = _dirs['root'].parent / 'shared_bias'
    print(f"[Stage 1] Loaded config: {_CTX['config_path']} (filter={FILTER_BAND}, layout={LAYOUT_MODE})")
else:
    _rcfg = None
    _icfg = None
    print("[Stage 1] Standalone mode (using inline configuration).")

# ── Derived absolute paths (do NOT edit below this line) ───────
import hashlib
import tempfile

# PyRAF/IRAF cannot handle spaces in paths; expose CWD via a space-free /tmp symlink if needed
if '_ORIG_CWD' not in globals():
    _ORIG_CWD = os.getcwd()

def _iraf_safe_dir(path):
    abs_p = os.path.normpath(path if os.path.isabs(path) else os.path.join(_ORIG_CWD, path))
    if ' ' not in abs_p:
        return abs_p
    tag = hashlib.md5(abs_p.encode()).hexdigest()[:10]
    link = os.path.join(tempfile.gettempdir(), f"iraf_dir_{tag}")
    if os.path.islink(link) and os.readlink(link) != abs_p:
        os.unlink(link)
    if not os.path.lexists(link):
        os.symlink(abs_p, link)
    return link

_SAFE_CWD = _iraf_safe_dir(_ORIG_CWD)
def _resolve_dir(p):
    return _iraf_safe_dir(p) if os.path.isabs(p) else os.path.normpath(os.path.join(_SAFE_CWD, p))

RAW_DATA_DIR = _resolve_dir(RAW_DATA_DIR)
_OUTPUT_ROOT = _resolve_dir(OUTPUT_DIR)

DIR_BIAS    = os.path.join(_OUTPUT_ROOT, 'bias')
DIR_FLATS   = os.path.join(_OUTPUT_ROOT, 'flats')
DIR_SCIENCE = os.path.join(_OUTPUT_ROOT, 'science')

TRIM_INPUT_DIR  = _resolve_dir(TRIM_INPUT_DIR)
TRIM_OUTPUT_DIR = DIR_SCIENCE if TRIM_OUTPUT_DIR is None else _resolve_dir(TRIM_OUTPUT_DIR)

MASTER_BIAS_PATH      = os.path.join(DIR_BIAS,  MASTER_BIAS_NAME)
MASTER_FLAT_PATH      = os.path.join(DIR_FLATS, MASTER_FLAT_NAME)
NORM_MASTER_FLAT_PATH = os.path.join(DIR_FLATS, NORM_MASTER_FLAT_NAME)
SUPERFLAT_PATH        = os.path.join(DIR_FLATS, SUPERFLAT_NAME)
BPM_PATH              = os.path.join(DIR_FLATS, BPM_NAME)
BPM_SCIENCE_PATH      = os.path.join(DIR_SCIENCE, BPM_NAME)

print("✅ Configuration loaded.")
print(f"   RAW_DATA_DIR   : {RAW_DATA_DIR}")
print(f"   OUTPUT_DIR     : {_OUTPUT_ROOT}")
print(f"   Mode           : {SCIENCE_INPUT_MODE}")
print(f"   Bias / Flats / Science : {DIR_BIAS} | {DIR_FLATS} | {DIR_SCIENCE}")
print("   Options        :"
      f" trim={'ON' if ENABLE_TRIM else 'OFF'}"
      f" | illum_flatten={'ON' if APPLY_ILLUM_FLATTEN else 'OFF'}"
      f" | manual_donuts={'ON' if ENABLE_DONUT_MASK else 'OFF'}"
      f" | auto_donuts={'ON' if AUTO_DETECT_DONUTS else 'OFF'}"
      f" | superflat={'ON' if ENABLE_SUPERFLAT else 'OFF'}")


# %% [markdown]
# ##  Cell 2 — Package Setup & Output Directories

# %%
import glob
import shutil
import tempfile

# Resolve execution backend: 'python' (PyRAF-free numpy/astropy/ccdproc) | 'pyraf' (legacy IRAF)
_raw_backend = str(
    os.environ.get("PHOTPIPE_PREPROC_BACKEND")
    or ((_rcfg.get("preproc") or {}).get("backend") if _rcfg else None)
    or "auto"
).strip().lower()
if _raw_backend == "auto":
    try:
        import importlib.util as _ilu
        PREPROC_BACKEND = "pyraf" if _ilu.find_spec("pyraf") is not None else "python"
    except Exception:
        PREPROC_BACKEND = "python"
elif _raw_backend in ("python", "pyraf"):
    PREPROC_BACKEND = _raw_backend
else:
    raise ValueError(f"Unsupported preproc.backend: {_raw_backend}")

iraf = None
if PREPROC_BACKEND == "pyraf":
    # PyRAF/IRAF splits paths on spaces — switch cwd to /tmp before importing pyraf
    if ' ' in os.getcwd():
        os.chdir(tempfile.gettempdir())
    from pyraf import iraf  # type: ignore[no-redef]
    # ── Load IRAF packages ─────────────────────────────────────
    iraf.noao()
    iraf.imred()
    iraf.ccdred()
    iraf.images()
    iraf.imutil()
    print("✅ IRAF/PyRAF backend loaded (PREPROC_BACKEND=pyraf).")
else:
    from photpipe import preproc_py
    print("✅ Pure-Python backend loaded (PREPROC_BACKEND=python; PyRAF not required).")

# ── Create output directories ──────────────────────────────────
for label, path in [('bias', DIR_BIAS), ('flats', DIR_FLATS), ('science', DIR_SCIENCE)]:
    os.makedirs(path, exist_ok=True)
    print(f"   📁 {label:8s} → {path}")

print("\n✅ Output directories ready.")

# ── Helper: case-insensitive glob relative to RAW_DATA_DIR ─────
def find_files(pattern, base=RAW_DATA_DIR, fallback_kind=None, filter_band=None):
    """Case-insensitive FITS glob inside *base* with optional typo-forgiving bias/flat fallback."""
    return [
        _iraf_safe_dir(p)
        for p in find_files_ci(
            base,
            pattern,
            fallback_kind=fallback_kind,
            filter_band=filter_band,
            instrument_cfg=_icfg,
        )
    ]

# ── Helper: write an IRAF @-list file ──────────────────────────
def write_list(paths, list_path):
    """Write *paths* (one per line) to *list_path* for IRAF @-file syntax."""
    with open(list_path, 'w') as fh:
        for p in paths:
            fh.write(p + '\n')
    print(f"   📝 List written: {list_path}  ({len(paths)} entries)")



# ── Discover raw bias / flat / science inputs (manifest or glob) ──
from astropy.io import fits as _fits_pre

RAW_BIAS_FILES = []
RAW_FLAT_FILES = []
RAW_SCIENCE_FILES = []
_MANIFEST = None

if _CTX is not None and (LAYOUT_MODE == 'mixed_night' or (_MANIFEST_PATH is not None and _MANIFEST_PATH.exists())):
    if _MANIFEST_PATH.exists():
        _MANIFEST = load_frames_manifest(_MANIFEST_PATH)
        print(f"📋 Loaded frames manifest: {_MANIFEST_PATH}")
    else:
        _MANIFEST = classify_raw_directory(RAW_DATA_DIR, _rcfg, _icfg)
        write_frames_manifest(_MANIFEST, _MANIFEST_PATH)
        print(f"📋 Generated frames manifest: {_MANIFEST_PATH}")
    print(format_manifest_summary(_MANIFEST))

    _dom_shape = _MANIFEST.get('dominant_shape')
    _bias_map = _MANIFEST.get('bias') or {}
    if _dom_shape and _dom_shape in _bias_map:
        RAW_BIAS_FILES = [_iraf_safe_dir(p) for p in _bias_map[_dom_shape]]
    elif _bias_map:
        RAW_BIAS_FILES = [_iraf_safe_dir(p) for p in next(iter(_bias_map.values()))]
    RAW_FLAT_FILES = [_iraf_safe_dir(p) for p in (_MANIFEST.get('flats') or {}).get(FILTER_BAND, [])]
    RAW_SCIENCE_FILES = [_iraf_safe_dir(p) for p in (_MANIFEST.get('science') or {}).get(FILTER_BAND, [])]
else:
    RAW_BIAS_FILES = find_files(BIAS_PATTERN, fallback_kind='bias')
    RAW_FLAT_FILES = find_files(FLAT_PATTERN, fallback_kind='flat', filter_band=FILTER_BAND)
    if SCIENCE_INPUT_MODE == 'unstacked':
        RAW_SCIENCE_FILES = find_files(UNSTACKED_PATTERN)

# Resolve detector GAIN / RDNOISE from first science frame header when configured
if _CTX is not None and RAW_SCIENCE_FILES:
    try:
        with _fits_pre.open(RAW_SCIENCE_FILES[0]) as _h0:
            _det = resolve_detector_params(_rcfg, _icfg, header=_h0[0].header)
            GAIN = float(_det['gain'])
            RDNOISE = float(_det['rdnoise'])
            print(f"🔧 Detector params: GAIN={GAIN:.3f} ({_det['gain_source']}), RDNOISE={RDNOISE:.3f} ({_det['rdnoise_source']})")
    except Exception as _exc:
        print(f"⚠️  Could not read header from {RAW_SCIENCE_FILES[0]}: {_exc}")

# Active lists updated by Cell 3 (trim) and Cell 4 (imslice)
ACTIVE_BIAS_FILES    = list(RAW_BIAS_FILES)
ACTIVE_FLAT_FILES    = list(RAW_FLAT_FILES)
ACTIVE_SCIENCE_FILES = list(RAW_SCIENCE_FILES)


# %% [markdown]
# ##  Cell 3 — Permanent Edge Trimming (Pre-Alignment)

# %%
# =====================================================================
# 3. Permanent Edge Trimming (Pre-Alignment, Auto/Header/Manual)
# =====================================================================
import os
import glob
import numpy as np
from astropy.io import fits
from photpipe.trim import (
    detect_overscan_trim,
    save_trim_diagnostic_plot as _pp_save_trim_plot,
    trim_frame_list as _pp_trim_frame_list,
    _open_fits_2d,
)

def trim_frame_list(files, out_dir, trim_bottom=0, trim_left=0, trim_top=0, trim_right=0, out_prefix="t"):
    """Asymmetrically trim a list of 2-D FITS frames (updating CRPIX1/CRPIX2); no-op when all 0."""
    if not files:
        return []
    if int(trim_bottom) == 0 and int(trim_left) == 0 and int(trim_top) == 0 and int(trim_right) == 0:
        return list(files)
    print(f"✂️ Trimming {len(files)} file(s) -> {out_dir} [T:{trim_top}, R:{trim_right}, B:{trim_bottom}, L:{trim_left}]")
    return _pp_trim_frame_list(
        files, out_dir,
        trim_bottom=trim_bottom, trim_left=trim_left, trim_top=trim_top, trim_right=trim_right,
        out_prefix=out_prefix,
    )

# Detect 3-D science cubes early so Cell 3 never tries to 2-D-trim an unpacked cube
_AUTO_CUBE_FILES = []
if SCIENCE_INPUT_MODE == 'unstacked' and RAW_SCIENCE_FILES:
    for _sf in RAW_SCIENCE_FILES:
        try:
            _shdr = fits.getheader(_sf, 0)
            if int(_shdr.get('NAXIS', 0)) == 3 and int(_shdr.get('NAXIS3', 0)) > 1:
                _AUTO_CUBE_FILES.append(_sf)
        except Exception:
            pass
    if _AUTO_CUBE_FILES:
        print(
            f"⚠️  Auto-detected {len(_AUTO_CUBE_FILES)} 3-D FITS cube(s) (NAXIS=3) in unstacked mode — "
            "automatically switching to imslice unpacking!"
        )
        SCIENCE_INPUT_MODE = 'cube'

_TRIM_RESOLVED = False
_TRIM_SOURCE = 'disabled'
_MANUAL_TRIM_DICT = {
    'bottom': int(TRIM_BOTTOM),
    'left': int(TRIM_LEFT),
    'top': int(TRIM_TOP),
    'right': int(TRIM_RIGHT),
}

def _resolve_and_apply_trim(bias_list, flat_list, sci_2d_list):
    """Resolve common (T, R, B, L) trim margins and apply consistently across 2-D frames."""
    global TRIM_BOTTOM, TRIM_LEFT, TRIM_TOP, TRIM_RIGHT, _TRIM_RESOLVED, _TRIM_SOURCE
    res = detect_overscan_trim(
        flat_files=flat_list,
        science_files=sci_2d_list,
        trim_mode=TRIM_MODE,
        manual_trim=_MANUAL_TRIM_DICT,
        enable_trim=ENABLE_TRIM,
        max_trim_px=TRIM_MAX_PX,
    )
    TRIM_BOTTOM = int(res['bottom'])
    TRIM_LEFT = int(res['left'])
    TRIM_TOP = int(res['top'])
    TRIM_RIGHT = int(res['right'])
    _TRIM_SOURCE = str(res.get('source', 'none'))
    _TRIM_RESOLVED = True

    for _tw in (res.get('warnings') or []):
        print(f"[WARN] {_tw}")
    print(
        f"[Trim] Resolved margins: top={TRIM_TOP}, right={TRIM_RIGHT}, bottom={TRIM_BOTTOM}, left={TRIM_LEFT} "
        f"(mode={TRIM_MODE}, max_px={TRIM_MAX_PX}, source={_TRIM_SOURCE})"
    )
    _trim_png_out = _pp_save_trim_plot(
        os.path.join(_OUTPUT_ROOT, 'stage1_trim_check.png'),
        science_file=sci_2d_list[0] if sci_2d_list else None,
        flat_file=flat_list[0] if flat_list else None,
        bias_file=bias_list[0] if bias_list else None,
        trim_bottom=TRIM_BOTTOM,
        trim_left=TRIM_LEFT,
        trim_top=TRIM_TOP,
        trim_right=TRIM_RIGHT,
        source=_TRIM_SOURCE,
        warnings_list=res.get('warnings') or [],
    )
    if _trim_png_out is not None:
        print(f"  [Output] Trim check PNG -> {_trim_png_out}")
    if TRIM_BOTTOM == 0 and TRIM_LEFT == 0 and TRIM_TOP == 0 and TRIM_RIGHT == 0:
        print("ℹ️  Resolved trim margins are all 0 — skipping redundant trim writes.")
        return list(bias_list), list(flat_list), list(sci_2d_list)

    # Verify matching 2-D shapes across bias/flat/science before applying common tuple
    shapes = set()
    for _p in (list(bias_list[:1]) + list(flat_list[:1]) + list(sci_2d_list[:1])):
        _ld = _open_fits_2d(_p)
        if _ld is not None:
            shapes.add(_ld[0].shape)
    if len(shapes) > 1:
        print(f"⚠️  Mismatched 2-D frame shapes across bias/flat/science ({sorted(shapes)}); skipping trim.")
        return list(bias_list), list(flat_list), list(sci_2d_list)

    b_out = trim_frame_list(bias_list, DIR_BIAS, TRIM_BOTTOM, TRIM_LEFT, TRIM_TOP, TRIM_RIGHT, TRIM_OUTPUT_PREFIX)
    f_out = trim_frame_list(flat_list, DIR_FLATS, TRIM_BOTTOM, TRIM_LEFT, TRIM_TOP, TRIM_RIGHT, TRIM_OUTPUT_PREFIX)
    s_out = trim_frame_list(sci_2d_list, DIR_SCIENCE, TRIM_BOTTOM, TRIM_LEFT, TRIM_TOP, TRIM_RIGHT, TRIM_OUTPUT_PREFIX)
    print("\n✅ Trimming complete! Downstream bias/flat/science steps will use trimmed frames.")
    return b_out, f_out, s_out

if ENABLE_TRIM and SCIENCE_INPUT_MODE == 'unstacked':
    ACTIVE_BIAS_FILES, ACTIVE_FLAT_FILES, ACTIVE_SCIENCE_FILES = _resolve_and_apply_trim(
        RAW_BIAS_FILES, RAW_FLAT_FILES, RAW_SCIENCE_FILES
    )
elif not ENABLE_TRIM:
    print("ℹ️  ENABLE_TRIM = False — edge trimming step skipped.")
    if SCIENCE_INPUT_MODE == 'unstacked':
        _trim_png_out = _pp_save_trim_plot(
            os.path.join(_OUTPUT_ROOT, 'stage1_trim_check.png'),
            science_file=RAW_SCIENCE_FILES[0] if RAW_SCIENCE_FILES else None,
            flat_file=RAW_FLAT_FILES[0] if RAW_FLAT_FILES else None,
            bias_file=RAW_BIAS_FILES[0] if RAW_BIAS_FILES else None,
            trim_bottom=0, trim_left=0, trim_top=0, trim_right=0,
            source='disabled',
        )
        if _trim_png_out is not None:
            print(f"  [Output] Trim check PNG -> {_trim_png_out}")
else:
    print("ℹ️  Cube mode detected — trim margins will be resolved and applied after Cell 4 cube unpacking.")


# %% [markdown]
# ##  Cell 4 — (Optional) Unpack 3-D FITS Cubes with `imslice`
# > **Skipped automatically** when `SCIENCE_INPUT_MODE = 'unstacked'`.

# %%
# This cell only runs when SCIENCE_INPUT_MODE == 'cube'.
# Sliced frames are written directly into DIR_SCIENCE so that
# subsequent cells always look in the same place regardless of mode.

if SCIENCE_INPUT_MODE == 'cube':
    cube_files = _AUTO_CUBE_FILES if _AUTO_CUBE_FILES else find_files(CUBE_PATTERN)
    if not cube_files:
        print(f"⚠️  No cube files matched pattern '{CUBE_PATTERN}' in {RAW_DATA_DIR}")
    else:
        print(f"Found {len(cube_files)} cube file(s) to slice:\n")
        for cube in cube_files:
            base     = os.path.splitext(os.path.basename(cube))[0]
            out_root = os.path.join(DIR_SCIENCE, base + '_slice')
            print(f"  Slicing  {os.path.basename(cube)}  →  {out_root}NNN.fits")
            if PREPROC_BACKEND == "python":
                preproc_py.slice_fits_cube(cube, out_root, slice_dimension=SLICE_DIMENSION)
            else:
                try:
                    iraf.imslice(
                        input          = cube,
                        output         = out_root,
                        slice_dimension= SLICE_DIMENSION,
                        verbose        = 'yes',
                        mode           = 'h'
                    )
                except iraf.IrafError as exc:
                    print(f"  ⚠️  imslice failed for {cube}:\n     {exc}")
        print("\n✅ All cubes sliced into:", DIR_SCIENCE)

    _sliced_sci = sorted(glob.glob(os.path.join(DIR_SCIENCE, '*_slice*.fit*')))
    _sliced_sci = [
        f for f in _sliced_sci
        if not os.path.basename(f).startswith((PREFIX_BIAS_CORR, PREFIX_FLAT_CORR, TRIM_OUTPUT_PREFIX))
    ]
    if ENABLE_TRIM and not _TRIM_RESOLVED:
        ACTIVE_BIAS_FILES, ACTIVE_FLAT_FILES, ACTIVE_SCIENCE_FILES = _resolve_and_apply_trim(
            RAW_BIAS_FILES, RAW_FLAT_FILES, _sliced_sci
        )
    else:
        ACTIVE_SCIENCE_FILES = _sliced_sci
        if not ENABLE_TRIM:
            _trim_png_out = _pp_save_trim_plot(
                os.path.join(_OUTPUT_ROOT, 'stage1_trim_check.png'),
                science_file=_sliced_sci[0] if _sliced_sci else None,
                flat_file=RAW_FLAT_FILES[0] if RAW_FLAT_FILES else None,
                bias_file=RAW_BIAS_FILES[0] if RAW_BIAS_FILES else None,
                trim_bottom=0, trim_left=0, trim_top=0, trim_right=0,
                source='disabled',
            )
            if _trim_png_out is not None:
                print(f"  [Output] Trim check PNG -> {_trim_png_out}")

elif SCIENCE_INPUT_MODE == 'unstacked':
    print("ℹ️  Mode = 'unstacked' — imslice step skipped.")
    print("   Pre-sliced science frames will be read from RAW_DATA_DIR in the next steps.")
else:
    raise ValueError(f"SCIENCE_INPUT_MODE must be 'cube' or 'unstacked', got '{SCIENCE_INPUT_MODE}'")


# %% [markdown]
# ##  Cell 5 — Master Bias Creation (with Shape-Matched Shared Reuse)

# %%
bias_files = list(ACTIVE_BIAS_FILES)

if not bias_files:
    raise FileNotFoundError(
        f"No bias frames found matching '{BIAS_PATTERN}' in {RAW_DATA_DIR}\n"
        "  ↳ Check BIAS_PATTERN / frames_manifest and RAW_DATA_DIR in the Configuration cell."
    )

with fits.open(bias_files[0]) as _hb:
    _b_shape = np.squeeze(_hb[0].data).shape
_bias_shape_tag = f"{_b_shape[0]}x{_b_shape[1]}"
_shared_mb_path = (
    os.path.join(_iraf_safe_dir(str(_SHARED_BIAS_DIR)), f"MasterBias_{_bias_shape_tag}.fits")
    if _SHARED_BIAS_DIR is not None else None
)

if _shared_mb_path and os.path.exists(_shared_mb_path):
    shutil.copy2(_shared_mb_path, MASTER_BIAS_PATH)
    print(f"♻️  Reused shape-matched Master Bias ({_bias_shape_tag}) -> {MASTER_BIAS_PATH}")
else:
    print(f"Found {len(bias_files)} bias frame(s) ({_bias_shape_tag}).")
    bias_list_path = os.path.join(DIR_BIAS, 'bias.list')
    write_list(bias_files, bias_list_path)

    if os.path.exists(MASTER_BIAS_PATH):
        os.remove(MASTER_BIAS_PATH)
        print(f"   🗑️  Removed existing {MASTER_BIAS_PATH}")

    if PREPROC_BACKEND == "python":
        preproc_py.combine_bias_frames(
            bias_files,
            MASTER_BIAS_PATH,
            combine=BIAS_COMBINE,
            reject=BIAS_REJECT,
            nlow=BIAS_NLOW,
            nhigh=BIAS_NHIGH,
            lsigma=3.0,
            hsigma=3.0,
            gain=GAIN,
            rdnoise=RDNOISE,
        )
        print(f"\n✅ Master Bias saved → {MASTER_BIAS_PATH}")
        if _shared_mb_path:
            os.makedirs(os.path.dirname(_shared_mb_path), exist_ok=True)
            shutil.copy2(MASTER_BIAS_PATH, _shared_mb_path)
            print(f"   💾 Cached shared Master Bias → {_shared_mb_path}")
    else:
        iraf.unlearn('zerocombine')
        try:
            iraf.zerocombine(
                input   = f'@{bias_list_path}',
                output  = MASTER_BIAS_PATH,
                combine = BIAS_COMBINE,
                reject  = BIAS_REJECT,
                ccdtype = '',
                process = 'no',
                delete  = 'no',
                clobber = 'no',
                scale   = 'none',
                statsec = '',
                nlow    = BIAS_NLOW,
                nhigh   = BIAS_NHIGH,
                nkeep   = 1,
                mclip   = 'yes',
                lsigma  = 3.0,
                hsigma  = 3.0,
                rdnoise = RDNOISE,
                gain    = GAIN
            )
            print(f"\n✅ Master Bias saved → {MASTER_BIAS_PATH}")
            if _shared_mb_path:
                os.makedirs(os.path.dirname(_shared_mb_path), exist_ok=True)
                shutil.copy2(MASTER_BIAS_PATH, _shared_mb_path)
                print(f"   💾 Cached shared Master Bias → {_shared_mb_path}")
        except iraf.IrafError as exc:
            print(f"❌ zerocombine failed:\n   {exc}")


# %% [markdown]
# ##  Cell 6 — Bias Correction: Science Frames

# %%
# Locate science frames depending on input mode (already trimmed consistently in Cell 3/4 when ENABLE_TRIM=True)
if SCIENCE_INPUT_MODE == 'cube':
    science_files = list(ACTIVE_SCIENCE_FILES) if ACTIVE_SCIENCE_FILES else sorted(glob.glob(os.path.join(DIR_SCIENCE, '*_slice*.fit*')))
    science_files = [f for f in science_files if not os.path.basename(f).startswith((PREFIX_BIAS_CORR, PREFIX_FLAT_CORR))]
else:  # unstacked
    science_files = list(ACTIVE_SCIENCE_FILES)

if not science_files:
    raise FileNotFoundError(
        "No science frames found.\n"
        f"  Mode = '{SCIENCE_INPUT_MODE}'\n"
        f"  Searched: {'DIR_SCIENCE' if SCIENCE_INPUT_MODE == 'cube' else 'RAW_DATA_DIR'}\n"
        "  ↳ Check UNSTACKED_PATTERN / CUBE_PATTERN in the Configuration cell."
    )

print(f"Found {len(science_files)} science frame(s) to bias-correct.\n")
if PREPROC_BACKEND == "pyraf":
    iraf.unlearn('ccdproc')

for src in science_files:
    bname  = PREFIX_BIAS_CORR + os.path.basename(src)
    dest   = os.path.join(DIR_SCIENCE, bname)
    if os.path.exists(dest):
        os.remove(dest)
    print(f"  {os.path.basename(src):40s}  →  {bname}")
    if PREPROC_BACKEND == "python":
        preproc_py.subtract_bias(src, MASTER_BIAS_PATH, dest)
    else:
        try:
            iraf.ccdproc(
                images   = src,
                output   = dest,
                ccdtype  = '',
                interactive = 'no',
                overscan = 'no',
                trim     = 'no',
                fixpix   = 'no',
                zerocor  = 'yes',        # ← Bias subtraction ON
                darkcor  = 'no',
                flatcor  = 'no',
                illumcor = 'no',
                fringecor= 'no',
                readcor  = 'no',
                scancor  = 'no',
                zero     = MASTER_BIAS_PATH
            )
        except iraf.IrafError as exc:
            print(f"  ⚠️  ccdproc failed for {src}:\n     {exc}")

print(f"\n✅ Bias-corrected science frames saved → {DIR_SCIENCE}")


# %% [markdown]
# ##  Cell 7 — Bias Correction: Flat Frames

# %%
flat_files = list(ACTIVE_FLAT_FILES)

if not flat_files:
    raise FileNotFoundError(
        f"No flat frames found matching '{FLAT_PATTERN}' in {RAW_DATA_DIR}\n"
        "  ↳ Check FLAT_PATTERN / frames_manifest and RAW_DATA_DIR in the Configuration cell."
    )

print(f"Found {len(flat_files)} flat frame(s) to bias-correct.\n")
if PREPROC_BACKEND == "pyraf":
    iraf.unlearn('ccdproc')

BIAS_CORR_FLAT_FILES = []
for src in flat_files:
    bname = PREFIX_BIAS_CORR + os.path.basename(src)
    dest  = os.path.join(DIR_FLATS, bname)
    if os.path.exists(dest):
        os.remove(dest)
    print(f"  {os.path.basename(src):40s}  →  {bname}")
    if PREPROC_BACKEND == "python":
        preproc_py.subtract_bias(src, MASTER_BIAS_PATH, dest)
        if os.path.exists(dest):
            BIAS_CORR_FLAT_FILES.append(dest)
    else:
        try:
            iraf.ccdproc(
                images   = src,
                output   = dest,
                ccdtype  = '',
                interactive = 'no',
                overscan = 'no',
                trim     = 'no',
                fixpix   = 'no',
                zerocor  = 'yes',        # ← Bias subtraction ON
                darkcor  = 'no',
                flatcor  = 'no',
                illumcor = 'no',
                fringecor= 'no',
                readcor  = 'no',
                scancor  = 'no',
                zero     = MASTER_BIAS_PATH
            )
            if os.path.exists(dest):
                BIAS_CORR_FLAT_FILES.append(dest)
        except iraf.IrafError as exc:
            print(f"  ⚠️  ccdproc failed for {src}:\n     {exc}")

print(f"\n✅ Bias-corrected flat frames saved → {DIR_FLATS}")


# %% [markdown]
# ##  Cell 8 — Master Flat Creation

# %%
b_flat_files = sorted(BIAS_CORR_FLAT_FILES) if BIAS_CORR_FLAT_FILES else sorted(
    f for f in glob.glob(os.path.join(DIR_FLATS, PREFIX_BIAS_CORR + '*.fit*'))
    if MASTER_FLAT_NAME not in f and NORM_MASTER_FLAT_NAME not in f
)

if not b_flat_files:
    raise FileNotFoundError(
        f"No bias-corrected flat frames found in {DIR_FLATS}\n"
        "  ↳ Make sure Cell 7 completed without errors."
    )

print(f"Found {len(b_flat_files)} bias-corrected flat frame(s) to combine.\n")

flat_list_path = os.path.join(DIR_FLATS, 'flat.list')
write_list(b_flat_files, flat_list_path)

if os.path.exists(MASTER_FLAT_PATH):
    os.remove(MASTER_FLAT_PATH)
    print(f"   🗑️  Removed existing {MASTER_FLAT_PATH}")

# ── Quality report on raw flats before combine ─────────────────
from astropy.io import fits
import numpy as np

flat_meds = []
for f in b_flat_files:
    with fits.open(f) as h:
        m = float(np.nanmedian(h[0].data))
        flat_meds.append(m)
        print(f"   Flat: {os.path.basename(f):35s}  median = {m:8.1f} ADU")

if flat_meds:
    group_med = float(np.median(flat_meds))
    for f, m in zip(b_flat_files, flat_meds):
        dev_pct = (m / group_med - 1.0) * 100.0
        if abs(dev_pct) > 35.0:
            print(f"   ⚠️  WARNING: {os.path.basename(f)} deviates {dev_pct:+.1f}% from median level ({group_med:.1f})")

if PREPROC_BACKEND == "python":
    preproc_py.combine_flat_frames(
        b_flat_files,
        MASTER_FLAT_PATH,
        combine=FLAT_COMBINE,
        reject=FLAT_REJECT,
        scale=FLAT_SCALE,
        lsigma=FLAT_LSIGMA,
        hsigma=FLAT_HSIGMA,
        gain=GAIN,
        rdnoise=RDNOISE,
        normalize=False,
    )
    print(f"\n✅ Master Flat saved → {MASTER_FLAT_PATH}")
else:
    iraf.unlearn('flatcombine')
    try:
        iraf.flatcombine(
            input   = f'@{flat_list_path}',
            output  = MASTER_FLAT_PATH,
            combine = FLAT_COMBINE,
            reject  = FLAT_REJECT,
            ccdtype = '',
            process = 'no',
            subsets = 'no',
            delete  = 'no',
            clobber = 'no',
            scale   = FLAT_SCALE,
            statsec = '',
            nlow    = 0,
            nhigh   = 0,
            nkeep   = 1,
            mclip   = 'yes',
            lsigma  = FLAT_LSIGMA,
            hsigma  = FLAT_HSIGMA,
            rdnoise = RDNOISE,
            gain    = GAIN,
            snoise  = '0.0',
            pclip   = '-0.5',
            blank   = '1.0',
            mode    = 'ql'
        )
        print(f"\n✅ Master Flat saved → {MASTER_FLAT_PATH}")
    except iraf.IrafError as exc:
        print(f"❌ flatcombine failed:\n   {exc}")


# %% [markdown]
# ##  Cell 9 — Normalise Master Flat & Generate Bad Pixel Mask (BPM)
# > Divides the Master Flat by the central illuminated region median,
# > flags dead/cold pixels into BPM.fits, and repairs bad pixels via local median
# > to prevent division-by-near-zero spikes in science frames.

# %%
if os.path.exists(NORM_MASTER_FLAT_PATH):
    os.remove(NORM_MASTER_FLAT_PATH)
    print(f"   🗑️  Removed existing {NORM_MASTER_FLAT_PATH}")
if os.path.exists(BPM_PATH):
    os.remove(BPM_PATH)
    print(f"   🗑️  Removed existing {BPM_PATH}")

print(f"Normalising {MASTER_FLAT_PATH} & generating Bad Pixel Mask ...")

try:
    from astropy.io import fits
    import numpy as np
    from scipy import ndimage

    with fits.open(MASTER_FLAT_PATH) as hdul:
        flat_data = np.squeeze(hdul[0].data).astype(np.float64)
        ny, nx = flat_data.shape
        cy, cx = ny // 2, nx // 2

        # ── Normalise by CENTRE-BOX median (not global) ──────────
        CBOX = min(200, max(16, ny // 4), max(16, nx // 4))  # safe half-size for small chips
        centre_box = flat_data[cy - CBOX:cy + CBOX, cx - CBOX:cx + CBOX]
        norm_val = float(np.nanmedian(centre_box))
        print(f"   Master Flat centre-box median = {norm_val:.4f} ADU")
        print(f"   (Calculated on {2*CBOX}×{2*CBOX} box centred at ({cx},{cy}))")

        norm_data = flat_data / norm_val

        # ── Bad Pixel Mask (BPM) detection ───────────────────────
        # Flag pixels with dead/negative response, non-finite, or < BPM_FLAT_THRESH
        bpm = (norm_data < BPM_FLAT_THRESH) | (~np.isfinite(norm_data)) | (norm_data <= 0.0)
        n_bad = int(np.sum(bpm))
        print(f"   Bad pixels flagged (<{BPM_FLAT_THRESH} or non-positive): {n_bad} ({100*n_bad/norm_data.size:.3f}%)")

        # ── Heal bad pixels in NormMasterFlat via local median ───
        if n_bad > 0:
            local_med = ndimage.median_filter(norm_data, size=5)
            norm_data[bpm] = local_med[bpm]
            norm_data = np.clip(norm_data, BPM_FLAT_THRESH, None)
            print(f"   ✅ Healed {n_bad} bad pixel(s) in NormMasterFlat using 5×5 local median.")

        # ── Donut & Custom Defect Masking ─────────────────────────
        Y, X = np.ogrid[:ny, :nx]
        n_custom_donut_px = 0
        if ENABLE_DONUT_MASK and DONUT_MASK_CIRCLES:
            for cx_d, cy_d, rad_d in DONUT_MASK_CIRCLES:
                circle_mask = ((X - cx_d)**2 + (Y - cy_d)**2) <= (rad_d**2)
                bpm[circle_mask] = 1
                n_custom_donut_px += int(np.sum(circle_mask))
            print(f"   ⭕ Masked {len(DONUT_MASK_CIRCLES)} custom donut region(s) in BPM: {n_custom_donut_px} px")

        # Auto-detect residual ring anomalies if enabled
        if AUTO_DETECT_DONUTS:
            smooth_flat = ndimage.uniform_filter(norm_data, size=51)
            flat_res = norm_data - smooth_flat
            res_sigma = float(np.nanstd(flat_res))
            auto_donut_mask = np.abs(flat_res) > (DONUT_SIGMA_THRESH * res_sigma)
            labeled_donuts, n_feat = ndimage.label(auto_donut_mask)
            if n_feat > 0:
                sizes = ndimage.sum(auto_donut_mask, labeled_donuts, range(1, n_feat + 1))
                auto_donut_px = 0
                for comp_id, sz in enumerate(sizes, start=1):
                    if sz >= 20:
                        bpm[labeled_donuts == comp_id] = 1
                        auto_donut_px += int(sz)
                if auto_donut_px > 0:
                    print(f"   🍩 Auto-detected & masked {auto_donut_px} donut/artifact px in BPM (>{DONUT_SIGMA_THRESH}σ)")

        # Interactive dust-donut picker (photpipe.gui)
        if INTERACTIVE_DONUTS and PIPELINE_MODE == 'semi-auto':
            from photpipe.gui import configure_matplotlib_backend, pick_dust_donuts
            _mpl_s1 = configure_matplotlib_backend(PIPELINE_MODE)
            _donut_preview = os.path.join(DIR_FLATS, 'donut_mask_preview.png')
            _cfg_p = _CTX['config_path'] if _CTX is not None else None
            picked_circles = pick_dust_donuts(
                norm_data,
                existing_circles=DONUT_MASK_CIRCLES,
                mode=PIPELINE_MODE,
                is_interactive=_mpl_s1['is_interactive'],
                save_path=_donut_preview,
                config_path=_cfg_p,
            )
            if picked_circles:
                DONUT_MASK_CIRCLES = [tuple(c) for c in picked_circles]
                for cx_d, cy_d, rad_d in DONUT_MASK_CIRCLES:
                    circle_mask = ((X - cx_d)**2 + (Y - cy_d)**2) <= (rad_d**2)
                    bpm[circle_mask] = 1
                local_med2 = ndimage.median_filter(norm_data, size=5)
                norm_data[bpm] = local_med2[bpm]
                norm_data = np.clip(norm_data, BPM_FLAT_THRESH, None)
                print(f"   🎯 Applied {len(DONUT_MASK_CIRCLES)} interactively picked donut circle(s) and re-healed flat.")

        # Save BPM.fits (1 = bad, 0 = good) to flats dir and sync to science dir
        bpm_hdr = hdul[0].header.copy()
        bpm_hdr['BPM_SRC'] = 'MasterFlat threshold + Donut masks'
        bpm_hdr['THRESH']  = BPM_FLAT_THRESH
        fits.writeto(BPM_PATH, bpm.astype(np.uint8), bpm_hdr, overwrite=True, output_verify='silentfix')
        print(f"   📝 Bad Pixel Mask saved → {BPM_PATH}")
        fits.writeto(BPM_SCIENCE_PATH, bpm.astype(np.uint8), bpm_hdr, overwrite=True, output_verify='silentfix')
        print(f"   📝 Bad Pixel Mask synced → {BPM_SCIENCE_PATH}")

        # Save NormMasterFlat.fits
        hdr = hdul[0].header.copy()
        hdr['CCDMEAN'] = 1.0  # Reset to 1.0 so IRAF ccdproc does not multiply science by old flat mean
        hdr['HISTORY'] = f'Normalised by centre-box median = {norm_val:.4f}'
        hdr['HISTORY'] = f'Bad pixels healed and floor clamped at {BPM_FLAT_THRESH}'
        fits.writeto(NORM_MASTER_FLAT_PATH, norm_data.astype(np.float32),
                     hdr, overwrite=True, output_verify='silentfix')

    print(f"\n✅ Normalised Master Flat saved → {NORM_MASTER_FLAT_PATH}")

except Exception as exc:
    print(f"❌ Error during flat normalisation: {exc}")


# %% [markdown]
# ##  Cell 9b — (Optional) Night-Sky Superflat Generation
# > **WHEN TO USE:**
# > • Only when you have >= 15-30 WIDELY DITHERED science frames in a sparse star field.
# > • In infrared bands (J/H/K) where sky brightness dominates twilight.
# >
# > **WHEN NOT TO USE (WARNING):**
# > • DO NOT USE if you have few frames (< 10) or undithered exposures (dither < 20 px).
# > • Why? Stacking few science frames injects high Poisson noise and creates fake dark
# >   "potholes" around unrejected faint ghost stars.
# > • For small or undithered datasets, use standard twilight flats + 2D illumination flattening (Cell 10).

# %%
FLAT_CORR_PATH = NORM_MASTER_FLAT_PATH  # Default: normalised twilight master flat

if ENABLE_SUPERFLAT:
    # Look for bias-corrected science frames (ready in DIR_SCIENCE)
    b_sci_for_superflat = sorted(glob.glob(os.path.join(DIR_SCIENCE, PREFIX_BIAS_CORR + '*.fit*')))
    b_sci_for_superflat = [f for f in b_sci_for_superflat if not os.path.basename(f).startswith(PREFIX_FLAT_CORR)]

    if len(b_sci_for_superflat) < SUPERFLAT_MIN_FRAMES:
        print(f"ℹ️ Found {len(b_sci_for_superflat)} science frame(s).")
        print(f"   Night-Sky Superflat requires >= {SUPERFLAT_MIN_FRAMES} frames.")
        print(f"   Falling back to standard Master Flat: {NORM_MASTER_FLAT_PATH}")
    else:
        print(f"🌌 Building Night-Sky Superflat from {len(b_sci_for_superflat)} science frame(s) ...")
        from astropy.io import fits
        import numpy as np
        from scipy import ndimage

        sf_frames = []
        for sf_src in b_sci_for_superflat:
            with fits.open(sf_src) as h:
                d = h[0].data.astype(np.float64)
                med = float(np.median(d))
                p16, p84 = np.percentile(d, [16, 84])
                std = float((p84 - p16) / 2.0)
                # Mask stars (sigma-clipping + dilation)
                star_mask = ndimage.binary_dilation(d > (med + 2.5 * std), iterations=2)
                d_norm = d / med
                d_norm[star_mask] = np.nan
                sf_frames.append(d_norm)

        # Median combine across unmasked science pixels
        superflat = np.nanmedian(np.array(sf_frames), axis=0)

        # Fill remaining all-masked pixels using 9x9 local median filter
        nan_mask = np.isnan(superflat)
        if np.sum(nan_mask) > 0:
            fill_map = ndimage.median_filter(np.nan_to_num(superflat, nan=1.0), size=9)
            superflat[nan_mask] = fill_map[nan_mask]

        # Normalise by centre box
        ny, nx = superflat.shape
        cy, cx = ny // 2, nx // 2
        CBOX = min(200, max(16, ny // 4), max(16, nx // 4))
        sf_norm = float(np.median(superflat[cy-CBOX:cy+CBOX, cx-CBOX:cx+CBOX]))
        superflat /= sf_norm

        # Save Superflat
        with fits.open(b_sci_for_superflat[0]) as h:
            sf_hdr = h[0].header.copy()
        sf_hdr['CCDMEAN'] = 1.0  # Reset to 1.0 so IRAF ccdproc does not multiply science by old flat mean
        sf_hdr['HISTORY'] = f'Night-Sky Superflat created from {len(b_sci_for_superflat)} frames'
        fits.writeto(SUPERFLAT_PATH, superflat.astype(np.float32), sf_hdr, overwrite=True, output_verify='silentfix')
        print(f"✅ Night-Sky Superflat saved → {SUPERFLAT_PATH}")

        if USE_SUPERFLAT_FOR_SCIENCE:
            FLAT_CORR_PATH = SUPERFLAT_PATH
            print(f"   👉 Using Superflat for science frame calibration in Cell 10.")
else:
    print("ℹ️ Night-Sky Superflat is disabled (ENABLE_SUPERFLAT = False). Using twilight Master Flat.")


# %% [markdown]
# ##  Cell 10 — Flat-Field Correction & 2D Illumination Flattening
# > Applies flat-field division, then fits and removes residual 2D sky/vignetting gradients
# > while strictly preserving stellar flux and positive ADU levels.

# %%
# Bias-corrected science frames are always in DIR_SCIENCE
bc_science_files = sorted(glob.glob(os.path.join(DIR_SCIENCE, PREFIX_BIAS_CORR + '*.fit*')))
bc_science_files = [f for f in bc_science_files if not os.path.basename(f).startswith(PREFIX_FLAT_CORR)]

if not bc_science_files:
    raise FileNotFoundError(
        f"No bias-corrected science frames found in {DIR_SCIENCE}\n"
        "  ↳ Make sure Cell 6 completed without errors."
    )

print(f"Found {len(bc_science_files)} bias-corrected science frame(s) to flat-field.\n")
if PREPROC_BACKEND == "pyraf":
    iraf.unlearn('ccdproc')

from astropy.io import fits
import numpy as np
from scipy import ndimage

for src in bc_science_files:
    fname = PREFIX_FLAT_CORR + os.path.basename(src)   # e.g.  fb_b_01_12_slice001.fits
    dest  = os.path.join(DIR_SCIENCE, fname)
    if os.path.exists(dest):
        os.remove(dest)
    print(f"  {os.path.basename(src):45s}  →  {fname}")
    try:
        if PREPROC_BACKEND == "python":
            preproc_py.apply_flat_field(src, FLAT_CORR_PATH, dest)
        else:
            iraf.ccdproc(
                images   = src,
                output   = dest,
                ccdtype  = '',
                interactive = 'no',
                overscan = 'no',
                trim     = 'no',
                fixpix   = 'no',
                zerocor  = 'no',         # ← Already done in Cell 6
                darkcor  = 'no',
                flatcor  = 'yes',        # ← Flat-field correction ON
                flat     = FLAT_CORR_PATH,
                illumcor = 'no',
                fringecor= 'no',
                readcor  = 'no',
                scancor  = 'no'
            )

        # ── 2D Illumination / Residual Gradient Flattening ───
        if APPLY_ILLUM_FLATTEN and os.path.exists(dest):
            with fits.open(dest) as h:
                sci_data = h[0].data.astype(np.float64)
                sci_hdr  = h[0].header.copy()

            med_val = float(np.median(sci_data))
            p16, p84 = np.percentile(sci_data, [16, 84])
            std_est = float((p84 - p16) / 2.0)

            # Mask point sources (stars) so they do not bias the background mesh
            star_mask = sci_data > (med_val + 2.5 * std_est)
            star_mask = ndimage.binary_dilation(star_mask, iterations=2)

            box = ILLUM_BOX_SIZE
            ny, nx = sci_data.shape
            grid_y, grid_x = ny // box, nx // box
            mesh = np.zeros((grid_y, grid_x), dtype=np.float64)

            for i in range(grid_y):
                for j in range(grid_x):
                    block = sci_data[i*box:(i+1)*box, j*box:(j+1)*box]
                    m = star_mask[i*box:(i+1)*box, j*box:(j+1)*box]
                    valid = block[~m]
                    if len(valid) > 10:
                        mesh[i, j] = np.median(valid)
                    else:
                        mesh[i, j] = med_val

            # Interpolate mesh to full image size via cubic spline
            smooth_bg = ndimage.zoom(mesh, (ny / grid_y, nx / grid_x), order=3)

            # Flatten 2D residual gradient while strictly conserving flux & positive ADU
            flat_sci = sci_data - smooth_bg + med_val

            sci_hdr['HISTORY'] = f'2D illumination/sky gradient flattened (mesh={box}px)'
            fits.writeto(dest, flat_sci.astype(np.float32), sci_hdr, overwrite=True, output_verify='silentfix')
            print(f"    ✨ Flattened residual 2D gradient on {fname} (mesh={box}px, sky={med_val:.1f} ADU)")

    except Exception as exc:
        print(f"  ⚠️  Flat-field / illumination flattening error on {dest}:\n     {exc}")

print(f"\n✅ Fully-reduced science frames saved → {DIR_SCIENCE}")


# %% [markdown]
# ##  Cell 11 — Reduction Summary

# %%
print("=" * 60)
print("         REDUCTION PIPELINE COMPLETE")
print("=" * 60)

for label, directory, pattern in [
    ("BIAS",    DIR_BIAS,    '*.fit*'),
    ("FLATS",   DIR_FLATS,   '*.fit*'),
    ("SCIENCE", DIR_SCIENCE, 'fb_*.fit*'),
    ("TRIMMED", DIR_SCIENCE, f"{TRIM_OUTPUT_PREFIX}*.fit*"),
]:
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    print(f"\n📁 {label}  ({directory})")
    for f in files:
        size_kb = os.path.getsize(f) / 1024
        print(f"   {os.path.basename(f):50s}  {size_kb:8.1f} KB")
    if not files:
        print("   (empty)")

print("\n" + "=" * 60)
print("Key calibration files:")
print(f"  Master Bias         : {MASTER_BIAS_PATH}")
print(f"  Master Flat         : {MASTER_FLAT_PATH}")
print(f"  Norm. Master Flat   : {NORM_MASTER_FLAT_PATH}")
print(f"  Bad Pixel Mask      : {BPM_PATH}")
if ENABLE_SUPERFLAT:
    print(f"  Night-Sky Superflat : {SUPERFLAT_PATH}")
print("=" * 60)


