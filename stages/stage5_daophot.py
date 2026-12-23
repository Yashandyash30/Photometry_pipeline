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
# # Standalone DAOPHOT II photometry pipeline
#
# Automated PSF photometry using Stetson's standalone DAOPHOT II and ALLSTAR binaries (`D0` through `D9`).
#
# - **`semi-auto` mode (default):** Runs `D0-D7` (FWHM, `FIND`, `PHOT`, Gaia/locus PSF selection, iterative `PSF` with outlier pruning, `ALLSTAR`, target matching/forced photometry) automatically in Cell 1, pauses for Zero-Point star review in Cell 2 (`D8`), and writes calibrated results in Cell 3 (`D9`).
# - **`auto` mode:** Runs `D0-D9` in one pass via the final cell with no prompts.
# - **Required workspace inputs:** A WCS-solved FITS frame (`STACKED_IMAGE`), `daophot.opt`, `photo.opt`, `allstar.opt`, and working `DAOPHOT_BIN` / `ALLSTAR_BIN` executables.

# %%
"""
daophot_pipeline_standalone.py
================================
Automated DAOPHOT II photometry pipeline using Stetson's original
standalone FORTRAN binaries (daophot + allstar) via subprocess.

Drop-in replacement for daophot_pipeline.py — all Python logic
(FWHM, WCS, Vizier, forced photometry, plots) is identical.
Only the D1–D7 reduction stages are changed.

Assumes you already have:
  • daophot  binary on PATH (or set DAOPHOT_BIN below)
  • allstar  binary on PATH (or set ALLSTAR_BIN below)
  • DAOPHOT.OPT in your working directory  (RE, GA, FW, HI, FI, PS set)
  • PHOTO.OPT in your working directory    (aperture radii set)
  • ALLSTAR.OPT in your working directory  (optional but recommended)

IMPORTANT — set WA = -2 in your DAOPHOT.OPT for non-interactive PSF
construction.  WA=-2 means DAOPHOT uses every PSF star without prompting
and writes minimal terminal output — essential for subprocess piping.

Pipeline stages
---------------
  D0  : FWHM, sky mean, sky std  (Gaussian fits to bright stars)
  D1  : FIND        → stem.coo
  D2  : PHOT        → stem.ap
  D3  : PICK        → stem.lst
  D4  : PSF         → stem.psf  (iterative neighbour-subtract loop)
  D5  : ALLSTAR     → stem.als  (full frame)
  D6  : Forced phot → stem_merged.ap → stem_merged.als  (when target missed)
  D7  : Source lookup  (RA/Dec → pixel → .als magnitude)
  D8  : Zero-point calibration  (Vizier / Pan-STARRS)
  D9  : Final calibrated magnitude
"""

# %% [markdown]
# ## Configuration reference
#
# Edit all pipeline parameters in the code cell below. Every setting is documented by group, along with presets for common observing cases.
#
# ### Target, image, and pipeline mode
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `TARGET_NAME` | `"M101"` | Prefix for output logs, plots, region files, and tables. |
# | `TARGET_RA` | `None` | Target RA (decimal deg or HMS string). Set to `None` for blind all-star or galaxy-field reduction. |
# | `TARGET_DEC` | `None` | Target Dec (decimal deg or DMS string). Set to `None` alongside `TARGET_RA`. |
# | `GRB_T0_JD` | `"2026-10-11 13:49:04"` | Trigger epoch (ISO/UT string or JD float) used only to compute `T - T_0` in logs. |
# | `STACKED_IMAGE` | `"M101_R.fits"` | Input WCS-solved FITS image path. |
# | `ASTROMETRY_REF_IMAGE` | `None` | Optional fallback FITS file to borrow WCS if `STACKED_IMAGE` has no WCS headers. |
# | `FRAMES_COUNT_MODE` | `'auto_avg'`, `'auto_sum'`, `'manual'` | Sets how `FRAMES_AVG` and `FRAMES_SUM` are determined for `FIND` noise scaling. |
# | `STACKED_IMAGE_WILDCARD` | `"al_*"` | Glob pattern counted when `FRAMES_COUNT_MODE` is `'auto_avg'` or `'auto_sum'`. |
# | `FRAMES_AVG` | `1` | Number of averaged frames used when `FRAMES_COUNT_MODE = 'manual'`. |
# | `FRAMES_SUM` | `1` | Number of summed frames used when `FRAMES_COUNT_MODE = 'manual'`. |
# | `PIPELINE_MODE` | `'semi-auto'`, `'auto'` | `'semi-auto'` runs `D0-D7` automatically and lets you inspect/edit ZP stars in Cell 2; `'auto'` runs `D0-D9` with no prompts. |
#
# ### Calibration catalog and filter
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `CALIBRATION_SYSTEM` | `'Gaia'`, `'Pan-STARRS'`, `'SDSS'`, `'DIRECT_VEGA'` | Use `'Gaia'` all-sky for nearby bright galaxies (immune to sky-subtraction bias) or southern fields; `'Pan-STARRS'` or `'SDSS'` for sparse northern fields; `'DIRECT_VEGA'` for APASS/Landolt/raw Gaia bands. |
# | `DIRECT_VEGA_CATALOG` | `'APASS'`, `'Landolt'`, `'Gaia'` | Reference catalog queried when `CALIBRATION_SYSTEM = 'DIRECT_VEGA'`. |
# | `FILTER_BAND` | `'R'` | Observing filter (`'B'`, `'V'`, `'R'`, `'I'`, `'g'`, `'r'`, `'i'`). Used for Lupton color transforms and output folder naming. |
#
# ### Detector and noise parameters
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `DETECTOR_PARAMS_MODE` | `'manual'`, `'fits_header'` | `'fits_header'` reads gain/readnoise 1:1 from FITS header; `'manual'` uses `GAIN` and `READ_NOISE` scaled by `FRAMES_AVG`/`FRAMES_SUM`. |
# | `GAIN_KEYWORD` | `'GAIN'` | Primary FITS header keyword for gain (`e-/ADU`). |
# | `RDNOISE_KEYWORD` | `'RDNOISE'` | Primary FITS header keyword for readout noise (`e-`). |
# | `READ_NOISE` | `10.0` | Single-frame readout noise in `e-` (fallback or `'manual'` mode). |
# | `GAIN` | `5.0` | Single-frame gain in `e-/ADU` (fallback or `'manual'` mode). |
# | `SATURATION` | `65535` | Detector saturation/linearity ceiling in ADU; mapped into DAOPHOT `HI` and PSF linearity cuts. |
#
# ### FWHM measurement and source detection (D0-D1)
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `FWHM_CATALOG` | `'Pan-STARRS'`, `'Gaia'`, `'locus_only'` | Catalog used in `D0` to ensure FWHM is measured on real point sources rather than galaxy knots. |
# | `FWHM_SEARCH_RADIUS_ARCMIN` | `None` | Catalog search radius in arcmin for `D0` (`None` uses frame half-diagonal + 20%). |
# | `DETECT_SIGMA` | `3.0` | DAOPHOT `FIND` detection threshold `TH` in sky sigma. Lower to `2.5` for very faint targets; raise to `4.0-5.0` in noisy/crowded frames. |
#
# ### PSF star selection and modeling (D3-D4)
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `PSF_SELECTION_MODE` | `'robust'`, `'pick'` | `'robust'` selects clean PSF stars via Gaia DR3 + aperture concentration locus + shape/isolation cuts; `'pick'` runs raw DAOPHOT `PICK`. |
# | `MAX_PSF_STARS` | `80` | Number of candidates requested when fallback `'pick'` mode runs. |
# | `PSF_FAINT_MAG` | `99` | Faint instrumental magnitude cutoff passed to fallback `PICK` (`99` = no limit). |
# | `PSF_ITERATIONS` | `3` | Neighbor-subtraction iterations (`PSF -> ALLSTAR(.nei) -> SUBSTAR -> PSF`). Keep `>= 2` in crowded fields. |
# | `VARIABLE_PSF` | `'auto'` | Spatial PSF model order: `'auto'` (recommended: picks `0`, `1`, or `2` from PSF star count, 4-quadrant coverage, and `SHARP`/`CHI`), or manual `-1` pure analytic, `0` constant, `1` linear `(X,Y)`, `2` quadratic. |
# | `PSF_MIN_STARS` | `6` | Minimum Gaia-matched stars required before `D3` falls back to shape + locus alone. |
# | `PSF_MAX_STARS` | `25` | Maximum number of top-SNR clean PSF stars written to `.lst`. |
# | `PSF_EDGE_MARGIN` | `40` | Minimum pixel distance from image borders for PSF stars. |
# | `PSF_MAX_ELLIP` | `0.18` | Maximum flux-weighted 2nd-moment ellipticity (`1 - b/a`) allowed for PSF stars. |
# | `PSF_CONC_TOL` | `0.025` | Max `|m(A1)-m(A2) - median|` tolerance (mag) around the stellar concentration locus; rejects blends and HII knots. |
# | `PSF_PEAK_FRAC_MAX` | `0.65` | Rejects stars whose raw peak exceeds this fraction of `min(SATURATION, 60000)` to avoid detector nonlinearity. |
# | `PSF_MIN_SNR` | `25.0` | Minimum peak-above-sky SNR for PSF candidate stars. |
# | `GAIA_MAX_RUWE` | `1.35` | Max Gaia DR3 `RUWE` allowed for both PSF and ZP foreground stars (rejects binaries, blends, and galaxy knots). |
# | `GAIA_MAX_AEN` | `1.0` | Max Gaia DR3 `astrometric_excess_noise` (mas) allowed for PSF and ZP stars. |
#
# ### OPT dynamic FWHM scaling
#
# | Variable | Default | Purpose |
# |---|---|---|
# | `DAOPHOT_FI_MULT`, `DAOPHOT_PS_MULT` | `1.0`, `3.0` | Sets DAOPHOT fitting radius `FI = FW * DAOPHOT_FI_MULT` and PSF radius `PS = FI * DAOPHOT_PS_MULT`. |
# | `ALLSTAR_FI_MULT`, `ALLSTAR_IS_MULT`, `ALLSTAR_OS_CONST` | `1.0`, `6.0`, `10.0` | Sets ALLSTAR fitting radius `FI`, inner sky `IS = FW * 6.0`, and outer sky `OS = IS + 10.0`. |
# | `PHOTO_A1_MULT`, `PHOTO_APERTURE_MULT`, `PHOTO_AC_MULT`, `PHOTO_OS_CONST` | `1.0`, `1.177`, `6.0`, `10.0` | Sets `PHOTO.OPT` 12 logarithmic apertures from `A1` out to `AC`, plus sky annulus `IS = AC`, `OS = IS + 10.0`. |
#
# ### Forced photometry and source matching (D6-D7)
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `FORCE_COORDS` | `None` | Optional `(ra_deg, dec_deg)` tuple to force PSF photometry at an exact coordinate even if `FIND` missed it. |
# | `FORCE_CENTROID` | `True` | If `True`, snaps `FORCE_COORDS` to the nearest local brightness peak before injecting; set `False` for faint non-detections. |
# | `MATCH_RADIUS_PIX` | `8.0` | Pixel search radius when matching a target coordinate in the `.als` catalog. |
# | `MATCH_RADIUS_ARCSEC` | `2.0` | Sky search radius (arcsec) for target matching in `.als`. |
# | `FILTER_EXTENDED` | `True` | Applies `MAX_CHI` and `MAX_SHARP_ABS` when producing the filtered all-star catalog (`D9`). |
# | `MAX_CHI` | `3.0` | All-star catalog stellarity cutoff on `CHI`. |
# | `MAX_SHARP_ABS` | `1.0` | All-star catalog cutoff on `|SHARP|`. |
#
# ### Zero-point catalog and star quality cuts (D8)
#
# The `DYNAMIC QUALITY CONSTRAINTS` block automatically selects catalog-appropriate query defaults from your `CALIBRATION_SYSTEM` and `DIRECT_VEGA_CATALOG` choice:
# - **Group 1 (`Pan-STARRS`, `Gaia`, `SDSS`, or `DIRECT_VEGA` + `Gaia`):** Deep, dense catalogs with sub-arcsecond astrometry (`12'` radius, `15.0-19.2` mag, `0.08` mag error limit, `2.0"` match radius).
# - **Group 2 (`DIRECT_VEGA` + `APASS` or `Landolt`):** Brighter, sparser classical catalogs (`15'` radius, `12.0-17.5` mag, `0.10` mag error limit, `5.0"` match radius).
#
# Edit the values inside whichever branch matches your catalog, plus the global ZP cuts below.
#
# | Variable | Default / Options | Purpose and when to change |
# |---|---|---|
# | `QUERY_RADIUS_ARCMIN` | `12` (`15` APASS/Landolt) | Search radius around frame center for reference catalog query. |
# | `REF_MAG_BRIGHT`, `REF_MAG_FAINT` | `15.0`, `19.2` (`12.0`, `17.5` APASS/Landolt) | Reference magnitude bounds. Widen if too few stars match; keep `REF_MAG_BRIGHT` above image saturation. |
# | `REF_MAG_ERR_MAX` | `0.08` (`0.10` APASS/Landolt) | Max catalog magnitude uncertainty per band. |
# | `ZP_MATCH_RADIUS_AS` | `2.0` (`5.0` APASS/Landolt) | Sky match tolerance (arcsec) between ALLSTAR detections and catalog stars. |
# | `VIZIER_ROW_LIMIT` | `5000` | Max catalog rows fetched per query. |
# | `ZP_MIN_STARS` | `3` | Minimum stars required before graduated `CHI`/`SHARP` fallback triggers (aim for `>= 5` in practice). |
# | `ZP_MAX_CHI` | `2.0` | Max `CHI` for ZP calibration stars. Raise cautiously (`3.0-4.0`) only if PSF residuals are clean and bright stars have slightly high `CHI`. |
# | `ZP_MAX_SHARP_ABS` | `0.5` | Max `|SHARP|` for ZP calibration stars. |
# | `ZP_MAX_MERR` | `0.10` | Max instrumental magnitude error `MERR` for ZP stars. |
# | `GALAXY_EXCL_RADIUS_ARCSEC` | `0` | Optional circular exclusion radius (arcsec) around frame center; set `0` when using 2D morphological segmentation instead. |
# | `EDGE_EXCL_MARGIN_PIXELS` | `50` | Excludes ZP stars within this pixel margin of frame edges (hard cut, never relaxed). |
# | `ZP_MAX_SCATTER_MAG` | `0.20` | Rejects ZP stars deviating from the robust baseline median by more than this (mag). |
# | `MANUAL_REJECT_ZP_STARS` | `None` | `None` prompts in Cell 2; set `[row#]` or `[ALS_ID]` to reject specific stars, or `'skip'` to accept clean stars with no prompt. |
# | `ZP_USE_GAIA_FILTER` | `True` | Cross-matches ZP stars to Gaia DR3 single non-variable Milky Way foreground stars (`RUWE < 1.35`, `AEN < 1.0`, not variable). |
# | `ZP_MAX_PS1_STD` | `0.30` | Max Pan-STARRS multi-epoch scatter (mag) on `rMeanPSFMagStd` plus `iMeanPSFMagStd` (`R`/`I`/`i`) or `gMeanPSFMagStd` (`B`/`V`/`g`). Use `0.05` on sparse GRB fields; `0.25-0.30` when a bright galaxy fills the frame. |
# | `ZP_MIN_PS1_NPT` | `3` | Minimum Pan-STARRS r-band epochs (`rMeanPSFMagNpt`) required to verify non-variability. |
# | `ZP_COLOR_GR_MIN`, `ZP_COLOR_GR_MAX` | `0.0`, `1.6` | Allowed `(g - r)` color range for valid Lupton `g,r,i -> R` transformations (`Pan-STARRS`). |
# | `ZP_GAIA_BPRP_MIN`, `ZP_GAIA_BPRP_MAX` | `0.3`, `1.8` | Allowed Gaia `(BP - RP)` color range for accurate Riello et al. (2021) transformations (`CALIBRATION_SYSTEM = 'Gaia'`). |
# | `ZP_FAINT_FALLBACK_MAG` | `20.5` | Auto-extends the faint magnitude cutoff when fewer than `ZP_MIN_STARS` match (handles high-Galactic-latitude or sparse fields). |
# | `ZP_BACKUP_CATALOGS` | `['Gaia', 'Pan-STARRS', 'SDSS', 'APASS']` | Ordered backup catalogs tried automatically if the primary catalog yields fewer than `ZP_MIN_STARS` matches. |
#
# ### Galaxy morphological segmentation
#
# | Variable | Default | Purpose and when to change |
# |---|---|---|
# | `GALAXY_SEGMENTATION_ENABLE` | `True` | Masks bright galaxy surface brightness from ZP calibration; set `False` for sparse GRB fields with no large foreground galaxy. |
# | `GALAXY_SEG_NSIGMA` | `6.0` | Threshold above sky sigma (`10.0` core only, `5.0` bulge, `2.5` full disk). |
# | `GALAXY_SEG_FWHM` | `9.0` | Smoothing kernel FWHM (px) before segmentation. |
# | `GALAXY_SEG_MIN_AREA` | `300` | Minimum contiguous pixel area to treat as galaxy structure. |
# | `GALAXY_SEG_DILATE_PIX` | `20` | Expands the galaxy mask outward by N pixels (`0` keeps a tight boundary). |
#
# ### Paths, timeouts, and binaries
#
# | Variable | Default | Purpose |
# |---|---|---|
# | `WORK_DIR` | `f"daophot_work_{FILTER_BAND}_{CALIBRATION_SYSTEM}"` | Working directory for DAOPHOT/ALLSTAR intermediate files. |
# | `PLOTS_DIR` | `f"daophot_output_{FILTER_BAND}_{CALIBRATION_SYSTEM}"` | Output directory for plots, `.reg` files, ZP star tables, and `*_pipeline.log`. |
# | `TIMEOUT_DAOPHOT`, `TIMEOUT_ALLSTAR` | `600`, `1200` | Subprocess timeouts in seconds. |
# | `DAOPHOT_BIN`, `ALLSTAR_BIN` | `distrobox enter astro-box ...` | Shell commands invoking DAOPHOT II and ALLSTAR binaries. |
#
# ### Presets by use case
#
# - **Sparse GRB or transient field (`Dec > -30°`):** Set `TARGET_RA`/`TARGET_DEC`, `GALAXY_SEGMENTATION_ENABLE = False`, `ZP_MAX_PS1_STD = 0.05`, `REF_MAG_FAINT = 19.0`.
# - **Large nearby galaxy filling the frame (such as M101):** Set `CALIBRATION_SYSTEM = 'Gaia'`, `TARGET_RA = None`, `TARGET_DEC = None`, `PSF_SELECTION_MODE = 'robust'`, `GALAXY_SEG_NSIGMA = 6.0`, and `VARIABLE_PSF = 1` if `SHARP` varies across the chip.
# - **Southern sky (`Dec < -30°`):** Set `CALIBRATION_SYSTEM = 'Gaia'` (all-sky) or `'DIRECT_VEGA'` with `DIRECT_VEGA_CATALOG = 'APASS'`.
# - **Faint or undetected transient (forced photometry):** Keep `FORCE_COORDS = (ra, dec)` and set `FORCE_CENTROID = False` to measure strictly at the target coordinate without centroid drift.

# %%
# ============================================================
# CELL 1 : CONFIGURATION
# ============================================================

# --- Target ---
TARGET_NAME   = "GRB261010A"
TARGET_RA     =  "16:34:59.46"               # Degrees float (e.g. 248.74775) OR sexagesimal string (e.g. "16:34:59.46" or "16 34 59.46")
TARGET_DEC    =  "+26:34:57.4"               # Degrees float (e.g. +26.58261) OR sexagesimal string (e.g. "+26:34:57.4" or "+26 34 57.4")
GRB_T0_JD     =  "2026-10-10 19:17:03.16"   # "YYYY-MM-DD HH:MM:SS", "19:17:03.16 UT on 10 October 2026", or JD float (2461324.303509)

# --- Input image (WCS-solved, stacked FITS) ---
STACKED_IMAGE = "r.fits"

# --- Astrometry / WCS Fallback ---
# If your primary STACKED_IMAGE lacks a WCS, the pipeline will borrow the WCS from this image.
# Set to None if your primary image already has WCS.
ASTROMETRY_REF_IMAGE = None

# How to determine FRAMES_AVG and FRAMES_SUM: 'auto_avg', 'auto_sum', or 'manual'
FRAMES_COUNT_MODE = 'auto_avg'
STACKED_IMAGE_WILDCARD = "al_*" # Wildcard pattern for auto counting frames (used if mode is auto)

# Pipeline mode :
PIPELINE_MODE    = 'semi-auto' # 'semi-auto' = automated D0-D7 + interactive ZP review; 'auto' = full end-to-end auto (no prompts)

# --- Zero-point calibration ---
CALIBRATION_SYSTEM  = 'Pan-STARRS'     # Options: 'Gaia', 'Pan-STARRS', 'SDSS', or 'DIRECT_VEGA'
DIRECT_VEGA_CATALOG = 'APASS'          # Options: 'APASS', 'Landolt', or 'Gaia'
FILTER_BAND         = 'r'              # Target observing filter



# ============================================================

# Manual values (used if FRAMES_COUNT_MODE == 'manual')
FRAMES_AVG    =  3       # N frames that were averaged together
FRAMES_SUM    =  1       # N frames that were summed together
               # entry format sent to FIND: "FRAMES_AVG,FRAMES_SUM"
               # examples: single exp → "1,1"; avg of 5 → "5,1"; sum of 3 → "1,3"

# --- Detector & Noise Parameters ---
# Mode for resolving GAIN and READ_NOISE: 'fits_header' or 'manual'
#   'fits_header' : read from FITS header if valid (> 0), fallback to manual values if missing/<=0
#   'manual'      : strictly use READ_NOISE and GAIN defined below
DETECTOR_PARAMS_MODE = 'manual'  # Options: 'fits_header' or 'manual'
# Note: In 'fits_header' mode, header parameters are treated as final effective values (1:1).

# FITS header keywords (checked when DETECTOR_PARAMS_MODE == 'fits_header')
GAIN_KEYWORD         = 'GAIN'         # Primary keyword (also checks EGAIN, CCDGAIN, DETGAIN)
RDNOISE_KEYWORD      = 'RDNOISE'      # Primary keyword (also checks READNOI, READNOISE, RON)

# Baseline / manual detector values (one raw frame)
READ_NOISE    =  10.0     # e⁻ / ADU (one raw frame)
GAIN          =  5.0     # photons / ADU (one raw frame)
SATURATION    = 65535    # ADU — detector linearity limit

# --- D0 FWHM Measurement Settings ---
FWHM_CATALOG              = 'Gaia' # Options: 'Pan-STARRS', 'Gaia', or 'locus_only'
FWHM_SEARCH_RADIUS_ARCMIN = None         # None = auto (diagonal + 20% margin); or set float in arcmin (e.g. 6.0)

# --- Detection ---
DETECT_SIGMA  =  3.0     # σ threshold for FIND

# --- PSF ---
MAX_PSF_STARS      = 30       # PICK target number of candidates (25-35 for GRB fields; 80 for crowded galaxies)
PSF_FAINT_MAG      = 99       # faintest magnitude for PICK (99 = no limit)
PSF_ITERATIONS     = 3        # PSF rebuild iterations (≥2 recommended for crowded fields)
VARIABLE_PSF       = 'auto'   # 'auto' (picks 0/1/2 from star count, quadrant coverage & SHARP/CHI) or manual: 0=constant, 1=linear, 2=quadratic, -1=pure analytic
PSF_SELECTION_MODE = 'robust' # 'robust' (Gaia + concentration locus + shape cuts) or 'pick' (raw DAOPHOT PICK)
PSF_MIN_STARS      = 6        # Minimum PSF stars desired
PSF_MAX_STARS      = 25       # Maximum PSF stars to write to .lst
PSF_EDGE_MARGIN    = 40       # Min pixels from image edge for PSF stars
PSF_MAX_ELLIP      = 0.18     # Max 2nd-moment ellipticity for PSF stars
PSF_CONC_TOL       = 0.025    # Max |col6 - median_col6| around stellar concentration locus (mag)
PSF_PEAK_FRAC_MAX  = 0.65     # Max peak fraction of min(SATURATION, 60000) to avoid nonlinearity
PSF_MIN_SNR        = 25.0     # Min peak SNR for PSF stars
GAIA_MAX_RUWE      = 1.35     # Max Gaia DR3 RUWE (rejects binaries, blends, extended knots)
GAIA_MAX_AEN       = 1.0      # Max Gaia DR3 astrometric_excess_noise (mas)

# --- OPT File Parameters (Dynamic scaling based on FWHM) ---
DAOPHOT_FI_MULT = 1.0
DAOPHOT_PS_MULT = 3.0

ALLSTAR_FI_MULT = 1.0
ALLSTAR_IS_MULT = 6.0
ALLSTAR_OS_CONST = 10.0

PHOTO_A1_MULT = 1.0
PHOTO_APERTURE_MULT = 1.177
PHOTO_AC_MULT = 6.0
PHOTO_OS_CONST = 10.0

# --- Forced photometry ---
FORCE_COORDS   = None  # (ra_deg, dec_deg) for GRB261010A (16:34:59.46, +26:34:57.4)
FORCE_CENTROID = False                   # True forced photometry: measure strictly at coordinate without centroid drift

# --- Matching ---
MATCH_RADIUS_PIX    = 8.0
MATCH_RADIUS_ARCSEC = 2.0

# --- Stellarity / Quality Cuts (for all-star catalog) ---
FILTER_EXTENDED = True     # If True, filter out non-stellar objects (galaxies, cosmic rays)
MAX_CHI         = 3.0      # Reject objects with CHI > this value (bad PSF fit)
MAX_SHARP_ABS   = 1.0      # Reject objects with |SHARP| > this value (extended or cosmic ray)

# --- DYNAMIC QUALITY CONSTRAINTS ---
# Automatically selects catalog query defaults based on CALIBRATION_SYSTEM / DIRECT_VEGA_CATALOG.
# Group 1: Dense, Deep, High-Precision Catalogs (Pan-STARRS DR2, Gaia DR3, or SDSS DR17)
if CALIBRATION_SYSTEM in ['Pan-STARRS', 'Gaia', 'SDSS'] or (CALIBRATION_SYSTEM == 'DIRECT_VEGA' and DIRECT_VEGA_CATALOG == 'Gaia'):
    QUERY_RADIUS_ARCMIN = 12
    REF_MAG_BRIGHT      = 15.0              # Intermediate brightness (avoids detector/catalog non-linearity)
    REF_MAG_FAINT       = 19.0              # Good SNR floor (sparse GRB field)
    REF_MAG_ERR_MAX     = 0.08
    ZP_MATCH_RADIUS_AS  = 2.0
# Group 2: Sparse, Shallow, or Classical Catalogs (APASS or Landolt)
elif CALIBRATION_SYSTEM == 'DIRECT_VEGA' and DIRECT_VEGA_CATALOG in ['APASS', 'Landolt']:
    QUERY_RADIUS_ARCMIN = 15
    REF_MAG_BRIGHT      = 12.0
    REF_MAG_FAINT       = 17.5
    REF_MAG_ERR_MAX     = 0.10
    ZP_MATCH_RADIUS_AS  = 5.0

# Global settings for all catalogs
VIZIER_ROW_LIMIT    = 5000             
ZP_MIN_STARS        = 3

# --- ZP Calibration Star Quality (tighter than catalog-wide cuts) ---
ZP_MAX_CHI          = 2.0      # Only use stars with CHI < this for ZP (good PSF fit)
ZP_MAX_SHARP_ABS    = 0.5      # Only use stars with |SHARP| < this for ZP (point sources)
ZP_MAX_MERR         = 0.10     # Max instrumental mag error for ZP calibration stars
GALAXY_EXCL_RADIUS_ARCSEC = 0  # Set > 0 to exclude stars within this radius of image centre
EDGE_EXCL_MARGIN_PIXELS   = 50 # Set > 0 to exclude stars within this many pixels of image edges
ZP_MAX_SCATTER_MAG        = 0.20 # Reject stars whose ZP differs from the median ZP by more than this
MANUAL_REJECT_ZP_STARS     = None # None = interactive prompt in Cell 4; or list like [5] to reject; 'skip' to bypass
ZP_USE_GAIA_FILTER = True      # Cross-match ZP stars to Gaia DR3 single non-variable foreground stars
ZP_MAX_PS1_STD     = 0.05      # Max Pan-STARRS multi-epoch Std on r (plus i for R/I/i, or g for B/V/g)
ZP_MIN_PS1_NPT     = 3         # Min Pan-STARRS r-band epochs (rMeanPSFMagNpt)
ZP_COLOR_GR_MIN    = 0.0       # Min (g - r) for reliable g,r,i -> R transformation
ZP_COLOR_GR_MAX    = 1.6       # Max (g - r) for reliable g,r,i -> R transformation
ZP_GAIA_BPRP_MIN      = 0.3                                    # Min Gaia (BP - RP) for accurate Riello+2021 color transform
ZP_GAIA_BPRP_MAX      = 1.8                                    # Max Gaia (BP - RP) (excludes red M-dwarfs with larger scatter)
ZP_FAINT_FALLBACK_MAG = 20.5                                   # Auto-extend faint cutoff when < ZP_MIN_STARS match (high-lat/deep fields)
ZP_BACKUP_CATALOGS    = ['Gaia', 'Pan-STARRS', 'SDSS', 'APASS'] # Backup catalog chain tried automatically if primary yields < ZP_MIN_STARS

# --- Galaxy Morphological Segmentation (Core/Disk Exclusion) ---
# Tuning Presets:
# - Tight White Core Only : nsigma = 10.0, dilate_pix = 0,  fwhm = 3.0 (~1.9% of frame)
# - Intermediate Bulge    : nsigma = 5.0,  dilate_pix = 0,  fwhm = 3.0 (~5.3% of frame)
# - Extended Disk + Arms  : nsigma = 2.5,  dilate_pix = 15, fwhm = 5.0 (~12.0% of frame)
GALAXY_SEGMENTATION_ENABLE = False  # True = mask galaxy body for ZP calibration; False = disabled (GRB field)
GALAXY_SEG_NSIGMA          = 6.0    # Detection threshold in background sigmas (higher = isolates bright core only)
GALAXY_SEG_FWHM            = 9.0    # Gaussian smoothing FWHM (px)
GALAXY_SEG_MIN_AREA        = 300    # Minimum contiguous pixels for galaxy structure
GALAXY_SEG_DILATE_PIX      = 20     # Outer dilation margin (px; set 0 to prevent expanding into disk)


# ============================================================



import argparse
import glob
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (_REPO_ROOT / "photpipe").is_dir() and (_REPO_ROOT.parent / "photpipe").is_dir():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from photpipe.config import (
    load_site_config as _pp_load_site_config,
    load_stage_context as _pp_load_stage_context,
    resolve_detector_params as _pp_resolve_detector_params,
    resolve_stage5_input_image as _pp_resolve_stage5_input_image,
)
from photpipe.catalogs import (
    get_catalog_columns as _pp_get_catalog_columns,
    landolt_reconstruct_band as _pp_landolt_reconstruct_band,
    lupton_transform as _pp_lupton_transform,
    riello_gaia_transform as _pp_riello_gaia_transform,
    route_catalog_chain as _pp_route_catalog_chain,
)
from photpipe.photometry import (
    build_empirical_psf_stamp as _pp_build_empirical_psf_stamp,
    compute_adaptive_zp_max_chi as _pp_compute_adaptive_zp_max_chi,
    compute_aperture_zero_point as _pp_compute_aperture_zero_point,
    compute_effective_detector_params as _pp_compute_effective_detector_params,
    compute_linearity_ceiling as _pp_compute_linearity_ceiling,
    compute_radial_aperture_profile as _pp_compute_radial_aperture_profile,
    empirical_sky_forced_psf_limits as _pp_empirical_sky_forced_psf_limits,
    filter_substar_exclusions as _pp_filter_substar_exclusions,
    fit_gated_color_term as _pp_fit_gated_color_term,
    forced_virtual_psf_photometry as _pp_forced_virtual_psf_photometry,
    measure_unresolved_galaxy_photometry as _pp_measure_unresolved_galaxy_photometry,
    patch_daophot_opt as _pp_patch_daophot_opt,
    plot_psf_model_and_map as _pp_plot_psf_model_and_map,
    plot_radial_aperture_profile as _pp_plot_radial_aperture_profile,
    plot_target_psf_residual as _pp_plot_target_psf_residual,
    plot_unresolved_galaxy_diagnostic as _pp_plot_unresolved_galaxy_diagnostic,
    plot_zp_color_diagnostics as _pp_plot_zp_color_diagnostics,
    propagate_zp_uncertainty as _pp_propagate_zp_uncertainty,
    select_target_search_coords as _pp_select_target_search_coords,
)
from photpipe.reliability import evaluate_detection_reliability as _pp_evaluate_reliability
from photpipe.report import (
    discover_run_artifacts as _pp_discover_run_artifacts,
    write_markdown_report as _pp_write_markdown_report,
)

SCIENCE_MODE = "grb"  # "grb" | "resolved_galaxy" | "unresolved_galaxy"
ZP_ADAPTIVE_CHI = True
ZP_ENABLE_COLOR_TERM = "auto"
ZP_SYS_FLOOR = 0.001
UL_N_SKY_SITES = 80
_LAST_PSF_MEDIAN_CHI = None
_LAST_PSF_CLEAN_IMAGE = None
_LAST_PSF_STAR_TABLE = None
_LAST_PRUNED_PSF_XY = []
UNRESOLVED_GAL_USE_SUBSTAR = True
UNRESOLVED_GAL_EXCL_FWHM = 2.5
UNRESOLVED_GAL_KRON_SCALE = 2.5
UNRESOLVED_GAL_COG_MAX_FWHM = 6.0
UNRESOLVED_GAL_AP_ZP_FWHM = 4.0
GALAXY_CORE_CIRCLE = None

# --- Standalone binary paths & OPT template dir (overridden by config/site.yaml) ---
_SITE_CFG = _pp_load_site_config()
DAOPHOT_BIN      = _SITE_CFG["daophot"]["daophot_bin"]
ALLSTAR_BIN      = _SITE_CFG["daophot"]["allstar_bin"]
OPT_TEMPLATE_DIR = _SITE_CFG["daophot"]["opt_template_dir"]

# --- Optional run_config.yaml override (--config / env / ./run_config.yaml) ---
_s5_parser = argparse.ArgumentParser(add_help=False)
_s5_parser.add_argument("--config", default=None)
_s5_parser.add_argument("--site", default=None)
_s5_parser.add_argument("--mode", default=None)
_s5_parser.add_argument("--science-mode", dest="science_mode", default=None)
_s5_parser.add_argument("--filter", dest="filter_band", default=None)
_s5_parser.add_argument("--catalog", default=None)
_s5_args, _ = _s5_parser.parse_known_args()

_s5_cfg_path = _s5_args.config or os.environ.get("PHOTPIPE_RUN_CONFIG")
if not _s5_cfg_path and Path("./run_config.yaml").is_file():
    _s5_cfg_path = str(Path("./run_config.yaml").resolve())

_CTX = _pp_load_stage_context(_s5_cfg_path, _s5_args.site) if _s5_cfg_path else None
_INSTRUMENT_CFG = None
_RUN_CFG = None
_STAGE_DIRS = None

if _CTX is not None:
    _RUN_CFG = _CTX["run_cfg"]
    _SITE_CFG = _CTX["site_cfg"]
    _INSTRUMENT_CFG = _CTX["instrument_cfg"]
    _STAGE_DIRS = _CTX["dirs"]

    DAOPHOT_BIN      = _SITE_CFG["daophot"]["daophot_bin"]
    ALLSTAR_BIN      = _SITE_CFG["daophot"]["allstar_bin"]
    OPT_TEMPLATE_DIR = _SITE_CFG["daophot"]["opt_template_dir"]

    PIPELINE_MODE = str(_s5_args.mode or _RUN_CFG.get("mode", PIPELINE_MODE))
    SCIENCE_MODE  = str(_s5_args.science_mode or _RUN_CFG.get("science_mode", SCIENCE_MODE))
    FILTER_BAND   = str(_s5_args.filter_band or _RUN_CFG.get("filter", FILTER_BAND))

    _tcfg = _RUN_CFG.get("target") or {}
    TARGET_NAME = str(_tcfg.get("name") or TARGET_NAME)
    TARGET_RA   = _tcfg.get("ra")
    TARGET_DEC  = _tcfg.get("dec")
    GRB_T0_JD   = _tcfg.get("grb_t0")

    STACKED_IMAGE = str(_pp_resolve_stage5_input_image(_RUN_CFG, band=FILTER_BAND))

    ASTROMETRY_REF_IMAGE = (_RUN_CFG.get("plate_solve") or {}).get("astrometry_ref_image")
    DETECTOR_PARAMS_MODE = str((_RUN_CFG.get("instrument") or {}).get("detector_params_mode", "auto"))
    _det_def = _pp_resolve_detector_params(_RUN_CFG, _INSTRUMENT_CFG, header=None)
    GAIN       = float(_det_def["gain"])
    READ_NOISE = float(_det_def["rdnoise"])
    SATURATION = float(_det_def["saturation"])

    _phcfg = _RUN_CFG.get("photometry") or {}
    CALIBRATION_SYSTEM  = str(_s5_args.catalog or _phcfg.get("calibration_system", "auto"))
    DIRECT_VEGA_CATALOG = str(_phcfg.get("direct_vega_catalog", DIRECT_VEGA_CATALOG))
    if _phcfg.get("saturate_override") is not None:
        SATURATION = float(_phcfg["saturate_override"])
    FRAMES_COUNT_MODE   = str(_phcfg.get("frames_count_mode", FRAMES_COUNT_MODE))
    FRAMES_AVG          = int(_phcfg.get("frames_avg", FRAMES_AVG))
    FRAMES_SUM          = int(_phcfg.get("frames_sum", FRAMES_SUM))
    FWHM_CATALOG        = str(_phcfg.get("fwhm_catalog", FWHM_CATALOG))
    if _phcfg.get("fwhm_search_radius_arcmin") is not None:
        FWHM_SEARCH_RADIUS_ARCMIN = float(_phcfg["fwhm_search_radius_arcmin"])
    if _phcfg.get("fwhm_init") is not None:
        FWHM_INIT = float(_phcfg["fwhm_init"])
    DETECT_SIGMA        = float(_phcfg.get("detect_sigma", DETECT_SIGMA))
    VARIABLE_PSF        = _phcfg.get("variable_psf", VARIABLE_PSF)
    PSF_SELECTION_MODE  = str(_phcfg.get("psf_selection_mode", PSF_SELECTION_MODE))
    PSF_ITERATIONS      = int(_phcfg.get("psf_iterations", PSF_ITERATIONS))
    MAX_PSF_STARS       = int(_phcfg.get("max_psf_stars", MAX_PSF_STARS))
    PSF_FAINT_MAG       = float(_phcfg.get("psf_faint_mag", PSF_FAINT_MAG))
    PSF_MIN_STARS       = int(_phcfg.get("psf_min_stars", PSF_MIN_STARS))
    PSF_MAX_STARS       = int(_phcfg.get("psf_max_stars", PSF_MAX_STARS))
    PSF_EDGE_MARGIN     = int(_phcfg.get("psf_edge_margin", PSF_EDGE_MARGIN))
    PSF_MAX_ELLIP       = float(_phcfg.get("psf_max_ellip", PSF_MAX_ELLIP))
    PSF_CONC_TOL        = float(_phcfg.get("psf_conc_tol", PSF_CONC_TOL))
    PSF_PEAK_FRAC_MAX   = float(_phcfg.get("psf_peak_frac_max", PSF_PEAK_FRAC_MAX))
    PSF_MIN_SNR         = float(_phcfg.get("psf_min_snr", PSF_MIN_SNR))
    GAIA_MAX_RUWE       = float(_phcfg.get("gaia_max_ruwe", GAIA_MAX_RUWE))
    GAIA_MAX_AEN        = float(_phcfg.get("gaia_max_aen", GAIA_MAX_AEN))
    DAOPHOT_FI_MULT     = float(_phcfg.get("daophot_fi_mult", DAOPHOT_FI_MULT))
    DAOPHOT_PS_MULT     = float(_phcfg.get("daophot_ps_mult", DAOPHOT_PS_MULT))
    ALLSTAR_FI_MULT     = float(_phcfg.get("allstar_fi_mult", ALLSTAR_FI_MULT))
    ALLSTAR_IS_MULT     = float(_phcfg.get("allstar_is_mult", ALLSTAR_IS_MULT))
    ALLSTAR_OS_CONST    = float(_phcfg.get("allstar_os_const", ALLSTAR_OS_CONST))
    PHOTO_A1_MULT       = float(_phcfg.get("photo_a1_mult", PHOTO_A1_MULT))
    PHOTO_APERTURE_MULT = float(_phcfg.get("photo_aperture_mult", PHOTO_APERTURE_MULT))
    PHOTO_AC_MULT       = float(_phcfg.get("photo_ac_mult", PHOTO_AC_MULT))
    PHOTO_OS_CONST      = float(_phcfg.get("photo_os_const", PHOTO_OS_CONST))
    FORCE_COORDS        = _phcfg.get("force_coords", FORCE_COORDS)
    FORCE_CENTROID      = bool(_phcfg.get("force_centroid", FORCE_CENTROID))
    MATCH_RADIUS_PIX    = float(_phcfg.get("match_radius_pix", MATCH_RADIUS_PIX))
    MATCH_RADIUS_ARCSEC = float(_phcfg.get("match_radius_arcsec", MATCH_RADIUS_ARCSEC))
    FILTER_EXTENDED     = bool(_phcfg.get("filter_extended", FILTER_EXTENDED))
    MAX_CHI             = float(_phcfg.get("max_chi", MAX_CHI))
    MAX_SHARP_ABS       = float(_phcfg.get("max_sharp_abs", MAX_SHARP_ABS))

    _gseg = _phcfg.get("galaxy_seg") or {}
    GALAXY_SEGMENTATION_ENABLE = bool(_gseg.get("enable", SCIENCE_MODE == "resolved_galaxy"))
    GALAXY_SEG_NSIGMA          = float(_gseg.get("nsigma", GALAXY_SEG_NSIGMA))
    GALAXY_SEG_FWHM            = float(_gseg.get("fwhm", GALAXY_SEG_FWHM))
    GALAXY_SEG_MIN_AREA        = int(_gseg.get("min_area", GALAXY_SEG_MIN_AREA))
    GALAXY_SEG_DILATE_PIX      = int(_gseg.get("dilate_pix", GALAXY_SEG_DILATE_PIX))
    GALAXY_CORE_CIRCLE         = _gseg.get("core_circle")

    _ugal = _phcfg.get("unresolved_galaxy") or {}
    UNRESOLVED_GAL_USE_SUBSTAR  = bool(_ugal.get("use_neighbor_subtracted", True))
    UNRESOLVED_GAL_EXCL_FWHM    = float(_ugal.get("exclude_radius_fwhm", 2.5))
    UNRESOLVED_GAL_KRON_SCALE   = float(_ugal.get("kron_scale", 2.5))
    UNRESOLVED_GAL_COG_MAX_FWHM = float(_ugal.get("cog_max_fwhm", 6.0))
    UNRESOLVED_GAL_AP_ZP_FWHM   = float(_ugal.get("ap_zp_radius_fwhm", 4.0))

    _zpcfg = _phcfg.get("zp") or {}
    ZP_MIN_STARS           = int(_zpcfg.get("min_stars", ZP_MIN_STARS))
    ZP_MAX_CHI             = float(_zpcfg.get("max_chi", ZP_MAX_CHI))
    ZP_MAX_SHARP_ABS       = float(_zpcfg.get("max_sharp_abs", ZP_MAX_SHARP_ABS))
    ZP_MAX_MERR            = float(_zpcfg.get("max_merr", ZP_MAX_MERR))
    ZP_MAX_SCATTER_MAG     = float(_zpcfg.get("max_scatter_mag", ZP_MAX_SCATTER_MAG))
    ZP_MAX_PS1_STD         = float(_zpcfg.get("max_ps1_std", ZP_MAX_PS1_STD))
    if _zpcfg.get("query_radius_arcmin") is not None:
        QUERY_RADIUS_ARCMIN = float(_zpcfg["query_radius_arcmin"])
    if _zpcfg.get("ref_mag_bright") is not None:
        REF_MAG_BRIGHT = float(_zpcfg["ref_mag_bright"])
    if _zpcfg.get("ref_mag_faint") is not None:
        REF_MAG_FAINT = float(_zpcfg["ref_mag_faint"])
    if _zpcfg.get("ref_mag_err_max") is not None:
        REF_MAG_ERR_MAX = float(_zpcfg["ref_mag_err_max"])
    if _zpcfg.get("match_radius_as") is not None:
        ZP_MATCH_RADIUS_AS = float(_zpcfg["match_radius_as"])
    VIZIER_ROW_LIMIT          = int(_zpcfg.get("vizier_row_limit", VIZIER_ROW_LIMIT))
    GALAXY_EXCL_RADIUS_ARCSEC = float(_zpcfg.get("galaxy_excl_radius_arcsec", GALAXY_EXCL_RADIUS_ARCSEC))
    EDGE_EXCL_MARGIN_PIXELS   = int(_zpcfg.get("edge_excl_margin_pixels", EDGE_EXCL_MARGIN_PIXELS))
    ZP_USE_GAIA_FILTER        = bool(_zpcfg.get("use_gaia_filter", ZP_USE_GAIA_FILTER))
    ZP_MIN_PS1_NPT            = int(_zpcfg.get("min_ps1_npt", ZP_MIN_PS1_NPT))
    ZP_COLOR_GR_MIN           = float(_zpcfg.get("color_gr_min", ZP_COLOR_GR_MIN))
    ZP_COLOR_GR_MAX           = float(_zpcfg.get("color_gr_max", ZP_COLOR_GR_MAX))
    ZP_GAIA_BPRP_MIN          = float(_zpcfg.get("gaia_bprp_min", ZP_GAIA_BPRP_MIN))
    ZP_GAIA_BPRP_MAX          = float(_zpcfg.get("gaia_bprp_max", ZP_GAIA_BPRP_MAX))
    ZP_FAINT_FALLBACK_MAG     = float(_zpcfg.get("faint_fallback_mag", ZP_FAINT_FALLBACK_MAG))
    ZP_ADAPTIVE_CHI           = bool(_zpcfg.get("adaptive_chi", ZP_ADAPTIVE_CHI))
    ZP_ENABLE_COLOR_TERM   = _zpcfg.get("enable_color_term", ZP_ENABLE_COLOR_TERM)
    ZP_SYS_FLOOR           = float(_zpcfg.get("zp_sys_floor", ZP_SYS_FLOOR))
    UL_N_SKY_SITES         = int(_phcfg.get("ul_n_sky_sites", UL_N_SKY_SITES))
    MANUAL_REJECT_ZP_STARS = _zpcfg.get("manual_reject_stars", MANUAL_REJECT_ZP_STARS)

    WORK_DIR  = str(_STAGE_DIRS["photometry_work"])
    PLOTS_DIR = str(_STAGE_DIRS["photometry_output"])
    _STAGE5_CFG_PATH = _STAGE_DIRS.get("photometry_run_config") or _CTX["config_path"]
    if _STAGE5_CFG_PATH is not None and not Path(_STAGE5_CFG_PATH).is_file():
        try:
            from photpipe.config import save_run_config as _pp_save_run_config
            _pp_save_run_config(_rcfg, _STAGE5_CFG_PATH)
        except Exception:
            _STAGE5_CFG_PATH = _CTX["config_path"]
    STACKED_IMAGE_WILDCARD = str(_STAGE_DIRS["stack"] / "al_*")
    print(f"[Stage 5] Loaded config: {_CTX['config_path']} (mode={PIPELINE_MODE}, science={SCIENCE_MODE}, band={FILTER_BAND})")
else:
    if FRAMES_COUNT_MODE == 'auto_avg':
        FRAMES_AVG = max(1, len(glob.glob(STACKED_IMAGE_WILDCARD)))
        FRAMES_SUM = 1
    elif FRAMES_COUNT_MODE == 'auto_sum':
        FRAMES_AVG = 1
        FRAMES_SUM = max(1, len(glob.glob(STACKED_IMAGE_WILDCARD)))
    WORK_DIR  = f"daophot_work_{FILTER_BAND}_{CALIBRATION_SYSTEM}"
    PLOTS_DIR = f"daophot_output_{FILTER_BAND}_{CALIBRATION_SYSTEM}"

# --- Subprocess timeouts (seconds) ---
TIMEOUT_DAOPHOT  = 600
TIMEOUT_ALLSTAR  = 1200

# %% [markdown]
# ## Imports and environment setup
#
# Loads `astropy`, `numpy`, `scipy`, `matplotlib`, and standard library modules. Matplotlib automatically selects inline display inside Jupyter or headless `Agg` when imported as a script. `astroquery.vizier` is optional (Pan-STARRS MAST and Gaia DR3 GAVO TAP queries use `urllib.request`).

# %%
# CELL 2 : IMPORTS
# ============================================================

import os
import shutil
import warnings
import subprocess
import re
import dateutil.parser
import numpy as np
from photpipe.gui import (
    configure_matplotlib_backend as _pp_configure_mpl,
    confirm_target_interactive as _pp_confirm_target_interactive,
    refine_galaxy_segmentation as _pp_refine_galaxy_segmentation,
    review_zero_point_stars as _pp_review_zero_point_stars,
)
_MPL_INFO = _pp_configure_mpl(PIPELINE_MODE)
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from astropy.visualization import ZScaleInterval

from astropy.io    import fits
from astropy.wcs   import WCS
from astropy.stats import sigma_clipped_stats, SigmaClip
from astropy.table import Table
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u
try:
    from astroquery.vizier import Vizier
except ImportError:
    Vizier = None
from astropy.io.fits.verify import VerifyWarning
warnings.filterwarnings('ignore', category=VerifyWarning)
from scipy.ndimage import maximum_filter
import io
import urllib.request
from PIL import Image


# %% [markdown]
# ## Pipeline functions (`D0` to `D9`)
#
# Defines all pipeline stages and utilities: WCS target refinement, galaxy morphological segmentation, DAOPHOT/ALLSTAR subprocess wrappers, Gaia DR3 + concentration-locus PSF star selection (`D3`), iterative neighbor-subtracted PSF building with outlier pruning (`D4`), forced photometry (`D6`), zero-point calibration (`D8`), diagnostic plots, and comprehensive logging (`D9`). Run this cell once before running the execution cells below.

# %%
# CELL 3 : Functions
# ============================================================
# ============================================================

from photpipe.catalogs import (
    VIZIER_MIRRORS as _PP_VIZIER_MIRRORS,
    vizier_query_region as _pp_vizier_query_region,
)

VIZIER_MIRRORS = list(_PP_VIZIER_MIRRORS)
_LAST_VIZIER_SERVER = None


def _vizier_query_region(center, radius, catalog, columns, row_limit=3000, timeout=15):
    """Query VizieR across mirror fallback chain; returns (table, server) or (None, None)."""
    global _LAST_VIZIER_SERVER
    if Vizier is None:
        return None, None
    tbl, srv = _pp_vizier_query_region(
        center=center,
        radius=radius,
        catalog=catalog,
        columns=columns,
        row_limit=row_limit,
        timeout=timeout,
        vizier_cls=Vizier,
    )
    if srv:
        _LAST_VIZIER_SERVER = srv
    return tbl, srv


def parse_target_coords(ra, dec):
    """
    Parse RA and Dec in either decimal degrees or sexagesimal formats:
    - RA: float degrees (e.g. 248.74775) or string (e.g. "16:34:59.46", "16 34 59.46", "16h34m59.46s")
    - Dec: float degrees (e.g. 26.58261) or string (e.g. "+26:34:57.4", "+26 34 57.4", "+26d34m57.4s")
    Returns (ra_deg, dec_deg) as floats.
    """
    if ra is None or dec is None:
        return None, None
    if isinstance(ra, (int, float)) and isinstance(dec, (int, float)):
        return float(ra), float(dec)

    ra_str = str(ra).strip().replace("h", ":").replace("m", ":").replace("s", "")
    dec_str = str(dec).strip().replace("d", ":").replace("m", ":").replace("s", "")
    try:
        if ":" in ra_str or " " in ra_str:
            c = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
        else:
            c = SkyCoord(float(ra_str), float(dec_str), unit=(u.deg, u.deg))
        return float(c.ra.deg), float(c.dec.deg)
    except Exception as e:
        print(f"  ⚠️ Could not parse coordinates with SkyCoord ({e}). Fallback to float conversion.")
        return float(ra), float(dec)


def format_hms_dms(ra, dec):
    """
    Format RA and Dec into standard sexagesimal strings:
    RA: HH:MM:SS.ss
    Dec: +DD:MM:SS.s (or -DD:MM:SS.s)
    Returns (ra_hms_str, dec_dms_str).
    """
    if ra is None or dec is None:
        return "N/A", "N/A"
    try:
        ra_deg, dec_deg = parse_target_coords(ra, dec)
        if ra_deg is None or dec_deg is None or np.isnan(ra_deg) or np.isnan(dec_deg):
            return "N/A", "N/A"
        c = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg)
        ra_hms = c.ra.to_string(unit=u.hour, sep=':', precision=2, pad=True)
        dec_dms = c.dec.to_string(unit=u.deg, sep=':', precision=1, pad=True, alwayssign=True)
        return ra_hms, dec_dms
    except Exception:
        return "N/A", "N/A"


# ====================================================================================================
# CELL 3B : ROBUST APERTURE PHOTOMETRY & PHOTOMETRIC UPPER LIMIT ENGINE
# ====================================================================================================
#
# ── THEORY & MATHEMATICAL FORMULATION OF PHOTOMETRIC DETECTION & UPPER LIMITS ──────────────────────
#
# 1. LIMITATION OF THE STANDARD CCD EQUATION IN REDUCED / STACKED DATA:
#    In idealized raw CCD frames, photon noise is Poissonian, governed by the classic CCD equation:
#        σ_theo² = (F_net / g) + N_ap * [ (B / g) + (σ_RN / g)² ]
#    where g is gain (e-/ADU), B is local sky background (ADU/px), and σ_RN is read noise (e-).
#
#    HOWEVER, in real astronomical science frames (co-added stacks, aligned images, flat-fielded frames):
#      a. Spatial resampling (sub-pixel shift, drizzling) introduces pixel-to-pixel covariance.
#      b. Residual flat-field non-uniformities, fringing, and sky gradients create spatial background
#         fluctuations that far exceed pure Poisson shot noise: σ_sky,emp >> sqrt(B / g).
#      c. Applying the raw Poisson formula underestimates background noise by factors of 3× to 10×,
#         which artificially inflates the signal-to-noise ratio (S/N) and produces spurious "detections"
#         out of random background ripples.
#
# 2. EMPIRICAL BACKGROUND VARIANCE & FLUX ERROR FORMULATION:
#    We measure the true empirical spatial variance σ_sky,emp directly from the local background annulus
#    using iterative sigma-clipping (rejecting stellar wings and cosmic rays).
#    The total empirical variance in an aperture of area N_ap with annulus area N_ann is:
#        σ_flux² = (max(0, F_net) / g) + σ_bkg,ap²
#    where the background-induced aperture flux uncertainty is:
#        σ_bkg,ap = σ_sky,emp * sqrt( N_ap * (1.0 + N_ap / N_ann) )
#    The term (1.0 + N_ap / N_ann) rigorously accounts for the statistical uncertainty in subtracting
#    the local sky mean derived from a finite annulus.
#
# 3. 4-GATE DETECTION VERIFICATION FRAMEWORK:
#    To prevent false detections on diffuse noise fluctuations or centroid jumps, a candidate must
#    pass all 4 gates to be classified as 'DETECTED':
#      Gate 1 (Peak Significance) : Central 5×5 peak pixel must exceed local background by >= 3.5σ:
#                                   Peak_sig = (max(stamp_5x5) - B_med) / σ_sky,emp >= 3.5
#      Gate 2 (Empirical S/N)     : Net integrated flux must satisfy S/N_emp = F_net / σ_flux >= 3.0
#      Gate 3 (Positive Flux)     : Net aperture flux F_net > 0
#      Gate 4 (Valid Calibration) : Photometric zero-point ZP must be finite.
#    If ANY gate fails, the measurement is declared a NON-DETECTION, and the pipeline calculates
#    rigorous photometric limiting magnitudes (Upper Limits).
#
# 4. MATHEMATICAL FORMULATION OF PHOTOMETRIC UPPER LIMITS:
#    In the absence of a statistically significant point source, we determine the maximum flux
#    that could remain undetected at the specified confidence level:
#        F_3σ = 3.0 * σ_bkg,ap   (3-sigma limiting flux, ~99.73% Gaussian confidence)
#        F_5σ = 5.0 * σ_bkg,ap   (5-sigma limiting flux, ~99.99994% Gaussian confidence)
#
#    Converting to calibrated instrumental and standard magnitudes:
#        m_inst,3σ = 25.0 - 2.5 * log10( F_3σ )
#        m_cal,3σ  = m_inst,3σ + ZP   ==>   Reported as:  Mag > m_cal,3σ  (3σ Upper Limit)
#
#        m_inst,5σ = 25.0 - 2.5 * log10( F_5σ )
#        m_cal,5σ  = m_inst,5σ + ZP   ==>   Reported as:  Mag > m_cal,5σ  (5σ Upper Limit)
# ====================================================================================================

def measure_aperture_photometry_at_pix(data, x, y, fwhm, zp, zp_err,
                                       gain=GAIN, readnoise=READ_NOISE,
                                       r_ap_mult=PHOTO_A1_MULT,
                                       min_peak_sigma=3.5,
                                       min_snr=3.0):
    """
    Perform rigorous circular aperture photometry directly at pixel (x, y) on the FITS array.
    Uses aperture radius r_ap = max(2.5, fwhm * r_ap_mult) and local background annulus.

    Features:
      • Directly samples local annulus pixels to derive TRUE empirical sky variance (σ_sky,emp),
        preventing inflated S/N from stacked/resampled image covariance.
      • Tests peak-pixel significance (must be >= min_peak_sigma) to reject diffuse background ripples.
      • Evaluates 4-gate detection criteria.
      • Computes both 3-sigma and 5-sigma calibrated limiting magnitudes (Upper Limits) in case of non-detection.

    Parameters:
      data           : 2D numpy float array of image counts (ADU)
      x, y           : 0-indexed pixel coordinates
      fwhm           : Seeing FWHM in pixels
      zp, zp_err     : Photometric zero-point and uncertainty
      gain           : Detector gain in e-/ADU
      readnoise      : Readout noise in e-
      r_ap_mult      : Aperture radius multiplier relative to FWHM
      min_peak_sigma : Minimum significance (above background std) required for peak pixel (default: 3.5)
      min_snr        : Minimum empirical S/N required for detection (default: 3.0)

    Returns:
      dict containing net_flux, flux_err, snr, peak_sig, m_cal, m_cal_err, ul_3sig_cal, ul_5sig_cal, status, r_ap
    """
    if data is None or np.isnan(x) or np.isnan(y):
        return {
            'net_flux': np.nan, 'flux_err': np.nan, 'bkg_flux_err': np.nan, 'snr': np.nan,
            'peak_val': np.nan, 'peak_sig': np.nan,
            'bkg_med': np.nan, 'bkg_std': np.nan,
            'm_inst': np.nan, 'merr': np.nan, 'm_cal': np.nan, 'm_cal_err': np.nan,
            'ul_3sig_cal': np.nan, 'ul_5sig_cal': np.nan, 'ul_cal': np.nan,
            'status': 'N/A', 'r_ap': np.nan
        }
    
    ny, nx = data.shape
    if x < 0 or x >= nx or y < 0 or y >= ny:
        return {
            'net_flux': np.nan, 'flux_err': np.nan, 'bkg_flux_err': np.nan, 'snr': np.nan,
            'peak_val': np.nan, 'peak_sig': np.nan,
            'bkg_med': np.nan, 'bkg_std': np.nan,
            'm_inst': np.nan, 'merr': np.nan, 'm_cal': np.nan, 'm_cal_err': np.nan,
            'ul_3sig_cal': np.nan, 'ul_5sig_cal': np.nan, 'ul_cal': np.nan,
            'status': 'OUT_OF_BOUNDS', 'r_ap': np.nan
        }

    try:
        from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
        from astropy.stats import sigma_clipped_stats

        gain = float(gain) if (gain is not None and float(gain) > 0) else 1.0
        readnoise = float(readnoise) if (readnoise is not None and float(readnoise) >= 0) else 0.0

        r_ap = max(2.5, float(fwhm * r_ap_mult))
        r_in = r_ap * PHOTO_AC_MULT
        r_out = r_in + PHOTO_OS_CONST

        ap = CircularAperture((x, y), r=r_ap)
        ann = CircularAnnulus((x, y), r_in=r_in, r_out=r_out)

        # ── 1. Local background extraction & empirical spatial variance ──────────
        ann_mask = ann.to_mask(method='center')
        ann_vals = ann_mask.get_values(data)
        if ann_vals is not None and len(ann_vals) > 5:
            _, bkg_med, bkg_std = sigma_clipped_stats(ann_vals, sigma=3.0, maxiters=5)
            bkg_med = float(bkg_med)
            bkg_std = float(bkg_std)
            n_ann   = float(len(ann_vals))
        else:
            tab_ann = aperture_photometry(data, ann)
            bkg_med = float(tab_ann['aperture_sum'][0] / ann.area)
            bkg_std = float(np.sqrt(max(0.0, bkg_med) / gain + (readnoise / gain)**2))
            n_ann   = float(ann.area)

        # ── 2. Net aperture flux ────────────────────────────────────────────────
        tab_ap = aperture_photometry(data, ap)
        ap_sum = float(tab_ap['aperture_sum'][0])
        n_ap   = float(ap.area)
        net_flux = float(ap_sum - bkg_med * n_ap)

        # ── 3. Empirical aperture flux noise budget ─────────────────────────────
        # Background uncertainty in aperture:
        # σ_bkg,ap = σ_sky,emp * sqrt( N_ap * (1 + N_ap / N_ann) )
        bkg_flux_err = float(bkg_std * np.sqrt(n_ap * (1.0 + n_ap / n_ann)))

        # Total flux error including source Poisson shot noise:
        source_shot_var = max(0.0, net_flux) / gain
        flux_err = float(np.sqrt(source_shot_var + bkg_flux_err**2))
        snr = float(net_flux / flux_err) if flux_err > 0 else 0.0

        # ── 4. Peak pixel significance in central 5x5 sub-stamp ─────────────────
        iy, ix = int(round(y)), int(round(x))
        sub_stamp = data[max(0, iy-2):min(ny, iy+3), max(0, ix-2):min(nx, ix+3)]
        peak_val = float(np.max(sub_stamp)) if sub_stamp.size > 0 else bkg_med
        peak_sig = float((peak_val - bkg_med) / bkg_std) if bkg_std > 0 else 0.0

        # ── 4b. Point-source PSF geometry and encircled energy fraction ──────
        sigma_psf = float(fwhm / 2.35482)
        eff_area_sqrt = float(np.sqrt(4.0 * np.pi * (sigma_psf ** 2)))  # matched-filter PSF noise scaling
        f_enc = float(1.0 - np.exp(-0.5 * (r_ap / sigma_psf)**2))
        f_enc = max(0.5, min(1.0, f_enc))

        # Aperture correction in magnitudes (converts aperture flux to total PSF flux)
        ap_corr_mag = float(-2.5 * np.log10(f_enc))

        # Instrumental magnitude and error (corrected to total flux matching PSF Zero Point)
        m_inst = float(25.0 - 2.5 * np.log10(net_flux) - ap_corr_mag) if net_flux > 0 else np.nan
        merr   = float(1.0857 * (flux_err / net_flux)) if net_flux > 0 else np.nan

        # ── 5. Point-Source Limiting Fluxes & Realistic Upper Limits ───────────
        # 3σ and 5σ matched-filter point-source limiting fluxes
        ul_3sig_flux = float(3.0 * bkg_std * eff_area_sqrt)
        m_inst_ul3   = float(25.0 - 2.5 * np.log10(ul_3sig_flux)) if ul_3sig_flux > 0 else np.nan
        ul_3sig_cal  = float(m_inst_ul3 + zp) if np.isfinite(zp) and np.isfinite(m_inst_ul3) else np.nan

        ul_5sig_flux = float(5.0 * bkg_std * eff_area_sqrt)
        m_inst_ul5   = float(25.0 - 2.5 * np.log10(ul_5sig_flux)) if ul_5sig_flux > 0 else np.nan
        ul_5sig_cal  = float(m_inst_ul5 + zp) if np.isfinite(zp) and np.isfinite(m_inst_ul5) else np.nan

        # Legacy alias for backward compatibility
        ul_cal = ul_3sig_cal

        # ── 6. 4-Gate Detection Decision ────────────────────────────────────────
        # A source is only classified as DETECTED if:
        #  1. Net flux > 0
        #  2. Empirical S/N >= min_snr (3.0σ)
        #  3. Peak pixel significance >= min_peak_sigma (3.5σ above local sky)
        #  4. Photometric zero-point is available
        is_detected = (net_flux > 0 and snr >= min_snr and peak_sig >= min_peak_sigma and np.isfinite(zp))

        if is_detected:
            m_cal     = float(m_inst + zp)
            m_cal_err = float(np.sqrt(merr**2 + zp_err**2))
            status    = 'DETECTED'
        else:
            m_cal     = np.nan
            m_cal_err = np.nan
            status    = f'LIMIT (<3σ, peak={peak_sig:.1f}σ)'

        return {
            'net_flux': net_flux, 'flux_err': flux_err, 'bkg_flux_err': bkg_flux_err,
            'snr': snr, 'peak_val': peak_val, 'peak_sig': peak_sig,
            'bkg_med': bkg_med, 'bkg_std': bkg_std,
            'm_inst': m_inst, 'merr': merr,
            'm_cal': m_cal, 'm_cal_err': m_cal_err,
            'ul_3sig_cal': ul_3sig_cal, 'ul_5sig_cal': ul_5sig_cal, 'ul_cal': ul_cal,
            'status': status, 'r_ap': r_ap
        }
    except Exception as e:
        print(f"  ⚠️ Aperture photometry calculation failed: {e}")
        return {
            'net_flux': np.nan, 'flux_err': np.nan, 'bkg_flux_err': np.nan, 'snr': np.nan,
            'peak_val': np.nan, 'peak_sig': np.nan,
            'bkg_med': np.nan, 'bkg_std': np.nan,
            'm_inst': np.nan, 'merr': np.nan, 'm_cal': np.nan, 'm_cal_err': np.nan,
            'ul_3sig_cal': np.nan, 'ul_5sig_cal': np.nan, 'ul_cal': np.nan,
            'status': 'ERROR', 'r_ap': np.nan
        }



def format_positions_summary_text(positions, target_name, filter_band, zp, zp_err, sigma_th=3.0, catalog_name=None):
    """
    Format a comprehensive multi-position photometry and coordinate comparison table.
    Covers:
      1. Exact Initial Location (GCN Input)
      2. Refined Centroid Location (FITS Sub-pixel Centroid)
      3. Matched ALLSTAR Detection (PSF-Fitted Source)
    Shows coordinates in both sexagesimal HH:MM:SS.ss, +DD:MM:SS.s and decimal degrees.
    """
    lines = []
    lines.append("=" * 125)
    lines.append(f"  TARGET COORDINATES & MULTI-POSITION PHOTOMETRY SUMMARY: {target_name}")
    lines.append("=" * 125)
    lines.append(f"  Photometric Filter : {filter_band}-band")
    lines.append(f"  Zero Point         : {zp:.4f} ± {zp_err:.4f}")
    lines.append("")

    # --- 1. Exact Initial (GCN) ---
    p_init = positions['initial']
    lines.append("  1. EXACT INITIAL LOCATION (GCN Input):")
    lines.append(f"     • Coordinates (Sexagesimal) : RA = {p_init['ra_hms']}, Dec = {p_init['dec_dms']}")
    lines.append(f"     • Coordinates (Decimal)     : RA = {p_init['ra_deg']:.6f}°, Dec = {p_init['dec_deg']:+.6f}°")
    lines.append(f"     • FITS Pixel (X, Y)         : X = {p_init['pixel_x']:.2f}, Y = {p_init['pixel_y']:.2f}")
    phot_i = p_init['phot']
    if phot_i.get('status') == 'DETECTED':
        lines.append(f"     • Detection Status          : ✅ DETECTED (S/N = {phot_i['snr']:.1f}σ, Peak = {phot_i.get('peak_sig', 0.0):.1f}σ)")
        lines.append(f"     • Calibrated Magnitude      : {phot_i['m_cal']:.3f} ± {phot_i['m_cal_err']:.3f} mag ({filter_band}-band, r={phot_i['r_ap']:.1f}px)")
        lines.append(f"     • Instrumental Photometry   : Inst Mag = {phot_i['m_inst']:.3f} ± {phot_i['merr']:.3f} (Net Flux = {phot_i['net_flux']:.1f} ± {phot_i['flux_err']:.1f} ADU)")
    elif np.isfinite(phot_i.get('ul_3sig_cal', np.nan)) or np.isfinite(phot_i.get('ul_cal', np.nan)):
        ul_3 = phot_i.get('ul_3sig_cal', phot_i.get('ul_cal', np.nan))
        ul_5 = phot_i.get('ul_5sig_cal', np.nan)
        lines.append(f"     • Detection Status          : ❌ NON-DETECTION (Peak={phot_i.get('peak_sig', 0.0):.1f}σ < 3.5σ threshold)")
        lines.append(f"     • 3σ Upper Limit            : Cal Mag > {ul_3:.2f} mag ({filter_band}-band, r={phot_i['r_ap']:.1f}px)")
        if np.isfinite(ul_5):
            lines.append(f"     • 5σ Upper Limit            : Cal Mag > {ul_5:.2f} mag ({filter_band}-band)")
        lines.append(f"     • Net Aperture Flux         : {phot_i['net_flux']:.1f} ± {phot_i['flux_err']:.1f} ADU (S/N = {phot_i['snr']:.1f}σ, Sky Std = {phot_i.get('bkg_std', 0.0):.1f} ADU)")
    else:
        lines.append("     • Aperture Photometry       : N/A")
    lines.append("")

    # --- 2. Refined Centroid (FITS) ---
    p_ref = positions['refined']
    lines.append("  2. REFINED CENTROID LOCATION (FITS Sub-Pixel Peak):")
    lines.append(f"     • Coordinates (Sexagesimal) : RA = {p_ref['ra_hms']}, Dec = {p_ref['dec_dms']}")
    lines.append(f"     • Coordinates (Decimal)     : RA = {p_ref['ra_deg']:.6f}°, Dec = {p_ref['dec_deg']:+.6f}°")
    lines.append(f"     • FITS Pixel (X, Y)         : X = {p_ref['pixel_x']:.2f}, Y = {p_ref['pixel_y']:.2f}")
    lines.append(f"     • Astrometric Offset (GCN)  : Δ = {p_ref['offset_arcsec']:.2f}\" ({p_ref['offset_pix']:.2f} px)")
    phot_r = p_ref['phot']
    if phot_r.get('status') == 'DETECTED':
        lines.append(f"     • Detection Status          : ✅ DETECTED (S/N = {phot_r['snr']:.1f}σ, Peak = {phot_r.get('peak_sig', 0.0):.1f}σ)")
        lines.append(f"     • Calibrated Magnitude      : {phot_r['m_cal']:.3f} ± {phot_r['m_cal_err']:.3f} mag ({filter_band}-band, r={phot_r['r_ap']:.1f}px)")
        lines.append(f"     • Instrumental Photometry   : Inst Mag = {phot_r['m_inst']:.3f} ± {phot_r['merr']:.3f} (Net Flux = {phot_r['net_flux']:.1f} ± {phot_r['flux_err']:.1f} ADU)")
    elif np.isfinite(phot_r.get('ul_3sig_cal', np.nan)) or np.isfinite(phot_r.get('ul_cal', np.nan)):
        ul_3 = phot_r.get('ul_3sig_cal', phot_r.get('ul_cal', np.nan))
        ul_5 = phot_r.get('ul_5sig_cal', np.nan)
        lines.append(f"     • Detection Status          : ❌ NON-DETECTION (Peak={phot_r.get('peak_sig', 0.0):.1f}σ < 3.5σ threshold)")
        lines.append(f"     • 3σ Upper Limit            : Cal Mag > {ul_3:.2f} mag ({filter_band}-band, r={phot_r['r_ap']:.1f}px)")
        if np.isfinite(ul_5):
            lines.append(f"     • 5σ Upper Limit            : Cal Mag > {ul_5:.2f} mag ({filter_band}-band)")
        lines.append(f"     • Net Aperture Flux         : {phot_r['net_flux']:.1f} ± {phot_r['flux_err']:.1f} ADU (S/N = {phot_r['snr']:.1f}σ, Sky Std = {phot_r.get('bkg_std', 0.0):.1f} ADU)")
    else:
        lines.append("     • Aperture Photometry       : N/A")
    lines.append("")

    # --- 3. Matched ALLSTAR PSF Detection ---
    p_mat = positions['matched']
    lines.append("  3. MATCHED ALLSTAR DETECTION (DAOPHOT PSF-Fitted Source):")
    if p_mat.get('detected'):
        lines.append(f"     • Coordinates (Sexagesimal) : RA = {p_mat['ra_hms']}, Dec = {p_mat['dec_dms']}")
        lines.append(f"     • Coordinates (Decimal)     : RA = {p_mat['ra_deg']:.6f}°, Dec = {p_mat['dec_deg']:+.6f}°")
        lines.append(f"     • FITS Pixel (X, Y)         : X = {p_mat['pixel_x']:.2f}, Y = {p_mat['pixel_y']:.2f} (Star ID #{p_mat['id']})")
        lines.append(f"     • Astrometric Offsets       : Δ(Initial) = {p_mat['offset_init_arcsec']:.2f}\" ({p_mat['offset_init_pix']:.2f} px) | Δ(Refined) = {p_mat['offset_ref_arcsec']:.2f}\" ({p_mat['offset_ref_pix']:.2f} px)")
        lines.append(f"     • Detection Type            : {p_mat['detect_type']} (Sigma Thresh: {sigma_th})")
        lines.append(f"     • PSF Calibrated Mag        : {p_mat['psf_cal_mag']:.3f} ± {p_mat['psf_cal_mag_err']:.3f} mag ({filter_band}-band)")
        lines.append(f"     • PSF Instrumental Mag      : {p_mat['psf_inst_mag']:.3f} ± {p_mat['psf_inst_merr']:.3f}")
        lines.append(f"     • PSF Profile Fit Quality   : CHI = {p_mat['chi']:.2f}, SHARP = {p_mat['sharp']:+.3f}")
        if p_mat['chi'] > 2.0 or abs(p_mat['sharp']) > 0.5:
            lines.append("     • ⚠️ Caution               : Fit parameters exceed stellar thresholds (CHI>2 or |SHARP|>0.5); likely noise or blend.")
    else:
        lines.append("     • Status                    : ❌ NON-DETECTION (Target not recovered in .als table)")
    lines.append("")

    # --- Side-by-Side Comparison Table ---
    lines.append("-" * 125)
    lines.append(f"{'POSITION':<28} | {'RA (HH:MM:SS.ss)  Dec (+DD:MM:SS.s)':<34} | {'RA (deg)':<11} {'Dec (deg)':<11} | {'Pixel (X, Y)':<15} | {'Offset (GCN)':<12} | {f'Photometry ({filter_band}-band)'}")
    lines.append("-" * 125)

    # Row 1: Initial
    c_i = f"{p_init['ra_hms']}   {p_init['dec_dms']}"
    pix_i = f"({p_init['pixel_x']:.1f}, {p_init['pixel_y']:.1f})"
    if phot_i.get('status') == 'DETECTED':
        phot_i_str = f"Aper {phot_i['m_cal']:.2f} ± {phot_i['m_cal_err']:.2f} mag"
    elif np.isfinite(phot_i.get('ul_3sig_cal', np.nan)) or np.isfinite(phot_i.get('ul_cal', np.nan)):
        ul_3 = phot_i.get('ul_3sig_cal', phot_i.get('ul_cal', np.nan))
        phot_i_str = f"Aper > {ul_3:.2f} mag (3σ)"
    else:
        phot_i_str = "N/A"
    lines.append(f"{'1. Exact Initial (GCN)':<28} | {c_i:<34} | {p_init['ra_deg']:<11.6f} {p_init['dec_deg']:<+11.6f} | {pix_i:<15} | {'-':<12} | {phot_i_str}")

    # Row 2: Refined
    c_r = f"{p_ref['ra_hms']}   {p_ref['dec_dms']}"
    pix_r = f"({p_ref['pixel_x']:.1f}, {p_ref['pixel_y']:.1f})"
    off_r = f"{p_ref['offset_arcsec']:.2f}\" ({p_ref['offset_pix']:.1f}p)"
    if phot_r.get('status') == 'DETECTED':
        phot_r_str = f"Aper {phot_r['m_cal']:.2f} ± {phot_r['m_cal_err']:.2f} mag"
    elif np.isfinite(phot_r.get('ul_3sig_cal', np.nan)) or np.isfinite(phot_r.get('ul_cal', np.nan)):
        ul_3 = phot_r.get('ul_3sig_cal', phot_r.get('ul_cal', np.nan))
        phot_r_str = f"Aper > {ul_3:.2f} mag (3σ)"
    else:
        phot_r_str = "N/A"
    lines.append(f"{'2. Refined Centroid (FITS)':<28} | {c_r:<34} | {p_ref['ra_deg']:<11.6f} {p_ref['dec_deg']:<+11.6f} | {pix_r:<15} | {off_r:<12} | {phot_r_str}")

    # Row 3: Matched
    if p_mat.get('detected'):
        c_m = f"{p_mat['ra_hms']}   {p_mat['dec_dms']}"
        pix_m = f"({p_mat['pixel_x']:.1f}, {p_mat['pixel_y']:.1f})"
        off_m = f"{p_mat['offset_init_arcsec']:.2f}\" ({p_mat['offset_init_pix']:.1f}p)"
        phot_m_str = f"PSF  {p_mat['psf_cal_mag']:.3f} ± {p_mat['psf_cal_mag_err']:.3f} mag (ID#{p_mat['id']})"
        lines.append(f"{'3. Matched ALLSTAR (PSF)':<28} | {c_m:<34} | {p_mat['ra_deg']:<11.6f} {p_mat['dec_deg']:<+11.6f} | {pix_m:<15} | {off_m:<12} | {phot_m_str}")
    else:
        lines.append(f"{'3. Matched ALLSTAR (PSF)':<28} | {'N/A':<34} | {'N/A':<11} {'N/A':<11} | {'N/A':<15} | {'N/A':<12} | NON-DETECTION")

    lines.append("-" * 125)

    # --- Ready-to-Publish GCN Circular Statement ---
    ul_report = phot_i.get('ul_3sig_cal', phot_i.get('ul_cal', np.nan))
    ul5_report = phot_i.get('ul_5sig_cal', np.nan)
    ul_str = f"> {ul_report:.2f}" if np.isfinite(ul_report) else "N/A"
    ul5_str = f"> {ul5_report:.2f}" if np.isfinite(ul5_report) else "N/A"

    lines.append("")
    lines.append("  📢 READY-TO-PUBLISH GCN CIRCULAR / ASTRONOMICAL REPORT STATEMENT:")
    lines.append("  " + "─" * 123)
    if phot_i.get('status') == 'DETECTED':
        lines.append(f"  \"We observed the optical field of {target_name} in {filter_band}-band. An optical counterpart is detected at")
        lines.append(f"   RA = {p_init['ra_hms']}, Dec = {p_init['dec_dms']} with a calibrated magnitude of {filter_band} = {phot_i['m_cal']:.2f} ± {phot_i['m_cal_err']:.2f} mag")
        _cat_lbl = catalog_name or VIZIER_CATALOG_ID or CALIBRATION_SYSTEM
        lines.append(f"   (S/N = {phot_i['snr']:.1f}σ, calibrated against {_cat_lbl}).\"")
    else:
        _cat_lbl = catalog_name or VIZIER_CATALOG_ID or CALIBRATION_SYSTEM
        lines.append(f"  \"We observed the field of {target_name} in {filter_band}-band. No optical counterpart is detected at")
        lines.append(f"   the counterpart position (RA = {p_init['ra_hms']}, Dec = {p_init['dec_dms']}) above the 3-sigma background noise.")
        lines.append(f"   We derive a 3-sigma limiting magnitude of {filter_band} {ul_str} mag (5-sigma limit {filter_band} {ul5_str} mag,")
        lines.append(f"   calibrated against {_cat_lbl}; Zero Point = {zp:.4f} ± {zp_err:.4f}).\"")
    lines.append("  " + "─" * 123)
    lines.append("")
    return "\n".join(lines)


def parse_trigger_time(t0, fits_header=None):
    """
    Parse trigger time T0 in either:
    - Full ISO timestamp (e.g. "2026-10-10 19:17:03.16" or "2026-10-10T19:17:03.16")
    - Text date & time (e.g. "19:17:03.16 UT on 10 October 2026" or "10 October 2026 19:17:03.16 UT")
    - Julian Date float (e.g. 2461324.303509)
    - Time-of-day only (e.g. "19:17:03.16 UT", uses DATE-OBS from FITS header for date)
    Returns Julian Date (float).
    """
    if t0 is None:
        return np.nan
    if isinstance(t0, (int, float)):
        return float(t0)

    s = str(t0).strip()
    try:
        val = float(s)
        if val > 2400000:
            return val
    except ValueError:
        pass

    clean_s = re.sub(r'\b(UT|UTC|on)\b', ' ', s, flags=re.IGNORECASE).strip()
    clean_s = re.sub(r'\s+', ' ', clean_s)

    # Check if time-of-day only (e.g. HH:MM:SS[.ss])
    time_only_match = re.fullmatch(r'(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?', clean_s)
    if time_only_match:
        if fits_header is not None:
            date_obs = fits_header.get('DATE-OBS', fits_header.get('DATE', None))
            if date_obs:
                date_part = str(date_obs).replace('"T"', 'T').split('T')[0].split()[0].strip()
                try:
                    return float(Time(f"{date_part} {clean_s}", scale='utc').jd)
                except Exception:
                    pass
        return np.nan

    # Try standard astropy Time formats (iso, isot)
    for fmt in [None, 'iso', 'isot']:
        try:
            return float(Time(clean_s if fmt != 'isot' else clean_s.replace(' ', 'T'), format=fmt, scale='utc').jd)
        except Exception:
            pass

    # Try dateutil flexible date parser (handles '10 October 2026 19:17:03.16', '19:17:03.16 on 10 October 2026', etc.)
    try:
        dt = dateutil.parser.parse(clean_s, fuzzy=True)
        return float(Time(dt, scale='utc').jd)
    except Exception:
        pass

    try:
        return float(s)
    except Exception:
        return np.nan


def fetch_online_archival_cutout(ra, dec, size_arcsec, pixscale, survey="ps1"):
    """
    Fetch an archival image cutout from the Legacy Survey / Pan-STARRS viewer API.
    survey can be 'ps1' (Pan-STARRS1) or 'ls-dr10' (DESI Legacy Survey).
    Returns a PIL Image object or None.
    """
    size_pix = int(round(size_arcsec / pixscale))
    size_pix = max(80, min(512, size_pix))
    url = (
        f"https://www.legacysurvey.org/viewer/jpeg-cutout"
        f"?ra={ra:.6f}&dec={dec:.6f}&width={size_pix}&height={size_pix}"
        f"&layer={survey}&pixscale={pixscale:.4f}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Astro-Pipeline)"})
        with urllib.request.urlopen(req, timeout=8) as response:
            return Image.open(io.BytesIO(response.read()))
    except Exception:
        if survey == "ps1":
            try:
                url_fb = (
                    f"https://www.legacysurvey.org/viewer/jpeg-cutout"
                    f"?ra={ra:.6f}&dec={dec:.6f}&width={size_pix}&height={size_pix}"
                    f"&layer=ls-dr10&pixscale={pixscale:.4f}"
                )
                req_fb = urllib.request.Request(url_fb, headers={"User-Agent": "Mozilla/5.0 (Astro-Pipeline)"})
                with urllib.request.urlopen(req_fb, timeout=8) as response:
                    return Image.open(io.BytesIO(response.read()))
            except Exception:
                pass
        return None


def get_catalog_columns(calib_system, vega_catalog, filter_band):
    return _pp_get_catalog_columns(calib_system, vega_catalog, filter_band)


VIZIER_CATALOG_ID, VIZIER_COLUMNS, VIZIER_MAG_COL, VIZIER_ERR_COL = (
    (None, None, None, None)
    if CALIBRATION_SYSTEM == 'auto'
    else get_catalog_columns(CALIBRATION_SYSTEM, DIRECT_VEGA_CATALOG, FILTER_BAND)
)


# ============================================================
# CELL 4 : FILE-MANAGEMENT HELPERS
# ============================================================

def setup_dirs():
    for d in [WORK_DIR, PLOTS_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)
    for sub in ['zero_point', 'photometry', 'fwhm']:
        Path(os.path.join(PLOTS_DIR, sub)).mkdir(parents=True, exist_ok=True)
    print(f"[Setup] Work dir  : {os.path.abspath(WORK_DIR)}")
    print(f"[Setup] Plots dir : {os.path.abspath(PLOTS_DIR)}")


def workpath(filename):
    return os.path.join(os.path.abspath(WORK_DIR), filename)


def resolve_detector_params(header=None):
    """
    Determine GAIN, READ_NOISE, effective values, and DAOPHOT FIND frame string.
    Reads NCOMBINE/COMBINE from FITS header when present and NEVER double-scales
    headers that already carry Stage 3 effective GAIN/RDNOISE.
    """
    mode = str(globals().get('DETECTOR_PARAMS_MODE', 'auto')).strip().lower()

    # Determine stack count (NCOMBINE/NFRAMES/NSUM/IMCMB*) from header first
    hdr_has_stage3_eff = header is not None and 'NCOMBINE' in header and 'COMBINE' in header
    n_comb = None
    comb_mode = 'average'
    if header is not None:
        for k, default_cm in (('NCOMBINE', 'average'), ('NFRAMES', 'average'), ('NSUM', 'sum')):
            if k in header:
                try:
                    v = int(float(header[k]))
                    if v >= 1:
                        n_comb = v
                        comb_mode = str(header.get('COMBINE') or default_cm).strip().lower()
                        break
                except (ValueError, TypeError):
                    pass
        if n_comb is None:
            imcmb_cnt = sum(1 for k in header.keys() if str(k).upper().startswith('IMCMB'))
            if imcmb_cnt >= 1:
                n_comb = imcmb_cnt
                comb_mode = str(header.get('COMBINE') or 'average').strip().lower()

    if n_comb is None:
        if mode in ['fits_header', 'header', 'fits', 'auto']:
            n_comb, comb_mode = 1, 'single'
        else:
            f_avg = max(1, int(globals().get('FRAMES_AVG', 1)))
            f_sum = max(1, int(globals().get('FRAMES_SUM', 1)))
            if f_sum > 1 and f_avg == 1:
                n_comb, comb_mode = f_sum, 'sum'
            else:
                n_comb, comb_mode = f_avg, 'average'

    if _RUN_CFG is not None and _INSTRUMENT_CFG is not None:
        base = _pp_resolve_detector_params(_RUN_CFG, _INSTRUMENT_CFG, header=header)
        raw_gain = float(base['gain'])
        raw_rn = float(base['rdnoise'])
        gain_source = base['gain_source']
        rn_source = base['rdnoise_source']
    else:
        manual_gain = float(globals().get('GAIN', 2.0))
        manual_rn   = float(globals().get('READ_NOISE', 7.0))
        raw_gain, gain_source = manual_gain, "manual"
        raw_rn, rn_source = manual_rn, "manual"
        if mode in ['fits_header', 'header', 'fits', 'auto'] and header is not None:
            for k in [globals().get('GAIN_KEYWORD', 'GAIN'), 'GAIN', 'EGAIN', 'CCDGAIN', 'GAIN1', 'DETGAIN']:
                if k in header:
                    try:
                        val = float(header[k])
                        if np.isfinite(val) and val > 0:
                            raw_gain, gain_source = val, f"fits_header:{k}"
                            break
                    except (ValueError, TypeError):
                        pass
            for k in [globals().get('RDNOISE_KEYWORD', 'RDNOISE'), 'RDNOISE', 'READNOI', 'READNOISE', 'RON', 'RDNOIS1']:
                if k in header:
                    try:
                        val = float(header[k])
                        if np.isfinite(val) and val > 0:
                            raw_rn, rn_source = val, f"fits_header:{k}"
                            break
                    except (ValueError, TypeError):
                        pass

    # Safeguard: if GAIN/RDNOISE came from a FITS header that already has NCOMBINE+COMBINE
    # (written by Stage 3), treat them as already effective and do NOT rescale a second time!
    from_hdr = str(gain_source).startswith('fits_header') and str(rn_source).startswith('fits_header')
    already_eff = (from_hdr and hdr_has_stage3_eff) or (from_hdr and mode in ['fits_header', 'header', 'fits'] and n_comb == 1)

    _phot_ov = (_RUN_CFG.get('photometry') or {}) if isinstance(_RUN_CFG, dict) else {}
    if _phot_ov.get('n_combine_override') is not None:
        n_comb = max(1, int(_phot_ov['n_combine_override']))
        comb_mode = 'single' if n_comb == 1 else 'average'
        already_eff = False if n_comb > 1 else already_eff
    if _phot_ov.get('gain_override') is not None:
        raw_gain = float(_phot_ov['gain_override'])
        gain_source = 'manual_override'
        already_eff = False
    if _phot_ov.get('rdnoise_override') is not None:
        raw_rn = float(_phot_ov['rdnoise_override'])
        rn_source = 'manual_override'
        already_eff = False

    scaled = _pp_compute_effective_detector_params(
        gain=raw_gain,
        rdnoise=raw_rn,
        n_combine=n_comb,
        combine=comb_mode,
        header_already_effective=already_eff,
    )
    re_adu = (scaled['eff_rdnoise'] / scaled['raw_gain']) if scaled['raw_gain'] > 0 else scaled['eff_rdnoise']

    sat_out = float(_phot_ov['saturate_override']) if _phot_ov.get('saturate_override') is not None else (
        float(header.get('SATURATE', SATURATION)) if header is not None else float(SATURATION)
    )
    sat_src = 'manual_override' if _phot_ov.get('saturate_override') is not None else (
        'fits_header:SATURATE' if (header is not None and 'SATURATE' in header) else 'config'
    )

    return {
        'gain': scaled['raw_gain'],
        'readnoise': scaled['raw_rdnoise'],
        'eff_gain': scaled['eff_gain'],
        'eff_rn': scaled['eff_rdnoise'],
        're_adu': float(re_adu),
        'saturation': float(sat_out),
        'sat_source': sat_src,
        'find_frames_str': scaled['find_frames_str'],
        'n_combine': scaled['n_combine'],
        'combine': scaled['combine'],
        'gain_source': gain_source,
        'rn_source': rn_source,
    }


def load_fits_data_and_header(image_path):
    """
    Safely load 2D image data and combined header from FITS, supporting MEF and PrimaryHDU.
    """
    with fits.open(image_path) as hdul:
        if hdul[0].data is not None and hdul[0].data.size > 0:
            data = hdul[0].data
            header = hdul[0].header.copy()
        else:
            found = False
            for i in range(1, len(hdul)):
                if hdul[i].data is not None and hdul[i].data.ndim >= 2:
                    data = hdul[i].data
                    header = hdul[0].header.copy()
                    header.update(hdul[i].header)
                    found = True
                    break
            if not found:
                raise ValueError(f"No 2D image data found in any HDU of {image_path}")
    data = np.squeeze(data)
    return data, header


def sanitize_and_prepare_fits_for_daophot(image_path, target_path=None):
    """
    Sanitize and copy a FITS image into WORK_DIR ensuring 100% compatibility with DAOPHOT II.
    
    DAOPHOT FORTRAN Compatibility Checks:
      1. BITPIX: DAOPHOT only accepts 16, 32, -32 (IEEE float32). Rejects -64 ('Unsupported data type.') and 8.
         Enforces np.float32 (BITPIX = -32).
      2. Multi-Extension FITS (MEF): Moves 2D science data from Extension to single PrimaryHDU.
      3. Dimensionality: Squeezes dummy axes so shape is strictly 2D (NAXIS = 2).
      4. Non-finite pixels (NaN/Inf): Replaces with median background so DAOPHOT won't loop or crash.
      5. Conflicting header cards: Strips BSCALE, BZERO, BLANK keywords that corrupt float32 counts in DAOPHOT.
         Sets EXTEND = False and sanitizes header cards to standard 80-char FITS compliance.
    """
    if target_path is None:
        target_path = workpath(os.path.basename(image_path))
    
    data, header = load_fits_data_and_header(image_path)
    if data.ndim != 2:
        raise ValueError(f"FITS image must be 2D after squeeze. Got shape: {data.shape}")
    
    needs_rewrite = True
    if os.path.exists(target_path):
        try:
            with fits.open(target_path) as chk_hdul:
                chk_hdr = chk_hdul[0].header
                chk_data = chk_hdul[0].data
                if (chk_hdr.get('BITPIX') == -32 and 
                    chk_data is not None and 
                    chk_data.ndim == 2 and 
                    'BSCALE' not in chk_hdr and 
                    'BZERO' not in chk_hdr and 
                    np.all(np.isfinite(chk_data))):
                    needs_rewrite = False
                    print(f"[Setup] Sanitized DAOPHOT image verified: {target_path}")
        except Exception:
            needs_rewrite = True

    if needs_rewrite:
        nan_mask = ~np.isfinite(data)
        if np.any(nan_mask):
            valid = data[~nan_mask]
            fill_val = float(np.median(valid)) if len(valid) > 0 else 0.0
            data[nan_mask] = fill_val
            print(f"  [Sanitize] Replaced {np.sum(nan_mask)} non-finite pixels (NaN/Inf) with {fill_val:.2f}")

        data_f32 = data.astype(np.float32)

        clean_hdr = fits.Header()
        for card in header.cards:
            try:
                if card.keyword.upper() in ['BSCALE', 'BZERO', 'BLANK']:
                    continue
                card.verify('silentfix')
                clean_hdr.append(card)
            except Exception:
                continue

        clean_hdr['BITPIX'] = -32
        clean_hdr['NAXIS']  = 2
        clean_hdr['NAXIS1'] = data_f32.shape[1]
        clean_hdr['NAXIS2'] = data_f32.shape[0]
        if 'EXTEND' in clean_hdr:
            clean_hdr['EXTEND'] = False

        fits.PrimaryHDU(data=data_f32, header=clean_hdr).writeto(target_path, overwrite=True)
        print(f"[Setup] Sanitized & prepared image for DAOPHOT (BITPIX=-32, shape={data_f32.shape}) → {target_path}")

    return target_path


def copy_image_to_workdir(image_path):
    """Copy and sanitize input FITS image into WORK_DIR so all DAOPHOT outputs land there.

    DAOPHOT II uses a 30-character Fortran filename buffer; stage long names as 'img.fits'
    so ATTACH / PSF / ALLSTAR / SUBSTAR never truncate the filename.
    """
    bn = os.path.basename(image_path)
    safe_bn = "img.fits" if len(bn) > 16 else bn
    dest = workpath(safe_bn)
    return sanitize_and_prepare_fits_for_daophot(image_path, target_path=dest)


def copy_opt_files_to_workdir(opt_source_dir='.'):
    """
    Copy .OPT files from opt_source_dir into WORK_DIR so DAOPHOT finds them.
    DAOPHOT looks for DAOPHOT.OPT, PHOTO.OPT in its current working directory.
    Call this if your .OPT files live somewhere other than WORK_DIR.
    """
    for opt in ['daophot.opt', 'photo.opt', 'allstar.opt',
                'DAOPHOT.OPT', 'PHOTO.OPT', 'ALLSTAR.OPT']:
        src = os.path.join(opt_source_dir, opt)
        if os.path.exists(src):
            dst = workpath(opt.lower())   # lowercase on Unix
            shutil.copy2(src, dst)
            print(f"[Setup] Copied {opt} → {dst}")


def get_stem(image_path):
    """Return bare filename without extension: stem for DAOPHOT default files."""
    return os.path.splitext(os.path.basename(image_path))[0]


def clean_previous_run(stem):
    """
    Remove output files from a previous run to prevent DAOPHOT's
    "file already exists — overwrite?" interactive prompt from firing.
    """
    patterns = [
        f"{stem}.coo", f"{stem}.ap", f"{stem}.lst",
        f"{stem}.nei", f"{stem}.psf", f"{stem}.als",
        f"{stem}s.fits", f"{stem}s",
        f"{stem}_nei*.als", f"{stem}_nei*.fits",
        f"{stem}_clean*.fits",
        f"{stem}_psfcheck*",
        f"{stem}_merged.ap", f"{stem}_merged.als",
        f"{stem}_forced.coo", f"{stem}_forced.ap",
        f"{stem}_forced_off.ap",
    ]
    for pat in patterns:
        for f in glob.glob(workpath(pat)):
            os.remove(f)
            print(f"[Clean] Removed: {os.path.basename(f)}")


# ============================================================
# CELL 5 : NATIVE FILE PARSERS
#           Standalone DAOPHOT writes plain ASCII — no IRAF overhead
# ============================================================


def parse_als_file(als_path):
    """
    Parse a standalone ALLSTAR .als file.

    Header (2 lines):
      NL NX NY LOWBAD HIGHBAD THRESH AP1 PH/ADU RNOISE FRAD
      1  284  492  400.0  24000.0  20.0  3.00  20.00  6.50  2.0

    Data (one line per star):
      ID  XCENTER  YCENTER  MAG  MERR  MSKY  NITER  CHI  SHARP
    """
    if not os.path.exists(als_path):
        print(f"[Parser] ❌ Not found: {als_path}")
        return None

    rows = []
    with open(als_path) as fh:
        header_lines = 0
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            # Header lines begin with non-digit characters (keyword or value line)
            if header_lines < 2 and not stripped[0].isdigit():
                header_lines += 1
                continue
            if header_lines < 2:
                header_lines += 1
                continue
            parts = stripped.split()
            if len(parts) < 9:
                continue
            try:
                rows.append({
                    'ID'     : int(parts[0]),
                    'XCENTER': float(parts[1]),
                    'YCENTER': float(parts[2]),
                    'MAG'    : float(parts[3]),
                    'MERR'   : float(parts[4]),
                    'MSKY'   : float(parts[5]),
                    'NITER'  : int(float(parts[6])),
                    'CHI'    : float(parts[7]),
                    'SHARP'  : float(parts[8]),
                })
            except (ValueError, IndexError):
                continue

    if not rows:
        print(f"[Parser] ⚠️  No valid rows in {os.path.basename(als_path)}")
        return None

    t = Table(rows=rows)
    print(f"[Parser] Read {len(t)} stars from {os.path.basename(als_path)}")
    return t


def create_forced_coo(forced_x, forced_y, coo_template_path, output_path,
                      id_offset=100000):
    """
    Write a minimal valid DAOPHOT .coo file containing one star
    at (forced_x, forced_y).
    """
    # Copy exact header from template to avoid DAOPHOT rejecting it
    with open(coo_template_path, 'r') as f:
        lines = [f.readline() for _ in range(3)]
        
    with open(output_path, 'w') as fh:
        fh.writelines(lines)
        # Use star_id=1 to fit in I5 format, OFFSET will add 100000 later
        star_id = 1
        fh.write(
            f" {star_id:5d} {forced_x:9.3f} {forced_y:9.3f} "
            f"  0.000   0.500   0.000   0.000\n"
        )
    print(f"[ForcedCoo] Written: {os.path.basename(output_path)}  "
          f"X={forced_x:.2f} Y={forced_y:.2f}")


# ============================================================
# CELL 6 : D0 — FWHM & SKY MEASUREMENT (Robust)
# ============================================================

def get_wcs(header, ref_image_path=None):
    """
    Get WCS from header. If missing/invalid, try to load from ref_image_path.
    """
    try:
        wcs = WCS(header, naxis=2)
        if wcs.wcs.has_cd() or wcs.wcs.has_pc():
            return wcs
    except Exception:
        pass
        
    if ref_image_path and os.path.exists(ref_image_path):
        print(f"  [WCS] Primary image lacks WCS. Falling back to {ref_image_path}")
        with fits.open(ref_image_path) as ref_hdul:
            return WCS(ref_hdul[0].header, naxis=2)
    return WCS(header, naxis=2)  # Will likely be invalid, but return it anyway


def measure_fwhm_and_sky(image_path):
    """
    Estimate FWHM (Gaussian fits) and sky statistics from the image.
    Robustly handles galaxy images by using shape-filtering and (if WCS available)
    Gaia cross-matching to ensure only true point sources are measured.
    """
    print("\n" + "="*60)
    print("  D0: FWHM & SKY MEASUREMENT")
    print("="*60)

    data, header = load_fits_data_and_header(image_path)
    data = data.astype(float)

    mean_sky, median_sky, std_sky = sigma_clipped_stats(
        data, sigma=3.0, maxiters=10
    )
    modal_sky = 3.0 * median_sky - 2.0 * mean_sky
    print(f"  Sky → mean={mean_sky:.2f}  median={median_sky:.2f}  "
          f"mode={modal_sky:.2f}  std={std_sky:.2f}")

    from astropy.modeling  import models, fitting
    from photutils.detection import find_peaks
    from astropy.nddata    import Cutout2D

    sat  = header.get('SATURATE', SATURATION)
    ny, nx = data.shape
    edge = int(min(nx, ny) * 0.05)

    # Find many peaks to build a robust statistical sample
    peaks = find_peaks(data - modal_sky, threshold=5.0 * std_sky, box_size=15)
    
    if peaks is None or len(peaks) == 0:
        raise RuntimeError("[D0] ❌ No sources found above 5 sigma.")

    valid = (
        (peaks['peak_value'] < sat - modal_sky) &
        (peaks['x_peak'] > edge) & (peaks['x_peak'] < nx - edge) &
        (peaks['y_peak'] > edge) & (peaks['y_peak'] < ny - edge)
    )
    peaks = peaks[valid]
    peaks.sort('peak_value')
    peaks.reverse()

    fitter = fitting.LevMarLSQFitter()
    box_sz = 21
    cy, cx = box_sz / 2.0, box_sz / 2.0
    yy, xx = np.mgrid[:box_sz, :box_sz]

    measured_sources = []
    
    # Process up to 500 bright peaks
    for star in peaks[:500]:
        xc, yc = int(star['x_peak']), int(star['y_peak'])
        try:
            cut = Cutout2D(data, (xc, yc), box_sz).data
        except Exception:
            continue
            
        g_init = (
            models.Const2D(amplitude=modal_sky) +
            models.Gaussian2D(
                amplitude=float(star['peak_value']),
                x_mean=cx, y_mean=cy,
                x_stddev=2.0, y_stddev=2.0
            )
        )
        g_init.x_stddev_1.bounds = (0.5, 7.0)
        g_init.y_stddev_1.bounds = (0.5, 7.0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g_fit = fitter(g_init, xx, yy, cut)
            
        sigma_x = abs(g_fit.x_stddev_1.value)
        sigma_y = abs(g_fit.y_stddev_1.value)
        sigma = (sigma_x + sigma_y) / 2.0
        fwhm  = 2.355 * sigma
        
        # Shape filtering: Must be roughly round (reject galaxies) and right size
        ratio = sigma_x / sigma_y if sigma_y > 0 else 0
        if 1.5 < fwhm < 15.0 and 0.8 < ratio < 1.25:
            measured_sources.append({
                'x': xc, 'y': yc, 'fwhm': fwhm, 'flux': float(star['peak_value'])
            })

    if len(measured_sources) < 3:
        raise RuntimeError(
            "[D0] ❌ Not enough clean, round stars to measure FWHM. "
            "Check your image or SATURATION limit."
        )

    # Convert to table for cross-matching
    src_table = Table(rows=measured_sources)
    wcs = get_wcs(header, ASTROMETRY_REF_IMAGE)
    
    final_fwhms = []
    cross_match_successful = False

    fwhm_cat_choice = str(globals().get('FWHM_CATALOG', 'Pan-STARRS')).strip().lower()

    if fwhm_cat_choice in ['locus', 'locus_only', 'none', 'off']:
        print("  [D0] Catalog cross-match disabled ('locus_only'). Using shape-filtered stellar locus directly.")
    elif wcs.wcs.has_cd() or wcs.wcs.has_pc():
        try:
            ra_cen, dec_cen = wcs.pixel_to_world_values(nx/2, ny/2)
            coord_cen = SkyCoord(ra_cen, dec_cen, unit='deg')

            # Expand radius to cover entire detector diagonal + 20% margin (or user config)
            fwhm_rad_cfg = globals().get('FWHM_SEARCH_RADIUS_ARCMIN', None)
            if fwhm_rad_cfg is not None and float(fwhm_rad_cfg) > 0:
                radius = float(fwhm_rad_cfg) * u.arcmin
            else:
                diag_arcsec = (np.hypot(nx, ny) / 2.0) * proj_plane_pixel_scales(wcs)[0] * 3600
                radius = (diag_arcsec * 1.2) * u.arcsec

            cat_coords = None
            cat_name = ""

            # --- 1. Query Pan-STARRS (default) ---
            if fwhm_cat_choice in ['pan-starrs', 'panstarrs', 'ps1', 'auto']:
                print(f"  [D0] WCS found. Querying Pan-STARRS for point sources within {radius.value:.1f}\"")
                # Try STScI MAST API first (fast ~1-2s & avoids VizieR timeout)
                try:
                    import urllib.request
                    import io
                    import pandas as pd
                    rad_deg = float(radius.to(u.deg).value)
                    url = (
                        f"https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
                        f"?ra={ra_cen:.6f}&dec={dec_cen:.6f}&radius={rad_deg:.4f}&pagesize=3000"
                        f"&rMeanPSFMag.lte=19.5&rMeanPSFMag.gte=12.0&nDetections.gte=3"
                    )
                    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        csv_data = resp.read().decode('utf-8')
                    df_ps1 = pd.read_csv(io.StringIO(csv_data))
                    ra_col = 'raMean' if 'raMean' in df_ps1.columns else 'raStack'
                    dec_col = 'decMean' if 'decMean' in df_ps1.columns else 'decStack'
                    valid_coords = df_ps1[ra_col].notna() & df_ps1[dec_col].notna() & (df_ps1[ra_col] > -900)
                    df_ps1 = df_ps1[valid_coords]
                    if len(df_ps1) > 0:
                        cat_coords = SkyCoord(df_ps1[ra_col].values, df_ps1[dec_col].values, unit='deg')
                        cat_name = "Pan-STARRS DR2"
                except Exception as mast_err:
                    # Fallback to VizieR Pan-STARRS DR1 across mirrors
                    ps_cat, srv = _vizier_query_region(
                        coord_cen, radius, 'II/349/ps1',
                        ['RAJ2000', 'DEJ2000', 'rmag'], row_limit=3000, timeout=15
                    )
                    if ps_cat is not None and len(ps_cat) > 0:
                        cat_coords = SkyCoord(ps_cat['RAJ2000'], ps_cat['DEJ2000'], unit='deg')
                        cat_name = f"Pan-STARRS DR1 ({srv})"

            # --- 2. Query Gaia DR3 (fallback or if explicitly configured) ---
            if cat_coords is None and fwhm_cat_choice not in ['locus', 'locus_only']:
                print(f"  [D0] Querying Gaia DR3 for point sources within {radius.value:.1f}\"")
                gdf = query_gaia_dr3_clean_stars(
                    ra_cen, dec_cen, float(radius.to(u.deg).value), max_gmag=19.5
                )
                if gdf is not None and len(gdf) > 0:
                    cat_coords = SkyCoord(gdf['ra'].values, gdf['dec'].values, unit='deg')
                    cat_name = "Gaia DR3 (TAP)"
                else:
                    gaia_cat, srv = _vizier_query_region(
                        coord_cen, radius, 'I/355/gaiadr3',
                        ['RA_ICRS', 'DE_ICRS', 'Gmag'], row_limit=3000, timeout=15
                    )
                    if gaia_cat is not None and len(gaia_cat) > 0:
                        cat_coords = SkyCoord(gaia_cat['RA_ICRS'], gaia_cat['DE_ICRS'], unit='deg')
                        cat_name = f"Gaia DR3 ({srv})"

            # --- Cross-match detected sources with catalog ---
            if cat_coords is not None and len(cat_coords) > 0:
                src_coords = SkyCoord(*wcs.pixel_to_world_values(src_table['x'], src_table['y']), unit='deg')
                idx, d2d, _ = src_coords.match_to_catalog_sky(cat_coords)
                match_limit = 2.5 * u.arcsec
                matched = d2d < match_limit
                matched_sources = src_table[matched]

                if len(matched_sources) >= 3:
                    final_fwhms = matched_sources['fwhm']
                    cross_match_successful = True
                    print(f"  [D0] Found {len(matched_sources)} {cat_name} point sources. Using these for FWHM.")
                else:
                    print(f"  [D0] Found {len(matched_sources)} matches in {cat_name} (< 3). Falling back to stellar locus.")
            else:
                print("  [D0] Catalog query returned no sources or timed out. Falling back to stellar locus.")
        except Exception as e:
            print(f"  [D0] Catalog cross-match query failed ({e}). Falling back to stellar locus.")
    else:
        print("  [D0] No valid WCS found. Falling back to stellar locus.")

    if not cross_match_successful:
        # Fall back to the mode (densest region) of the FWHM distribution
        # Since we already shape-filtered, the median of the smallest objects is usually safe
        # but to be robust against a few small artifacts, we use sigma_clipped_stats
        _, fwhm_median, _ = sigma_clipped_stats(src_table['fwhm'], sigma=2.0)
        final_fwhms = src_table['fwhm']
        print(f"  [D0] Using shape-filtered locus ({len(src_table)} objects).")

    _, fwhm_median, _ = sigma_clipped_stats(final_fwhms, sigma=2.5)
    print(f"  FWHM → {fwhm_median:.2f} px")

    # --- SAVE FWHM DATA & PLOT ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from astropy.visualization import ZScaleInterval, ImageNormalize
        fwhm_dir = os.path.join(PLOTS_DIR, 'fwhm')
        
        if cross_match_successful:
            final_table = matched_sources
        else:
            final_table = src_table
            
        txt_path = os.path.join(fwhm_dir, f"{TARGET_NAME}_fwhm_stars.txt")
        with open(txt_path, 'w') as f:
            f.write("X, Y, FWHM, FLUX\n")
            for row in final_table:
                f.write(f"{row['x']:.2f}, {row['y']:.2f}, {row['fwhm']:.3f}, {row['flux']:.2f}\n")
                
        img_path = os.path.join(fwhm_dir, f"{TARGET_NAME}_fwhm_stars.png")
        fig, ax = plt.subplots(figsize=(10, 10))
        norm = ImageNormalize(data, interval=ZScaleInterval())
        ax.imshow(data, cmap='gray', origin='lower', norm=norm)
        for row in final_table:
            ax.add_patch(patches.Circle((row['x'], row['y']), radius=15, edgecolor='red', facecolor='none', lw=2))
            ax.text(row['x']+18, row['y']+18, f"{row['fwhm']:.2f}", color='red', fontsize=8)
        ax.set_title(f"Stars used for FWHM Calculation (Median FWHM = {fwhm_median:.2f})")
        fig.savefig(img_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  [D0] Saved FWHM plot to {img_path}")
        print(f"  [D0] Saved FWHM data to {txt_path}")
    except Exception as e:
        print(f"  [D0] Warning: Could not save FWHM plot/data: {e}")

    return fwhm_median, modal_sky, std_sky, header, data


# ============================================================
# CELL 7 : SUBPROCESS WRAPPERS  ← replaces every iraf.* call
# ============================================================

def _run_binary(binary, commands, cwd, timeout, label):
    """
    Pipe a list of command strings to a DAOPHOT / ALLSTAR binary with `shell=False`.

    `binary` may be a resolved `list[str]` argv (preferred) or a legacy command string.
    Each item in `commands` is one input line.
    Empty string ''  →  bare carriage return  (accept default).

    Returns (stdout, stderr, returncode).
    Raises RuntimeError on timeout or if the binary is not found.
    """
    import shlex
    from photpipe.runtime import _ensure_distrobox_no_tty

    if isinstance(binary, (list, tuple)):
        argv = [str(x) for x in binary]
    else:
        argv = _ensure_distrobox_no_tty(shlex.split(str(binary)))
    if not argv:
        raise RuntimeError(
            f"[{label}] ❌ No executable configured. "
            "Run `bash scripts/setup_daophot.sh --dao2-zip <path>` or configure daophot in machine.yaml."
        )

    stdin_text = "\n".join(str(c) for c in commands) + "\n"

    try:
        result = subprocess.run(
            argv,
            shell          = False,
            input          = stdin_text,
            capture_output = True,
            text           = True,
            cwd            = cwd,
            timeout        = timeout,
        )
    except FileNotFoundError:
        raise RuntimeError(
            f"[{label}] ❌ Binary '{argv[0]}' not found (cmd={' '.join(argv)}). "
            "Install DAOPHOT II via `bash scripts/setup_daophot.sh` or set "
            f"{label}_BIN in machine.yaml."
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"[{label}] ❌ Timed out after {timeout}s. "
            "Increase TIMEOUT_DAOPHOT / TIMEOUT_ALLSTAR if the frame is large."
        )

    # Surface any fatal DAOPHOT error messages
    if result.returncode != 0:
        print(f"[{label}] Non-zero return code: {result.returncode}")
        print(f"[{label}] STDERR:\n{result.stderr[-500:]}")

    import datetime
    log_path = os.path.join(cwd, "daophot_run.log")
    try:
        with open(log_path, "a") as f:
            f.write(f"\n{'='*60}\n[{label}] RUN at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}\n")
            f.write("--- INPUT ---\n")
            f.write(stdin_text)
            f.write("--- OUTPUT ---\n")
            f.write(result.stdout)
            if result.stderr:
                f.write("--- STDERR ---\n")
                f.write(result.stderr)
            f.write("\n")
    except Exception as e:
        print(f"Failed to write log: {e}")

    return result.stdout, result.stderr, result.returncode


def _resolve_stage5_tool_argv(tool, fallback_bin, cwd):
    from photpipe.runtime import resolve_daophot_command

    site_ref = dict(_SITE_CFG) if isinstance(_SITE_CFG, dict) else {}
    dao_sec = dict(site_ref.get("daophot") or {})
    # Respect standalone notebook overrides if DAOPHOT_BIN / ALLSTAR_BIN was edited inline
    key = f"{tool}_bin"
    if fallback_bin and fallback_bin != dao_sec.get(key):
        dao_sec[key] = fallback_bin
    site_ref["daophot"] = dao_sec
    argv, _ = resolve_daophot_command(tool, site_ref, work_dir=cwd)
    return argv if argv else fallback_bin


def run_daophot_session(commands, label="DAOPHOT"):
    """
    Run one complete daophot session in WORK_DIR.
    commands : list of strings, one per input line.
    """
    cwd = os.path.abspath(WORK_DIR)
    argv = _resolve_stage5_tool_argv("daophot", DAOPHOT_BIN, cwd)
    stdout, stderr, rc = _run_binary(
        argv, commands,
        cwd     = cwd,
        timeout = TIMEOUT_DAOPHOT,
        label   = label,
    )
    _print_session_summary(stdout, label)
    return stdout


def run_allstar_session(commands, label="ALLSTAR"):
    """Run one complete allstar session in WORK_DIR."""
    cwd = os.path.abspath(WORK_DIR)
    argv = _resolve_stage5_tool_argv("allstar", ALLSTAR_BIN, cwd)
    stdout, stderr, rc = _run_binary(
        argv, commands,
        cwd     = cwd,
        timeout = TIMEOUT_ALLSTAR,
        label   = label,
    )
    _print_session_summary(stdout, label)
    return stdout


def _print_session_summary(stdout, label):
    """Print a condensed view of DAOPHOT/ALLSTAR terminal output."""
    if not stdout:
        return
    lines = stdout.splitlines()
    # Show first 5 and last 15 lines — catches startup params and final stats
    head = lines[:5]
    tail = lines[-15:] if len(lines) > 20 else lines[5:]
    print(f"\n  [{label} output — head]")
    for ln in head:
        print(f"    {ln}")
    if len(lines) > 20:
        print(f"    ... ({len(lines) - 20} lines) ...")
    print(f"  [{label} output — tail]")
    for ln in tail:
        print(f"    {ln}")


# ============================================================
# CELL 8 : OPTIONAL DAOPHOT.OPT UPDATE
#           Updates FW (FWHM) and RE/GA if measured dynamically.
#           Leaves every other parameter in your existing file intact.
# ============================================================

def update_daophot_opt(fwhm, std_sky=None, header=None):
    """
    Patch FW, FI, PS, GA, RE, TH (DETECT_SIGMA), HI (SATURATION), and WA (-2)
    in the copy of DAOPHOT.OPT inside WORK_DIR.
    """
    opt_path = workpath('daophot.opt')
    det_params = resolve_detector_params(header)
    ga_val = det_params['eff_gain']
    re_val = det_params['re_adu']
    sat_val = float(det_params.get('saturation', float(header.get('SATURATE', SATURATION)) if header is not None else float(SATURATION)))
    th_val = float(globals().get('DETECT_SIGMA', 3.0))

    _pp_patch_daophot_opt(
        opt_path=opt_path,
        fwhm=fwhm,
        ga=ga_val,
        re=re_val,
        fi_mult=DAOPHOT_FI_MULT,
        ps_mult=DAOPHOT_PS_MULT,
        detect_sigma=th_val,
        saturation=sat_val,
        watch_progress=-2,
    )
    print(
        f"[OPT] Updated daophot.opt — GA={ga_val:.3f} e-/ADU ({det_params['gain_source']}), "
        f"RE={re_val:.3f} ADU ({det_params['rn_source']}), FW={fwhm:.3f}, "
        f"TH={th_val:.2f}, HI={sat_val:.1f}, WA=-2"
    )


def update_allstar_opt(fwhm):
    """Patch FI, IS, OS in ALLSTAR.OPT"""
    opt_path = workpath('allstar.opt')
    fi_val = fwhm * ALLSTAR_FI_MULT
    is_val = min(fi_val * ALLSTAR_IS_MULT, 35.0)
    os_val = is_val + ALLSTAR_OS_CONST

    if not os.path.exists(opt_path):
        print("[OPT] ⚠️  allstar.opt not found in WORK_DIR — creating minimal version.")
        with open(opt_path, 'w') as fh:
            fh.write(f"FI = {fi_val:.3f}\n")
            fh.write(f"IS = {is_val:.3f}\n")
            fh.write(f"OS = {os_val:.3f}\n")
            fh.write(f"RED = 1\n")
        print(f"[OPT] Created minimal allstar.opt with FI={fi_val:.3f}, IS={is_val:.3f}, OS={os_val:.3f}")
        return

    with open(opt_path) as fh:
        lines = fh.readlines()

    updated = {}
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or '=' not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split('=')[0].strip().upper()[:2]
        if key == 'FI':
            new_lines.append(f"FI = {fi_val:.3f}\n")
            updated['FI'] = True
        elif key == 'IS':
            new_lines.append(f"IS = {is_val:.3f}\n")
            updated['IS'] = True
        elif key == 'OS':
            new_lines.append(f"OS = {os_val:.3f}\n")
            updated['OS'] = True
        else:
            new_lines.append(line)

    if 'FI' not in updated: new_lines.append(f"FI = {fi_val:.3f}\n")
    if 'IS' not in updated: new_lines.append(f"IS = {is_val:.3f}\n")
    if 'OS' not in updated: new_lines.append(f"OS = {os_val:.3f}\n")

    with open(opt_path, 'w') as fh:
        fh.writelines(new_lines)

    print(f"[OPT] Updated allstar.opt — FI={fi_val:.3f}, IS={is_val:.3f}, OS={os_val:.3f}")


def update_photo_opt(fwhm):
    """Patch Apertures and Sky in PHOTO.OPT"""
    opt_path = workpath('photo.opt')
    a1_val = fwhm * PHOTO_A1_MULT
    
    apertures = {'A1': a1_val}
    current_ap = a1_val
    for i in range(2, 10):
        current_ap *= PHOTO_APERTURE_MULT
        apertures[f'A{i}'] = current_ap
    for i in ['A', 'B']:
        current_ap *= PHOTO_APERTURE_MULT
        apertures[f'A{i}'] = current_ap

    ac_val = a1_val * PHOTO_AC_MULT
    is_val = ac_val
    os_val = is_val + PHOTO_OS_CONST

    if not os.path.exists(opt_path):
        print("[OPT] ⚠️  photo.opt not found in WORK_DIR — creating minimal version.")
        with open(opt_path, 'w') as fh:
            for k, v in apertures.items():
                fh.write(f"{k} = {v:.3f}\n")
            fh.write(f"AC = {ac_val:.3f}\n")
            fh.write(f"IS = {is_val:.3f}\n")
            fh.write(f"OS = {os_val:.3f}\n")
        print(f"[OPT] Created minimal photo.opt with A1={a1_val:.3f}, AC={ac_val:.3f}, IS={is_val:.3f}, OS={os_val:.3f}")
        return

    with open(opt_path) as fh:
        lines = fh.readlines()

    updated = {}
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or '=' not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split('=')[0].strip().upper()[:2]
        if key in apertures:
            new_lines.append(f"{key} = {apertures[key]:.3f}\n")
            updated[key] = True
        elif key == 'AC':
            new_lines.append(f"AC = {ac_val:.3f}\n")
            updated['AC'] = True
        elif key == 'IS':
            new_lines.append(f"IS = {is_val:.3f}\n")
            updated['IS'] = True
        elif key == 'OS':
            new_lines.append(f"OS = {os_val:.3f}\n")
            updated['OS'] = True
        else:
            new_lines.append(line)

    for k, v in apertures.items():
        if k not in updated:
            new_lines.append(f"{k} = {v:.3f}\n")
    if 'AC' not in updated: new_lines.append(f"AC = {ac_val:.3f}\n")
    if 'IS' not in updated: new_lines.append(f"IS = {is_val:.3f}\n")
    if 'OS' not in updated: new_lines.append(f"OS = {os_val:.3f}\n")

    with open(opt_path, 'w') as fh:
        fh.writelines(new_lines)

    print(f"[OPT] Updated photo.opt — A1={a1_val:.3f}, AC={ac_val:.3f}, IS={is_val:.3f}, OS={os_val:.3f}")


# ============================================================
# CELL 9 : D1 — FIND  (standalone)
# ============================================================

def run_find(image_basename, fwhm, header=None):
    """
    Run DAOPHOT FIND using non-double-scaled frame count from resolve_detector_params.
    """
    print("\n" + "="*60)
    print("  D1: FIND — Source Detection")
    print("="*60)

    stem     = get_stem(image_basename)
    coo_path = workpath(f"{stem}.coo")
    if os.path.exists(coo_path): os.remove(coo_path)

    attach_name = stem
    det_params = resolve_detector_params(header)
    find_frames_str = det_params['find_frames_str']

    stdout = run_daophot_session([
        f"AT {attach_name}",
        "FI",
        find_frames_str,
        "",
        "Y",
        "EX",
    ], label="D1-FIND")

    # Count detections
    n = 0
    if os.path.exists(coo_path):
        with open(coo_path) as fh:
            n = sum(1 for ln in fh
                    if ln.strip() and ln.strip()[0].isdigit())
    print(f"  FIND → {n} sources  ({os.path.basename(coo_path)})")

    if n == 0:
        warnings.warn(
            "[D1] FIND detected 0 sources. Check DAOPHOT.OPT (FW, TH, LO, HI) "
            "and verify the image contains stars.",
            RuntimeWarning
        )
    return coo_path, n


# ============================================================
# CELL 10 : D2 — PHOT  (standalone)
# ============================================================

def run_phot(image_basename, coo_file=None, ap_out=None):
    """
    Run DAOPHOT PHOTOMETRY.

    Uses PHOTO.OPT from WORK_DIR for aperture / annulus settings.
    Pass coo_file / ap_out to override the defaults (used for forced phot).

    DAOPHOT command sequence
    ------------------------
    AT  stem
    PH
    <CR>          → accept PHOTO.OPT
    <CR>          → accept current table (no changes)
    [coo_name]    → coordinate file  ('' = default)
    [ap_name]     → output mag file  ('' = default)
    EX
    """
    print("\n" + "="*60)
    print("  D2: PHOT — Aperture Photometry")
    print("="*60)

    stem = get_stem(image_basename)

    # Decide input / output filenames — '' means DAOPHOT uses its default
    coo_arg = os.path.basename(coo_file) if coo_file else ""
    ap_arg  = os.path.basename(ap_out)   if ap_out  else ""

    default_ap = workpath(f"{stem}.ap")
    out_ap = workpath(ap_arg) if ap_arg else default_ap
    if os.path.exists(out_ap): os.remove(out_ap)

    stdout = run_daophot_session([
        f"AT {stem}",     # ATTACH
        "PH",             # PHOTOMETRY
        "",               # accept PHOTO.OPT
        "",               # accept PHO> table unchanged
        coo_arg,          # coordinate file ('' = default ?.coo)
        ap_arg,           # output file     ('' = default ?.ap)
        "EX",
    ], label="D2-PHOT")

    out_ap = workpath(ap_arg) if ap_arg else default_ap
    print(f"  PHOT → {os.path.basename(out_ap)}")
    return out_ap


# ============================================================
# CELL 11 : D3 — PICK & ROBUST PSF STAR SELECTION
# ============================================================

def query_gaia_dr3_clean_stars(ra_cen, dec_cen, radius_deg, max_gmag=20.0,
                               max_ruwe=None, max_aen=None):
    """
    Query Gaia DR3 via fast GAVO TAP (gaia.dr3lite) plus optional AIP TAP
    variability flags, returning single non-variable Milky Way foreground stars.
    Returns a pandas DataFrame or None if offline/unreachable.
    """
    import urllib.parse
    import pandas as pd

    if max_ruwe is None:
        max_ruwe = float(globals().get('GAIA_MAX_RUWE', 1.35))
    if max_aen is None:
        max_aen = float(globals().get('GAIA_MAX_AEN', 1.0))

    tap_endpoints = [
        (
            "GAVO",
            "https://dc.g-vo.org/tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY="
            + urllib.parse.quote(
                "SELECT source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,"
                "ruwe,parallax,pmra,pmdec,astrometric_excess_noise,phot_bp_rp_excess_factor "
                "FROM gaia.dr3lite "
                f"WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra_cen:.6f},{dec_cen:.6f},{radius_deg:.5f})) "
                f"AND phot_g_mean_mag < {max_gmag:.2f}"
            ),
        ),
        (
            "ESA Archive",
            "https://gea.esac.esa.int/tap-server/tap/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY="
            + urllib.parse.quote(
                "SELECT source_id,ra,dec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,"
                "ruwe,parallax,pmra,pmdec,astrometric_excess_noise,phot_bp_rp_excess_factor "
                "FROM gaiadr3.gaia_source "
                f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_cen:.6f},{dec_cen:.6f},{radius_deg:.5f})) "
                f"AND phot_g_mean_mag < {max_gmag:.2f}"
            ),
        ),
    ]
    gdf = None
    for tap_name, gurl in tap_endpoints:
        try:
            req = urllib.request.Request(gurl, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode('utf-8')
            if raw.lstrip().startswith('<') or not raw.strip() or 'source_id' not in raw.splitlines()[0]:
                print(f"  [Gaia DR3] ⚠️ Unexpected {tap_name} TAP response.")
                continue
            gdf = pd.read_csv(io.StringIO(raw))
            break
        except Exception as e:
            print(f"  [Gaia DR3] ⚠️ {tap_name} TAP failed ({e}).")
    if gdf is None:
        return None

    if len(gdf) == 0:
        return gdf

    # Best-effort variability flag lookup from AIP TAP (VOTable)
    gdf['phot_variable_flag'] = 'NOT_AVAILABLE'
    try:
        vadql = (
            "SELECT source_id,phot_variable_flag FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_cen:.6f},{dec_cen:.6f},{radius_deg:.5f})) "
            f"AND phot_g_mean_mag < {max_gmag:.2f}"
        )
        vurl = "https://gaia.aip.de/tap/sync?REQUEST=doQuery&LANG=ADQL&QUERY=" + urllib.parse.quote(vadql)
        vreq = urllib.request.Request(vurl, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(vreq, timeout=8) as vresp:
            vraw = vresp.read()
        vtbl = Table.read(io.BytesIO(vraw), format='votable')
        if len(vtbl) > 0:
            vdf = vtbl.to_pandas()[['source_id', 'phot_variable_flag']]
            vdf['phot_variable_flag'] = vdf['phot_variable_flag'].astype(str).str.strip()
            vmap = dict(zip(vdf['source_id'], vdf['phot_variable_flag']))
            gdf['phot_variable_flag'] = gdf['source_id'].map(vmap).fillna('NOT_AVAILABLE')
    except Exception:
        pass

    ruwe = pd.to_numeric(gdf['ruwe'], errors='coerce')
    aen = pd.to_numeric(gdf['astrometric_excess_noise'], errors='coerce').fillna(0.0)
    is_var = gdf['phot_variable_flag'].astype(str).str.upper().eq('VARIABLE')
    clean_mask = np.isfinite(ruwe) & (ruwe < max_ruwe) & np.isfinite(aen) & (aen < max_aen) & (~is_var)
    clean_df = gdf[clean_mask].copy().reset_index(drop=True)
    print(f"  [Gaia DR3] {len(gdf)} sources in field → {len(clean_df)} clean single non-variable stars "
          f"(RUWE<{max_ruwe}, AEN<{max_aen}, !VARIABLE)")
    return clean_df


def parse_daophot_ap_file(ap_path):
    """
    Parse a 2-line-per-star DAOPHOT .ap file.
    Returns (hdr1, hdr2, rows) where rows is a list of dicts with
    id, x, y, ap1, ap2, err1, sky, sky_std, conc (= ap1 - ap2).
    """
    with open(ap_path) as fh:
        raw_lines = fh.readlines()
    hdr1 = raw_lines[0] if len(raw_lines) > 0 else " NL NX NY LOWBAD HIGHBAD THRESH AP1 PH/ADU RNOISE FRAD\n"
    hdr2 = raw_lines[1] if len(raw_lines) > 1 else "\n"

    data_lines = [ln for ln in raw_lines[2:] if ln.strip()]
    rows = []
    for k in range(0, len(data_lines) - 1, 2):
        pa = data_lines[k].split()
        pb = data_lines[k + 1].split()
        if len(pa) < 5 or len(pb) < 5:
            continue
        try:
            sid = int(pa[0])
            x, y = float(pa[1]), float(pa[2])
            ap1, ap2 = float(pa[3]), float(pa[4])
            ln2 = data_lines[k + 1]
            try:
                sky, sky_std = float(pb[0]), float(pb[1])
                err1 = float(pb[3])
            except ValueError:
                # DAOPHOT fixed-width F14.3 + F6.2 + F6.2 overflow when sky>=10000 & sky_std>=100
                sky = float(ln2[:14])
                sky_std = float(ln2[14:20])
                err1 = float(ln2[26:].split()[0])
        except (ValueError, IndexError):
            continue
        if ap1 >= 90.0 or ap2 >= 90.0 or err1 >= 9.0:
            continue
        rows.append({
            'id': sid,
            'x': x,
            'y': y,
            'ap1': ap1,
            'ap2': ap2,
            'err1': err1,
            'sky': sky,
            'sky_std': sky_std,
            'conc': ap1 - ap2,
        })
    return hdr1, hdr2, rows


def _write_daophot_lst(lst_path, hdr1, hdr2, stars):
    """Write selected PSF stars in standard DAOPHOT .lst format (NL=3)."""
    hdr2_parts = hdr2.split()
    if len(hdr2_parts) >= 1:
        hdr2_parts[0] = "3"
        hdr2_fmt = "  " + "  ".join(hdr2_parts) + "\n"
    else:
        hdr2_fmt = hdr2
    with open(lst_path, 'w') as fh:
        fh.write(hdr1 if hdr1.endswith('\n') else hdr1 + '\n')
        fh.write(hdr2_fmt)
        fh.write("\n")
        for s in stars:
            fh.write(f"  {s['id']:5d} {s['x']:8.3f} {s['y']:8.3f} {s['ap1']:8.3f} {s['err1']:8.3f} {s['conc']:8.3f}\n")


def _plot_psf_candidates_grid(data, stars, fwhm, save_path):
    """Save a 2D zscale cutout grid of selected PSF stars for visual verification."""
    if not stars:
        return
    n = len(stars)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))
    half = max(14, int(round(3.0 * fwhm)))
    ny, nx = data.shape
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    zscale = ZScaleInterval()

    for idx_ax, ax in enumerate(axes):
        if idx_ax >= n:
            ax.axis('off')
            continue
        s = stars[idx_ax]
        xi, yi = int(round(s['x'])) - 1, int(round(s['y'])) - 1
        x0, x1 = max(0, xi - half), min(nx, xi + half + 1)
        y0, y1 = max(0, yi - half), min(ny, yi + half + 1)
        cut = data[y0:y1, x0:x1]
        vmin, vmax = zscale.get_limits(cut)
        ax.imshow(cut, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
        ruwe_txt = f" R={s['ruwe']:.2f}" if np.isfinite(s.get('ruwe', np.nan)) else ""
        ax.set_title(
            f"ID {s['id']} (m={s['ap1']:.2f})\n"
            f"c6={s['conc']:.3f} e={s['ellip']:.2f}{ruwe_txt}",
            fontsize=9
        )
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"{TARGET_NAME} — Curated PSF Stars ({n} selected)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Plot] PSF Candidates Grid → {save_path}")


def select_psf_stars_robust(image_basename, fwhm, wcs=None):
    """
    Catalog-guided + stellar-locus PSF star selector.
    Filters .ap sources by edge margin, linearity, SNR, 2nd-moment ellipticity,
    isolation, Gaia DR3 foreground single-star status (RUWE/AEN/non-var), and
    tight aperture concentration locus (m(A1)-m(A2)), then writes stem.lst.
    """
    print("\n" + "="*60)
    print("  D3: ROBUST PSF STAR SELECTION (Gaia + Stellar Locus)")
    print("="*60)

    stem = get_stem(image_basename)
    ap_path = workpath(f"{stem}.ap")
    lst_path = workpath(f"{stem}.lst")
    img_path = workpath(image_basename)

    if not os.path.exists(ap_path):
        print(f"  ⚠️ Missing {ap_path}; cannot run robust selection.")
        return lst_path, 0

    with fits.open(img_path) as hdul:
        header = hdul[0].header
        data = hdul[0].data.astype(float)
    if wcs is None:
        wcs = get_wcs(header, ASTROMETRY_REF_IMAGE)

    ny, nx = data.shape
    hdr1, hdr2, ap_rows = parse_daophot_ap_file(ap_path)
    if len(ap_rows) == 0:
        return lst_path, 0

    # Isolation arrays from all valid .ap sources
    all_x = np.array([r['x'] for r in ap_rows])
    all_y = np.array([r['y'] for r in ap_rows])
    all_m = np.array([r['ap1'] for r in ap_rows])

    edge_margin = max(int(globals().get('PSF_EDGE_MARGIN', 40)),
                      int(round(DAOPHOT_PS_MULT * fwhm)) + 5)
    max_ellip = float(globals().get('PSF_MAX_ELLIP', 0.18))
    min_snr = float(globals().get('PSF_MIN_SNR', 25.0))
    sat_val = float(header.get('SATURATE', globals().get('SATURATION', 65535.0)))
    iso_rad = 1.2 * float(DAOPHOT_PS_MULT) * float(fwhm)
    cut_r = max(12, int(round(2.6 * fwhm)))

    shape_cands = []
    for idx_r, r in enumerate(ap_rows):
        x, y = r['x'], r['y']
        if x < edge_margin or x > nx - edge_margin or y < edge_margin or y > ny - edge_margin:
            continue
        if r['err1'] >= 0.05:
            continue

        xi, yi = int(round(x)) - 1, int(round(y)) - 1
        if xi - cut_r < 0 or xi + cut_r >= nx or yi - cut_r < 0 or yi + cut_r >= ny:
            continue

        cut = data[yi - cut_r:yi + cut_r + 1, xi - cut_r:xi + cut_r + 1]
        if not np.all(np.isfinite(cut)):
            continue
        yy, xx = np.mgrid[-cut_r:cut_r + 1, -cut_r:cut_r + 1]
        rad = np.hypot(xx, yy)

        ann = cut[(rad >= 1.8 * fwhm) & (rad <= 2.6 * fwhm)]
        if len(ann) < 10:
            continue
        sky_med = float(np.median(ann))
        sky_mad = float(1.4826 * np.median(np.abs(ann - sky_med)))
        sky_std = max(sky_mad, float(r['sky_std']), 1.0)

        core_mask = rad <= max(4.0, 1.3 * fwhm)
        max_raw = float(np.max(cut[core_mask]))
        pk = max_raw - sky_med
        snr = pk / sky_std
        peak_cap = _pp_compute_linearity_ceiling(sat_val, sky_med)
        if max_raw >= sat_val or max_raw >= peak_cap or snr < min_snr:
            continue

        # 2nd-moment ellipticity on sky-subtracted core
        w = np.clip(cut[core_mask] - sky_med, 0.0, None)
        wsum = float(np.sum(w))
        if wsum <= 0:
            continue
        cx, cy = xx[core_mask], yy[core_mask]
        mx = float(np.sum(w * cx) / wsum)
        my = float(np.sum(w * cy) / wsum)
        vx = float(np.sum(w * (cx - mx) ** 2) / wsum)
        vy = float(np.sum(w * (cy - my) ** 2) / wsum)
        vxy = float(np.sum(w * (cx - mx) * (cy - my)) / wsum)
        disc = np.sqrt(max(0.0, 0.25 * (vx - vy) ** 2 + vxy ** 2))
        lam1 = 0.5 * (vx + vy) + disc
        lam2 = max(1e-6, 0.5 * (vx + vy) - disc)
        ellip = 1.0 - np.sqrt(lam2 / max(lam1, 1e-6))
        if ellip > max_ellip:
            continue

        # Isolation check against brighter/comparable neighbors
        dist = np.hypot(all_x - x, all_y - y)
        nbrs = (dist > 1.0) & (dist < iso_rad) & (all_m < r['ap1'] + 1.5)
        if np.any(nbrs):
            continue

        cand = dict(r)
        cand.update({'peak': pk, 'snr': snr, 'ellip': ellip, 'local_sky_std': sky_std, 'ruwe': np.nan})
        shape_cands.append(cand)

    print(f"  [D3] {len(ap_rows)} .ap stars → {len(shape_cands)} pass edge/linearity/SNR/shape/isolation cuts")
    if len(shape_cands) == 0:
        return lst_path, 0

    # Gaia DR3 foreground single-star cross-match
    cra, cdec = wcs.wcs_pix2world(nx / 2.0, ny / 2.0, 0)
    diag_deg = float((np.hypot(nx, ny) / 2.0) * proj_plane_pixel_scales(wcs)[0] * 1.15)
    gdf = query_gaia_dr3_clean_stars(float(cra), float(cdec), diag_deg)

    working_cands = shape_cands
    if gdf is not None and len(gdf) > 0:
        g_coords = SkyCoord(ra=gdf['ra'].values * u.deg, dec=gdf['dec'].values * u.deg)
        c_ra, c_dec = wcs.wcs_pix2world([c['x'] for c in shape_cands], [c['y'] for c in shape_cands], 0)
        c_coords = SkyCoord(ra=c_ra * u.deg, dec=c_dec * u.deg)
        g_idx, g_d2d, _ = c_coords.match_to_catalog_sky(g_coords)
        gaia_matched = []
        for i_c, cand in enumerate(shape_cands):
            if float(g_d2d[i_c].arcsec) < 2.0:
                cand['ruwe'] = float(gdf.iloc[int(g_idx[i_c])]['ruwe'])
                gaia_matched.append(cand)
        min_req = min(int(globals().get('PSF_MIN_STARS', 6)), 3)
        if len(gaia_matched) >= min_req:
            working_cands = gaia_matched
            print(f"  [D3] Gaia DR3 verified: {len(working_cands)} clean foreground stars")
        else:
            print(f"  [D3] ⚠️ Only {len(gaia_matched)} Gaia matches — falling back to shape + concentration locus.")

    # Concentration locus sigma-clip around sharp point-source locus
    concs = np.array([c['conc'] for c in working_cands])
    snrs = np.array([c['snr'] for c in working_cands])
    hi_snr = snrs > 50.0
    conc_ref = float(np.median(concs[hi_snr])) if np.sum(hi_snr) >= 3 else float(np.median(concs))
    conc_tol = float(globals().get('PSF_CONC_TOL', 0.025))
    locus_cands = [c for c in working_cands if abs(c['conc'] - conc_ref) <= conc_tol]
    if len(locus_cands) < 3:
        locus_cands = [c for c in working_cands if abs(c['conc'] - conc_ref) <= 2.0 * conc_tol]
    if len(locus_cands) == 0:
        locus_cands = working_cands

    # Sort by highest SNR, cap at PSF_MAX_STARS
    max_keep = int(globals().get('PSF_MAX_STARS', 25))
    locus_cands.sort(key=lambda c: c['snr'], reverse=True)
    selected = locus_cands[:max_keep]

    _write_daophot_lst(lst_path, hdr1, hdr2, selected)
    print(f"  [D3] Concentration locus conc={conc_ref:.3f}±{conc_tol:.3f} → {len(selected)} PSF stars written to {os.path.basename(lst_path)}")
    for s in selected:
        ruwe_s = f"RUWE={s['ruwe']:.2f}" if np.isfinite(s['ruwe']) else "RUWE=N/A"
        print(f"       ID={s['id']:5d}  X={s['x']:7.2f} Y={s['y']:7.2f}  mag={s['ap1']:6.3f}  "
              f"c6={s['conc']:.3f}  ellip={s['ellip']:.3f}  SNR={s['snr']:6.1f}  {ruwe_s}")

    _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
    _grid_png = os.path.join(_zp_dir, f"{TARGET_NAME}_psf_stars_grid.png")
    _plot_psf_candidates_grid(data, selected, fwhm, _grid_png)
    return lst_path, len(selected)


def run_pick(image_basename, fwhm, wcs=None):
    """
    Select PSF-star candidates.
    Uses catalog-guided + stellar-locus selection ('robust') by default,
    with fallback to DAOPHOT PICK if configured as 'pick' or too few stars found.
    """
    mode = str(globals().get('PSF_SELECTION_MODE', 'robust')).strip().lower()
    if mode != 'pick':
        lst_path, n_psf = select_psf_stars_robust(image_basename, fwhm, wcs=wcs)
        if n_psf >= 3:
            return lst_path, n_psf
        print(f"  [D3] ⚠️ Robust selector yielded {n_psf} (<3) stars — falling back to DAOPHOT PICK.")

    print("\n" + "="*60)
    print("  D3: PICK — PSF Star Selection")
    print("="*60)

    stem     = get_stem(image_basename)
    lst_path = workpath(f"{stem}.lst")
    if os.path.exists(lst_path): os.remove(lst_path)

    run_daophot_session([
        f"AT {stem}",
        "PICK",
        "",                                       # default .ap
        f"{MAX_PSF_STARS} {PSF_FAINT_MAG}",       # n_stars  faintest_mag
        "",                                       # default .lst
        "EX",
    ], label="D3-PICK")

    n_psf = 0
    if os.path.exists(lst_path):
        with open(lst_path) as fh:
            n_psf = sum(1 for ln in fh
                        if ln.strip() and ln.strip()[0].isdigit())
    print(f"  PICK → {n_psf} PSF candidates  ({os.path.basename(lst_path)})")

    if n_psf < 3:
        warnings.warn(
            f"[D3] Only {n_psf} PSF stars selected. "
            "Consider increasing PSF_FAINT_MAG or reducing DETECT_SIGMA.",
            RuntimeWarning
        )
    return lst_path, n_psf


# ============================================================
# CELL 12 : D4 — PSF  (standalone, iterative + outlier pruning)
# ============================================================

def _plot_psf_residuals_grid(orig_img_path, sub_img_path, als_table, fwhm, save_path):
    """Save side-by-side original vs PSF-subtracted residual cutouts for PSF stars."""
    if als_table is None or len(als_table) == 0:
        return
    if not os.path.exists(orig_img_path) or not os.path.exists(sub_img_path):
        return
    with fits.open(orig_img_path) as h1, fits.open(sub_img_path) as h2:
        d_orig = h1[0].data.astype(float)
        d_sub = h2[0].data.astype(float)

    n = len(als_table)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    half = max(12, int(round(2.5 * fwhm)))
    ny, nx = d_orig.shape
    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(3.6 * ncols, 2.6 * nrows))
    axes = np.atleast_2d(axes).reshape(nrows, ncols * 2)
    zscale = ZScaleInterval()

    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax_o, ax_s = axes[r, 2 * c], axes[r, 2 * c + 1]
        if i >= n:
            ax_o.axis('off'); ax_s.axis('off')
            continue
        row = als_table[i]
        xi, yi = int(round(row['XCENTER'])) - 1, int(round(row['YCENTER'])) - 1
        x0, x1 = max(0, xi - half), min(nx, xi + half + 1)
        y0, y1 = max(0, yi - half), min(ny, yi + half + 1)
        co, cs = d_orig[y0:y1, x0:x1], d_sub[y0:y1, x0:x1]
        vmin, vmax = zscale.get_limits(co)
        ax_o.imshow(co, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
        ax_s.imshow(cs, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
        ax_o.set_title(f"ID {int(row['ID'])} Orig", fontsize=8)
        ax_s.set_title(f"Sub χ={row['CHI']:.2f} s={row['SHARP']:+.2f}", fontsize=8)
        ax_o.set_xticks([]); ax_o.set_yticks([])
        ax_s.set_xticks([]); ax_s.set_yticks([])

    fig.suptitle(f"{TARGET_NAME} — PSF Star Fit & Subtraction Residuals ({n} stars)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [Plot] PSF Residuals Grid → {save_path}")


def _run_psf_single_pass(work_img, stem, va, label):
    """Run one DAOPHOT PSF pass using explicit .ap, .lst, .psf filenames.
    Preserves any existing non-empty .psf if DAOPHOT fails to converge."""
    psf_path = workpath(f"{stem}.psf")
    nei_path = workpath(f"{stem}.nei")
    psf_bak = psf_path + ".lastgood.bak"
    had_good_psf = os.path.exists(psf_path) and os.path.getsize(psf_path) > 0
    if had_good_psf:
        shutil.copy2(psf_path, psf_bak)
    for fp in (psf_path, nei_path):
        if os.path.exists(fp):
            os.remove(fp)
    run_daophot_session([
        f"AT {work_img}",
        "OP",
        "",
        "WA=-2",
        f"VA={va}",
        "",
        "PSF",
        f"{stem}.ap",
        f"{stem}.lst",
        f"{stem}.psf",
        "EX",
    ], label=label)
    if (not os.path.exists(psf_path) or os.path.getsize(psf_path) == 0) and had_good_psf and os.path.exists(psf_bak):
        print(f"  [{label}] ⚠️ PSF failed to converge (empty .psf) — restoring previous valid PSF.")
        shutil.copy2(psf_bak, psf_path)
    if os.path.exists(psf_bak):
        os.remove(psf_bak)
    return psf_path


def _write_ap_subset(ap_path, out_ap_path, keep_ids):
    """Write a valid NL=2 DAOPHOT .ap subset file containing only keep_ids."""
    with open(ap_path) as fh:
        raw_lines = fh.readlines()
    hdr = raw_lines[:2]
    data_lines = [ln for ln in raw_lines[2:] if ln.strip()]
    kept = []
    for k in range(0, len(data_lines) - 1, 2):
        pa = data_lines[k].split()
        if pa and pa[0].lstrip('-').isdigit() and int(pa[0]) in keep_ids:
            kept.append(data_lines[k])
            kept.append(data_lines[k + 1])
            kept.append("\n")
    with open(out_ap_path, 'w') as fh:
        fh.writelines(hdr)
        fh.write("\n")
        fh.writelines(kept)


def _check_psf_stars_allstar(work_img, stem):
    """Fit PSF stars themselves with ALLSTAR (via NL=2 .ap subset) to check CHI, SHARP, and residuals."""
    ap_path = workpath(f"{stem}.ap")
    lst_path = workpath(f"{stem}.lst")
    if not os.path.exists(ap_path) or not os.path.exists(lst_path):
        return None, None
    keep_ids = set()
    with open(lst_path) as fh:
        for ln in fh.readlines()[3:]:
            parts = ln.split()
            if parts and parts[0].lstrip('-').isdigit():
                keep_ids.add(int(parts[0]))
    if not keep_ids:
        return None, None

    check_ap = workpath(f"{stem}_psfcheck.ap")
    check_als = workpath(f"{stem}_psfcheck.als")
    check_sub_stem = f"{stem}_psfcheck_sub"
    check_sub = workpath(f"{check_sub_stem}.fits")
    for fp in (check_ap, check_als, check_sub):
        if os.path.exists(fp):
            os.remove(fp)

    _write_ap_subset(ap_path, check_ap, keep_ids)
    run_allstar_session([
        "",
        work_img,
        f"{stem}.psf",
        os.path.basename(check_ap),
        os.path.basename(check_als),
        check_sub_stem,
    ], label="D4-PSFCHECK")
    tbl = parse_als_file(check_als) if os.path.exists(check_als) else None
    return tbl, check_sub


def _psf_max_order_from_lst(lst_path, nx, ny):
    """Return (max_va, n_psf, n_quads) allowed by PSF star count and quadrant coverage."""
    xs, ys = [], []
    if os.path.exists(lst_path):
        with open(lst_path) as fh:
            for ln in fh.readlines()[3:]:
                parts = ln.split()
                if len(parts) >= 3 and parts[0].lstrip('-').isdigit():
                    try:
                        xs.append(float(parts[1]))
                        ys.append(float(parts[2]))
                    except ValueError:
                        pass
    n_psf = len(xs)
    quads = set((1 if x >= nx / 2.0 else 0) + (2 if y >= ny / 2.0 else 0)
                for x, y in zip(xs, ys))
    n_quads = len(quads)
    if n_psf < 8 or n_quads < 3:
        max_va = 0
    elif n_psf < 16 or n_quads < 4:
        max_va = 1
    else:
        max_va = 2
    return max_va, n_psf, n_quads


def _auto_select_variable_psf(work_img, stem, lst_path, work_img_f):
    """
    Choose VA in {0, 1, 2} automatically on the cleaned image:
    1. Cap max order by PSF star count & 4-quadrant coverage (prevents sparse-field overfitting).
    2. Benchmark VA=0..max_va via ALLSTAR self-check on PSF stars; upgrade only if SHARP RMS
       drops >=15% or median CHI drops >=10% without degrading fit quality.
    Leaves stem.psf on disk built with the winning VA.
    """
    hdr = fits.getheader(workpath(work_img_f))
    nx, ny = int(hdr.get('NAXIS1', 2048)), int(hdr.get('NAXIS2', 2048))
    max_va, n_psf, n_quads = _psf_max_order_from_lst(lst_path, nx, ny)
    print(f"\n  [D4-AUTO] PSF stars={n_psf}, quadrants={n_quads}/4 → testing VA in 0..{max_va}")

    if max_va == 0:
        print("  [D4-AUTO] Sparse/uneven PSF coverage → forcing VA=0 (constant PSF).")
        _run_psf_single_pass(work_img, stem, 0, label="D4-PSF-auto-VA0")
        return 0

    best_va, best_chi, best_sharp_rms = 0, float('inf'), float('inf')
    last_va = None
    for va in range(max_va + 1):
        _run_psf_single_pass(work_img, stem, va, label=f"D4-PSF-auto-VA{va}")
        last_va = va
        tbl, _ = _check_psf_stars_allstar(work_img, stem)
        if tbl is None or len(tbl) == 0:
            print(f"    VA={va}: ALLSTAR self-check failed — skipping.")
            continue
        n_fit = len(tbl)
        med_chi = float(np.median(tbl['CHI']))
        sharp_rms = float(np.sqrt(np.mean(np.square(np.asarray(tbl['SHARP'], dtype=float)))))
        print(f"    VA={va}: N_fit={n_fit}/{n_psf}, med_CHI={med_chi:.2f}, rms_SHARP={sharp_rms:.3f}")

        if va == 0:
            best_va, best_chi, best_sharp_rms = 0, med_chi, sharp_rms
        else:
            if n_fit < max(6, int(0.8 * n_psf)):
                continue
            if best_sharp_rms < 0.06 and best_chi < 1.0:
                continue
            improved = (
                med_chi <= best_chi * 1.05
                and (
                    sharp_rms < best_sharp_rms * 0.85
                    or (med_chi < best_chi * 0.90 and sharp_rms <= best_sharp_rms * 1.02)
                )
            )
            if improved:
                best_va, best_chi, best_sharp_rms = va, med_chi, sharp_rms

    print(f"  [D4-AUTO] Selected VA={best_va} (med_CHI={best_chi:.2f}, rms_SHARP={best_sharp_rms:.3f})")
    if last_va != best_va:
        _run_psf_single_pass(work_img, stem, best_va, label=f"D4-PSF-auto-final-VA{best_va}")
    return best_va


def run_psf_iterative(image_basename):
    """
    Build the empirical PSF with PSF_ITERATIONS of:
        PSF → ALLSTAR(neighbors) → SUBSTAR → PSF(cleaner) → …
    Uses explicit .ap/.lst/.psf filenames across cleaned-image iterations, then
    self-checks PSF stars with ALLSTAR and prunes any CHI/SHARP outliers once.
    """
    print("\n" + "="*60)
    print(f"  D4: PSF BUILD  ({PSF_ITERATIONS} iterations, VARIABLE_PSF={VARIABLE_PSF})")
    print("="*60)

    stem = get_stem(image_basename)
    psf_path = workpath(f"{stem}.psf")
    nei_path = workpath(f"{stem}.nei")
    lst_path = workpath(f"{stem}.lst")

    # Pre-flight .lst check: DAOPHOT PSF requires an existing .lst with >= 3 PSF stars
    if not os.path.exists(lst_path):
        raise RuntimeError(
            f"[D4] PSF star list not found: {lst_path}. "
            "D3 (PICK) produced no .lst file — check D1/D2 outputs and daophot_run.log."
        )
    with open(lst_path, "r", encoding="utf-8", errors="replace") as _lf:
        _lst_stars = [ln for ln in _lf.readlines()[3:] if ln.strip()]
    if len(_lst_stars) < 3:
        raise RuntimeError(
            f"[D4] Insufficient PSF stars in {lst_path}: found {len(_lst_stars)} (need >= 3). "
            "Relax D3 PICK/stellar-locus cuts or check image quality / saturation."
        )

    work_img = stem
    work_img_f = image_basename
    auto_va = isinstance(VARIABLE_PSF, str) and VARIABLE_PSF.strip().lower() == 'auto'
    resolved_va = 0 if auto_va else int(VARIABLE_PSF)

    for iteration in range(PSF_ITERATIONS):
        if auto_va and iteration == PSF_ITERATIONS - 1:
            resolved_va = _auto_select_variable_psf(work_img, stem, lst_path, work_img_f)
        else:
            va = -1 if iteration == 0 else (0 if auto_va else resolved_va)
            print(f"\n  --- PSF iteration {iteration + 1}/{PSF_ITERATIONS}   VA={va} ---")
            _run_psf_single_pass(work_img, stem, va, label=f"D4-PSF-iter{iteration+1}")

        if not os.path.exists(psf_path):
            _tail = ""
            _dao_log = workpath("daophot_run.log")
            if os.path.exists(_dao_log):
                with open(_dao_log, "r", encoding="utf-8", errors="replace") as _df:
                    _tail = "\n--- DAOPHOT tail (last 20 lines) ---\n" + "".join(_df.readlines()[-20:])
            raise RuntimeError(
                f"[D4] PSF file not created on iteration {iteration + 1}. "
                f"Check DAOPHOT.OPT (WA must be -1 or -2 for non-interactive PSF).{_tail}"
            )
        print(f"  PSF written: {psf_path}")

        if iteration < PSF_ITERATIONS - 1 and os.path.exists(nei_path):
            print("  Reducing PSF-star neighbours (ALLSTAR on .nei) …")
            nei_als = workpath(f"{stem}_nei_iter{iteration+1}.als")
            nei_sub_stem = f"{stem}_clean_iter{iteration+1}"
            nei_sub = workpath(f"{nei_sub_stem}.fits")
            for fp in (nei_als, nei_sub):
                if os.path.exists(fp):
                    os.remove(fp)

            run_allstar_session([
                "",
                work_img,
                f"{stem}.psf",
                os.path.basename(nei_path),
                os.path.basename(nei_als),
                nei_sub_stem,
            ], label=f"D4-ALLSTAR-nei-iter{iteration+1}")

            if not os.path.exists(nei_als):
                print("  ⚠️  Neighbour ALLSTAR failed — proceeding with same image.")
                continue

            if os.path.exists(nei_sub):
                os.remove(nei_sub)

            run_daophot_session([
                f"AT {work_img}",
                "SU",
                f"{stem}.psf",
                os.path.basename(nei_als),
                "Y",
                f"{stem}.lst",
                nei_sub_stem,
                "EX",
            ], label=f"D4-SUBSTAR-iter{iteration+1}")

            if os.path.exists(nei_sub):
                work_img = nei_sub_stem
                work_img_f = os.path.basename(nei_sub)
                print(f"  Next PSF iteration uses: {nei_sub_stem}")
            else:
                print("  ⚠️  SUBSTAR output not found — using same image.")

    # ── Self-consistent PSF outlier + saturation check & one clean rebuild ─
    global _LAST_PRUNED_PSF_XY
    _LAST_PRUNED_PSF_XY = []
    check_tbl, check_sub = _check_psf_stars_allstar(work_img, stem)
    if check_tbl is not None and len(check_tbl) > 0:
        chis = np.array(check_tbl['CHI'], dtype=float)
        sharps = np.array(check_tbl['SHARP'], dtype=float)
        chi_thresh = max(3.5, 2.5 * float(np.median(chis)))
        sat_bad_ids = set()
        try:
            with fits.open(workpath(work_img_f)) as _hd_d4:
                _d4_data = np.squeeze(_hd_d4[0].data).astype(float)
                _d4_sat = float(_hd_d4[0].header.get('SATURATE', globals().get('SATURATION', 65535.0)))
            _ny4, _nx4 = _d4_data.shape
            for i in range(len(check_tbl)):
                _x0 = int(round(float(check_tbl['XCENTER'][i]) - 1.0))
                _y0 = int(round(float(check_tbl['YCENTER'][i]) - 1.0))
                _st4 = _d4_data[max(0, _y0 - 3):min(_ny4, _y0 + 4), max(0, _x0 - 3):min(_nx4, _x0 + 4)]
                if _st4.size > 0 and float(np.nanmax(_st4)) >= _d4_sat:
                    sat_bad_ids.add(int(check_tbl['ID'][i]))
        except Exception:
            pass
        bad_ids = set(
            int(check_tbl['ID'][i])
            for i in range(len(check_tbl))
            if chis[i] > chi_thresh or abs(sharps[i]) > 0.40 or int(check_tbl['ID'][i]) in sat_bad_ids
        )
        _LAST_PRUNED_PSF_XY = [
            (float(check_tbl['XCENTER'][i]), float(check_tbl['YCENTER'][i]))
            for i in range(len(check_tbl))
            if int(check_tbl['ID'][i]) in bad_ids
        ]
        clean_count = len(check_tbl) - len(bad_ids)
        if bad_ids and clean_count >= 4 and os.path.exists(lst_path):
            print(f"  [D4] ✂ Pruning {len(bad_ids)} PSF star outlier(s) {sorted(bad_ids)} "
                  f"(CHI>{chi_thresh:.2f} or |SHARP|>0.40) and rebuilding PSF...")
            psf_bak = psf_path + '.preprune.bak'
            lst_bak = lst_path + '.preprune.bak'
            if os.path.exists(psf_path):
                shutil.copy2(psf_path, psf_bak)
            if os.path.exists(lst_path):
                shutil.copy2(lst_path, lst_bak)
            with open(lst_path) as fh:
                lst_lines = fh.readlines()
            kept_lines = lst_lines[:3]
            for ln in lst_lines[3:]:
                parts = ln.split()
                if parts and parts[0].isdigit() and int(parts[0]) in bad_ids:
                    continue
                kept_lines.append(ln)
            with open(lst_path, 'w') as fh:
                fh.writelines(kept_lines)
            if auto_va:
                hdr = fits.getheader(workpath(work_img_f))
                max_va, _, _ = _psf_max_order_from_lst(
                    lst_path, int(hdr.get('NAXIS1', 2048)), int(hdr.get('NAXIS2', 2048))
                )
                if resolved_va > max_va:
                    print(f"  [D4-AUTO] Stepping VA down {resolved_va} → {max_va} after pruning.")
                    resolved_va = max_va
            _run_psf_single_pass(work_img, stem, resolved_va, label="D4-PSF-pruned")
            if not os.path.exists(psf_path) or os.path.getsize(psf_path) == 0:
                print("  [D4] ⚠️ Pruned PSF failed to converge — restoring pre-pruning PSF.")
                if os.path.exists(psf_bak):
                    shutil.copy2(psf_bak, psf_path)
                if os.path.exists(lst_bak):
                    shutil.copy2(lst_bak, lst_path)
            else:
                check_tbl, check_sub = _check_psf_stars_allstar(work_img, stem)
            for _bak in (psf_bak, lst_bak):
                if os.path.exists(_bak):
                    os.remove(_bak)

    global _LAST_PSF_CLEAN_IMAGE, _LAST_PSF_STAR_TABLE
    _LAST_PSF_CLEAN_IMAGE = workpath(work_img_f)
    _LAST_PSF_STAR_TABLE = check_tbl
    if check_tbl is not None and len(check_tbl) > 0:
        global _LAST_PSF_MEDIAN_CHI
        _LAST_PSF_MEDIAN_CHI = float(np.median(check_tbl['CHI']))
        print(f"  [D4] PSF-star fit check: median CHI={_LAST_PSF_MEDIAN_CHI:.2f}, "
              f"median SHARP={np.median(check_tbl['SHARP']):+.3f} ({len(check_tbl)} stars)")
        fwhm_est = 5.0
        _opt_file = workpath('daophot.opt')
        if os.path.exists(_opt_file):
            with open(_opt_file) as _fh:
                for _ln in _fh:
                    if _ln.strip().upper().startswith('FW') and '=' in _ln:
                        try:
                            fwhm_est = float(_ln.split('=')[1].split('#')[0].strip())
                        except ValueError:
                            pass
                        break
        _res_png = os.path.join(PLOTS_DIR, 'zero_point', f"{TARGET_NAME}_psf_residuals_grid.png")
        _plot_psf_residuals_grid(workpath(work_img_f), check_sub, check_tbl, fwhm_est, _res_png)

    print(f"\n  ✅ Final PSF: {psf_path}")
    return psf_path


# ============================================================
# CELL 13 : D5 — ALLSTAR  (standalone, full frame)
# ============================================================

def run_allstar_full(image_basename, ap_file=None):
    """
    Run standalone ALLSTAR on the complete star list.

    image_basename : filename of the original image (in WORK_DIR)
    ap_file        : .ap file to use; defaults to stem.ap

    ALLSTAR command sequence
    ------------------------
    image_name
    <CR>          → default .psf
    [ap_basename] → input photometry file
    <CR>          → default .als output
    <CR>          → default subtracted image

    Returns (als_path, sub_image_path, als_table).
    """
    print("\n" + "="*60)
    print("  D5: ALLSTAR — Full-Frame PSF Fitting")
    print("="*60)

    stem      = get_stem(image_basename)
    als_path  = workpath(f"{stem}.als")
    # ALLSTAR default subtracted image: ?s  →  stems (no fits extension noted)
    # Specify explicitly to be safe
    sub_stem  = f"{stem}s"
    sub_path  = workpath(f"{sub_stem}.fits")

    ap_arg = os.path.basename(ap_file) if ap_file else ""

    for f in [als_path, sub_path]:
        if os.path.exists(f): os.remove(f)

    run_allstar_session([
        "",               # Exit the OPT> menu that ALLSTAR opens automatically
        stem,             # bare filename without extension (ALLSTAR auto-adds .fits)
        "",               # default .psf
        ap_arg,           # .ap file  ('' = default ?.ap)
        "",               # default .als
        sub_stem,         # subtracted image name (explicit)
    ], label="D5-ALLSTAR")

    als_table = parse_als_file(als_path) if os.path.exists(als_path) else None
    n = len(als_table) if als_table is not None else 0
    print(f"  ALLSTAR fitted {n} stars  →  {os.path.basename(als_path)}")
    print(f"  Subtracted image         →  {sub_stem}.fits")
    return als_path, sub_path, als_table


# ============================================================
# CELL 14 : D6 — FORCED PHOTOMETRY  (standalone)
# ============================================================

def run_forced_photometry(image_basename, als_table, fwhm, wcs,
                           force_ra, force_dec):
    """
    Inject a manual RA/Dec position when DAOFIND misses the target.

    Workflow (all within standalone DAOPHOT)
    ----------------------------------------
    1. Convert RA/Dec → pixel via WCS; optionally re-centre
    2. Write a .coo file with the forced position
    3. DAOPHOT PHOT on that .coo  → forced.ap
    4. DAOPHOT OFFSET on forced.ap  (add +100 000 to IDs)  → forced_off.ap
    5. DAOPHOT APPEND  stem.ap + forced_off.ap  → stem_merged.ap
    6. ALLSTAR on merged .ap  → stem_merged.als

    Returns (merged_als_path, merged_table, forced_x, forced_y).
    """
    print("\n" + "="*60)
    print("  D6: FORCED PHOTOMETRY")
    print(f"  Target  RA={force_ra:.5f}  Dec={force_dec:.5f}")
    print("="*60)

    stem = get_stem(image_basename)

    # 1. RA/Dec → pixel
    forced_x, forced_y = wcs.wcs_world2pix(force_ra, force_dec, 0)
    forced_x, forced_y = float(forced_x), float(forced_y)
    print(f"  WCS pixel position: X={forced_x:.2f}, Y={forced_y:.2f}")

    # Optional re-centring on local peak
    if FORCE_CENTROID:
        forced_x, forced_y = _recenter(
            workpath(image_basename), forced_x, forced_y, fwhm, wcs
        )

    # 2. Write forced .coo
    coo_template = workpath(f"{stem}.coo")
    forced_coo   = workpath(f"{stem}_forced.coo")
    create_forced_coo(forced_x, forced_y, coo_template, forced_coo,
                      id_offset=100000)

    # 3. PHOT on forced position
    #    Use centroiding='none' by setting it in OPTIONS before PH.
    #    This prevents DAOPHOT from wandering off the forced position.
    forced_ap  = workpath(f"{stem}_forced.ap")
    if os.path.exists(forced_ap): os.remove(forced_ap)

    psf_file = workpath(f"{stem}.psf")
    psf_hidden = False
    if os.path.exists(psf_file):
        os.rename(psf_file, psf_file + ".bak")
        psf_hidden = True

    try:
        run_daophot_session([
            f"AT {stem}",
            "PH",
            "",          # default PHOTO.OPT
            "",          # accept table
            f"{stem}_forced.coo",       # forced coordinate file
            f"{stem}_forced.ap",        # output
            "EX",
        ], label="D6-FORCED-PHOT")
    finally:
        if psf_hidden:
            os.rename(psf_file + ".bak", psf_file)

    if not os.path.exists(forced_ap):
        print("  ❌ Forced PHOT failed — no .ap output.")
        return None, als_table, forced_x, forced_y

    # 4. OFFSET: add 100 000 to IDs so there's no clash
    forced_off = workpath(f"{stem}_forced_off.ap")
    if os.path.exists(forced_off): os.remove(forced_off)

    run_daophot_session([
        # OFFSET works without an attached image
        "OF",
        f"{stem}_forced.ap",        # input file
        "100000 0 0 0/",            # ID_offset DX DY DMAG  (/ terminates)
        f"{stem}_forced_off.ap",    # output file
        "EX",
    ], label="D6-OFFSET")

    # 5. APPEND: merge original .ap with forced_off .ap
    merged_ap = workpath(f"{stem}_merged.ap")
    if os.path.exists(merged_ap): os.remove(merged_ap)

    run_daophot_session([
        "AP",                        # APPEND (no image needed)
        f"{stem}.ap",                # first input
        f"{stem}_forced_off.ap",     # second input
        f"{stem}_merged.ap",         # output
        "EX",
    ], label="D6-APPEND")

    if not os.path.exists(merged_ap):
        print("  ❌ APPEND failed — using original .als.")
        return None, als_table, forced_x, forced_y

    # 6. ALLSTAR on merged list
    merged_als  = workpath(f"{stem}_merged.als")
    merged_sub  = workpath(f"{stem}_merged_sub.fits")
    merged_stem = f"{stem}_merged_sub"

    for f in [merged_als, merged_sub]:
        if os.path.exists(f): os.remove(f)

    run_allstar_session([
        "",                              # Exit OPT> menu
        stem,                            # bare filename without extension
        "",                              # default .psf
        f"{stem}_merged.ap",             # merged input
        f"{stem}_merged.als",            # output
        merged_stem,                     # subtracted image
    ], label="D6-ALLSTAR-FORCED")

    merged_table = parse_als_file(merged_als) if os.path.exists(merged_als) else None
    n = len(merged_table) if merged_table is not None else 0
    print(f"  Forced+merged ALLSTAR: {n} stars  →  "
          f"{os.path.basename(merged_als)}")
    return merged_als, merged_table, forced_x, forced_y


def _recenter(image_path, x, y, fwhm, wcs=None):
    """Snap (x, y) to the nearest Gaussian centroid within 2×FWHM."""
    try:
        from astropy.nddata import Cutout2D
        from photutils.centroids import centroid_2dg
        with fits.open(image_path) as hdul:
            data = hdul[0].data.astype(float)
        box  = max(int(2 * fwhm) * 2 + 1, 7)
        cut  = Cutout2D(data, (x, y), box)
        cx, cy = centroid_2dg(cut.data)
        nx, ny = cut.to_original_position((cx, cy))
        shift  = np.hypot(nx - x, ny - y)
        if not (np.isnan(nx) or np.isnan(ny)) and shift < 2.0 * fwhm:
            if wcs:
                ra, dec = wcs.pixel_to_world_values(nx, ny)
                print(f"  Re-centred {shift:.2f}px → "
                      f"X={nx:.2f} Y={ny:.2f}  "
                      f"(RA={float(ra):.5f} Dec={float(dec):.5f})")
            else:
                print(f"  Re-centred {shift:.2f}px → X={nx:.2f} Y={ny:.2f}")
            return float(nx), float(ny)
        else:
            print(f"  ⚠️  Re-centre shift too large ({shift:.2f}px) — "
                  "using WCS position.")
    except Exception as exc:
        print(f"  ⚠️  Re-centre failed ({exc}) — using WCS position.")
    return x, y


# ============================================================
# CELL 15 : D7 — SOURCE LOOKUP  (unchanged)
# ============================================================

def lookup_target_in_als(als_table, wcs, target_ra, target_dec,
                          match_radius_pix=MATCH_RADIUS_PIX):
    print("\n" + "="*60)
    print("  D7: TARGET LOOKUP IN .ALS")
    print("="*60)

    if als_table is None or len(als_table) == 0:
        print("  ❌ .als table is empty.")
        return _empty_result()

    target_x, target_y = wcs.wcs_world2pix(target_ra, target_dec, 0)
    target_x, target_y = float(target_x), float(target_y)
    t_hms, t_dms = format_hms_dms(target_ra, target_dec)
    print(f"  Target expected at RA={target_ra:.6f}°, Dec={target_dec:+.6f}° ({t_hms}, {t_dms})")
    print(f"  Target expected at X={target_x:.2f}, Y={target_y:.2f}")

    dx   = als_table['XCENTER'] - target_x
    dy   = als_table['YCENTER'] - target_y
    dist = np.sqrt(dx**2 + dy**2)
    idx  = int(np.argmin(dist))
    dmin = float(dist[idx])

    if dmin <= match_radius_pix:
        row = als_table[idx]
        matched_ra, matched_dec = wcs.wcs_pix2world(row['XCENTER'], row['YCENTER'], 0)
        matched_ra, matched_dec = float(matched_ra), float(matched_dec)
        m_hms, m_dms = format_hms_dms(matched_ra, matched_dec)
        print(f"  ✅ Matched!  ID={row['ID']}  "
              f"X={row['XCENTER']:.2f}  Y={row['YCENTER']:.2f}  "
              f"dist={dmin:.2f}px")
        print(f"     Matched WCS : RA={matched_ra:.6f}°, Dec={matched_dec:+.6f}° ({m_hms}, {m_dms})")
        print(f"  MAG={row['MAG']:.3f}±{row['MERR']:.3f}  "
              f"CHI={row['CHI']:.2f}  SHARP={row['SHARP']:.3f}")
        return {
            'detected'   : True,
            'mag'        : float(row['MAG']),
            'merr'       : float(row['MERR']),
            'chi'        : float(row['CHI']),
            'sharp'      : float(row['SHARP']),
            'pixel_x'    : float(row['XCENTER']),
            'pixel_y'    : float(row['YCENTER']),
            'matched_ra' : matched_ra,
            'matched_dec': matched_dec,
            'matched_hms': m_hms,
            'matched_dms': m_dms,
            'dist_pix'   : dmin,
            'id'         : int(row['ID']),
        }
    else:
        print(f"  ❌ No match within {match_radius_pix:.1f}px  "
              f"(closest = {dmin:.1f}px)")
        return _empty_result()


def _empty_result():
    return dict(detected=False, mag=np.nan, merr=np.nan,
                chi=np.nan, sharp=np.nan, pixel_x=np.nan,
                pixel_y=np.nan, matched_ra=np.nan, matched_dec=np.nan,
                matched_hms='N/A', matched_dms='N/A',
                dist_pix=np.nan, id=-1)


# ============================================================
# GALAXY MORPHOLOGICAL SEGMENTATION (2D Core/Disk Exclusion)
# ============================================================

def create_galaxy_segmentation_mask(data, header=None, target_ra=None, target_dec=None,
                                   nsigma=2.5, fwhm_smooth=5.0, min_area=300, dilate_pix=15):
    """
    Generate a 2D morphological galaxy exclusion mask using Gaussian smoothing
    and source segmentation. Traces non-circular galaxy profiles (bulge + disk + arms).
    """
    from photutils.segmentation import detect_sources, make_2dgaussian_kernel
    from astropy.convolution import convolve
    from scipy.ndimage import binary_dilation

    bkg_med = float(np.nanmedian(data))
    bkg_std = float(1.4826 * np.nanmedian(np.abs(data - bkg_med)))

    # Smooth to suppress point stars & isolate diffuse galaxy emission
    kernel = make_2dgaussian_kernel(fwhm=fwhm_smooth, size=int(fwhm_smooth * 3) | 1)
    convolved = convolve(data - bkg_med, kernel, boundary='extend')

    thresh = nsigma * bkg_std
    segm = detect_sources(convolved, threshold=thresh, n_pixels=min_area)

    if segm is None or segm.n_labels == 0:
        return np.zeros(data.shape, dtype=bool), None

    ny, nx = data.shape
    if target_ra is not None and target_dec is not None and header is not None:
        try:
            w = WCS(header)
            target_x, target_y = w.wcs_world2pix(target_ra, target_dec, 0)
        except Exception:
            target_x, target_y = nx / 2.0, ny / 2.0
    else:
        target_x, target_y = nx / 2.0, ny / 2.0

    # Pick segment whose centroid is closest to target position
    best_label = None
    min_score = float('inf')
    for label in segm.labels:
        seg_mask = (segm.data == label)
        y_idx, x_idx = np.where(seg_mask)
        cx, cy = np.mean(x_idx), np.mean(y_idx)
        dist = np.hypot(cx - target_x, cy - target_y)
        area = len(x_idx)
        score = dist / np.sqrt(area)
        if score < min_score:
            min_score = score
            best_label = label

    if best_label is None:
        best_label = segm.labels[np.argmax(segm.areas)]

    raw_mask = (segm.data == best_label)
    if dilate_pix > 0:
        final_mask = binary_dilation(raw_mask, iterations=dilate_pix)
    else:
        final_mask = raw_mask

    return final_mask, segm


def plot_galaxy_segmentation_preview(image_path, target_ra=None, target_dec=None,
                                    nsigma=2.5, fwhm_smooth=5.0, min_area=300, dilate_pix=15,
                                    save_dir=None, target_name='Target'):
    """
    Generate side-by-side 2-panel preview of the galaxy segmentation mask:
    Panel 1: Raw stacked image (ZScale)
    Panel 2: Image with cyan contour and translucent red fill of the segmented galaxy
    """
    import matplotlib.pyplot as plt
    from astropy.visualization import ZScaleInterval, ImageNormalize

    with fits.open(image_path) as hd:
        data = hd[0].data.astype(float)
        header = hd[0].header

    mask, segm = create_galaxy_segmentation_mask(
        data, header=header, target_ra=target_ra, target_dec=target_dec,
        nsigma=nsigma, fwhm_smooth=fwhm_smooth, min_area=min_area, dilate_pix=dilate_pix
    )

    norm = ImageNormalize(data, interval=ZScaleInterval())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), sharex=True, sharey=True)

    # Panel 1: Original Image
    ax1.imshow(data, cmap='gray', origin='lower', norm=norm)
    ax1.set_title(f"{target_name} — Original Stacked Image", fontsize=12, fontweight='bold')
    ax1.set_xlabel('X (pixels)')
    ax1.set_ylabel('Y (pixels)')

    # Panel 2: Segmented Galaxy Overlay
    ax2.imshow(data, cmap='gray', origin='lower', norm=norm)
    if np.any(mask):
        overlay = np.zeros((data.shape[0], data.shape[1], 4), dtype=float)
        overlay[mask] = [1.0, 0.0, 0.0, 0.35] # Red 35% alpha
        ax2.imshow(overlay, origin='lower')
        ax2.contour(mask, levels=[0.5], colors='cyan', linewidths=1.5)
        pct = (np.sum(mask) / mask.size) * 100.0
        ax2.set_title(f"Galaxy Segmentation Mask (Cyan boundary, {pct:.1f}% masked)", fontsize=12, fontweight='bold')
    else:
        ax2.set_title("No Extended Mask Generated (Check threshold)", fontsize=12, fontweight='bold')
    ax2.set_xlabel('X (pixels)')

    plt.tight_layout()
    out_png = None
    if save_dir is not None:
        zp_dir = os.path.join(save_dir, 'zero_point')
        os.makedirs(zp_dir, exist_ok=True)
        out_png = os.path.join(zp_dir, f"{target_name}_galaxy_segmentation_preview.png")
        fig.savefig(out_png, dpi=150, bbox_inches='tight')
        print(f"  [Segmentation] Saved visual preview → {out_png}")

    try:
        from IPython.display import display, Image
        if out_png is not None and os.path.exists(out_png):
            display(Image(filename=out_png))
        else:
            display(fig)
        plt.close(fig)
    except Exception:
        plt.show()

    return mask


# ============================================================
# ZP INTERACTIVE REVIEW HELPER (Two-Panel Plot)
# ============================================================

def plot_zp_review_twopanel(image_path, zp_table, master_zp, master_zp_err, save_path=None):
    """
    2-panel interactive review figure:
      Panel 1: Stacked image showing ONLY the used stars (lime circles & row numbers).
      Panel 2: Calibration quality (used only) showing m_inst vs m_ref, fit line, # labels, and uncertainty box.
    """
    if image_path is None or not os.path.exists(image_path) or zp_table is None or len(zp_table) == 0:
        return None

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.lines import Line2D
    from astropy.visualization import ZScaleInterval

    with fits.open(image_path) as hdul:
        clean_data = hdul[0].data.astype(float)

    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)

    has_auto   = 'auto_reject'   in zp_table.colnames
    has_manual = 'manual_reject' in zp_table.colnames

    used_x, used_y, used_idx = [], [], []
    used_inst, used_ref = [], []

    for i, row in enumerate(zp_table):
        is_auto = has_auto and row['auto_reject'] != ''
        is_clip = bool(row['clipped'])
        is_man  = has_manual and bool(row['manual_reject'])
        if not (is_auto or is_clip or is_man):
            used_x.append(row['xcenter'])
            used_y.append(row['ycenter'])
            used_idx.append(i)
            used_inst.append(float(row['m_inst']))
            used_ref.append(float(row['m_ref']))

    n_used = len(used_idx)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.5))

    # --- Left Panel: Image with ONLY used stars ---
    ax1.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
    ax1.set_title(f"ZP Calibration Stars ({n_used} used)", fontsize=13, fontweight='bold')
    ax1.set_xlabel('X (pixels)', fontsize=11)
    ax1.set_ylabel('Y (pixels)', fontsize=11)

    for x, y, idx in zip(used_x, used_y, used_idx):
        ax1.add_patch(patches.Circle((x, y), radius=16, edgecolor='lime', facecolor='none', lw=2))
        ax1.text(x + 18, y + 18, f"{idx+1}", color='lime', fontsize=11, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6, edgecolor='lime', lw=1))

    if n_used > 0:
        leg_items = [Line2D([0], [0], marker='o', color='lime', lw=0, markersize=8, label=f'Used ({n_used})')]
        ax1.legend(handles=leg_items, loc='upper left', fontsize=10,
                   facecolor='black', edgecolor='white', labelcolor='white')

    # --- Right Panel: Calibration Quality (Used Only) ---
    ax2.set_title("Calibration Quality (Used Only)", fontsize=13, fontweight='bold')
    if n_used > 0:
        ax2.scatter(used_inst, used_ref, color='blue', s=70, edgecolor='black', zorder=5, label='Used')
        for inst, ref, idx in zip(used_inst, used_ref, used_idx):
            ax2.annotate(f"#{idx+1}", (inst, ref), textcoords="offset points", xytext=(8, -4),
                         fontsize=10, color='darkblue', fontweight='bold')

        x_min = min(used_inst) - 0.2
        x_max = max(used_inst) + 0.2
        x_fit = np.array([x_min, x_max])
        y_fit = x_fit + master_zp
        ax2.plot(x_fit, y_fit, color='red', linestyle='--', lw=2, label=f'ZP = {master_zp:.3f}')
        ax2.set_xlim(x_min, x_max)

    cat_name = globals().get('CALIBRATION_SYSTEM', 'Pan-STARRS')
    ax2.set_xlabel(r"Instrumental Magnitude ($m_{inst}$)", fontsize=11)
    ax2.set_ylabel(f"{cat_name} True Magnitude", fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.legend(loc='lower right', fontsize=10, framealpha=0.9)
    ax2.text(0.05, 0.95, f"ZP Uncertainty: ±{master_zp_err:.3f} mag",
             transform=ax2.transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', alpha=0.9))

    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    try:
        from IPython.display import display, Image
        if save_path is not None and os.path.exists(save_path):
            display(Image(filename=save_path))
        else:
            display(fig)
        plt.close(fig)
    except Exception:
        plt.show()

    return save_path


# ============================================================
# CELL 16 : D8 — ZERO-POINT CALIBRATION  (unchanged)
# ============================================================

def _lupton_transform(g, r, i, e_g, e_r, e_i, target_band, u=None, e_u=None, z=None, e_z=None):
    """Native AB for u/g/r/i/z, or Lupton (2005) color transforms for B/V/R/I."""
    return _pp_lupton_transform(g, r, i, e_g, e_r, e_i, target_band, u=u, e_u=e_u, z=z, e_z=e_z)


def _riello_gaia_transform(G, bp, rp, target_band):
    """ESA Gaia DR3 transformations (Riello et al. 2021); warns & returns (None, None) for u/z."""
    return _pp_riello_gaia_transform(G, bp, rp, target_band)


def _fetch_zp_reference_stars(calib_sys, target_band, cra, cdec, rad_deg,
                              mag_bright, mag_faint, err_max,
                              bprp_bounds=None, ps1_std_max=None,
                              apply_gaia_filter=True, gaia_cache=None):
    """
    Fetch and filter clean reference stars for one catalog/magnitude-cut attempt.
    Supports 'Gaia', 'Pan-STARRS', 'SDSS', 'APASS', and 'DIRECT_VEGA'.
    Returns (good_stars_table_with_true_mag, ra_col, dec_col) or (None, None, None).
    """
    import urllib.parse
    import pandas as pd

    if bprp_bounds is None:
        bprp_bounds = (
            float(globals().get('ZP_GAIA_BPRP_MIN', 0.3)),
            float(globals().get('ZP_GAIA_BPRP_MAX', 1.8)),
        )
    if ps1_std_max is None:
        ps1_std_max = float(globals().get('ZP_MAX_PS1_STD', 0.30))

    def _get_gaia_clean(max_g):
        if gaia_cache is not None and 'df' in gaia_cache and gaia_cache['max_g'] >= max_g:
            df_c = gaia_cache['df']
            if df_c is None:
                return None
            return df_c[df_c['phot_g_mean_mag'] < max_g].copy()
        df_c = query_gaia_dr3_clean_stars(float(cra), float(cdec), float(rad_deg), max_gmag=max_g)
        if gaia_cache is not None:
            gaia_cache['df'] = df_c
            gaia_cache['max_g'] = max_g
        return df_c

    def _valid_col(tbl, col_name):
        col = tbl[col_name]
        if hasattr(col, 'mask'):
            return ~np.ma.getmaskarray(col) & np.isfinite(col.data)
        return np.isfinite(col)

    center = SkyCoord(cra, cdec, unit=(u.deg, u.deg))
    rad_arcmin = float(rad_deg * 60.0)
    catalog_table = None
    good_stars = None
    ra_col, dec_col = 'RAJ2000', 'DEJ2000'

    # ── 1. Gaia DR3 (GAVO TAP + Riello et al. 2021) ──────────────────
    if calib_sys == 'Gaia':
        gdf_cat = _get_gaia_clean(float(mag_faint) + 0.5)
        if gdf_cat is None or len(gdf_cat) == 0:
            return None, None, None
        t = Table()
        t['RAJ2000'] = gdf_cat['ra'].values * u.deg
        t['DEJ2000'] = gdf_cat['dec'].values * u.deg
        t['Gmag']    = gdf_cat['phot_g_mean_mag'].values.astype(float)
        t['BPmag']   = gdf_cat['phot_bp_mean_mag'].values.astype(float)
        t['RPmag']   = gdf_cat['phot_rp_mean_mag'].values.astype(float)

        gmag, bpmag, rpmag = np.asarray(t['Gmag']), np.asarray(t['BPmag']), np.asarray(t['RPmag'])
        bprp = bpmag - rpmag
        bprp_min, bprp_max = bprp_bounds
        valid_g = (
            np.isfinite(gmag) & np.isfinite(bpmag) & np.isfinite(rpmag) &
            (gmag > mag_bright) & (gmag < mag_faint) &
            (bprp >= bprp_min) & (bprp <= bprp_max)
        )
        good_stars = t[valid_g]
        print(f"  Gaia DR3: {len(t)} clean stars → {len(good_stars)} pass "
              f"G∈({mag_bright:.1f},{mag_faint:.1f}) & (BP-RP)∈[{bprp_min:.1f},{bprp_max:.1f}].")
        if len(good_stars) == 0:
            return None, None, None
        true_mag, true_mag_err = _riello_gaia_transform(
            np.asarray(good_stars['Gmag'], dtype=float),
            np.asarray(good_stars['BPmag'], dtype=float),
            np.asarray(good_stars['RPmag'], dtype=float),
            target_band,
        )
        if true_mag is None:
            return None, None, None
        good_stars['true_mag'] = true_mag
        good_stars['true_mag_err'] = true_mag_err
        good_stars['cat_color'] = bprp[valid_g]
        good_stars['cat_color_err'] = np.full(len(good_stars), np.nan)
        good_stars.meta['color_name'] = 'BP-RP'
        return good_stars, ra_col, dec_col

    # ── 2. Pan-STARRS DR2 (MAST -> VizieR fallback) ──────────────────
    elif calib_sys == 'Pan-STARRS':
        if target_band == 'u':
            print("  [D8] Pan-STARRS DR2 does not cover u-band; skipping to next catalog.")
            return None, None, None
        try:
            columns = (
                'raMean,decMean,gMeanPSFMag,gMeanPSFMagErr,gMeanPSFMagStd,'
                'rMeanPSFMag,rMeanPSFMagErr,rMeanPSFMagStd,rMeanPSFMagNpt,rMeanKronMag,'
                'iMeanPSFMag,iMeanPSFMagErr,iMeanPSFMagStd,iMeanKronMag,'
                'zMeanPSFMag,zMeanPSFMagErr,zMeanPSFMagStd,nDetections,qualityFlag'
            )
            mag_filter_col = 'zMeanPSFMag' if target_band == 'z' else 'rMeanPSFMag'
            url = (
                f"https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
                f"?ra={cra:.6f}&dec={cdec:.6f}&radius={rad_deg:.4f}&pagesize={VIZIER_ROW_LIMIT}"
                f"&columns={columns}"
                f"&{mag_filter_col}.lte={mag_faint}&{mag_filter_col}.gte={mag_bright}&nDetections.gte=3"
            )
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                df_ps1 = pd.read_csv(io.StringIO(resp.read().decode('utf-8')))
            if len(df_ps1) > 0:
                t = Table()
                t['RAJ2000'] = df_ps1['raMean'].values * u.deg
                t['DEJ2000'] = df_ps1['decMean'].values * u.deg
                t['gmag'] = np.where(df_ps1['gMeanPSFMag'] > -900, df_ps1['gMeanPSFMag'], np.nan)
                t['e_gmag'] = np.where(df_ps1['gMeanPSFMagErr'] > -900, df_ps1['gMeanPSFMagErr'], np.nan)
                t['rmag'] = np.where(df_ps1['rMeanPSFMag'] > -900, df_ps1['rMeanPSFMag'], np.nan)
                t['e_rmag'] = np.where(df_ps1['rMeanPSFMagErr'] > -900, df_ps1['rMeanPSFMagErr'], np.nan)
                t['imag'] = np.where(df_ps1['iMeanPSFMag'] > -900, df_ps1['iMeanPSFMag'], np.nan)
                t['e_imag'] = np.where(df_ps1['iMeanPSFMagErr'] > -900, df_ps1['iMeanPSFMagErr'], np.nan)
                t['zmag'] = np.where(df_ps1['zMeanPSFMag'] > -900, df_ps1['zMeanPSFMag'], np.nan)
                t['e_zmag'] = np.where(df_ps1['zMeanPSFMagErr'] > -900, df_ps1['zMeanPSFMagErr'], np.nan)
                t['g_std'] = np.where(df_ps1['gMeanPSFMagStd'] >= 0, df_ps1['gMeanPSFMagStd'], np.nan)
                t['r_std'] = np.where(df_ps1['rMeanPSFMagStd'] >= 0, df_ps1['rMeanPSFMagStd'], np.nan)
                t['i_std'] = np.where(df_ps1['iMeanPSFMagStd'] >= 0, df_ps1['iMeanPSFMagStd'], np.nan)
                t['z_std'] = np.where(df_ps1['zMeanPSFMagStd'] >= 0, df_ps1['zMeanPSFMagStd'], np.nan)
                t['r_npt'] = np.where(df_ps1['rMeanPSFMagNpt'] >= 0, df_ps1['rMeanPSFMagNpt'], 0)
                t['quality_flag'] = df_ps1['qualityFlag'].fillna(0).astype(int).values
                catalog_table = t
                print(f"  MAST: Downloaded {len(catalog_table)} Pan-STARRS DR2 stars within {rad_arcmin:.1f} arcmin.")
        except Exception as e_mast:
            print(f"  [D8] MAST query failed ({e_mast}). Trying VizieR...")

        if catalog_table is None and Vizier is not None:
            viz_ps_cols = (
                ['RAJ2000', 'DEJ2000', 'zmag', 'e_zmag', 'imag', 'e_imag', 'rmag', 'e_rmag']
                if target_band == 'z'
                else ['RAJ2000', 'DEJ2000', 'gmag', 'e_gmag', 'rmag', 'e_rmag', 'imag', 'e_imag']
            )
            catalog_table, srv = _vizier_query_region(
                center, rad_arcmin*u.arcmin, 'II/349/ps1',
                viz_ps_cols,
                row_limit=VIZIER_ROW_LIMIT, timeout=15
            )
            if catalog_table is not None:
                print(f"  VizieR ({srv}): Downloaded {len(catalog_table)} PS1 stars.")

        if catalog_table is None or len(catalog_table) == 0:
            return None, None, None

        if target_band == 'z':
            base_mask = (
                _valid_col(catalog_table, 'zmag') & _valid_col(catalog_table, 'e_zmag') &
                (catalog_table['zmag'] > mag_bright) & (catalog_table['zmag'] < mag_faint) &
                (catalog_table['e_zmag'] < err_max)
            )
            color_mask = np.ones(len(catalog_table), dtype=bool)
        else:
            has_valid = (
                _valid_col(catalog_table, 'gmag') & _valid_col(catalog_table, 'e_gmag') &
                _valid_col(catalog_table, 'rmag') & _valid_col(catalog_table, 'e_rmag') &
                _valid_col(catalog_table, 'imag') & _valid_col(catalog_table, 'e_imag')
            )
            base_mask = (
                has_valid &
                (catalog_table['gmag'] > mag_bright) & (catalog_table['gmag'] < mag_faint) & (catalog_table['e_gmag'] < err_max) &
                (catalog_table['rmag'] > mag_bright) & (catalog_table['rmag'] < mag_faint) & (catalog_table['e_rmag'] < err_max) &
                (catalog_table['imag'] > mag_bright) & (catalog_table['imag'] < mag_faint) & (catalog_table['e_imag'] < err_max)
            )
            gr_min = float(globals().get('ZP_COLOR_GR_MIN', 0.0))
            gr_max = float(globals().get('ZP_COLOR_GR_MAX', 1.6))
            gr_col = np.asarray(catalog_table['gmag'], dtype=float) - np.asarray(catalog_table['rmag'], dtype=float)
            color_mask = np.isfinite(gr_col) & (gr_col >= gr_min) & (gr_col <= gr_max)

        ext_mask = (np.asarray(catalog_table['quality_flag'], dtype=int) & 1) == 0 if 'quality_flag' in catalog_table.colnames else np.ones(len(catalog_table), dtype=bool)

        var_mask = np.ones(len(catalog_table), dtype=bool)
        if 'r_std' in catalog_table.colnames and 'r_npt' in catalog_table.colnames:
            min_npt = int(globals().get('ZP_MIN_PS1_NPT', 3))
            r_std_a = np.asarray(catalog_table['r_std'], dtype=float)
            r_npt_a = np.asarray(catalog_table['r_npt'], dtype=float)
            var_mask = (r_npt_a >= min_npt) & np.isfinite(r_std_a) & (r_std_a >= 0) & (r_std_a <= ps1_std_max)
            if target_band == 'z' and 'z_std' in catalog_table.colnames:
                z_std_a = np.asarray(catalog_table['z_std'], dtype=float)
                var_mask &= np.isfinite(z_std_a) & (z_std_a >= 0) & (z_std_a <= ps1_std_max)
            elif target_band in ('R', 'I', 'i') and 'i_std' in catalog_table.colnames:
                i_std_a = np.asarray(catalog_table['i_std'], dtype=float)
                var_mask &= np.isfinite(i_std_a) & (i_std_a >= 0) & (i_std_a <= ps1_std_max)
            elif target_band in ('B', 'V', 'g') and 'g_std' in catalog_table.colnames:
                g_std_a = np.asarray(catalog_table['g_std'], dtype=float)
                var_mask &= np.isfinite(g_std_a) & (g_std_a >= 0) & (g_std_a <= ps1_std_max)

        good_stars = catalog_table[base_mask & ext_mask & var_mask & color_mask]
        print(f"  PS1 cuts: {int(np.sum(base_mask))} pass mag/err → {len(good_stars)} pass "
              f"(✂ ext={int(np.sum(base_mask & (~ext_mask)))}, "
              f"var/npt={int(np.sum(base_mask & ext_mask & (~var_mask)))}, "
              f"color={int(np.sum(base_mask & ext_mask & var_mask & (~color_mask)))})")
        if len(good_stars) == 0:
            return None, None, None

        if target_band == 'z':
            true_mag, true_mag_err = _lupton_transform(
                None, None, None, None, None, None, 'z',
                z=np.asarray(good_stars['zmag'], dtype=float),
                e_z=np.asarray(good_stars['e_zmag'], dtype=float),
            )
        else:
            true_mag, true_mag_err = _lupton_transform(
                np.asarray(good_stars['gmag'], dtype=float), np.asarray(good_stars['rmag'], dtype=float), np.asarray(good_stars['imag'], dtype=float),
                np.asarray(good_stars['e_gmag'], dtype=float), np.asarray(good_stars['e_rmag'], dtype=float), np.asarray(good_stars['e_imag'], dtype=float),
                target_band,
            )
        good_stars['true_mag'] = true_mag
        good_stars['true_mag_err'] = true_mag_err
        _ps_c, _ps_ce, _ps_cn = np.full(len(good_stars), np.nan), np.full(len(good_stars), np.nan), ''
        if target_band in ('i', 'R', 'I') and 'rmag' in good_stars.colnames and 'imag' in good_stars.colnames:
            _ps_c = np.asarray(good_stars['rmag'], dtype=float) - np.asarray(good_stars['imag'], dtype=float)
            _ps_ce = np.hypot(np.asarray(good_stars['e_rmag'], dtype=float), np.asarray(good_stars['e_imag'], dtype=float))
            _ps_cn = 'r-i'
        elif target_band == 'z' and 'imag' in good_stars.colnames and 'zmag' in good_stars.colnames:
            _ps_c = np.asarray(good_stars['imag'], dtype=float) - np.asarray(good_stars['zmag'], dtype=float)
            _ps_ce = np.hypot(np.asarray(good_stars['e_imag'], dtype=float), np.asarray(good_stars['e_zmag'], dtype=float))
            _ps_cn = 'i-z'
        elif 'gmag' in good_stars.colnames and 'rmag' in good_stars.colnames:
            _ps_c = np.asarray(good_stars['gmag'], dtype=float) - np.asarray(good_stars['rmag'], dtype=float)
            _ps_ce = np.hypot(np.asarray(good_stars['e_gmag'], dtype=float), np.asarray(good_stars['e_rmag'], dtype=float))
            _ps_cn = 'g-r'
        good_stars['cat_color'] = _ps_c
        good_stars['cat_color_err'] = _ps_ce
        good_stars.meta['color_name'] = _ps_cn

    # ── 3. SDSS DR17 (SkyServer REST SQL; supports native u, g, r, i, z) ──
    elif calib_sys == 'SDSS':
        try:
            cos_dec = max(0.1, float(np.cos(np.deg2rad(cdec))))
            d_dec = float(rad_deg)
            d_ra = float(rad_deg) / cos_dec
            sdss_mag_col = {'u': 'psfMag_u', 'z': 'psfMag_z'}.get(target_band, 'psfMag_r')
            sql = (
                "SELECT TOP 2000 ra,dec,psfMag_u,psfMagErr_u,psfMag_g,psfMagErr_g,"
                "psfMag_r,psfMagErr_r,psfMag_i,psfMagErr_i,psfMag_z,psfMagErr_z "
                "FROM Star WHERE clean=1 "
                f"AND {sdss_mag_col} BETWEEN {mag_bright:.2f} AND {mag_faint:.2f} "
                f"AND ra BETWEEN {cra - d_ra:.6f} AND {cra + d_ra:.6f} "
                f"AND dec BETWEEN {cdec - d_dec:.6f} AND {cdec + d_dec:.6f}"
            )
            surl = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch?format=csv&cmd=" + urllib.parse.quote(sql)
            req = urllib.request.Request(surl, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode('utf-8')
            data_lines = [ln for ln in raw.splitlines() if not ln.startswith('#')]
            if len(data_lines) <= 1:
                return None, None, None
            df_sdss = pd.read_csv(io.StringIO("\n".join(data_lines)))
            if len(df_sdss) == 0:
                return None, None, None
            t = Table()
            t['RAJ2000'] = df_sdss['ra'].values * u.deg
            t['DEJ2000'] = df_sdss['dec'].values * u.deg
            for b in ('u', 'g', 'r', 'i', 'z'):
                t[f'{b}mag']   = df_sdss[f'psfMag_{b}'].values.astype(float)
                t[f'e_{b}mag'] = df_sdss[f'psfMagErr_{b}'].values.astype(float)
            catalog_table = t
            print(f"  SDSS DR17: Downloaded {len(catalog_table)} clean stars within {rad_arcmin:.1f} arcmin.")
        except Exception as e_sdss:
            print(f"  [D8] SDSS DR17 query failed: {e_sdss}")
            return None, None, None

        if target_band in ('u', 'z'):
            mc, ec = f'{target_band}mag', f'e_{target_band}mag'
            mask_sdss = (
                _valid_col(catalog_table, mc) & _valid_col(catalog_table, ec) &
                (catalog_table[mc] > mag_bright) & (catalog_table[mc] < mag_faint) &
                (catalog_table[ec] < err_max)
            )
        else:
            gr_min = float(globals().get('ZP_COLOR_GR_MIN', 0.0))
            gr_max = float(globals().get('ZP_COLOR_GR_MAX', 1.6))
            gr_col = np.asarray(catalog_table['gmag']) - np.asarray(catalog_table['rmag'])
            mask_sdss = (
                _valid_col(catalog_table, 'gmag') & _valid_col(catalog_table, 'rmag') & _valid_col(catalog_table, 'imag') &
                (catalog_table['gmag'] > mag_bright) & (catalog_table['gmag'] < mag_faint) & (catalog_table['e_gmag'] < err_max) &
                (catalog_table['rmag'] > mag_bright) & (catalog_table['rmag'] < mag_faint) & (catalog_table['e_rmag'] < err_max) &
                (catalog_table['imag'] > mag_bright) & (catalog_table['imag'] < mag_faint) & (catalog_table['e_imag'] < err_max) &
                (gr_col >= gr_min) & (gr_col <= gr_max)
            )
        good_stars = catalog_table[mask_sdss]
        print(f"  SDSS DR17: {len(good_stars)} pass mag/err/color cuts.")
        if len(good_stars) == 0:
            return None, None, None

        true_mag, true_mag_err = _lupton_transform(
            np.asarray(good_stars['gmag'], dtype=float), np.asarray(good_stars['rmag'], dtype=float), np.asarray(good_stars['imag'], dtype=float),
            np.asarray(good_stars['e_gmag'], dtype=float), np.asarray(good_stars['e_rmag'], dtype=float), np.asarray(good_stars['e_imag'], dtype=float),
            target_band,
            u=np.asarray(good_stars['umag'], dtype=float), e_u=np.asarray(good_stars['e_umag'], dtype=float),
            z=np.asarray(good_stars['zmag'], dtype=float), e_z=np.asarray(good_stars['e_zmag'], dtype=float),
        )
        good_stars['true_mag'] = true_mag
        good_stars['true_mag_err'] = true_mag_err
        _sd_c, _sd_ce, _sd_cn = np.full(len(good_stars), np.nan), np.full(len(good_stars), np.nan), ''
        if target_band in ('i', 'R', 'I') and 'rmag' in good_stars.colnames and 'imag' in good_stars.colnames:
            _sd_c = np.asarray(good_stars['rmag'], dtype=float) - np.asarray(good_stars['imag'], dtype=float)
            _sd_ce = np.hypot(np.asarray(good_stars['e_rmag'], dtype=float), np.asarray(good_stars['e_imag'], dtype=float))
            _sd_cn = 'r-i'
        elif target_band == 'z' and 'imag' in good_stars.colnames and 'zmag' in good_stars.colnames:
            _sd_c = np.asarray(good_stars['imag'], dtype=float) - np.asarray(good_stars['zmag'], dtype=float)
            _sd_ce = np.hypot(np.asarray(good_stars['e_imag'], dtype=float), np.asarray(good_stars['e_zmag'], dtype=float))
            _sd_cn = 'i-z'
        elif 'gmag' in good_stars.colnames and 'rmag' in good_stars.colnames:
            _sd_c = np.asarray(good_stars['gmag'], dtype=float) - np.asarray(good_stars['rmag'], dtype=float)
            _sd_ce = np.hypot(np.asarray(good_stars['e_gmag'], dtype=float), np.asarray(good_stars['e_rmag'], dtype=float))
            _sd_cn = 'g-r'
        good_stars['cat_color'] = _sd_c
        good_stars['cat_color_err'] = _sd_ce
        good_stars.meta['color_name'] = _sd_cn

    # ── 4. APASS / Landolt / DIRECT_VEGA (VizieR) ────────────────────
    elif calib_sys in ('APASS', 'Landolt', 'DIRECT_VEGA'):
        if Vizier is None:
            return None, None, None
        vega_cat = calib_sys if calib_sys in ('APASS', 'Landolt') else DIRECT_VEGA_CATALOG
        if vega_cat == 'APASS' and target_band == 'R':
            viz_id = 'II/336/apass9'
            viz_cols = ['RAJ2000', 'DEJ2000', "r'mag", "e_r'mag", "i'mag", "e_i'mag"]
            mag_col = err_col = None
        else:
            try:
                viz_id, viz_cols, mag_col, err_col = get_catalog_columns('DIRECT_VEGA', vega_cat, target_band)
            except ValueError as e_col:
                print(f"  [D8] {vega_cat} skipped: {e_col}")
                return None, None, None

        catalog_table, srv = _vizier_query_region(
            center, rad_arcmin*u.arcmin, viz_id, viz_cols,
            row_limit=VIZIER_ROW_LIMIT, timeout=15
        )
        if catalog_table is not None:
            print(f"  VizieR ({srv}, {vega_cat}): Downloaded {len(catalog_table)} stars.")

        if catalog_table is None or len(catalog_table) == 0:
            return None, None, None

        if vega_cat == 'Landolt':
            t_m, t_e = _pp_landolt_reconstruct_band(catalog_table, target_band)
            valid_l = np.isfinite(t_m) & np.isfinite(t_e) & (t_m > mag_bright) & (t_m < mag_faint) & (t_e < max(err_max, 0.15))
            good_stars = catalog_table[valid_l]
            if len(good_stars) == 0:
                return None, None, None
            good_stars['true_mag'] = t_m[valid_l]
            good_stars['true_mag_err'] = t_e[valid_l]
        elif vega_cat == 'APASS' and target_band == 'R':
            r_c = "r'mag" if "r'mag" in catalog_table.colnames else "r_mag"
            er_c = "e_r'mag" if "e_r'mag" in catalog_table.colnames else "e_r_mag"
            i_c = "i'mag" if "i'mag" in catalog_table.colnames else "i_mag"
            ei_c = "e_i'mag" if "e_i'mag" in catalog_table.colnames else "e_i_mag"
            if r_c not in catalog_table.colnames or i_c not in catalog_table.colnames:
                return None, None, None
            valid_a = (
                _valid_col(catalog_table, r_c) & _valid_col(catalog_table, er_c) &
                _valid_col(catalog_table, i_c) & _valid_col(catalog_table, ei_c) &
                (catalog_table[r_c] > mag_bright) & (catalog_table[r_c] < mag_faint) & (catalog_table[er_c] < err_max) &
                (catalog_table[i_c] > mag_bright) & (catalog_table[i_c] < mag_faint) & (catalog_table[ei_c] < err_max)
            )
            good_stars = catalog_table[valid_a]
            if len(good_stars) == 0:
                return None, None, None
            r_a = np.asarray(good_stars[r_c], dtype=float)
            i_a = np.asarray(good_stars[i_c], dtype=float)
            er_a = np.asarray(good_stars[er_c], dtype=float)
            ei_a = np.asarray(good_stars[ei_c], dtype=float)
            good_stars['true_mag'] = r_a - 0.2936 * (r_a - i_a) - 0.1439
            good_stars['true_mag_err'] = np.sqrt((0.7064**2) * (er_a**2) + (0.2936**2) * (ei_a**2))
            good_stars['cat_color'] = r_a - i_a
            good_stars['cat_color_err'] = np.hypot(er_a, ei_a)
            good_stars.meta['color_name'] = "r'-i'"
        else:
            if mag_col not in catalog_table.colnames or err_col not in catalog_table.colnames:
                return None, None, None
            valid_a = (
                _valid_col(catalog_table, mag_col) & _valid_col(catalog_table, err_col) &
                (catalog_table[mag_col] > mag_bright) & (catalog_table[mag_col] < mag_faint) &
                (catalog_table[err_col] < err_max)
            )
            good_stars = catalog_table[valid_a]
            if len(good_stars) == 0:
                return None, None, None
            good_stars['true_mag'] = good_stars[mag_col]
            good_stars['true_mag_err'] = good_stars[err_col]
        ra_col = 'RA_ICRS' if 'RA_ICRS' in good_stars.colnames else 'RAJ2000'
        dec_col = 'DE_ICRS' if 'DE_ICRS' in good_stars.colnames else 'DEJ2000'

    else:
        print(f"  ❌ Unknown calibration system '{calib_sys}'.")
        return None, None, None

    # Optional Gaia DR3 foreground single-star cross-match for non-Gaia catalogs
    if apply_gaia_filter and calib_sys != 'Gaia' and good_stars is not None and len(good_stars) > 0:
        gdf_zp = _get_gaia_clean(max(float(mag_faint) + 0.5, 20.5))
        if gdf_zp is not None and len(gdf_zp) > 0:
            g_zp_coords = SkyCoord(ra=gdf_zp['ra'].values * u.deg, dec=gdf_zp['dec'].values * u.deg)
            ref_pre = SkyCoord(ra=good_stars[ra_col], dec=good_stars[dec_col], unit='deg')
            _, d2d_g, _ = ref_pre.match_to_catalog_sky(g_zp_coords)
            gaia_ok = d2d_g.arcsec < 1.5
            n_gaia_ok = int(np.sum(gaia_ok))
            if n_gaia_ok >= max(int(globals().get('ZP_MIN_STARS', 3)), 3):
                print(f"  [D8] Gaia DR3 foreground filter: {n_gaia_ok}/{len(good_stars)} "
                      f"{calib_sys} stars verified as single non-variable MW stars.")
                good_stars = good_stars[gaia_ok]
            else:
                print(f"  [D8] ⚠️ Only {n_gaia_ok} Gaia-verified matches (<3); keeping {calib_sys}-filtered stars.")

    return good_stars, ra_col, dec_col


def calibrate_zero_point_daophot(als_table, wcs, image_shape, target_band=None, pipeline_mode='auto', image_path=None, manual_reject_stars=None, median_psf_chi=None):
    if target_band is None:
        target_band = FILTER_BAND

    print("\n" + "="*60)
    print(f"  D8: ZERO-POINT CALIBRATION  "
          f"(primary={CALIBRATION_SYSTEM}, band={target_band})")
    print("="*60)

    if als_table is None or len(als_table) == 0:
        print("  ❌ ALLSTAR table empty — cannot calibrate.")
        return np.nan, np.nan, None

    # Get instrumental magnitudes
    als_ra, als_dec = wcs.wcs_pix2world(
        als_table['XCENTER'], als_table['YCENTER'], 0
    )
    catalog_coords = SkyCoord(ra=als_ra * u.deg, dec=als_dec * u.deg)

    m_inst     = np.array(als_table['MAG'],  dtype=float)
    m_inst_err = np.array(als_table['MERR'], dtype=float)
    
    valid = (np.isfinite(m_inst) & (m_inst < 90) &
             np.isfinite(m_inst_err) & (m_inst_err < 1.0))
    m_inst[~valid] = np.nan
    m_inst_err[~valid] = np.nan

    ny, nx = image_shape
    cra, cdec = wcs.wcs_pix2world(nx / 2, ny / 2, 0)
    cra, cdec = float(cra), float(cdec)
    img_center_coord = SkyCoord(cra, cdec, unit=(u.deg, u.deg))
    rad_deg = float(QUERY_RADIUS_ARCMIN / 60.0)

    # Compute Morphological Galaxy Segmentation Exclusion once
    galaxy_mask = None
    if globals().get('GALAXY_SEGMENTATION_ENABLE', False) and image_path is not None and os.path.exists(image_path):
        try:
            with fits.open(image_path) as _hdul_seg:
                _seg_data = _hdul_seg[0].data.astype(float)
                _seg_hdr = _hdul_seg[0].header
            galaxy_mask, _ = create_galaxy_segmentation_mask(
                _seg_data,
                header=_seg_hdr,
                target_ra=globals().get('TARGET_RA', None),
                target_dec=globals().get('TARGET_DEC', None),
                nsigma=globals().get('GALAXY_SEG_NSIGMA', 10.0),
                fwhm_smooth=globals().get('GALAXY_SEG_FWHM', 3.0),
                min_area=globals().get('GALAXY_SEG_MIN_AREA', 300),
                dilate_pix=globals().get('GALAXY_SEG_DILATE_PIX', 0)
            )
            _core_c = globals().get('GALAXY_CORE_CIRCLE', None)
            if _core_c is not None and len(_core_c) == 3:
                _yy_c, _xx_c = np.ogrid[:_seg_data.shape[0], :_seg_data.shape[1]]
                galaxy_mask = galaxy_mask | (((_xx_c - float(_core_c[0]))**2 + (_yy_c - float(_core_c[1]))**2) <= float(_core_c[2])**2)
            pct_m = (np.sum(galaxy_mask) / galaxy_mask.size) * 100.0
            print(f"  [Segmentation] Active: {np.sum(galaxy_mask)} px masked ({pct_m:.1f}% of frame)")
        except Exception as _seg_err:
            print(f"  [Segmentation] ⚠️ Failed to generate galaxy mask: {_seg_err}")
            galaxy_mask = None

    # Build filter- and Dec-aware ordered catalog + faint-limit fallback schedule
    faint_fb = float(globals().get('ZP_FAINT_FALLBACK_MAG', 20.5))
    bprp_def = (float(globals().get('ZP_GAIA_BPRP_MIN', 0.3)), float(globals().get('ZP_GAIA_BPRP_MAX', 1.8)))
    use_gaia_filt = bool(globals().get('ZP_USE_GAIA_FILTER', True))
    routed_chain = _pp_route_catalog_chain(
        filter_band=target_band,
        dec_deg=cdec,
        calibration_system=CALIBRATION_SYSTEM,
        direct_vega_catalog=DIRECT_VEGA_CATALOG,
        science_mode=str(globals().get('SCIENCE_MODE', 'grb')),
    )

    attempts = []
    for idx_c, (c_sys, v_cat) in enumerate(routed_chain):
        eff_sys = v_cat if (c_sys == 'DIRECT_VEGA' and v_cat in ('APASS', 'Landolt')) else c_sys
        c_bright = 12.0 if eff_sys in ('APASS', 'Landolt') else float(REF_MAG_BRIGHT)
        c_err = 0.10 if eff_sys in ('APASS', 'Landolt') else float(REF_MAG_ERR_MAX)
        tag_prefix = "primary" if idx_c == 0 else f"backup:{eff_sys}"
        attempts.append((eff_sys, c_bright, float(REF_MAG_FAINT), c_err, bprp_def, tag_prefix))
        if eff_sys not in ('APASS', 'Landolt') and faint_fb > float(REF_MAG_FAINT):
            attempts.append((eff_sys, c_bright, faint_fb, max(c_err, 0.12), bprp_def, f"{tag_prefix}-deep"))
        if eff_sys == 'Gaia':
            attempts.append((eff_sys, c_bright, max(float(REF_MAG_FAINT), faint_fb), max(c_err, 0.12), (0.2, 2.2), f"{tag_prefix}-widecolor"))

    def _count_interior_matches(gs, rc, dc):
        r_coords = SkyCoord(ra=gs[rc], dec=gs[dc], unit='deg')
        m_idx, m_d2d, _ = r_coords.match_to_catalog_sky(catalog_coords)
        best = {}
        for k in range(len(gs)):
            sep_as = float(m_d2d[k].arcsec)
            if sep_as < ZP_MATCH_RADIUS_AS:
                als_k = int(m_idx[k])
                if als_k not in best or sep_as < best[als_k][1]:
                    best[als_k] = (k, sep_as)
        n_int = 0
        for als_k, (k, _) in best.items():
            if np.isnan(m_inst[als_k]):
                continue
            xc, yc = float(als_table['XCENTER'][als_k]), float(als_table['YCENTER'][als_k])
            if EDGE_EXCL_MARGIN_PIXELS > 0 and (
                xc < EDGE_EXCL_MARGIN_PIXELS or xc > nx - EDGE_EXCL_MARGIN_PIXELS or
                yc < EDGE_EXCL_MARGIN_PIXELS or yc > ny - EDGE_EXCL_MARGIN_PIXELS
            ):
                continue
            if GALAXY_EXCL_RADIUS_ARCSEC > 0:
                if img_center_coord.separation(SkyCoord(ra=gs[rc][k], dec=gs[dc][k], unit='deg')).arcsec < GALAXY_EXCL_RADIUS_ARCSEC:
                    continue
            if galaxy_mask is not None:
                xi, yi = int(round(xc)), int(round(yc))
                if 0 <= yi < ny and 0 <= xi < nx and galaxy_mask[yi, xi]:
                    continue
            n_int += 1
        return n_int, len(best), r_coords, m_idx, m_d2d

    gaia_cache = {}
    chosen = None
    best_score = (-1, -1)
    for att_idx, (c_sys, m_br, m_fa, e_max, b_rng, tag) in enumerate(attempts):
        if att_idx > 0:
            print(f"\n  [D8 Fallback] Trying {tag} ({c_sys}, mag={m_br:.1f}..{m_fa:.1f})...")
        gs, rc, dc = _fetch_zp_reference_stars(
            c_sys, target_band, cra, cdec, rad_deg, m_br, m_fa, e_max,
            bprp_bounds=b_rng, apply_gaia_filter=use_gaia_filt, gaia_cache=gaia_cache,
        )
        if gs is None or len(gs) == 0:
            continue
        n_int, n_tot, r_coords, m_idx, m_d2d = _count_interior_matches(gs, rc, dc)
        score = (n_int, n_tot)
        if score > best_score:
            best_score = score
            chosen = (c_sys, tag, gs, rc, dc, m_idx, m_d2d)
        if n_int >= ZP_MIN_STARS:
            break
        print(f"  [D8] {tag} yielded {n_int} interior matches (<{ZP_MIN_STARS}); continuing fallback...")

    if chosen is None or best_score[1] == 0:
        if target_band == 'u':
            print(
                f"  ⚠️ WARNING: No calibration stars found for u-band at Dec={cdec:+.2f}°. "
                "Field may lie outside the SDSS footprint with no Landolt standards."
            )
        else:
            print(f"  ⚠️ No matches found for {target_band}-band zero-point calibration across routed catalogs.")
        return np.nan, np.nan, None

    chosen_cat, chosen_tag, good_stars, ra_col, dec_col, idx, d2d = chosen
    true_mag = good_stars['true_mag']
    true_mag_err = good_stars['true_mag_err']
    if chosen_tag != "primary":
        print(f"  [D8] Using fallback catalog: {chosen_cat} ({chosen_tag}) with {best_score[0]} interior matches.")

    # Extract color columns if present
    _has_cat_col = 'cat_color' in good_stars.colnames
    _cat_col_arr = np.asarray(good_stars['cat_color'], dtype=float) if _has_cat_col else np.full(len(good_stars), np.nan)
    _cat_cole_arr = np.asarray(good_stars['cat_color_err'], dtype=float) if ('cat_color_err' in good_stars.colnames) else np.full(len(good_stars), np.nan)
    _ref_err_arr = np.asarray(true_mag_err, dtype=float)
    _color_name = str(good_stars.meta.get('color_name', '')) if hasattr(good_stars, 'meta') else ''

    # Peak-linearity pre-ZP cut (headroom-aware ceiling + hard < SATURATE)
    _zp_img_data = None
    _zp_sat_val = float(SATURATION)
    _zp_sat_thresh = 0.85 * _zp_sat_val
    if image_path is not None and os.path.exists(image_path):
        try:
            with fits.open(image_path) as _hd_lin:
                _zp_img_data = np.squeeze(_hd_lin[0].data).astype(float)
                _zp_sat_val = float(_hd_lin[0].header.get('SATURATE', SATURATION))
                _zp_sky_med = float(np.nanmedian(_zp_img_data))
                _zp_sat_thresh = _pp_compute_linearity_ceiling(_zp_sat_val, _zp_sky_med)
        except Exception:
            _zp_img_data = None

    # --- Extract ALLSTAR quality columns ---
    als_chi   = np.array(als_table['CHI'],   dtype=float)
    als_sharp = np.array(als_table['SHARP'], dtype=float)

    calculated_zps = []
    zp_indices = []
    reject_reasons = []  # track why each matched star was kept or auto-rejected
    
    n_matched = 0
    n_chi_rej = 0
    n_sharp_rej = 0
    n_merr_rej = 0
    n_gal_rej = 0
    n_edge_rej = 0
    n_sat_rej = 0
    
    # 1-to-1 matching: keep closest catalog match per ALLSTAR star to prevent duplicates
    best_matches = {}
    for k in range(len(good_stars)):
        sep_as = d2d[k].arcsec
        if sep_as < ZP_MATCH_RADIUS_AS:
            als_k = idx[k]
            if als_k not in best_matches or sep_as < best_matches[als_k][1]:
                best_matches[als_k] = (k, sep_as)

    # Adaptive CHI ceiling when empirical PSF median CHI > 1.5
    _psf_mchi = median_psf_chi if median_psf_chi is not None else globals().get('_LAST_PSF_MEDIAN_CHI', None)
    eff_zp_max_chi, _chi_relaxed = _pp_compute_adaptive_zp_max_chi(
        ZP_MAX_CHI, _psf_mchi, adaptive=bool(globals().get('ZP_ADAPTIVE_CHI', True)), cap=3.5
    )
    if _chi_relaxed:
        print(
            f"  [D8] Adaptive CHI threshold: empirical PSF median CHI={_psf_mchi:.2f} > 1.5 → "
            f"relaxing ZP_MAX_CHI from {ZP_MAX_CHI:.2f} to {eff_zp_max_chi:.2f}"
        )

    for als_k, (k, sep_as) in best_matches.items():
        inst_mag = m_inst[als_k]
        inst_err = m_inst_err[als_k]
        chi_val  = als_chi[als_k]
        sharp_val = als_sharp[als_k]
        
        if np.isnan(inst_mag):
            continue
        
        n_matched += 1
        reason = ''

        # Hard spatial exclusions FIRST (edge / galaxy zone / 2D galaxy mask must never be masked by CHI/SHARP)
        if EDGE_EXCL_MARGIN_PIXELS > 0:
            x_c = als_table['XCENTER'][als_k]
            y_c = als_table['YCENTER'][als_k]
            if (x_c < EDGE_EXCL_MARGIN_PIXELS or x_c > nx - EDGE_EXCL_MARGIN_PIXELS or
                y_c < EDGE_EXCL_MARGIN_PIXELS or y_c > ny - EDGE_EXCL_MARGIN_PIXELS):
                reason = f'edge_zone (margin={EDGE_EXCL_MARGIN_PIXELS}px)'
                n_edge_rej += 1

        if not reason and GALAXY_EXCL_RADIUS_ARCSEC > 0:
            star_coord = SkyCoord(
                ra=good_stars[ra_col][k], dec=good_stars[dec_col][k], unit='deg')
            sep = img_center_coord.separation(star_coord).arcsec
            if sep < GALAXY_EXCL_RADIUS_ARCSEC:
                reason = f'galaxy_zone ({sep:.0f}"<{GALAXY_EXCL_RADIUS_ARCSEC}")'
                n_gal_rej += 1

        if not reason and galaxy_mask is not None:
            x_c = als_table['XCENTER'][als_k]
            y_c = als_table['YCENTER'][als_k]
            xi = int(round(x_c))
            yi = int(round(y_c))
            if 0 <= yi < ny and 0 <= xi < nx and galaxy_mask[yi, xi]:
                reason = 'galaxy_mask'
                n_gal_rej += 1

        # Peak linearity cut (< 0.85 * SATURATE), converting 1-based DAOPHOT -> 0-based NumPy
        if not reason and _zp_img_data is not None:
            _x0 = int(round(float(als_table['XCENTER'][als_k]) - 1.0))
            _y0 = int(round(float(als_table['YCENTER'][als_k]) - 1.0))
            _st = _zp_img_data[max(0, _y0 - 2):min(ny, _y0 + 3), max(0, _x0 - 2):min(nx, _x0 + 3)]
            if _st.size > 0 and float(np.nanmax(_st)) >= _zp_sat_thresh:
                reason = f'saturated (>={_zp_sat_thresh:.0f})'
                n_sat_rej += 1

        # Stellarity filters (tighter than catalog-wide)
        if not reason and chi_val > eff_zp_max_chi:
            reason = f'CHI={chi_val:.2f}>{eff_zp_max_chi:.2f}'
            n_chi_rej += 1
        elif not reason and abs(sharp_val) > ZP_MAX_SHARP_ABS:
            reason = f'|SHARP|={abs(sharp_val):.3f}>{ZP_MAX_SHARP_ABS}'
            n_sharp_rej += 1
        elif not reason and inst_err > ZP_MAX_MERR:
            reason = f'MERR={inst_err:.3f}>{ZP_MAX_MERR}'
            n_merr_rej += 1
        
        zp_val = true_mag[k] - inst_mag
        calculated_zps.append(zp_val)
        zp_indices.append((k, als_k))
        reject_reasons.append(reason)  # '' = passed all filters

    # Report auto-filter results
    n_auto_pass = sum(1 for r in reject_reasons if r == '')
    print(f"  Matched {n_matched} catalog↔ALLSTAR pairs, "
          f"{n_auto_pass} pass stellarity filters")
    if n_chi_rej:   print(f"    ✂ CHI filter:   {n_chi_rej} rejected")
    if n_sharp_rej: print(f"    ✂ SHARP filter: {n_sharp_rej} rejected")
    if n_merr_rej:  print(f"    ✂ MERR filter:  {n_merr_rej} rejected")
    if n_gal_rej:   print(f"    ✂ Galaxy mask/zone: {n_gal_rej} rejected")
    if n_edge_rej:  print(f"    ✂ Edge zone:    {n_edge_rej} rejected")
    if n_sat_rej:   print(f"    ✂ Linearity:    {n_sat_rej} rejected (>=0.85*SATURATE)")

    # Build enriched ZP table (including auto-rejected for visibility)
    als_ids, xcenters, ycenters = [], [], []
    matched_ras, matched_decs = [], []
    matched_insts, matched_refs, matched_ref_errs = [], [], []
    matched_cols, matched_col_errs = [], []
    matched_chis, matched_sharps, matched_merrs = [], [], []
    auto_rejected = []

    for i, (ref_k, als_k) in enumerate(zp_indices):
        als_ids.append(als_table['ID'][als_k])
        xcenters.append(als_table['XCENTER'][als_k])
        ycenters.append(als_table['YCENTER'][als_k])
        matched_ras.append(float(als_ra[als_k]))
        matched_decs.append(float(als_dec[als_k]))
        matched_insts.append(m_inst[als_k])
        matched_refs.append(true_mag[ref_k])
        matched_ref_errs.append(float(_ref_err_arr[ref_k]))
        matched_cols.append(float(_cat_col_arr[ref_k]))
        matched_col_errs.append(float(_cat_cole_arr[ref_k]))
        matched_chis.append(als_chi[als_k])
        matched_sharps.append(als_sharp[als_k])
        matched_merrs.append(m_inst_err[als_k])
        auto_rejected.append(reject_reasons[i])

    if len(calculated_zps) == 0:
        print("  ⚠️ No matches found for zero-point calibration.")
        return np.nan, np.nan, None

    # Sigma-clip ONLY the stars that passed auto filters
    calculated_zps = np.array(calculated_zps)
    auto_pass_mask = np.array([r == '' for r in reject_reasons])

    if np.sum(auto_pass_mask) < ZP_MIN_STARS:
        # Graduated fallback: NEVER relax edge_zone, galaxy_mask, galaxy_zone, extreme |SHARP|>1.0, or MERR>0.15
        hard_rej = np.array([
            r.startswith('edge_zone') or r.startswith('galaxy_') or
            abs(matched_sharps[i]) > 1.0 or matched_merrs[i] > 0.15
            for i, r in enumerate(reject_reasons)
        ])
        relaxed_ok = False
        for chi_lim, shp_lim in [(4.0, 0.8), (6.0, 0.9)]:
            cand_mask = (~hard_rej) & (np.array(matched_chis) <= chi_lim) & (np.abs(matched_sharps) <= shp_lim)
            if np.sum(cand_mask) >= ZP_MIN_STARS:
                print(f"  ⚠️ Only {np.sum(auto_pass_mask)} stars passed strict stellarity filters "
                      f"(need {ZP_MIN_STARS}). Relaxed to CHI<={chi_lim}, |SHARP|<={shp_lim} "
                      f"(hard edge/galaxy/non-point cuts preserved) → {np.sum(cand_mask)} stars.")
                auto_pass_mask = cand_mask
                for i in range(len(auto_rejected)):
                    if auto_pass_mask[i]:
                        auto_rejected[i] = ''
                relaxed_ok = True
                break
        if not relaxed_ok:
            cand_mask = ~hard_rej
            if np.sum(cand_mask) >= 1:
                print(f"  ⚠️ Only {np.sum(auto_pass_mask)} stars passed strict stellarity filters. "
                      f"Using {np.sum(cand_mask)} stars passing hard edge/galaxy/point-source cuts.")
                auto_pass_mask = cand_mask
                for i in range(len(auto_rejected)):
                    if auto_pass_mask[i]:
                        auto_rejected[i] = ''

    # Robust baseline: prefer high-SNR stars (MERR <= 0.015) to prevent
    # faint, background-corrupted stars from mode-trapping the median
    pass_zps = calculated_zps[auto_pass_mask]
    pass_errs = np.array([matched_merrs[i] for i in range(len(calculated_zps)) if auto_pass_mask[i]])
    
    high_snr_mask = (pass_errs <= 0.015)
    if np.sum(high_snr_mask) >= ZP_MIN_STARS:
        temp_median = np.median(pass_zps[high_snr_mask])
    else:
        sc = SigmaClip(sigma=2.5, maxiters=5)
        clipped_result = sc(pass_zps)
        clip_mask_temp = clipped_result.mask if hasattr(clipped_result, 'mask') else np.zeros(len(pass_zps), dtype=bool)
        temp_median = np.median(pass_zps[~clip_mask_temp]) if np.any(~clip_mask_temp) else np.median(pass_zps)

    # Hard absolute scatter cut relative to robust baseline
    max_scatter = globals().get('ZP_MAX_SCATTER_MAG', 0.20)
    clip_mask_pass = np.abs(pass_zps - temp_median) > max_scatter
    min_stars = globals().get('ZP_MIN_STARS', 3)
    if np.sum(~clip_mask_pass) < min_stars:
        sc = SigmaClip(sigma=2.5, maxiters=5)
        clipped_result = sc(pass_zps)
        clip_mask_pass = clipped_result.mask if hasattr(clipped_result, 'mask') else np.zeros(len(pass_zps), dtype=bool)

    # Build full clipped mask (auto-rejected stars are marked as clipped too)
    full_clipped = np.ones(len(calculated_zps), dtype=bool)
    j = 0
    for i in range(len(calculated_zps)):
        if auto_pass_mask[i]:
            full_clipped[i] = clip_mask_pass[j]
            j += 1

    good_zp = calculated_zps[~full_clipped]

    if len(good_zp) == 0:
        print("  ⚠️ Not enough valid matches for a reliable zero point after clipping.")
        return np.nan, np.nan, None

    master_zp = float(np.median(good_zp))
    master_zp_err = float(np.std(good_zp, ddof=1) / np.sqrt(len(good_zp))) if len(good_zp) > 1 else 0.05

    print(f"  ✅ Master Zero Point = {master_zp:.4f} ± {master_zp_err:.4f}  "
          f"(from {len(good_zp)}/{len(calculated_zps)} stars)")

    zp_table = Table({
        'als_id'       : als_ids,
        'xcenter'      : xcenters,
        'ycenter'      : ycenters,
        'ra'           : matched_ras,
        'dec'          : matched_decs,
        'm_inst'       : matched_insts,
        'm_ref'        : matched_refs,
        'm_ref_err'    : matched_ref_errs,
        'cat_color'    : matched_cols,
        'cat_color_err': matched_col_errs,
        'zp_star'      : calculated_zps,
        'chi'          : matched_chis,
        'sharp'        : matched_sharps,
        'merr'         : matched_merrs,
        'auto_reject'  : auto_rejected,
        'clipped'      : full_clipped,
        'manual_reject': np.zeros(len(als_ids), dtype=bool),
    })
    zp_table.meta['catalog_used'] = f"{chosen_cat} ({chosen_tag})"
    zp_table.meta['color_name'] = _color_name
    if _LAST_VIZIER_SERVER:
        zp_table.meta['vizier_server'] = _LAST_VIZIER_SERVER

    def _apply_gated_cterm(tbl):
        _m = (~tbl['clipped']) & (~np.array(tbl['manual_reject'])) & np.array([r == '' for r in tbl['auto_reject']])
        _fit = _pp_fit_gated_color_term(
            np.asarray(tbl['m_inst'], dtype=float)[_m],
            np.asarray(tbl['m_ref'], dtype=float)[_m],
            np.asarray(tbl['cat_color'], dtype=float)[_m],
            np.asarray(tbl['merr'], dtype=float)[_m],
            np.asarray(tbl['m_ref_err'], dtype=float)[_m],
            color_err=np.asarray(tbl['cat_color_err'], dtype=float)[_m],
            color_name=_color_name,
            enable=globals().get('ZP_ENABLE_COLOR_TERM', 'auto'),
            sys_floor=float(globals().get('ZP_SYS_FLOOR', 0.001)),
        )
        _zp_v, _zp_e, _unk_e = _pp_propagate_zp_uncertainty(_fit, target_color=None)
        _fit['unknown_color_sys_err'] = _unk_e
        tbl.meta['color_term_fit'] = _fit
        return _zp_v, _zp_e, _fit

    master_zp, master_zp_err, _zp_fit_init = _apply_gated_cterm(zp_table)
    if _zp_fit_init.get('used_color_term'):
        print(
            f"  [D8 Color-Term] ZP = {_zp_fit_init['zp_ref']:.4f} ± {_zp_fit_init['zp_ref_err']:.4f} "
            f"+ ({_zp_fit_init['color_term']:+.4f} ± {_zp_fit_init['color_term_err']:.4f}) * "
            f"({_color_name or 'col'} - {_zp_fit_init['color_med']:.3f})  "
            f"[unk_col_sys=±{_zp_fit_init['unknown_color_sys_err']:.4f}, total_err=±{master_zp_err:.4f}]"
        )

    # ── Interactive review (semi-auto mode) ──────────────
    if pipeline_mode == 'semi-auto':

        # Check for pre-configured manual rejections via argument or global config
        if manual_reject_stars is None:
            cfg_rejects = globals().get('MANUAL_REJECT_ZP_STARS', None)
            if cfg_rejects is not None and cfg_rejects != 'skip' and len(cfg_rejects) > 0:
                manual_reject_stars = cfg_rejects

        if manual_reject_stars and manual_reject_stars != 'skip':
            for item in manual_reject_stars:
                if isinstance(item, int) and 1 <= item <= len(zp_table):
                    zp_table['manual_reject'][item - 1] = True
                    print(f"    ❌ Rejected star #{item} (ALS_ID={zp_table['als_id'][item-1]})")
                else:
                    matched_als = np.where(zp_table['als_id'] == item)[0]
                    if len(matched_als) > 0:
                        idx = matched_als[0]
                        zp_table['manual_reject'][idx] = True
                        print(f"    ❌ Rejected star ALS_ID={item} (#{idx+1})")
                    else:
                        print(f"    ⚠️ Star {item} not found in calibration table, ignoring.")

            # Recompute ZP excluding manual rejections
            final_mask = (~zp_table['clipped']) & (~np.array(zp_table['manual_reject'])) & \
                         np.array([r == '' for r in zp_table['auto_reject']])
            final_zps = np.array(zp_table['zp_star'])[final_mask]
            if len(final_zps) >= 2:
                master_zp = float(np.median(final_zps))
                master_zp_err = float(np.std(final_zps, ddof=1) / np.sqrt(len(final_zps)))
            elif len(final_zps) == 1:
                master_zp = float(final_zps[0])
                master_zp_err = 0.05

        # ── Show 2-panel used-stars review preview BEFORE prompt / in notebook ───
        if image_path is not None:
            _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
            os.makedirs(_zp_dir, exist_ok=True)
            _preview_png = os.path.join(_zp_dir, f"{TARGET_NAME}_zp_star_map.png")
            plot_zp_review_twopanel(image_path, zp_table, master_zp, master_zp_err, save_path=_preview_png)

        # ── Point source criteria guide ────────────────────────
        print("\n" + "─"*90)
        print("  📋 ZP CALIBRATION STAR TABLE & REVIEW")
        print("─"*90)
        print("  ┌─────────────────────────────────────────────────────────┐")
        print("  │  POINT SOURCE CRITERIA (ideal values for good stars):  │")
        print("  │    CHI   ≈ 1.0  (good PSF fit,  reject if > 2.0)      │")
        print("  │    SHARP ≈ 0.0  (point source,  reject if |val| > 0.5)│")
        print("  │    MERR  < 0.05 (well-measured,  caution if > 0.1)    │")
        print("  │    Resid ≈ 0.0  (consistent ZP,  suspect if > ±0.1)   │")
        print("  └─────────────────────────────────────────────────────────┘")
        print(f"\n  {'#':>3} {'ALS_ID':>7} {'m_inst':>8} {'m_ref':>8} "
              f"{'ZP':>8} {'Resid':>8} {'CHI':>6} {'SHARP':>7} {'MERR':>6} {'Status'}")
        print("  " + "-"*90)

        for i, row in enumerate(zp_table):
            resid = row['zp_star'] - master_zp
            chi_flag   = '⚠' if row['chi'] > 2.0 else ' '
            sharp_flag = '⚠' if abs(row['sharp']) > 0.5 else ' '
            merr_flag  = '⚠' if row['merr'] > 0.05 else ' '
            resid_flag = '⚠' if abs(resid) > 0.1 else ' '

            status = '✓ USED'
            if row['manual_reject']:
                status = '✂ MANUAL REJECT'
            elif row['auto_reject']:
                status = f'✂ AUTO ({row["auto_reject"]})'
            elif row['clipped']:
                status = '✂ SIGMA-CLIP'
            print(f"  {i+1:>3} {row['als_id']:>7} {row['m_inst']:>8.3f} "
                  f"{row['m_ref']:>8.3f} {row['zp_star']:>8.4f} "
                  f"{resid_flag}{resid:>+7.4f} {chi_flag}{row['chi']:>5.2f} {sharp_flag}{row['sharp']:>+6.3f} "
                  f"{merr_flag}{row['merr']:>5.3f}  {status}")

        final_mask = (~zp_table['clipped']) & (~np.array(zp_table['manual_reject'])) & \
                     np.array([r == '' for r in zp_table['auto_reject']])
        n_used = np.sum(final_mask)
        print(f"\n  Current ZP = {master_zp:.4f} ± {master_zp_err:.4f} (from {n_used} stars)")

        # Interactive ZP review via photpipe.gui (GUI click-to-toggle or terminal fallback)
        if manual_reject_stars is None:
            def _recompute_zp_from_set(rej_set):
                man_mask = np.array([i in rej_set for i in range(len(zp_table))], dtype=bool)
                f_mask = (~zp_table['clipped']) & (~man_mask) & np.array([r == '' for r in zp_table['auto_reject']])
                f_zps = np.array(zp_table['zp_star'])[f_mask]
                if len(f_zps) >= 2:
                    m_zp = float(np.median(f_zps))
                    rms_v = float(np.std(f_zps, ddof=1))
                    return m_zp, float(rms_v / np.sqrt(len(f_zps))), rms_v, int(len(f_zps))
                if len(f_zps) == 1:
                    return float(f_zps[0]), 0.05, 0.0, 1
                return float('nan'), float('nan'), float('nan'), 0

            _img_arr = None
            if image_path is not None and os.path.exists(image_path):
                with fits.open(image_path) as _hd_zp:
                    _img_arr = np.squeeze(_hd_zp[0].data).astype(float)
            if _img_arr is None:
                _img_arr = np.zeros(image_shape, dtype=float)

            _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
            os.makedirs(_zp_dir, exist_ok=True)
            _preview_png = os.path.join(_zp_dir, f"{TARGET_NAME}_zp_star_map.png")
            _cfg_p = globals().get('_STAGE5_CFG_PATH') or (_CTX['config_path'] if _CTX is not None else None)

            rej_set, master_zp, master_zp_err = _pp_review_zero_point_stars(
                image_data=_img_arr,
                zp_table=zp_table,
                recompute_zp_fn=_recompute_zp_from_set,
                mode=pipeline_mode,
                is_interactive=bool(_MPL_INFO.get('is_interactive', False)),
                save_path=_preview_png,
                config_path=_cfg_p,
                catalog_name=str(zp_table.meta.get('catalog_used', CALIBRATION_SYSTEM)),
                manual_reject_stars=None,
            )
            for _ri in range(len(zp_table)):
                zp_table['manual_reject'][_ri] = (_ri in rej_set)
            if not np.isfinite(master_zp):
                print("  ⚠️ No stars remaining after manual rejection!")
                return np.nan, np.nan, zp_table
            master_zp, master_zp_err, _ = _apply_gated_cterm(zp_table)
            print(f"\n  ✅ Adopted Zero Point = {master_zp:.4f} ± {master_zp_err:.4f} (rejected {len(rej_set)} star(s))")
        elif manual_reject_stars == 'skip':
            print(f"    ✓ Skipped prompt: {n_used} stars adopted for zero point.")
        else:
            print(f"    ✓ Applied manual selection: {n_used} stars adopted for zero point.")

    if zp_table is not None and np.isfinite(master_zp):
        _final_used_n = int(np.sum(
            (~zp_table['clipped']) & (~np.array(zp_table['manual_reject'])) &
            np.array([r == '' for r in zp_table['auto_reject']])
        ))
        if master_zp_err > 0.03 or _final_used_n < 6:
            print(
                f"  ⚠️  [D8 Quality Warning] High ZP uncertainty or low star count "
                f"(ZP_err={master_zp_err:.4f} mag, N_used={_final_used_n}). "
                "Consider reviewing stars in semi-auto mode."
            )
        _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
        os.makedirs(_zp_dir, exist_ok=True)
        _used_txt = os.path.join(_zp_dir, f"{TARGET_NAME}_zp_calibration_stars_used.txt")
        with open(_used_txt, 'w') as _f_used:
            _f_used.write(format_used_zp_stars_table(zp_table, master_zp, master_zp_err, wcs=wcs))
            _cat_used = zp_table.meta.get('catalog_used', CALIBRATION_SYSTEM)
            _f_used.write(f"\n  Master ZP = {master_zp:.4f} ± {master_zp_err:.4f}  [Catalog: {_cat_used}]\n")
        print(f"  [Output] Calibration Stars (ONLY USED) → {_used_txt}")

    return master_zp, master_zp_err, zp_table


def format_used_zp_stars_table(zp_table, zp, zp_err=np.nan, wcs=None):
    has_auto   = 'auto_reject'   in zp_table.colnames
    has_manual = 'manual_reject' in zp_table.colnames
    has_id     = 'als_id'        in zp_table.colnames
    has_xy     = 'xcenter' in zp_table.colnames and 'ycenter' in zp_table.colnames
    has_radec  = 'ra' in zp_table.colnames and 'dec' in zp_table.colnames
    has_chi    = 'chi' in zp_table.colnames

    header = (
        f"{'#':<4} | {'ID':<6} | {'X(px)':<9} | {'Y(px)':<9} | "
        f"{'RA(deg)':<12} | {'DEC(deg)':<12} | {'m_inst':<8} | {'MERR':<7} | "
        f"{'m_ref(cat)':<10} | {'ZP_star':<9} | {'ΔZP':<8} | "
        f"{'CHI':<6} | {'SHARP':<7} | {'Status'}"
    )
    lines = ["Calibration Stars (ONLY USED):", header, "-" * len(header)]

    for i, row in enumerate(zp_table):
        if has_auto and row['auto_reject']:
            continue
        if has_manual and row['manual_reject']:
            continue
        if row['clipped']:
            continue

        star_id = int(row['als_id']) if has_id else -1
        x_px = float(row['xcenter']) if has_xy else np.nan
        y_px = float(row['ycenter']) if has_xy else np.nan
        if has_radec:
            ra_deg, dec_deg = float(row['ra']), float(row['dec'])
        elif has_xy and wcs is not None:
            ra_w, dec_w = wcs.wcs_pix2world(x_px, y_px, 0)
            ra_deg, dec_deg = float(ra_w), float(dec_w)
        else:
            ra_deg, dec_deg = np.nan, np.nan

        zp_star  = float(row['zp_star'])
        delta_zp = zp_star - zp
        merr_val = float(row['merr']) if has_chi else np.nan
        chi_val  = float(row['chi']) if has_chi else np.nan
        shp_val  = float(row['sharp']) if has_chi else np.nan

        lines.append(
            f"{i+1:<4} | {star_id:<6} | {x_px:<9.2f} | {y_px:<9.2f} | "
            f"{ra_deg:<12.6f} | {dec_deg:<+12.6f} | {float(row['m_inst']):<8.3f} | {merr_val:<7.3f} | "
            f"{float(row['m_ref']):<10.3f} | {zp_star:<9.4f} | {delta_zp:<+8.4f} | "
            f"{chi_val:<6.2f} | {shp_val:<+7.3f} | USED"
        )

    return "\n".join(lines) + "\n"


# ============================================================
# CELL 17 : D9 — APPLY ZP  (unchanged)
# ============================================================

def compute_final_magnitude(target_result, zp, zp_err):
    r = dict(target_result)
    if not r.get('detected', False) or np.isnan(r.get('mag', np.nan)) or np.isnan(zp):
        r['cal_mag']     = np.nan
        r['cal_mag_err'] = np.nan
        return r
    r['cal_mag']     = r['mag'] + zp
    r['cal_mag_err'] = float(np.sqrt(r['merr']**2 + zp_err**2))
    return r

def compute_all_magnitudes(als_table, zp, zp_err, wcs=None):
    if als_table is None or len(als_table) == 0:
        return None, None
    
    all_cal_mags = []
    all_cal_mag_errs = []
    filt_cal_mags = []
    filt_cal_mag_errs = []
    
    for row in als_table:
        mag = float(row['MAG'])
        merr = float(row['MERR'])
        chi = float(row['CHI'])
        sharp = float(row['SHARP'])
        
        # Unfiltered magnitudes
        if np.isnan(mag) or mag > 89 or np.isnan(zp):
            all_cal_mags.append(np.nan)
            all_cal_mag_errs.append(np.nan)
        else:
            all_cal_mags.append(mag + zp)
            all_cal_mag_errs.append(np.sqrt(merr**2 + zp_err**2))
            
        # Filtered magnitudes
        if (chi > MAX_CHI or abs(sharp) > MAX_SHARP_ABS) or np.isnan(mag) or mag > 89 or np.isnan(zp):
            filt_cal_mags.append(np.nan)
            filt_cal_mag_errs.append(np.nan)
        else:
            filt_cal_mags.append(mag + zp)
            filt_cal_mag_errs.append(np.sqrt(merr**2 + zp_err**2))
            
    out_all = als_table.copy()
    out_all['CAL_MAG'] = all_cal_mags
    out_all['CAL_MAG_ERR'] = all_cal_mag_errs
    
    out_filt = als_table.copy()
    out_filt['CAL_MAG'] = filt_cal_mags
    out_filt['CAL_MAG_ERR'] = filt_cal_mag_errs
    
    if wcs is not None:
        ras, decs = wcs.wcs_pix2world(out_all['XCENTER'], out_all['YCENTER'], 0)
        out_all['RA'] = ras
        out_all['DEC'] = decs
        out_filt['RA'] = ras
        out_filt['DEC'] = decs
        
    return out_all, out_filt


# ============================================================
# CELL 18 : DIAGNOSTIC PLOTS  (unchanged)
# ============================================================

def plot_chi_sharp(als_table, target_name, save=True):
    if als_table is None: return
    mag   = np.array(als_table['MAG'],   dtype=float)
    chi   = np.array(als_table['CHI'],   dtype=float)
    sharp = np.array(als_table['SHARP'], dtype=float)
    valid = (mag < 90) & np.isfinite(chi) & np.isfinite(sharp)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(mag[valid], chi[valid],   s=5, alpha=0.4, color='steelblue')
    axes[0].axhline(1.0, color='red', lw=1.5, ls='--', label='CHI=1 (ideal)')
    axes[0].set_xlabel("Instrumental Magnitude")
    axes[0].set_ylabel("CHI")
    axes[0].set_title(f"{target_name} — CHI Diagnostic")
    axes[0].legend()
    axes[0].set_ylim(0, min(chi[valid].max()*1.1, 5))

    axes[1].scatter(mag[valid], sharp[valid], s=5, alpha=0.4, color='darkorange')
    axes[1].axhline(0.0, color='red', lw=1.5, ls='--', label='SHARP=0 (star)')
    axes[1].set_xlabel("Instrumental Magnitude")
    axes[1].set_ylabel("SHARP")
    axes[1].set_title(f"{target_name} — SHARP Diagnostic")
    axes[1].legend()

    plt.tight_layout()
    if save:
        p = os.path.join(PLOTS_DIR, 'photometry', f"{target_name}_chi_sharp.png")
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"[Plot] CHI/SHARP → {p}")
    plt.close(fig)


def plot_calibration_diagnostics(image_path, zp_table, master_zp, master_zp_err, save=True):
    if zp_table is None or len(zp_table) == 0:
        return

    with fits.open(image_path) as hdul:
        clean_data = hdul[0].data.astype(float)

    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    ax1.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)

    # Categorise each star
    has_manual = 'manual_reject' in zp_table.colnames
    has_auto   = 'auto_reject'   in zp_table.colnames

    used_x, used_y, used_inst, used_ref, used_idx = [], [], [], [], []
    n_used = 0

    for i, row in enumerate(zp_table):
        x, y = row['xcenter'], row['ycenter']
        is_auto    = has_auto and row['auto_reject'] != ''
        is_clipped = bool(row['clipped'])
        is_manual  = has_manual and bool(row['manual_reject'])

        if is_auto:
            color, label_prefix = 'red', '✂'
        elif is_manual:
            color, label_prefix = 'magenta', '✗'
        elif is_clipped:
            color, label_prefix = 'orange', 'σ'
        else:
            color, label_prefix = 'lime', ''
            used_x.append(x); used_y.append(y)
            used_inst.append(row['m_inst']); used_ref.append(row['m_ref'])
            used_idx.append(i)
            n_used += 1

        ax1.add_patch(patches.Circle((x, y), radius=15,
                                      edgecolor=color, facecolor='none', lw=2))
        ax1.text(x+20, y+20, f"{label_prefix}{i+1}",
                 color=color, fontsize=11, fontweight='bold')

    # Legend patches for image panel
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], marker='o', color='lime',   lw=0, markersize=10, label=f'Used ({n_used})'),
        Line2D([0], [0], marker='o', color='red',    lw=0, markersize=10, label='Auto-rejected'),
        Line2D([0], [0], marker='o', color='orange', lw=0, markersize=10, label='Sigma-clipped'),
    ]
    if has_manual:
        legend_items.append(
            Line2D([0], [0], marker='o', color='magenta', lw=0, markersize=10, label='Manual-rejected'))
    ax1.legend(handles=legend_items, loc='upper left', fontsize=10,
               facecolor='black', edgecolor='white', labelcolor='white')
    ax1.set_title(f"ZP Calibration Stars ({n_used} used / {len(zp_table)} matched)", fontsize=14)

    # Scatter plot: used stars
    if len(used_inst) > 0:
        x_vals = np.array([min(used_inst), max(used_inst)])
        ax2.scatter(used_inst, used_ref, color='blue', s=80, edgecolor='black',
                    zorder=5, label='Used')
        ax2.plot(x_vals, x_vals + master_zp, color='red', linestyle='--', lw=2,
                 label=f'ZP = {master_zp:.3f}')

    # Plot rejected stars as faded markers
    for i, row in enumerate(zp_table):
        is_auto    = has_auto and row['auto_reject'] != ''
        is_clipped = bool(row['clipped'])
        is_manual  = has_manual and bool(row['manual_reject'])
        if is_auto or is_clipped or is_manual:
            ax2.scatter(row['m_inst'], row['m_ref'], color='red', s=50,
                        alpha=0.4, zorder=3, marker='x')

    ax2.set_xlabel(r"Instrumental Magnitude ($m_{inst}$)", fontsize=12)
    ax2.set_ylabel(f"{CALIBRATION_SYSTEM} True Magnitude", fontsize=12)
    ax2.set_title("Calibration Quality", fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.7)
    ax2.text(0.05, 0.95, f"ZP Uncertainty: ±{master_zp_err:.3f} mag",
             transform=ax2.transAxes, fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    if save:
        p = os.path.join(PLOTS_DIR, 'zero_point', f'{TARGET_NAME}_zp_calibration.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"[Plot] Calibration Diagnostics → {p}")
        try:
            from IPython.display import display, Image
            if os.path.exists(p):
                display(Image(filename=p))
        except Exception:
            pass

        # --- Generate Second Plot (Used Only) ---
        fig_used, (ax1_u, ax2_u) = plt.subplots(1, 2, figsize=(20, 9))
        ax1_u.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
        
        for x, y, idx in zip(used_x, used_y, used_idx):
            ax1_u.add_patch(patches.Circle((x, y), radius=15, edgecolor='lime', facecolor='none', lw=2))
            ax1_u.text(x+20, y+20, f"{idx+1}", color='lime', fontsize=11, fontweight='bold')
            
        legend_items_u = [Line2D([0], [0], marker='o', color='lime', lw=0, markersize=10, label=f'Used ({n_used})')]
        ax1_u.legend(handles=legend_items_u, loc='upper left', fontsize=10, facecolor='black', edgecolor='white', labelcolor='white')
        ax1_u.set_title(f"ZP Calibration Stars ({n_used} used)", fontsize=14)
        
        if len(used_inst) > 0:
            x_vals = np.array([min(used_inst), max(used_inst)])
            ax2_u.scatter(used_inst, used_ref, color='blue', s=80, edgecolor='black', zorder=5, label='Used')
            ax2_u.plot(x_vals, x_vals + master_zp, color='red', linestyle='--', lw=2, label=f'ZP = {master_zp:.3f}')
            
        ax2_u.set_xlabel(r"Instrumental Magnitude ($m_{inst}$)", fontsize=12)
        ax2_u.set_ylabel(f"{CALIBRATION_SYSTEM} True Magnitude", fontsize=12)
        ax2_u.set_title("Calibration Quality (Used Only)", fontsize=14)
        ax2_u.legend(fontsize=12)
        ax2_u.grid(True, linestyle=':', alpha=0.7)
        ax2_u.text(0.05, 0.95, f"ZP Uncertainty: ±{master_zp_err:.3f} mag", transform=ax2_u.transAxes, fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        p_used = os.path.join(PLOTS_DIR, 'zero_point', f'{TARGET_NAME}_zp_calibration_used_only.png')
        fig_used.savefig(p_used, dpi=150, bbox_inches='tight')
        print(f"[Plot] Calibration Diagnostics (Used Only) → {p_used}")
        plt.close(fig_used)

    plt.close(fig)


def plot_target_confirmation(image_path, target_x, target_y, target_name, init_x=None, init_y=None, save=True):
    with fits.open(image_path) as hdul:
        clean_data = hdul[0].data.astype(float)
        
    zscale     = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9))
    for ax in (ax1, ax2):
        ax.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
        if init_x is not None and init_y is not None and (abs(init_x - target_x) > 0.3 or abs(init_y - target_y) > 0.3):
            ax.scatter(init_x, init_y, marker='+', color='red', s=400, lw=2, label='Initial GCN', alpha=0.7)
        ax.scatter(target_x, target_y, marker='o', facecolors='none', edgecolors='lime', s=250, lw=2, label='Target / Centroid')
        ax.scatter(target_x, target_y, marker='+', color='lime', s=100, lw=1.5)
        
    ax1.set_title(f"Full Image: {target_name} Position", fontsize=14)
    ax1.add_patch(patches.Circle((target_x, target_y), radius=100,
                                  edgecolor='red', facecolor='none', lw=2, linestyle='--'))
    ax2.set_title(f"Zoom: {target_name} Site", fontsize=14)
    ax2.add_patch(patches.Circle((target_x, target_y), radius=6,
                                  edgecolor='lime', facecolor='none', lw=1.5, linestyle='--'))
    zoom = 60
    ax2.set_xlim(target_x - zoom, target_x + zoom)
    ax2.set_ylim(target_y - zoom, target_y + zoom)
    ax2.grid(color='white', alpha=0.2, linestyle=':')
    ax2.legend(loc='upper right', framealpha=0.85)
    plt.tight_layout()
    if save:
        p = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_confirmation.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"[Plot] Target Confirmation → {p}")
    plt.close(fig)


def confirm_and_refine_target(
    image_path           = STACKED_IMAGE,
    target_ra            = TARGET_RA,
    target_dec           = TARGET_DEC,
    target_name          = TARGET_NAME,
    search_radius_arcsec = 5.0,
    cutout_size_arcsec   = 40.0,
    selected_candidate   = 1,
    ref_image            = ASTROMETRY_REF_IMAGE,
    plots_dir            = PLOTS_DIR,
    auto_update          = True,
    show_plot            = True,
    save_plot            = True,
):
    """
    Pre-confirmation and coordinate refinement for transient / GRB optical afterglow.

    1. Parses RA and Dec in either decimal degrees or sexagesimal HMS/DMS strings.
    2. Outputs direct clickable links to online archival sky surveys (Legacy Survey, Pan-STARRS, Aladin).
    3. Fetches pre-burst archival catalogue image from Pan-STARRS1 / Legacy Survey.
    4. Generates a 3-panel side-by-side comparison:
       - Panel 1: Your FITS File (Wide Field Context)
       - Panel 2: Online Catalogue (Pre-Burst Archival: Pan-STARRS1 / Legacy Survey)
       - Panel 3: Your FITS File (Zoomed Frame) with a VERY TRANSPARENT marker (alpha=0.3)
                 at the initial coordinate so underlying pixels are fully visible.
    5. Measures the sub-pixel centroid of candidate point sources and converts to refined WCS (RA, Dec).
    """
    parsed_ra, parsed_dec = parse_target_coords(target_ra, target_dec)
    if parsed_ra is None or parsed_dec is None:
        print("  [Pre-Check] ⚠️ No valid target coordinates provided (TARGET_RA / TARGET_DEC is None).")
        return None

    if not os.path.exists(image_path):
        print(f"  [Pre-Check] ❌ Image not found: {image_path}")
        return None

    with fits.open(image_path) as hdul:
        header = hdul[0].header
        data   = hdul[0].data.astype(float)

    wcs = get_wcs(header, ref_image)
    pix_scales = proj_plane_pixel_scales(wcs)
    pix_scale = float(pix_scales[0] * 3600.0)
    ny, nx = data.shape

    init_x, init_y = wcs.wcs_world2pix(parsed_ra, parsed_dec, 0)
    init_x, init_y = float(init_x), float(init_y)
    init_ra_hms, init_dec_dms = format_hms_dms(parsed_ra, parsed_dec)

    print("\n" + "╔" + "═"*66 + "╗")
    print(f"║{'TARGET PRE-CONFIRMATION & CENTROID REFINEMENT':^66}║")
    print(f"║  Target  : {target_name:<55}║")
    print(f"║  Initial : RA = {parsed_ra:.6f}°, Dec = {parsed_dec:+.6f}°{'':<21}║")
    print(f"║  Sexages : RA = {init_ra_hms}, Dec = {init_dec_dms}{'':<20}║")
    if str(target_ra) != f"{parsed_ra:.6f}" or str(target_dec) != f"{parsed_dec:+.6f}":
        print(f"║  Input   : RA = {str(target_ra):<20} Dec = {str(target_dec):<22}║")
    print(f"║  FITS Pix: X = {init_x:.2f}, Y = {init_y:.2f} (Scale: {pix_scale:.4f}\"/pix){'':<20}║")
    print("╚" + "═"*66 + "╝")

    # ── 1. Online Archival Sky Survey Links ────────────────────────────
    legacy_url = f"https://www.legacysurvey.org/viewer?ra={parsed_ra:.6f}&dec={parsed_dec:.6f}&layer=ls-dr10&zoom=16"
    ps1_url    = f"https://ps1images.stsci.edu/cgi-bin/ps1cutouts?pos={parsed_ra:.6f}+{parsed_dec:.6f}&filter=color"
    aladin_url = f"https://aladin.cds.unistra.fr/AladinLite/?target={parsed_ra:.6f}%20%2B{parsed_dec:.6f}&fov=0.03&survey=P%2FPanSTARRS%2FDR1%2Fcolor-r-i-z"

    print("\n  🌐 Direct Online Archival Check (Pre-explosion images):")
    print(f"     • Legacy Survey (DESI / PS1 / SDSS) : {legacy_url}")
    print(f"     • Pan-STARRS1 STScI Image Cutout    : {ps1_url}")
    print(f"     • CDS Aladin Lite Interactive View  : {aladin_url}")

    # ── 2. Local Candidate Detection in Search Area ───────────────────
    search_r_pix = search_radius_arcsec / pix_scale
    box_r = int(np.ceil(search_r_pix + 15))

    x0, x1 = max(0, int(round(init_x)) - box_r), min(nx, int(round(init_x)) + box_r + 1)
    y0, y1 = max(0, int(round(init_y)) - box_r), min(ny, int(round(init_y)) + box_r + 1)
    sub = data[y0:y1, x0:x1]

    _, med_bkg, std_bkg = sigma_clipped_stats(sub, sigma=3.0, maxiters=5)
    sub_s = sub - med_bkg

    # ── ROBUST CANDIDATE DETECTION & CENTROID REFINEMENT ────────────────
    # In pure 2D Gaussian background noise, extreme value statistics dictate that a 5" search box
    # contains dozens of random 2.0σ-2.5σ noise fluctuations.
    # We require a strict peak threshold of >= 3.5σ above the local background standard deviation
    # to prevent centroid refinement from locking onto noise ripples and creating artificial detections.
    CANDIDATE_SIGMA_THRESH = 3.5
    local_max = (sub_s == maximum_filter(sub_s, size=5)) & (sub_s >= CANDIDATE_SIGMA_THRESH * std_bkg)
    yy_loc, xx_loc = np.where(local_max)

    candidates = []
    for xi, yi in zip(xx_loc, yy_loc):
        xf = x0 + xi
        yf = y0 + yi
        d_px = np.hypot(xf - init_x, yf - init_y)
        if d_px <= search_r_pix:
            c_ra, c_dec = wcs.wcs_pix2world(xf, yf, 0)
            candidates.append({
                "x": float(xf), "y": float(yf),
                "peak_flux": float(sub_s[yi, xi]),
                "snr": float(sub_s[yi, xi] / std_bkg),
                "dist_pix": float(d_px),
                "dist_as": float(d_px * pix_scale),
                "ra": float(c_ra), "dec": float(c_dec)
            })

    # Prioritize candidates closest to the GCN position
    candidates.sort(key=lambda c: c["dist_pix"])

    # ── 3. Centroid Refinement ─────────────────────────────────────────
    detected = len(candidates) > 0
    if detected:
        cand_idx = max(1, min(selected_candidate, len(candidates))) - 1
        sel = candidates[cand_idx]
        px_c, py_c = sel["x"], sel["y"]

        # Sub-pixel centroid using 5x5 weighted box
        c_r = 2
        cx0, cx1 = max(0, int(round(px_c)) - c_r), min(nx, int(round(px_c)) + c_r + 1)
        cy0, cy1 = max(0, int(round(py_c)) - c_r), min(ny, int(round(py_c)) + c_r + 1)
        w_stamp = data[cy0:cy1, cx0:cx1] - med_bkg
        w_stamp[w_stamp < 0] = 0
        if w_stamp.sum() > 0:
            wy, wx = np.indices(w_stamp.shape)
            ref_x = float(cx0 + (wx * w_stamp).sum() / w_stamp.sum())
            ref_y = float(cy0 + (wy * w_stamp).sum() / w_stamp.sum())
        else:
            ref_x, ref_y = float(px_c), float(py_c)

        ref_ra, ref_dec = wcs.wcs_pix2world(ref_x, ref_y, 0)
        ref_ra, ref_dec = float(ref_ra), float(ref_dec)
        ref_ra_hms, ref_dec_dms = format_hms_dms(ref_ra, ref_dec)
        offset_as = float(SkyCoord(parsed_ra*u.deg, parsed_dec*u.deg).separation(SkyCoord(ref_ra*u.deg, ref_dec*u.deg)).arcsec)
        offset_px = float(np.hypot(ref_x - init_x, ref_y - init_y))

        print(f"\n  🔍 Detected {len(candidates)} candidate point source(s) >= {CANDIDATE_SIGMA_THRESH:.1f}σ within {search_radius_arcsec:.1f}\":")
        for i, c in enumerate(candidates):
            marker_str = "--> [SELECTED]" if i == cand_idx else "   "
            print(f"    {marker_str} #{i+1}: Pixel=({c['x']:.2f}, {c['y']:.2f})  "
                  f"Offset={c['dist_as']:.2f}\" ({c['dist_pix']:.2f}px)  "
                  f"S/N~{c['snr']:.1f}σ  RA={c['ra']:.6f}°, Dec={c['dec']:+.6f}°")

        print(f"\n  🎯 Refined Centroid (Candidate #{cand_idx+1}):")
        print(f"     Refined FITS Pixel : X = {ref_x:.2f}, Y = {ref_y:.2f}")
        print(f"     Refined WCS Coords : RA = {ref_ra:.6f}°, Dec = {ref_dec:+.6f}°")
        print(f"     Refined Sexagesimal: RA = {ref_ra_hms}, Dec = {ref_dec_dms}")
        print(f"     Astrometric Offset : {offset_as:.2f}\" ({offset_px:.2f} pixels)")
    else:
        print(f"\n  ⚠️ No point source found above {CANDIDATE_SIGMA_THRESH:.1f}σ within {search_radius_arcsec:.1f}\" of GCN position.")
        print("     Retaining initial coordinates for pipeline execution (preventing noise-hunting centroid drift).")
        ref_ra, ref_dec = parsed_ra, parsed_dec
        ref_ra_hms, ref_dec_dms = init_ra_hms, init_dec_dms
        ref_x, ref_y    = init_x, init_y
        offset_as       = 0.0
        offset_px       = 0.0

    # ── 4. 3-Panel Side-by-Side Comparison Plot ───────────────────────
    print("\n  📥 Fetching pre-burst archival catalogue image...")
    online_img = fetch_online_archival_cutout(parsed_ra, parsed_dec, cutout_size_arcsec, pix_scale, survey="ps1")

    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(data)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 7))

    # Panel 1: Your FITS File (Wide Context)
    cut_pix = int(round(cutout_size_arcsec / pix_scale / 2.0))
    wx0, wx1 = max(0, int(round(init_x)) - cut_pix), min(nx, int(round(init_x)) + cut_pix)
    wy0, wy1 = max(0, int(round(init_y)) - cut_pix), min(ny, int(round(init_y)) + cut_pix)

    ax1.imshow(data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax1.set_xlim(wx0, wx1)
    ax1.set_ylim(wy0, wy1)
    ax1.scatter([init_x], [init_y], marker="+", color="red", s=300, lw=2, label="Initial GCN")
    ax1.add_patch(patches.Circle((init_x, init_y), radius=search_r_pix,
                                 edgecolor="yellow", facecolor="none", lw=1.5, ls="--",
                                 label=f"Search ({search_radius_arcsec:.1f}\")"))
    ax1.set_title(f"1. Your FITS Image (Wide: {cutout_size_arcsec:.0f}\" × {cutout_size_arcsec:.0f}\")", fontsize=13)
    ax1.set_xlabel("FITS X (pixels)")
    ax1.set_ylabel("FITS Y (pixels)")
    ax1.legend(loc="upper right", framealpha=0.85)

    # Panel 2: Online Catalogue Archival Pre-burst
    if online_img is not None:
        ax2.imshow(online_img)
        w_on, h_on = online_img.size
        ax2.scatter([w_on / 2.0], [h_on / 2.0], marker="+", color="red", s=350, lw=2, alpha=0.85, label="Initial GCN Position")
        ax2.add_patch(patches.Circle((w_on / 2.0, h_on / 2.0), radius=(search_radius_arcsec / pix_scale),
                                     edgecolor="yellow", facecolor="none", lw=1.5, ls="--",
                                     label=f"Search ({search_radius_arcsec:.1f}\")"))
        ax2.set_title("2. Online Catalogue (Pre-Burst: Pan-STARRS1)", fontsize=13)
        ax2.set_xlabel("Sky Field (North Up, East Left)")
        ax2.legend(loc="upper right", framealpha=0.85)
        ax2.set_xticks([])
        ax2.set_yticks([])
    else:
        ax2.text(0.5, 0.5, "Archival Catalogue Image\n(Check links printed in log)",
                 ha="center", va="center", color="gray", fontsize=12, transform=ax2.transAxes)
        ax2.set_title("2. Online Catalogue (Offline)", fontsize=13)
        ax2.set_xticks([])
        ax2.set_yticks([])

    # Panel 3: Your FITS File (Zoomed Site with VERY TRANSPARENT marker at initial coord)
    zoom_arcsec = max(12.0, search_radius_arcsec * 2.5)
    zoom_pix = int(round(zoom_arcsec / pix_scale / 2.0))
    zx0, zx1 = max(0, int(round(init_x)) - zoom_pix), min(nx, int(round(init_x)) + zoom_pix)
    zy0, zy1 = max(0, int(round(init_y)) - zoom_pix), min(ny, int(round(init_y)) + zoom_pix)

    ax3.imshow(data, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax3.set_xlim(zx0, zx1)
    ax3.set_ylim(zy0, zy1)

    # Very transparent markers for initial position (alpha=0.25 - 0.30)
    ax3.scatter([init_x], [init_y], marker="+", color="red", s=400, lw=1.5, alpha=0.30,
                label="Initial GCN (Transparent Reticle, α=0.3)")
    ax3.add_patch(patches.Circle((init_x, init_y), radius=search_r_pix,
                                 edgecolor="yellow", facecolor="none", lw=1.2, ls="--", alpha=0.35,
                                 label=f"Search Area ({search_radius_arcsec:.1f}\")"))
    ax3.add_patch(patches.Circle((init_x, init_y), radius=2.5,
                                 edgecolor="red", facecolor="none", lw=1.0, ls=":", alpha=0.25))

    for i, c in enumerate(candidates):
        is_sel = (detected and i == cand_idx)
        col = "cyan" if is_sel else "lime"
        s_sz = 260 if is_sel else 180
        ax3.scatter([c["x"]], [c["y"]], marker="o", facecolors="none", edgecolors=col, s=s_sz, lw=2, alpha=0.85)
        ax3.scatter([c["x"]], [c["y"]], marker="x", color=col, s=70, lw=1.5, alpha=0.85)
        lbl_text = f"#{i+1} ({c['dist_as']:.1f}\")"
        ax3.text(c["x"] + 1.2, c["y"] + 1.2, lbl_text, color=col, fontsize=11, fontweight="bold", alpha=0.9)

    if detected:
        ax3.scatter([ref_x], [ref_y], marker="*", color="yellow", s=180, alpha=0.9, label=f"Refined Centroid (#{cand_idx+1})")
        ax3.set_title(f"3. Your FITS Zoom (Refined Offset = {offset_as:.2f}\" / {offset_px:.2f}px)", fontsize=13)
    else:
        ax3.set_title(f"3. Your FITS Zoom Site", fontsize=13)

    ax3.set_xlabel("FITS X (pixels)")
    ax3.set_ylabel("FITS Y (pixels)")
    ax3.grid(color="white", alpha=0.20, ls=":")
    ax3.legend(loc="upper right", framealpha=0.85)
    plt.tight_layout()

    if save_plot:
        plot_dir = os.path.join(plots_dir, 'photometry')
        Path(plot_dir).mkdir(parents=True, exist_ok=True)
        p = os.path.join(plot_dir, f"{target_name}_pre_confirmation.png")
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"\n  [Plot] Target 3-Panel Pre-Confirmation Saved → {p}")

    if show_plot:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)

    print("═"*68 + "\n")
    return {
        "detected"       : detected,
        "init_ra"        : parsed_ra,
        "init_dec"       : parsed_dec,
        "init_ra_hms"    : init_ra_hms,
        "init_dec_dms"   : init_dec_dms,
        "init_x"         : init_x,
        "init_y"         : init_y,
        "refined_ra"     : ref_ra,
        "refined_dec"    : ref_dec,
        "refined_ra_hms" : ref_ra_hms,
        "refined_dec_dms": ref_dec_dms,
        "refined_x"      : ref_x,
        "refined_y"      : ref_y,
        "offset_arcsec"  : offset_as,
        "offset_pix"     : offset_px,
        "candidates"     : candidates,
        "online_img"     : online_img,
        "urls"           : {"legacy_survey": legacy_url, "panstarrs": ps1_url, "aladin": aladin_url}
    }


def plot_source_detections(image_path, coo_file, target_name, save=True):
    if not os.path.exists(coo_file):
        return
        
    x_coords, y_coords = [], []
    with open(coo_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or not line[0].isdigit(): continue
            parts = line.split()
            if len(parts) >= 3:
                try:
                    x_coords.append(float(parts[1]))
                    y_coords.append(float(parts[2]))
                except ValueError:
                    continue
                
    if len(x_coords) == 0:
        return
        
    with fits.open(image_path) as hdul:
        clean_data = hdul[0].data.astype(float)
        
    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)
    
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
    ax.scatter(x_coords, y_coords, marker='o', facecolors='none', edgecolors='cyan', s=50, lw=1)
    
    ax.set_title(f"Source Detections ({len(x_coords)} sources)", fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    if save:
        p = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_source_detections.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"[Plot] Source Detections → {p}")
    plt.close(fig)

def plot_all_stars_magnitudes(image_path, cal_table, target_name, save=True):
    if cal_table is None or len(cal_table) == 0:
        return
        
    with fits.open(image_path) as hdul:
        clean_data = hdul[0].data.astype(float)
        
    zscale = ZScaleInterval()
    vmin, vmax = zscale.get_limits(clean_data)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(clean_data, cmap='gray', origin='lower', vmin=vmin, vmax=vmax)
    
    valid = ~np.isnan(cal_table['CAL_MAG'])
    for row in cal_table[valid]:
        x = row['XCENTER']
        y = row['YCENTER']
        mag = row['CAL_MAG']
        
        ax.add_patch(patches.Circle((x, y), radius=10, edgecolor='yellow', facecolor='none', lw=1.5))
        ax.text(x + 12, y + 12, f"{mag:.2f}", color='yellow', fontsize=9, fontweight='bold')
        
    ax.set_title(f"All Stars Calibrated Magnitudes ({np.sum(valid)} stars)", fontsize=14)
    ax.axis('off')
    plt.tight_layout()
    if save:
        p = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_all_stars_mags.png')
        fig.savefig(p, dpi=150, bbox_inches='tight')
        print(f"[Plot] All Stars Magnitudes → {p}")
    plt.close(fig)


# ============================================================
# CELL 18.5 : COMPREHENSIVE PIPELINE LOG
# ============================================================

def write_comprehensive_log(final_results, pipeline_mode, image_path=STACKED_IMAGE, target_ra=TARGET_RA, target_dec=TARGET_DEC):
    import datetime

    log_path = os.path.join(PLOTS_DIR, f"{TARGET_NAME}_pipeline.log")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    fwhm    = final_results.get('fwhm', np.nan)
    sky     = final_results.get('sky', np.nan)
    std_sky = final_results.get('std_sky', np.nan)
    als_table = final_results.get('als_table')
    num_sources = len(als_table) if als_table is not None else 0

    zp      = final_results.get('zp', np.nan)
    zp_err  = final_results.get('zp_err', np.nan)
    zp_table = final_results.get('zp_table')

    detected = final_results.get('detected', False)
    cal_mag  = final_results.get('cal_mag', np.nan)
    cal_mag_err = final_results.get('cal_mag_err', np.nan)
    inst_mag = final_results.get('inst_mag', np.nan)
    inst_merr = final_results.get('inst_merr', np.nan)
    chi = final_results.get('chi', np.nan)
    sharp = final_results.get('sharp', np.nan)

    detect_type = final_results.get('detect_type', 'None')
    sigma_th = final_results.get('sigma_th', np.nan)
    pixel_x = final_results.get('pixel_x', np.nan)
    pixel_y = final_results.get('pixel_y', np.nan)
    ap_raw = final_results.get('ap_raw')
    als_raw = final_results.get('als_raw')

    with open(log_path, 'a') as f:
        f.write("==================================================\n")
        f.write(f" PIPELINE RUN: {TARGET_NAME} @ {timestamp}\n")
        f.write("==================================================\n")
        _sci_mode_log = str(final_results.get('science_mode') or globals().get('SCIENCE_MODE', 'grb'))
        f.write(f"Run Mode    : DAOPHOT II ({pipeline_mode.upper()})\n")
        f.write(f"Science Mode: {_sci_mode_log}\n")
        f.write(f"Input file  : {image_path}\n")
        _cat_meta = zp_table.meta.get('catalog_used') if (zp_table is not None and hasattr(zp_table, 'meta')) else None
        _viz_meta = zp_table.meta.get('vizier_server') if (zp_table is not None and hasattr(zp_table, 'meta')) else None
        _viz_meta = _viz_meta or globals().get('_LAST_VIZIER_SERVER')
        _cal_str = str(_cat_meta) if _cat_meta else f"{CALIBRATION_SYSTEM} ({VIZIER_CATALOG_ID})"
        if _viz_meta:
            _cal_str = f"{_cal_str} | VizieR: {_viz_meta}"
        f.write(f"Calibration : {_cal_str}\n")
        
        with fits.open(image_path, ignore_missing_simple=True) as hdul:
            hdul.verify('fix')
            orig_header = hdul[0].header
        raw_date_obs = orig_header.get('DATE-OBS') or orig_header.get('DATE') or 'UNKNOWN'
        date_obs_str = str(raw_date_obs).strip()
        t_obs_jd = np.nan
        t0_jd = np.nan
        delta_t_days = np.nan

        try:
            t0_jd = parse_trigger_time(GRB_T0_JD, orig_header)
        except Exception as e:
            print(f"⚠️ Could not parse T0: {e}")

        if date_obs_str != 'UNKNOWN':
            date_obs_clean = date_obs_str.replace('"T"', 'T')
            for fmt in ['isot', 'iso', None]:
                try:
                    s = date_obs_clean if fmt != 'isot' else date_obs_clean.replace(' ', 'T')
                    t_obs = Time(s, format=fmt, scale='utc')
                    t_obs_jd = float(t_obs.jd)
                    break
                except Exception:
                    continue

        if np.isfinite(t_obs_jd) and np.isfinite(t0_jd):
            delta_t_days = t_obs_jd - t0_jd

        f.write(f"DATE-OBS    : {date_obs_str}\n")
        f.write(f"Obs JD      : {t_obs_jd:.4f}\n" if np.isfinite(t_obs_jd) else "Obs JD      : N/A\n")
        if np.isfinite(t0_jd):
            try:
                t0_iso = Time(t0_jd, format='jd', scale='utc').iso
                f.write(f"Trigger T_0 : {t0_jd:.4f} ({t0_iso} UT)\n")
            except Exception:
                f.write(f"Trigger T_0 : {t0_jd:.4f}\n")
            if np.isfinite(delta_t_days):
                f.write(f"T - T_0     : {delta_t_days:.4f} days ({delta_t_days * 24.0:.2f} hours)\n")
            else:
                f.write(f"T - T_0     : N/A\n")
        else:
            f.write(f"Trigger T_0 : N/A\n")
            f.write(f"T - T_0     : N/A\n")
        det_p = resolve_detector_params(orig_header)
        n_eff_log = int(det_p.get('n_combine', 1))
        eff_tag = "1:1" if n_eff_log == 1 else f"N={n_eff_log}, {det_p.get('combine', 'average')}"
        f.write(f"CCD Gain    : {det_p['gain']:.2f} e⁻/ADU ({det_p['gain_source']})\n")
        f.write(f"CCD ReadN   : {det_p['readnoise']:.2f} e⁻ ({det_p['rn_source']})\n")
        f.write(f"Effective GAIN: {det_p['eff_gain']:.2f} e⁻/ADU ({eff_tag})\n")
        f.write(f"Effective ReadN: {det_p['eff_rn']:.2f} e⁻ ({eff_tag})\n\n")

        with fits.open(image_path) as hdul:
            wcs = get_wcs(hdul[0].header, ASTROMETRY_REF_IMAGE)
        pixel_scale_degrees = proj_plane_pixel_scales(wcs)[0]
        pixel_scale_arcsec = pixel_scale_degrees * 3600
        f.write(f"Pixel Scale : {pixel_scale_arcsec:.3f} arcsec/pix\n")
        parsed_log_ra, parsed_log_dec = parse_target_coords(target_ra, target_dec)
        if parsed_log_ra is not None and parsed_log_dec is not None:
            hms_log_ra, dms_log_dec = format_hms_dms(parsed_log_ra, parsed_log_dec)
            f.write(f"GRB Target (GCN)  : RA={parsed_log_ra:.6f}°, Dec={parsed_log_dec:+.6f}° ({hms_log_ra}, {dms_log_dec})\n")
            if str(target_ra) != f"{parsed_log_ra:.6f}" or str(target_dec) != f"{parsed_log_dec:+.6f}":
                f.write(f"Input Target Coords: RA={target_ra}, Dec={target_dec}\n")
        else:
            f.write("Target Coords     : None (Galaxy / blind field reduction)\n")
        
        pos_sum = final_results.get('positions_summary')
        if pos_sum:
            p_init = pos_sum.get('initial')
            p_ref  = pos_sum.get('refined')
            p_mat  = pos_sum.get('matched')
            if p_init and p_init.get('ra_deg') is not None and np.isfinite(p_init.get('ra_deg', np.nan)):
                f.write(f"Exact Initial Pos : RA={p_init['ra_deg']:.6f}°, Dec={p_init['dec_deg']:+.6f}° ({p_init['ra_hms']}, {p_init['dec_dms']}) [X={p_init['pixel_x']:.2f}, Y={p_init['pixel_y']:.2f}]\n")
            if p_ref and p_ref.get('ra_deg') is not None and np.isfinite(p_ref.get('ra_deg', np.nan)):
                f.write(f"Refined Centroid  : RA={p_ref['ra_deg']:.6f}°, Dec={p_ref['dec_deg']:+.6f}° ({p_ref['ra_hms']}, {p_ref['dec_dms']}) [X={p_ref['pixel_x']:.2f}, Y={p_ref['pixel_y']:.2f}, Δ={p_ref['offset_arcsec']:.2f}\"]\n")
            if p_mat and p_mat.get('detected') and p_mat.get('ra_deg') is not None and np.isfinite(p_mat.get('ra_deg', np.nan)):
                f.write(f"Matched ALLSTAR   : RA={p_mat['ra_deg']:.6f}°, Dec={p_mat['dec_deg']:+.6f}° ({p_mat['ra_hms']}, {p_mat['dec_dms']}) [X={p_mat['pixel_x']:.2f}, Y={p_mat['pixel_y']:.2f}, ID#{p_mat['id']}, Δ={p_mat['offset_init_arcsec']:.2f}\"]\n")
        elif pixel_x is not None and np.isfinite(pixel_x):
            recentered_ra, recentered_dec = wcs.pixel_to_world_values(pixel_x, pixel_y)
            recentered_hms, recentered_dms = format_hms_dms(recentered_ra, recentered_dec)
            f.write(f"Recentered        : RA={float(recentered_ra):.6f}°, Dec={float(recentered_dec):+.6f}° ({recentered_hms}, {recentered_dms}) [X={pixel_x:.2f}, Y={pixel_y:.2f}]\n")
        f.write("\n")

        f.write("--- IMAGE QUALITY SUMMARY ---\n")
        f.write(f"FWHM        : {fwhm:.2f} px\n")
        f.write(f"Sky mean    : {sky:.2f}\n")
        f.write(f"Sky std     : {std_sky:.2f}\n")
        f.write(f"Num sources : {num_sources}\n\n")

        f.write("--- ZERO POINT CALIBRATION ---\n")
        f.write(f"Zero Point  : {zp:.3f} ± {zp_err:.3f}\n")
        
        if zp_table is not None:
            has_auto = 'auto_reject' in zp_table.colnames
            has_manual = 'manual_reject' in zp_table.colnames
            has_chi = 'chi' in zp_table.colnames

            f.write("\nCalibration Stars (All Matched):\n")
            f.write(f"{'#':<4} | {'m_inst':<10} | {'m_ref(cat)':<12} | "
                    f"{'ZP_star':<10} | {'ΔZP':<8} |")
            if has_chi:
                f.write(f" {'CHI':<6} | {'SHARP':<7} | {'MERR':<6} |")
            f.write(f" {'Status'}\n")
            f.write("-" * 105 + "\n")
            
            for i, row in enumerate(zp_table):
                zp_star = row['zp_star']
                delta_zp = zp_star - zp  # per-star ZP minus master ZP
                
                status = 'USED'
                if has_auto and row['auto_reject']:
                    status = f"AUTO-REJ ({row['auto_reject']})"
                elif has_manual and row['manual_reject']:
                    status = 'MANUAL-REJ'
                elif row['clipped']:
                    status = 'SIGMA-CLIP'
                
                f.write(f"{i+1:<4} | {row['m_inst']:<10.3f} | {row['m_ref']:<12.3f} | "
                        f"{zp_star:<10.4f} | {delta_zp:+.4f} |")
                if has_chi:
                    f.write(f" {row['chi']:<6.2f} | {row['sharp']:<+7.3f} | {row['merr']:<6.3f} |")
                f.write(f" {status}\n")

            f.write("\n" + format_used_zp_stars_table(zp_table, zp, zp_err, wcs=wcs))
            
            f.write(f"\n  Master ZP = {zp:.4f} ± {zp_err:.4f}\n")
            _ct_fit = zp_table.meta.get('color_term_fit') if hasattr(zp_table, 'meta') else None
            if isinstance(_ct_fit, dict) and np.isfinite(_ct_fit.get('zp_const', np.nan)):
                _cname = _ct_fit.get('color_name') or 'color'
                _cmed = _ct_fit.get('color_med', np.nan)
                _cmed_s = f"{_cmed:.3f}" if np.isfinite(_cmed) else "N/A"
                f.write(
                    f"  ZP_const  = {_ct_fit['zp_const']:.4f} ± {_ct_fit['zp_const_err']:.4f} | "
                    f"ZP_cterm = {_ct_fit['zp_ref']:.4f} + ({_ct_fit['color_term']:+.4f})*({_cname}-{_cmed_s}) "
                    f"(applied={bool(_ct_fit.get('used_color_term', False))}, N={_ct_fit.get('n_inliers', 0)}, "
                    f"gate={_ct_fit.get('gate_reason', 'N/A')})\n"
                )
                f.write(
                    f"  ZP_sys_floor = {_ct_fit.get('sys_floor', 0.001):.4f} | "
                    f"Unknown-color sys = ±{_ct_fit.get('unknown_color_sys_err', 0.0):.4f}\n"
                )
            f.write(f"  ΔZP = per-star ZP − Master ZP (scatter indicates calibration quality)\n")
        f.write("\n")

        f.write("--- PHOTOMETRY RESULTS ---\n")
        pos_sum = final_results.get('positions_summary')
        if target_ra is not None and target_dec is not None:
            if pos_sum:
                _zpt = final_results.get('zp_table')
                _cat_lbl = _zpt.meta.get('catalog_used') if (_zpt is not None and hasattr(_zpt, 'meta')) else None
                f.write(format_positions_summary_text(pos_sum, TARGET_NAME, FILTER_BAND, zp, zp_err, sigma_th, catalog_name=_cat_lbl) + "\n\n")
            elif detected and not np.isnan(cal_mag):
                f.write("Result      : DETECTED\n")
                f.write(f"Detect Type : {detect_type}\n")
                f.write(f"Sigma Thresh: {sigma_th}\n")
                f.write(f"FINAL MAG   : {cal_mag:.3f} ± {cal_mag_err:.3f} mag ({FILTER_BAND}-band)\n")
                f.write(f"Instrumental: {inst_mag:.3f} ± {inst_merr:.3f}\n")
                f.write(f"CHI / SHARP : {chi:.2f} / {sharp:.3f}\n")
            else:
                f.write("Result      : NON-DETECTION (Target not recovered by DAOPHOT)\n")

            if ap_raw:
                f.write("  --- Raw .ap row data ---\n")
                f.write(f"{ap_raw}\n\n")
            if als_raw:
                f.write("  --- Raw .als row data ---\n")
                f.write(f"{als_raw}\n\n")
        else:
            f.write(f"Result      : ALL STARS PROCESSED\n")
            f.write(f"See {TARGET_NAME}_filtered_stars_mags.png for visual magnitudes.\n")
            cal_table_all = final_results.get('all_sources_calibrated')
            cal_table_filt = final_results.get('filtered_stars_calibrated')
            if cal_table_all is not None:
                valid_all = ~np.isnan(cal_table_all['CAL_MAG'])
                f.write(f"Total sources (unfiltered): {np.sum(valid_all)}\n")
            if cal_table_filt is not None:
                valid_filt = ~np.isnan(cal_table_filt['CAL_MAG'])
                f.write(f"Total clean stars (filtered): {np.sum(valid_filt)}\n")

        # Additive per-mode summary block (never removes any existing lines above)
        _artifacts = final_results.get('artifacts') or {}
        _ug = final_results.get('unresolved_galaxy')
        if _sci_mode_log == 'unresolved_galaxy' and isinstance(_ug, dict):
            f.write(f"\n--- MODE SUMMARY: UNRESOLVED GALAXY ({FILTER_BAND}-band) ---\n")
            _km = _ug.get('primary_kron_cal_mag')
            _ke = _ug.get('primary_kron_cal_err')
            _cm = _ug.get('cog_cal_mag')
            _ce = _ug.get('cog_cal_err')
            _pm = _ug.get('psf_cal_mag')
            _ext = _ug.get('extendedness_psf_minus_kron')
            if _km is not None and np.isfinite(_km):
                f.write(
                    f"Primary Kron Mag ({FILTER_BAND}) : {_km:.3f} ± {_ke:.3f}  "
                    f"(a={_ug.get('kron_a_px', np.nan):.2f}px, b={_ug.get('kron_b_px', np.nan):.2f}px, "
                    f"r1={_ug.get('kron_r_first_moment_px', np.nan):.2f}px)\n"
                )
            if _cm is not None and np.isfinite(_cm):
                f.write(f"CoG Asymptotic ({FILTER_BAND})   : {_cm:.3f} ± {_ce:.3f}\n")
            if _pm is not None and np.isfinite(_pm):
                _ext_s = f"{_ext:+.3f}" if (_ext is not None and np.isfinite(_ext)) else "N/A"
                f.write(f"PSF Diagnostic ({FILTER_BAND})   : {_pm:.3f}  |  Extendedness (m_psf - m_kron) = {_ext_s}\n")
            if _ug.get('zp_ap') is not None and np.isfinite(_ug.get('zp_ap', np.nan)):
                f.write(
                    f"Aperture ZP (ZP_ap)  : {_ug['zp_ap']:.4f} ± {_ug.get('zp_ap_err', np.nan):.4f}  "
                    f"(N={_ug.get('n_zp_ap_stars', 0)} stars)\n"
                )
            f.write(
                f"Local Sky ({_ug.get('sky_method', 'plane')})      : "
                f"grad={_ug.get('sky_grad_adu_per_px', 0.0):.3f} ADU/px, "
                f"core_SNR={_ug.get('core_snr', 0.0):.1f}, flags={_ug.get('flags', [])}\n"
            )
            for _ug_w in (_ug.get('warnings') or []):
                f.write(f"Warning              : {_ug_w}\n")
            f.write(f"PSF Fit Quality      : CHI = {chi:.3f}, SHARP = {sharp:+.3f}\n")
            f.write(
                f"SUBSTAR Neighbor Sub : {_ug.get('substar_used', False)}  "
                f"(excluded target-zone IDs: {_ug.get('substar_excluded_ids', [])})\n"
            )
        elif _sci_mode_log == 'grb':
            f.write(f"\n--- MODE SUMMARY: GRB / TRANSIENT ({FILTER_BAND}-band) ---\n")
            f.write(f"Adopt Refined Coords : {bool(globals().get('ADOPT_REFINED_COORDS', False))}\n")
            f.write(f"Detect Type          : {detect_type}\n")
            f.write(f"PSF Fit Quality      : CHI = {chi:.3f}, SHARP = {sharp:+.3f}\n")
        elif _sci_mode_log == 'resolved_galaxy':
            f.write(f"\n--- MODE SUMMARY: RESOLVED GALAXY ({FILTER_BAND}-band) ---\n")
            f.write(
                f"Galaxy Seg Mask      : enable={bool(globals().get('GALAXY_SEGMENTATION_ENABLE', False))}, "
                f"nsigma={globals().get('GALAXY_SEG_NSIGMA', 'N/A')}, "
                f"min_area={globals().get('GALAXY_SEG_MIN_AREA', 'N/A')}, "
                f"dilate={globals().get('GALAXY_SEG_DILATE_PIX', 'N/A')}\n"
            )
            f.write(f"Variable PSF Order   : {globals().get('VARIABLE_PSF', 0)}\n")
        else:
            f.write(f"\n--- MODE SUMMARY: {_sci_mode_log.upper()} ({FILTER_BAND}-band) ---\n")
            f.write(f"PSF Fit Quality      : CHI = {chi:.3f}, SHARP = {sharp:+.3f}\n")

        _vpsf = final_results.get('virtual_psf')
        if isinstance(_vpsf, dict):
            _vf = _vpsf.get('flux', np.nan)
            _vfe = _vpsf.get('flux_err', np.nan)
            _vsnr = _vpsf.get('snr', np.nan)
            _vm = _vpsf.get('m_cal', np.nan)
            _vme = _vpsf.get('m_cal_err', np.nan)
            _vul3 = _vpsf.get('ul_3sig_cal', np.nan)
            _vul5 = _vpsf.get('ul_5sig_cal', np.nan)
            _vns = _vpsf.get('n_sky_sites_used', 0)
            _vdm = _vpsf.get('dm_vpsf', 0.0)
            _vm_str = f"{_vm:.3f} ± {_vme:.3f}" if (np.isfinite(_vm) and np.isfinite(_vme)) else "N/A"
            _vul3_s = f"{_vul3:.3f}" if np.isfinite(_vul3) else "N/A"
            _vul5_s = f"{_vul5:.3f}" if np.isfinite(_vul5) else "N/A"
            f.write(
                f"Virtual-PSF Forced   : flux={_vf:+.2f} ± {_vfe:.2f} ADU (SNR={_vsnr:+.2f}σ), "
                f"mag={_vm_str}, dm_vpsf={_vdm:+.4f}\n"
            )
            f.write(
                f"Empirical Blank-Sky UL: 3σ > {_vul3_s}, 5σ > {_vul5_s} "
                f"(N_sites={_vns}, method={_vpsf.get('ul_method', 'N/A')})\n"
            )

        _rel_res = final_results.get('reliability')
        if isinstance(_rel_res, dict) and _rel_res.get('verdict'):
            f.write(f"Reliability Verdict  : {_rel_res['verdict']}\n")
            f.write(f"Recommended Action   : {_rel_res.get('recommended_result', '')}\n")

        if _artifacts:
            f.write("Artifacts:\n")
            for _ak, _av in _artifacts.items():
                if _av:
                    f.write(f"  {_ak:<24}: {_av}\n")

        f.write("==================================================\n")

    print(f"\n[Save] Comprehensive Log → {os.path.abspath(log_path)}")


# ============================================================
# CELL 19 : MAIN ORCHESTRATOR
# ============================================================


def extract_raw_target_data(file_path, target_id):
    """
    Extracts header line, column names, and raw data lines for a target_id 
    from a DAOPHOT output file (.ap or .als).
    """
    import os
    if not file_path or not os.path.exists(file_path):
        return None
        
    with open(file_path, "r") as f:
        lines = f.readlines()
        
    if len(lines) < 3:
        return None
        
    header_str = lines[0].rstrip() + "\n" + lines[1].rstrip()
    
    try:
        nl = int(lines[1].split()[0])
    except:
        nl = 1
    
    data_str = ""
    for i in range(2, len(lines)):
        tokens = lines[i].split()
        if tokens:
            try:
                line_id = int(tokens[0])
                if line_id == target_id:
                    for j in range(nl):
                        if i + j < len(lines):
                            data_str += lines[i+j].rstrip() + "\n"
                    break
            except ValueError:
                pass
                
    if data_str:
        return f"{header_str}\n{data_str.rstrip()}"
    return None

def run_daophot_photometry(
    image_path            = STACKED_IMAGE,
    target_ra             = TARGET_RA,
    target_dec            = TARGET_DEC,
    target_name           = TARGET_NAME,
    filter_band           = FILTER_BAND,
    force_coords          = FORCE_COORDS,
    fwhm_override         = None,
    sky_override          = None,
    std_sky_override      = None,
    pipeline_mode         = PIPELINE_MODE,
    refine_target_coords  = False,
    initial_target_coords = None,
    refined_target_coords = None,
):
    """
    Run the full standalone DAOPHOT II pipeline.

    Parameters
    ----------
    image_path            : WCS-solved stacked FITS (absolute or relative path)
    target_ra/dec         : target celestial coordinates (degrees or sexagesimal HMS/DMS)
    target_name           : used in filenames and plot titles
    filter_band           : photometric band  ('r', 'V', 'B', …)
    force_coords          : (ra, dec) tuple or None — enable forced photometry
    fwhm_override         : pass your photutil FWHM to skip D0
    sky_override          : pass your photutil sky mode to skip D0
    std_sky_override      : pass your photutil sky std to skip D0
    refine_target_coords  : boolean — refine target position via centroid search before DAOPHOT
    initial_target_coords : (ra, dec) tuple of original GCN / user coordinates
    refined_target_coords : (ra, dec) tuple of pre-refined centroid coordinates

    Returns
    -------
    dict with: detected, cal_mag, cal_mag_err, zp, zp_err,
               als_table, target_info, fwhm, sky, std_sky, positions_summary
    """
    print("\n" + "╔" + "═"*58 + "╗")
    print(f"║{'DAOPHOT II  (standalone)  PIPELINE':^58}║")
    print(f"║  Target  : {target_name:<46}║")
    print(f"║  Image   : {os.path.basename(image_path):<46}║")
    print(f"║  Filter  : {filter_band:<46}║")
    print("╚" + "═"*58 + "╝")

    # ── Setup ──────────────────────────────────────────────────────────
    setup_dirs()
    copy_opt_files_to_workdir(OPT_TEMPLATE_DIR)
    image_work = copy_image_to_workdir(image_path)
    stem       = get_stem(image_work)
    image_bn   = os.path.basename(image_work)   # basename used by DAOPHOT

    clean_previous_run(stem)

    with fits.open(image_work) as hdul:
        header          = hdul[0].header
        image_shape     = hdul[0].data.shape
        clean_fits_data = hdul[0].data.astype(float)
    wcs = get_wcs(header, ASTROMETRY_REF_IMAGE)

    # ── Parse Initial & Refined Target Coordinates ───────────────────────
    init_ra, init_dec = parse_target_coords(target_ra, target_dec)
    if initial_target_coords is not None:
        init_ra, init_dec = parse_target_coords(*initial_target_coords)

    init_x, init_y = np.nan, np.nan
    init_ra_hms, init_dec_dms = "N/A", "N/A"
    if init_ra is not None and init_dec is not None:
        init_x, init_y = wcs.wcs_world2pix(init_ra, init_dec, 0)
        init_x, init_y = float(init_x), float(init_y)
        init_ra_hms, init_dec_dms = format_hms_dms(init_ra, init_dec)

    ref_ra, ref_dec = init_ra, init_dec
    ref_x, ref_y = init_x, init_y
    ref_ra_hms, ref_dec_dms = init_ra_hms, init_dec_dms
    ref_offset_as = 0.0
    ref_offset_px = 0.0

    if refined_target_coords is not None:
        ref_ra, ref_dec = parse_target_coords(*refined_target_coords)
        if ref_ra is not None and ref_dec is not None:
            ref_x, ref_y = wcs.wcs_world2pix(ref_ra, ref_dec, 0)
            ref_x, ref_y = float(ref_x), float(ref_y)
            ref_ra_hms, ref_dec_dms = format_hms_dms(ref_ra, ref_dec)
            if np.isfinite(init_x) and np.isfinite(ref_x):
                ref_offset_px = float(np.hypot(ref_x - init_x, ref_y - init_y))
                ref_offset_as = float(SkyCoord(init_ra*u.deg, init_dec*u.deg).separation(SkyCoord(ref_ra*u.deg, ref_dec*u.deg)).arcsec)
    elif init_ra is not None and init_dec is not None:
        ref_check = confirm_and_refine_target(
            image_path           = image_path,
            target_ra            = init_ra,
            target_dec           = init_dec,
            target_name          = target_name,
            ref_image            = ASTROMETRY_REF_IMAGE,
            plots_dir            = PLOTS_DIR,
            show_plot            = False,
            save_plot            = True,
        )
        if ref_check and ref_check.get('detected'):
            ref_ra        = ref_check['refined_ra']
            ref_dec       = ref_check['refined_dec']
            ref_x         = ref_check['refined_x']
            ref_y         = ref_check['refined_y']
            ref_offset_as = ref_check['offset_arcsec']
            ref_offset_px = ref_check['offset_pix']
            ref_ra_hms, ref_dec_dms = format_hms_dms(ref_ra, ref_dec)

    _adopt_ref = bool(globals().get('ADOPT_REFINED_COORDS', False) or refine_target_coords)
    search_ra, search_dec = _pp_select_target_search_coords(
        init_ra, init_dec, ref_ra, ref_dec, adopt_refined_coords=_adopt_ref
    )
    if not _adopt_ref and init_ra is not None and (ref_ra != init_ra or ref_dec != init_dec):
        print(f"  [Target Lock] ADOPT_REFINED_COORDS=False → keeping exact initial coords (offset to nearest peak was {ref_offset_as:.2f}\")")

    # ── D0 : FWHM & sky ────────────────────────────────────────────────
    if fwhm_override is not None:
        fwhm    = fwhm_override
        sky     = sky_override     if sky_override     is not None else 0.0
        std_sky = std_sky_override if std_sky_override is not None else 1.0
        print(f"\n  D0: Using supplied FWHM={fwhm:.2f}  "
              f"sky={sky:.2f}  std={std_sky:.2f}")
    else:
        fwhm, sky, std_sky, _, _ = measure_fwhm_and_sky(image_work)

    # Update DAOPHOT.OPT, ALLSTAR.OPT, and PHOTO.OPT with the measured FWHM
    update_daophot_opt(fwhm, std_sky=std_sky, header=header)
    update_allstar_opt(fwhm)
    update_photo_opt(fwhm)

    # ── D1 : FIND ──────────────────────────────────────────────────────
    coo_file, n_sources = run_find(image_bn, fwhm, header=header)

    # ── D2 : PHOT ──────────────────────────────────────────────────────
    ap_file = run_phot(image_bn)

    # ── D3 : PICK (robust Gaia + stellar locus) ────────────────────────
    lst_file, n_psf = run_pick(image_bn, fwhm, wcs=wcs)

    # ── D4 : PSF (iterative + outlier pruning) ─────────────────────────
    psf_file = run_psf_iterative(image_bn)

    # ── D5 : ALLSTAR (full frame) ──────────────────────────────────────
    als_file, sub_image, als_table = run_allstar_full(image_bn)

    # ── D7 : Target lookup (Initial) ───────────────────────────────────
    target_info = None
    if search_ra is not None and search_dec is not None:
        target_info = lookup_target_in_als(
            als_table, wcs, search_ra, search_dec
        )
        if not target_info['detected'] and (search_ra != init_ra or search_dec != init_dec):
            info_init = lookup_target_in_als(als_table, wcs, init_ra, init_dec)
            if info_init['detected']:
                target_info = info_init

    # ── D6 : Forced photometry (Fallback) ─────────────────────────────
    final_als_table = als_table
    is_forced = False

    if search_ra is not None and search_dec is not None:
        if not target_info['detected'] or force_coords is not None:
            is_forced = True
            if not target_info["detected"] and force_coords is None:
                print("\n  ⚠️ Target not initially detected. Falling back to forced photometry...")
                frc_ra, frc_dec = search_ra, search_dec
            else:
                frc_ra, frc_dec = force_coords

            merged_als, merged_table, forced_x, forced_y = run_forced_photometry(
                image_bn, als_table, fwhm, wcs, frc_ra, frc_dec
            )
            if merged_table is not None:
                final_als_table = merged_table
                print(f"  Using merged table ({len(merged_table)} stars)")
                
                # ── D7 : Target lookup (Post-Forced) ───────────────────────
                target_info = lookup_target_in_als(
                    final_als_table, wcs, search_ra, search_dec
                )

    phot_data = {
        'final_als_table': final_als_table,
        'target_info': target_info,
        'wcs': wcs,
        'image_shape': image_shape,
        'clean_fits_data': clean_fits_data,
        'header': header,
        'fwhm': fwhm,
        'sky': sky,
        'std_sky': std_sky,
        'image_work': image_work,
        'stem': stem,
        'image_bn': image_bn,
        'is_forced': is_forced,
        'init_ra': init_ra,
        'init_dec': init_dec,
        'init_x': init_x,
        'init_y': init_y,
        'init_ra_hms': init_ra_hms,
        'init_dec_dms': init_dec_dms,
        'ref_ra': ref_ra,
        'ref_dec': ref_dec,
        'ref_x': ref_x,
        'ref_y': ref_y,
        'ref_ra_hms': ref_ra_hms,
        'ref_dec_dms': ref_dec_dms,
        'ref_offset_as': ref_offset_as,
        'ref_offset_px': ref_offset_px,
        'median_psf_chi': globals().get('_LAST_PSF_MEDIAN_CHI', None),
    }
    return phot_data


def _run_substar_excluding_target(image_bn, als_table, target_x, target_y, fwhm, exclude_radius_fwhm=2.5):
    """Run DAOPHOT SUBSTAR to remove field stars while keeping ALL detections within exclude_radius_fwhm*fwhm."""
    stem = get_stem(image_bn)
    als_path = workpath(f"{stem}.als")
    if not os.path.exists(als_path) or als_table is None or len(als_table) == 0:
        return None, []

    subtract_ids, excluded_ids = _pp_filter_substar_exclusions(
        als_table, target_x, target_y, fwhm, exclude_radius_fwhm=exclude_radius_fwhm
    )
    if not subtract_ids:
        return None, excluded_ids

    excl_set = set(excluded_ids)
    filt_als = workpath(f"{stem}_gal_sub.als")
    with open(als_path, "r") as fin, open(filt_als, "w") as fout:
        header_done = False
        for ln in fin:
            s = ln.strip()
            if not header_done:
                fout.write(ln)
                if s == "":
                    header_done = True
                continue
            parts = s.split()
            if parts and parts[0].isdigit() and int(parts[0]) in excl_set:
                continue
            fout.write(ln)

    sub_out_stem = f"{stem}_gal_sub"
    sub_out_fits = workpath(f"{sub_out_stem}.fits")
    if os.path.exists(sub_out_fits):
        os.remove(sub_out_fits)

    run_daophot_session([
        f"AT {stem}",
        "SU",
        f"{stem}.psf",
        f"{stem}_gal_sub.als",
        "N",
        sub_out_stem,
        "EX",
    ], label="D9-SUBSTAR-GAL")

    if os.path.exists(sub_out_fits):
        return sub_out_fits, excluded_ids
    return None, excluded_ids


# ============================================================
# D9 — APPLY ZP & FINALIZE PHOTOMETRY
# ============================================================

def finalize_photometric_results(
    phot_data, zp, zp_err, zp_table=None,
    image_path=STACKED_IMAGE, target_name=TARGET_NAME,
    filter_band=FILTER_BAND, pipeline_mode=PIPELINE_MODE
):
    """
    Apply calibrated zero point to ALLSTAR detections, measure multi-position
    photometry, generate visual diagnostic plots, write region files and comprehensive logs.
    """
    final_als_table = phot_data['final_als_table']
    target_info     = phot_data['target_info']
    wcs             = phot_data['wcs']
    image_shape     = phot_data['image_shape']
    clean_fits_data = phot_data['clean_fits_data']
    header          = phot_data['header']
    fwhm            = phot_data['fwhm']
    sky             = phot_data['sky']
    std_sky         = phot_data['std_sky']
    image_work      = phot_data['image_work']
    stem            = phot_data['stem']
    image_bn        = phot_data['image_bn']
    is_forced       = phot_data['is_forced']
    init_ra         = phot_data['init_ra']
    init_dec        = phot_data['init_dec']
    init_x          = phot_data['init_x']
    init_y          = phot_data['init_y']
    init_ra_hms     = phot_data['init_ra_hms']
    init_dec_dms    = phot_data['init_dec_dms']
    ref_ra          = phot_data['ref_ra']
    ref_dec         = phot_data['ref_dec']
    ref_x           = phot_data['ref_x']
    ref_y           = phot_data['ref_y']
    ref_ra_hms      = phot_data['ref_ra_hms']
    ref_dec_dms     = phot_data['ref_dec_dms']
    ref_offset_as   = phot_data['ref_offset_as']
    ref_offset_px   = phot_data['ref_offset_px']

    # ── D9 : Apply ZP ──────────────────────────────────────────────────
    final = {}
    if target_info is not None:
        final = compute_final_magnitude(target_info, zp, zp_err)
    final['detected'] = final.get('detected', False)

    all_sources_calibrated, filtered_stars_calibrated = compute_all_magnitudes(final_als_table, zp, zp_err, wcs)

    # ── Multi-Position Photometry (Exact Initial / Refined / Matched) ───
    positions_summary = None
    if init_ra is not None and init_dec is not None:
        det_params = resolve_detector_params(header)
        eff_gain = det_params['eff_gain']
        eff_rn   = det_params['eff_rn']
        phot_exact = measure_aperture_photometry_at_pix(clean_fits_data, init_x, init_y, fwhm, zp, zp_err, gain=eff_gain, readnoise=eff_rn)
        phot_ref   = measure_aperture_photometry_at_pix(clean_fits_data, ref_x, ref_y, fwhm, zp, zp_err, gain=eff_gain, readnoise=eff_rn)
        
        match_detected = target_info.get('detected', False) if target_info else False
        if match_detected:
            m_x = float(target_info['pixel_x'])
            m_y = float(target_info['pixel_y'])
            m_ra = float(target_info.get('matched_ra', np.nan))
            m_dec = float(target_info.get('matched_dec', np.nan))
            m_hms = target_info.get('matched_hms', 'N/A')
            m_dms = target_info.get('matched_dms', 'N/A')
            if np.isnan(m_ra):
                m_ra, m_dec = wcs.wcs_pix2world(m_x, m_y, 0)
                m_ra, m_dec = float(m_ra), float(m_dec)
                m_hms, m_dms = format_hms_dms(m_ra, m_dec)
            m_off_init_as = float(SkyCoord(init_ra*u.deg, init_dec*u.deg).separation(SkyCoord(m_ra*u.deg, m_dec*u.deg)).arcsec)
            m_off_init_px = float(np.hypot(m_x - init_x, m_y - init_y))
            m_off_ref_as  = float(SkyCoord(ref_ra*u.deg, ref_dec*u.deg).separation(SkyCoord(m_ra*u.deg, m_dec*u.deg)).arcsec)
            m_off_ref_px  = float(np.hypot(m_x - ref_x, m_y - ref_y))
            phot_match = measure_aperture_photometry_at_pix(clean_fits_data, m_x, m_y, fwhm, zp, zp_err, gain=eff_gain, readnoise=eff_rn)
        else:
            m_x, m_y = np.nan, np.nan
            m_ra, m_dec = np.nan, np.nan
            m_hms, m_dms = "N/A", "N/A"
            m_off_init_as, m_off_init_px = np.nan, np.nan
            m_off_ref_as, m_off_ref_px = np.nan, np.nan
            phot_match = None

        positions_summary = {
            'initial': {
                'desc': 'Exact Initial Location (GCN)',
                'ra_deg': init_ra, 'dec_deg': init_dec,
                'ra_hms': init_ra_hms, 'dec_dms': init_dec_dms,
                'pixel_x': init_x, 'pixel_y': init_y,
                'phot': phot_exact,
            },
            'refined': {
                'desc': 'Refined Centroid Location (FITS)',
                'ra_deg': ref_ra, 'dec_deg': ref_dec,
                'ra_hms': ref_ra_hms, 'dec_dms': ref_dec_dms,
                'pixel_x': ref_x, 'pixel_y': ref_y,
                'offset_arcsec': ref_offset_as, 'offset_pix': ref_offset_px,
                'phot': phot_ref,
            },
            'matched': {
                'desc': 'Matched ALLSTAR Detection (PSF Fit)',
                'detected': match_detected,
                'id': target_info.get('id', -1) if target_info else -1,
                'ra_deg': m_ra, 'dec_deg': m_dec,
                'ra_hms': m_hms, 'dec_dms': m_dms,
                'pixel_x': m_x, 'pixel_y': m_y,
                'offset_init_arcsec': m_off_init_as, 'offset_init_pix': m_off_init_px,
                'offset_ref_arcsec': m_off_ref_as, 'offset_ref_pix': m_off_ref_px,
                'psf_inst_mag': target_info.get('mag', np.nan) if target_info else np.nan,
                'psf_inst_merr': target_info.get('merr', np.nan) if target_info else np.nan,
                'psf_cal_mag': final.get('cal_mag', np.nan),
                'psf_cal_mag_err': final.get('cal_mag_err', np.nan),
                'chi': target_info.get('chi', np.nan) if target_info else np.nan,
                'sharp': target_info.get('sharp', np.nan) if target_info else np.nan,
                'detect_type': "Forced Photometry" if is_forced else "Normal Intrinsic Find",
                'phot': phot_match,
            }
        }

    # ── Diagnostic plots ───────────────────────────────────────────────
    plot_chi_sharp(final_als_table, target_name)
    if pipeline_mode == 'auto':
        plot_calibration_diagnostics(image_path, zp_table, zp, zp_err)

    _zp_color_diag_png = None
    if zp_table is not None:
        try:
            _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
            os.makedirs(_zp_dir, exist_ok=True)
            _zp_fit_meta = zp_table.meta.get('color_term_fit', {'zp_ref': zp}) if hasattr(zp_table, 'meta') else {'zp_ref': zp}
            _zp_color_diag_png = str(_pp_plot_zp_color_diagnostics(
                zp_table, _zp_fit_meta,
                os.path.join(_zp_dir, f"{target_name}_{filter_band}_zp_color_diag.png"),
                target_name=target_name, filter_band=filter_band,
            ))
        except Exception as _zp_plt_e:
            print(f"  ⚠️ Could not save ZP/color diagnostic plot: {_zp_plt_e}")

    # ── Empirical Virtual-PSF Forced Photometry & Blank-Sky Upper Limits ──
    _vpsf_result = None
    _target_psf_resid_png = None
    _psf_model_map_png = None
    _n_psf_stars = len(_LAST_PSF_STAR_TABLE) if _LAST_PSF_STAR_TABLE is not None else 0
    try:
        _psf_src_img = clean_fits_data
        if _LAST_PSF_CLEAN_IMAGE and os.path.exists(_LAST_PSF_CLEAN_IMAGE):
            with fits.open(_LAST_PSF_CLEAN_IMAGE) as _hd_pc:
                _psf_src_img = np.squeeze(_hd_pc[0].data).astype(float)
        _psf_tbl = _LAST_PSF_STAR_TABLE
        if _psf_tbl is not None and len(_psf_tbl) >= 3:
            _star_xy_1b = list(zip(_psf_tbl['XCENTER'], _psf_tbl['YCENTER']))
            _emp_psf = _pp_build_empirical_psf_stamp(_psf_src_img, _star_xy_1b, fwhm=fwhm, coords_1based=True)
            if _emp_psf is not None:
                _zp_dir = os.path.join(PLOTS_DIR, 'zero_point')
                os.makedirs(_zp_dir, exist_ok=True)
                _tgt_xy_0b = (init_x, init_y) if (np.isfinite(init_x) and np.isfinite(init_y)) else None
                _psf_model_map_png = str(_pp_plot_psf_model_and_map(
                    clean_fits_data, _emp_psf, _star_xy_1b,
                    pruned_stars_xy=globals().get('_LAST_PRUNED_PSF_XY', []),
                    fwhm=fwhm,
                    out_png=os.path.join(_zp_dir, f"{target_name}_{filter_band}_psf_model_and_map.png"),
                    target_xy=_tgt_xy_0b, target_name=target_name, filter_band=filter_band,
                    psf_star_ids=list(_psf_tbl['ID']), coords_1based=True,
                ))
                # Match virtual-PSF flux scale to DAOPHOT ALLSTAR: dm_vpsf = median(m_als - m_vpsf)
                _dm_list = []
                for _pr in _psf_tbl:
                    _px0, _py0 = float(_pr['XCENTER']) - 1.0, float(_pr['YCENTER']) - 1.0
                    _m_als = float(_pr['MAG'])
                    if np.isfinite(_m_als) and _m_als < 90:
                        _pfit = _pp_forced_virtual_psf_photometry(_psf_src_img, _emp_psf, _px0, _py0, fwhm)
                        if np.isfinite(_pfit.get('m_inst', np.nan)):
                            _dm_list.append(_m_als - _pfit['m_inst'])
                _dm_vpsf = float(np.median(_dm_list)) if _dm_list else 0.0
                _zp_vpsf = float(zp + _dm_vpsf) if np.isfinite(zp) else np.nan

                if init_ra is not None and init_dec is not None and np.isfinite(init_x) and np.isfinite(init_y):
                    _src_mask = np.zeros(clean_fits_data.shape, dtype=bool)
                    _ny_m, _nx_m = _src_mask.shape
                    _mr = max(3, int(round(1.5 * fwhm)))
                    if final_als_table is not None:
                        for _ar in final_als_table:
                            _ax0 = int(round(float(_ar['XCENTER']) - 1.0))
                            _ay0 = int(round(float(_ar['YCENTER']) - 1.0))
                            _src_mask[max(0, _ay0 - _mr):min(_ny_m, _ay0 + _mr + 1),
                                      max(0, _ax0 - _mr):min(_nx_m, _ax0 + _mr + 1)] = True
                    _f_vpsf = _pp_forced_virtual_psf_photometry(clean_fits_data, _emp_psf, init_x, init_y, fwhm)
                    _ul_vpsf = _pp_empirical_sky_forced_psf_limits(
                        clean_fits_data, _emp_psf, init_x, init_y,
                        source_mask=_src_mask, n_sites=int(globals().get('UL_N_SKY_SITES', 80)),
                        fwhm=fwhm, zp_vpsf=_zp_vpsf, zp_err=zp_err,
                    )
                    _m_v_cal = float(_f_vpsf['m_inst'] + _zp_vpsf) if (np.isfinite(_f_vpsf.get('m_inst', np.nan)) and np.isfinite(_zp_vpsf)) else np.nan
                    _m_v_err = float(np.hypot(_f_vpsf['m_err'], zp_err)) if (np.isfinite(_f_vpsf.get('m_err', np.nan)) and np.isfinite(zp_err)) else np.nan
                    _vpsf_result = {
                        'flux': _f_vpsf.get('flux', np.nan),
                        'flux_err': _f_vpsf.get('flux_err', np.nan),
                        'snr': _f_vpsf.get('snr', np.nan),
                        'm_inst': _f_vpsf.get('m_inst', np.nan),
                        'm_err': _f_vpsf.get('m_err', np.nan),
                        'm_cal': _m_v_cal,
                        'm_cal_err': _m_v_err,
                        'dm_vpsf': _dm_vpsf,
                        'zp_vpsf': _zp_vpsf,
                        'n_neg_bleed_px': _f_vpsf.get('n_neg_bleed_px', 0),
                        'cutout_res_rms_ratio': _f_vpsf.get('cutout_res_rms_ratio', np.nan),
                        'ul_3sig_cal': _ul_vpsf.get('ul_3sig_cal', np.nan),
                        'ul_5sig_cal': _ul_vpsf.get('ul_5sig_cal', np.nan),
                        'n_sky_sites_used': _ul_vpsf.get('n_sky_sites_used', 0),
                        'ul_used_analytical_fallback': bool(_ul_vpsf.get('ul_used_analytical_fallback', False)),
                        'ul_method': _ul_vpsf.get('method', 'N/A'),
                    }
                    _fit_dx = float(final['pixel_x'] - init_x) if (final.get('detected') and np.isfinite(final.get('pixel_x', np.nan))) else None
                    _fit_dy = float(final['pixel_y'] - init_y) if (final.get('detected') and np.isfinite(final.get('pixel_y', np.nan))) else None
                    _phot_dir = os.path.join(PLOTS_DIR, 'photometry')
                    os.makedirs(_phot_dir, exist_ok=True)
                    _target_psf_resid_png = str(_pp_plot_target_psf_residual(
                        _f_vpsf,
                        os.path.join(_phot_dir, f"{target_name}_{filter_band}_target_psf_residual.png"),
                        fitted_dx=_fit_dx, fitted_dy=_fit_dy,
                        target_name=target_name, filter_band=filter_band,
                    ))
                    print(
                        f"  [Virtual-PSF] flux={_vpsf_result['flux']:+.1f}±{_vpsf_result['flux_err']:.1f} ADU "
                        f"(SNR={_vpsf_result['snr']:+.2f}σ, dm={_dm_vpsf:+.4f}), "
                        f"3σ UL={_vpsf_result['ul_3sig_cal']:.3f}, 5σ UL={_vpsf_result['ul_5sig_cal']:.3f} "
                        f"(N_sites={_vpsf_result['n_sky_sites_used']})"
                    )
    except Exception as _vpsf_e:
        print(f"  ⚠️ Virtual-PSF / empirical UL step skipped: {_vpsf_e}")

    if zp_table is not None:
        reg_zp = os.path.join(PLOTS_DIR, 'zero_point', f'{target_name}_zp_calibration_stars.reg')
        try:
            with open(reg_zp, 'w') as f:
                f.write('global dashlist=8 3 width=2 font="helvetica 10 normal roman"\n')
                f.write('image\n')
                for i, row in enumerate(zp_table):
                    x, y = row['xcenter'], row['ycenter']
                    is_auto = row['auto_reject'] != ''
                    is_clip = bool(row['clipped'])
                    is_manual = 'manual_reject' in zp_table.colnames and bool(row['manual_reject'])
                    
                    if not (is_auto or is_clip or is_manual):
                        # Write used stars with a lime circle
                        f.write(f'circle({x:.2f},{y:.2f},15) # color=lime text="{{{i+1}}}"\n')
            print(f"  [Output] Calibration Stars Regions → {reg_zp}")
        except Exception as e:
            print(f"  ⚠️ Could not save ZP regions: {e}")

    if init_ra is not None and init_dec is not None:
        px = final.get('pixel_x', np.nan)
        py = final.get('pixel_y', np.nan)
        if np.isnan(px):
            px, py = ref_x, ref_y
        plot_target_confirmation(image_path, px, py, target_name, init_x=init_x, init_y=init_y)
    
    coo_file = workpath(f"{get_stem(image_bn)}.coo")
    plot_source_detections(image_path, coo_file, target_name)
    plot_all_stars_magnitudes(image_path, filtered_stars_calibrated, target_name + "_filtered")

    # Extract raw rows if detected
    ap_raw = None
    als_raw = None
    sigma_th = 3.0  # default DAOPHOT sigma threshold
    opt_path = workpath("daophot.opt")
    if os.path.exists(opt_path):
        with open(opt_path, "r") as f:
            for ln in f:
                if "TH" in ln and "=" in ln:
                    try:
                        sigma_th = float(ln.split("=")[1].strip())
                    except:
                        pass

    if final.get('detected'):
        target_id = final.get("id", -1)
        ap_f = workpath(f"{get_stem(image_bn)}_merged.ap") if is_forced else workpath(f"{get_stem(image_bn)}.ap")
        als_f = workpath(f"{get_stem(image_bn)}_merged.als") if is_forced else workpath(f"{get_stem(image_bn)}.als")
        
        ap_raw = extract_raw_target_data(ap_f, target_id)
        als_raw = extract_raw_target_data(als_f, target_id)

    # ── Summary Output ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  RESULT")
    print("="*60)
    
    if init_ra is not None and init_dec is not None:
        if positions_summary is not None:
            _cat_lbl = zp_table.meta.get('catalog_used') if (zp_table is not None and hasattr(zp_table, 'meta')) else None
            print("\n" + format_positions_summary_text(positions_summary, target_name, filter_band, zp, zp_err, sigma_th, catalog_name=_cat_lbl))
            if ap_raw:
                print("\n  --- Raw .ap row data ---")
                print(ap_raw)
            if als_raw:
                print("\n  --- Raw .als row data ---")
                print(als_raw)
        elif final['detected'] and not np.isnan(final.get('cal_mag', np.nan)):
            print(f"  Target      : {target_name}")
            print(f"  Calibrated  : {final['cal_mag']:.3f} ± {final['cal_mag_err']:.3f}  ({filter_band}-band)")
            print(f"  Instrumental: {final['mag']:.3f} ± {final['merr']:.3f}")
            print(f"  Zero-point  : {zp:.4f} ± {zp_err:.4f}")
            print(f"  CHI / SHARP : {final['chi']:.2f} / {final['sharp']:.3f}")
            print(f"  Pixel pos   : X={final['pixel_x']:.2f}  Y={final['pixel_y']:.2f}  (dist={final['dist_pix']:.2f}px)")
        else:
            print("  ⚠️  Target not recovered by DAOPHOT.")
            print("     → Set  FORCE_COORDS = (ra, dec)  to inject position.")
            print(f"  Zero-point  : {zp:.4f} ± {zp_err:.4f}")
    else:
        print(f"  Processed all stars without specific target matching.")
        print(f"  Zero-point  : {zp:.4f} ± {zp_err:.4f}")
        
        if all_sources_calibrated is not None and filtered_stars_calibrated is not None:
            valid_all = ~np.isnan(all_sources_calibrated['CAL_MAG'])
            valid_filt = ~np.isnan(filtered_stars_calibrated['CAL_MAG'])
            print(f"  Total sources (unfiltered): {np.sum(valid_all)}")
            print(f"  Total clean stars (filtered): {np.sum(valid_filt)}")
            print(f"  See {target_name}_filtered_all_stars_mags.png for visual magnitudes.")
            
            # Save Unfiltered
            csv_all = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_all_sources_mags.csv')
            reg_all = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_all_sources_mags.reg')
            try:
                all_sources_calibrated.write(csv_all, format='csv', overwrite=True)
                with open(reg_all, 'w') as f:
                    f.write('global color=cyan dashlist=8 3 width=1 font="helvetica 10 normal roman"\n')
                    f.write('image\n')
                    for row in all_sources_calibrated[valid_all]:
                        f.write(f'circle({row["XCENTER"]:.2f},{row["YCENTER"]:.2f},10) # text="{{{row["ID"]} m:{row["CAL_MAG"]:.2f}±{row["CAL_MAG_ERR"]:.2f}}}"\n')
            except Exception as e: print(f"  ⚠️ Could not save unfiltered catalogs: {e}")

            # Save Filtered
            csv_filt = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_filtered_stars_mags.csv')
            reg_filt = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_filtered_stars_mags.reg')
            try:
                filtered_stars_calibrated.write(csv_filt, format='csv', overwrite=True)
                with open(reg_filt, 'w') as f:
                    f.write('global color=green dashlist=8 3 width=1 font="helvetica 10 normal roman"\n')
                    f.write('image\n')
                    for row in filtered_stars_calibrated[valid_filt]:
                        f.write(f'circle({row["XCENTER"]:.2f},{row["YCENTER"]:.2f},10) # text="{{{row["ID"]} m:{row["CAL_MAG"]:.2f}±{row["CAL_MAG_ERR"]:.2f}}}"\n')
                print(f"  Saved outputs to {PLOTS_DIR}/")
            except Exception as e: print(f"  ⚠️ Could not save filtered catalogs: {e}")
                
    print("="*60)

    # ── Unresolved / Compact Galaxy Photometry (Kron + CoG + ZP_ap) ─────
    unresolved_gal_result = None
    if str(globals().get('SCIENCE_MODE', 'grb')) == 'unresolved_galaxy' and init_ra is not None and init_dec is not None:
        gx = float(ref_x) if np.isfinite(ref_x) else float(init_x)
        gy = float(ref_y) if np.isfinite(ref_y) else float(init_y)
        det_p = resolve_detector_params(header)
        eff_g, eff_rn = det_p['eff_gain'], det_p['eff_rn']

        meas_data = clean_fits_data
        sub_fits_path = None
        excluded_ids = []
        if globals().get('UNRESOLVED_GAL_USE_SUBSTAR', True):
            try:
                sub_fits_path, excluded_ids = _run_substar_excluding_target(
                    image_bn, final_als_table, gx, gy, fwhm,
                    exclude_radius_fwhm=float(globals().get('UNRESOLVED_GAL_EXCL_FWHM', 2.5)),
                )
                if sub_fits_path and os.path.exists(sub_fits_path):
                    with fits.open(sub_fits_path) as hsub:
                        meas_data = np.squeeze(hsub[0].data).astype(float)
                    print(f"  [Unresolved Galaxy] Using SUBSTAR neighbor-subtracted frame (excluded {len(excluded_ids)} target-zone detection(s))")
            except Exception as exc_sub:
                print(f"  [Unresolved Galaxy] ⚠️ SUBSTAR neighbor subtraction skipped: {exc_sub}")

        gal_phot = _pp_measure_unresolved_galaxy_photometry(
            meas_data, gx, gy, fwhm, gain=eff_g, rdnoise=eff_rn,
            kron_scale=float(globals().get('UNRESOLVED_GAL_KRON_SCALE', 2.5)),
            cog_max_fwhm=float(globals().get('UNRESOLVED_GAL_COG_MAX_FWHM', 6.0)),
        )
        zp_ap, zp_ap_err, n_zp_ap = _pp_compute_aperture_zero_point(
            clean_fits_data, zp_table, fwhm,
            ap_radius_fwhm=float(globals().get('UNRESOLVED_GAL_AP_ZP_FWHM', 4.0)),
        )
        kron_cal = gal_phot['kron_inst_mag'] + zp_ap if np.isfinite(gal_phot['kron_inst_mag']) and np.isfinite(zp_ap) else np.nan
        kron_cal_err = float(np.hypot(gal_phot['kron_inst_merr'], zp_ap_err)) if np.isfinite(kron_cal) else np.nan
        cog_cal = gal_phot['cog_inst_mag'] + zp_ap if np.isfinite(gal_phot['cog_inst_mag']) and np.isfinite(zp_ap) else np.nan
        cog_cal_err = float(np.hypot(gal_phot['cog_inst_merr'], zp_ap_err)) if np.isfinite(cog_cal) else np.nan
        psf_cal = final.get('cal_mag', np.nan)
        ext_diag = (float(psf_cal) - float(kron_cal)) if (np.isfinite(psf_cal) and np.isfinite(kron_cal)) else np.nan

        diag_png = os.path.join(PLOTS_DIR, 'photometry', f'{target_name}_unresolved_galaxy_diag.png')
        try:
            _pp_plot_unresolved_galaxy_diagnostic(
                clean_fits_data, meas_data, gx, gy, fwhm, gal_phot, diag_png, target_name=target_name
            )
            print(f"  [Unresolved Galaxy] Diagnostic plot saved → {diag_png}")
        except Exception as exc_plt:
            print(f"  [Unresolved Galaxy] ⚠️ Could not save diagnostic plot: {exc_plt}")

        unresolved_gal_result = {
            'primary_kron_cal_mag': float(kron_cal) if np.isfinite(kron_cal) else None,
            'primary_kron_cal_err': float(kron_cal_err) if np.isfinite(kron_cal_err) else None,
            'cog_cal_mag': float(cog_cal) if np.isfinite(cog_cal) else None,
            'cog_cal_err': float(cog_cal_err) if np.isfinite(cog_cal_err) else None,
            'zp_ap': float(zp_ap) if np.isfinite(zp_ap) else None,
            'zp_ap_err': float(zp_ap_err) if np.isfinite(zp_ap_err) else None,
            'n_zp_ap_stars': int(n_zp_ap),
            'psf_cal_mag': float(psf_cal) if np.isfinite(psf_cal) else None,
            'extendedness_psf_minus_kron': float(ext_diag) if np.isfinite(ext_diag) else None,
            'psf_chi': float(final.get('chi', np.nan)) if np.isfinite(final.get('chi', np.nan)) else None,
            'psf_sharp': float(final.get('sharp', np.nan)) if np.isfinite(final.get('sharp', np.nan)) else None,
            'kron_a_px': gal_phot['kron_a_px'],
            'kron_b_px': gal_phot['kron_b_px'],
            'kron_r_first_moment_px': gal_phot['kron_r_first_moment_px'],
            'substar_used': sub_fits_path is not None,
            'substar_excluded_ids': excluded_ids,
            'sky_method': gal_phot.get('sky_method', 'plane'),
            'sky_grad_adu_per_px': gal_phot.get('sky_grad_adu_per_px', 0.0),
            'core_snr': gal_phot.get('core_snr', None),
            'flags': gal_phot.get('flags', []),
            'warnings': gal_phot.get('warnings', []),
            'diagnostic_png': diag_png,
        }
        print("\n  [Unresolved Galaxy Summary]")
        print(f"    Primary Kron ({filter_band}) : {kron_cal:.3f} ± {kron_cal_err:.3f}  (ZP_ap={zp_ap:.4f} ± {zp_ap_err:.4f}, N={n_zp_ap})")
        print(f"    CoG Asymptotic ({filter_band}): {cog_cal:.3f} ± {cog_cal_err:.3f}")
        print(f"    PSF Diagnostic ({filter_band}): {psf_cal:.3f}  |  m_psf - m_kron = {ext_diag:+.3f}  |  SHARP={final.get('sharp', np.nan):+.3f}")
        print(f"    Local Sky ({gal_phot.get('sky_method', 'plane')}): grad={gal_phot.get('sky_grad_adu_per_px', 0.0):.3f} ADU/px | core_SNR={gal_phot.get('core_snr', 0.0):.1f} | flags={gal_phot.get('flags', [])}")
        for _ug_w in gal_phot.get('warnings', []):
            print(f"    ⚠️ {_ug_w}")

    _sci_mode_cur = str(globals().get('SCIENCE_MODE', 'grb'))
    # Radial & aperture growth profile for point-source modes (grb / star)
    _radial_prof = None
    _radial_prof_png = None
    _pix_scale_as = float((_INSTRUMENT_CFG or {}).get('pixel_scale_arcsec', 0.4) or 0.4)
    if _sci_mode_cur in ('grb', 'star') and init_ra is not None and init_dec is not None and np.isfinite(init_x) and np.isfinite(init_y):
        try:
            _emp_for_rad = _emp_psf if '_emp_psf' in locals() else None
            _radial_prof = _pp_compute_radial_aperture_profile(
                clean_fits_data, _emp_for_rad, init_x, init_y, fwhm=fwhm, pixel_scale=_pix_scale_as
            )
            _phot_dir = os.path.join(PLOTS_DIR, 'photometry')
            os.makedirs(_phot_dir, exist_ok=True)
            _radial_prof_png = str(_pp_plot_radial_aperture_profile(
                _radial_prof,
                os.path.join(_phot_dir, f"{target_name}_{filter_band}_radial_aperture_profile.png"),
                target_name=target_name, filter_band=filter_band,
            ))
        except Exception as _rad_e:
            print(f"  ⚠️ Could not generate radial aperture profile: {_rad_e}")

    # Mode-matched finding chart saved into 05_photometry/<science_mode>/output/photometry/
    _fc_png_path = None
    if init_ra is not None and init_dec is not None and image_path and os.path.exists(image_path):
        try:
            from photpipe.finding_chart import generate_finding_chart as _pp_gen_fc
            _fc_out = _pp_gen_fc(
                fits_path=image_path,
                target_ra=init_ra,
                target_dec=init_dec,
                target_name=target_name,
                grb_t0=globals().get('GRB_T0_JD'),
                fov_arcsec=50.0,
                out_dir=os.path.join(PLOTS_DIR, 'photometry'),
                prefix=f"{target_name}_{filter_band}_finding_chart",
                science_mode=_sci_mode_cur,
                save_pdf=False,
            )
            _fc_png_path = _fc_out.get('png')
            print(f"  [Output] Finding chart ({_sci_mode_cur}) → {_fc_png_path}")
        except Exception as _fc_exc:
            print(f"  ⚠️ Could not generate Stage 5 finding chart: {_fc_exc}")

    _summary_json = os.path.join(PLOTS_DIR, f"{target_name}_{filter_band}_summary.json")
    _artifacts_map = {
        'pipeline_log': os.path.join(PLOTS_DIR, f"{target_name}_pipeline.log"),
        'summary_json': _summary_json,
        'finding_chart_png': _fc_png_path,
        'zp_star_map_png': os.path.join(PLOTS_DIR, 'zero_point', f"{target_name}_zp_star_map.png")
            if os.path.exists(os.path.join(PLOTS_DIR, 'zero_point', f"{target_name}_zp_star_map.png")) else None,
        'zp_color_diag_png': _zp_color_diag_png,
        'psf_model_and_map_png': _psf_model_map_png,
        'target_psf_residual_png': _target_psf_resid_png,
        'radial_aperture_profile_png': _radial_prof_png,
        'pre_confirmation_png': os.path.join(PLOTS_DIR, 'photometry', f"{target_name}_pre_confirmation.png")
            if os.path.exists(os.path.join(PLOTS_DIR, 'photometry', f"{target_name}_pre_confirmation.png")) else None,
        'unresolved_galaxy_diag_png': unresolved_gal_result.get('diagnostic_png') if isinstance(unresolved_gal_result, dict) else None,
    }

    # Evaluate detection reliability & generate Markdown audit report
    _fwhm_as = fwhm * _pix_scale_as
    _nearby_dist_as = np.nan
    if _sci_mode_cur in ('grb', 'star') and final_als_table is not None and np.isfinite(init_x) and np.isfinite(init_y):
        _tgt_id = int(final.get('id', -1)) if final.get('detected') else -1
        _min_sep_lim = max(0.8, 0.5 * _fwhm_as)
        _max_sep_lim = 3.0 * _fwhm_as
        for _ar in final_als_table:
            if int(_ar['ID']) == _tgt_id:
                continue
            if float(_ar['MERR']) > 0.25:
                continue
            _d_as = float(np.hypot(float(_ar['XCENTER']) - 1.0 - init_x, float(_ar['YCENTER']) - 1.0 - init_y)) * _pix_scale_as
            if _min_sep_lim < _d_as <= _max_sep_lim:
                if not np.isfinite(_nearby_dist_as) or _d_as < _nearby_dist_as:
                    _nearby_dist_as = _d_as

    _n_zp_used = int(np.sum(
        (~zp_table['clipped']) & (~np.array(zp_table['manual_reject'])) &
        np.array([r == '' for r in zp_table['auto_reject']])
    )) if zp_table is not None else 0
    _delta_pos_as = float(final.get('dist_pix', np.nan)) * _pix_scale_as if np.isfinite(final.get('dist_pix', np.nan)) else np.nan
    _rel_metrics = {
        'detected': bool(final.get('detected', False)),
        'free_detected': bool(final.get('detected', False)) and not is_forced,
        'subtract_requested': False,
        'subtraction_applied': False,
        'fwhm_arcsec': _fwhm_as,
        'delta_pos_arcsec': _delta_pos_as,
        'forced_snr': _vpsf_result.get('snr', np.nan) if isinstance(_vpsf_result, dict) else np.nan,
        'cutout_res_rms_ratio': _vpsf_result.get('cutout_res_rms_ratio', np.nan) if isinstance(_vpsf_result, dict) else np.nan,
        'chi': final.get('chi', np.nan),
        'sharp': final.get('sharp', np.nan),
        'cal_mag': unresolved_gal_result['primary_kron_cal_mag'] if (unresolved_gal_result and unresolved_gal_result['primary_kron_cal_mag'] is not None) else final.get('cal_mag', np.nan),
        'ul_3sig_cal': _vpsf_result.get('ul_3sig_cal', np.nan) if isinstance(_vpsf_result, dict) else np.nan,
        'radial_excess_mag': _radial_prof.get('radial_excess_mag', np.nan) if isinstance(_radial_prof, dict) else np.nan,
        'core_1fwhm_snr': _radial_prof.get('core_1fwhm_snr', np.nan) if isinstance(_radial_prof, dict) else np.nan,
        'nearby_source_dist_arcsec': _nearby_dist_as,
        'n_neg_bleed_px': _vpsf_result.get('n_neg_bleed_px', 0) if isinstance(_vpsf_result, dict) else 0,
        'n_psf_stars': _n_psf_stars,
        'n_sky_sites_used': _vpsf_result.get('n_sky_sites_used') if isinstance(_vpsf_result, dict) else None,
        'ul_used_analytical_fallback': _vpsf_result.get('ul_used_analytical_fallback', False) if isinstance(_vpsf_result, dict) else False,
        'sky_med': sky,
        'sat_val': float(header.get('SATURATE', SATURATION)),
        'n_zp_stars': _n_zp_used,
        'zp_err': zp_err,
        'flags': unresolved_gal_result.get('flags', []) if isinstance(unresolved_gal_result, dict) else [],
    }
    _reliability = _pp_evaluate_reliability(_rel_metrics, mode=_sci_mode_cur, engine='daophot')
    _report_md = os.path.join(PLOTS_DIR, f"{target_name}_{filter_band}_{_sci_mode_cur}_report.md")
    _artifacts_map['report_md'] = _report_md

    final_output_dict = {
        'engine'           : 'daophot',
        'target_name'      : target_name,
        'filter_band'      : filter_band,
        'fwhm_arcsec'      : _fwhm_as,
        'science_mode'     : _sci_mode_cur,
        'detected'         : final.get('detected', False),
        'cal_mag'          : _rel_metrics['cal_mag'],
        'cal_mag_err'      : unresolved_gal_result['primary_kron_cal_err'] if (unresolved_gal_result and unresolved_gal_result['primary_kron_cal_err'] is not None) else final.get('cal_mag_err', np.nan),
        'psf_cal_mag'      : final.get('cal_mag', np.nan),
        'psf_cal_mag_err'  : final.get('cal_mag_err', np.nan),
        'inst_mag'         : final.get('mag', np.nan),
        'inst_merr'        : final.get('merr', np.nan),
        'zp'               : zp,
        'zp_err'           : zp_err,
        'zp_color_fit'     : zp_table.meta.get('color_term_fit') if (zp_table is not None and hasattr(zp_table, 'meta')) else None,
        'virtual_psf'      : _vpsf_result,
        'reliability'      : _reliability,
        'chi'              : final.get('chi', np.nan),
        'sharp'            : final.get('sharp', np.nan),
        'pixel_x'          : final.get('pixel_x', np.nan),
        'pixel_y'          : final.get('pixel_y', np.nan),
        'id'               : final.get('id', -1),
        'dist_pix'         : final.get('dist_pix', np.nan),
        'fwhm'             : fwhm,
        'sky'              : sky,
        'std_sky'          : std_sky,
        'als_table'        : final_als_table if 'final_als_table' in locals() else None,
        'zp_table'         : zp_table if 'zp_table' in locals() else None,
        'all_sources_calibrated': all_sources_calibrated,
        'filtered_stars_calibrated': filtered_stars_calibrated,
        'detect_type'      : "Forced Photometry" if is_forced else "Normal Intrinsic Find",
        'sigma_th'         : sigma_th,
        'ap_raw'           : ap_raw,
        'als_raw'          : als_raw,
        'positions_summary': positions_summary,
        'unresolved_galaxy': unresolved_gal_result,
        'artifacts'        : _artifacts_map,
    }

    write_comprehensive_log(final_output_dict, pipeline_mode, image_path, init_ra, init_dec)

    # Save machine-readable JSON summary
    try:
        _json_payload = {
            k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in final_output_dict.items()
            if k not in ('als_table', 'zp_table', 'all_sources_calibrated', 'filtered_stars_calibrated', 'positions_summary')
        }
        with open(_summary_json, 'w') as _jf:
            json.dump(_json_payload, _jf, indent=2, default=str)
        print(f"  [Output] JSON summary → {_summary_json}")
    except Exception as _je:
        print(f"  ⚠️ Could not write JSON summary: {_je}")

    # Export / upsert consolidated 19-column Stage 5 photometry_summary.csv (mode/coord gated)
    try:
        from photpipe.report import build_stage5_csv_row as _pp_build_csv_row
        from photpipe.report import should_export_photometry_summary as _pp_should_export_csv
        from photpipe.report import upsert_photometry_summary_csv as _pp_upsert_csv

        _rcfg_csv = _CTX.get('run_cfg') if (_CTX is not None and isinstance(_CTX, dict)) else None
        _xy_csv = (init_x, init_y) if (init_x is not None and init_y is not None and np.isfinite(init_x) and np.isfinite(init_y)) else None
        if not _pp_should_export_csv(
            _rcfg_csv,
            science_mode=_sci_mode_cur,
            target_ra=init_ra,
            target_dec=init_dec,
            target_xy=_xy_csv,
        ):
            print(
                f"  [Stage 5a] Skipping photometry_summary.csv export "
                f"(mode='{_sci_mode_cur}', no target coordinates)."
            )
        else:
            _sky_mean_csv, _, _sky_std_csv = sigma_clipped_stats(clean_fits_data, sigma=3.0, maxiters=10)
            _det_csv = resolve_detector_params(header)
            _n_frames_csv = int(_det_csv.get('n_combine', 1))
            _ul3_csv = _vpsf_result.get('ul_3sig_cal', np.nan) if isinstance(_vpsf_result, dict) else np.nan
            _ul5_csv = _vpsf_result.get('ul_5sig_cal', np.nan) if isinstance(_vpsf_result, dict) else np.nan
            if (not np.isfinite(_ul3_csv)) and isinstance(positions_summary, dict):
                _pi = (positions_summary.get('initial') or {}).get('phot') or {}
                _ul3_csv = _pi.get('ul_3sig_cal', _pi.get('ul_cal', np.nan))
                _ul5_csv = _pi.get('ul_5sig_cal', np.nan)
            _n_sites_csv = _vpsf_result.get('n_sky_sites_used') if isinstance(_vpsf_result, dict) else None
            if isinstance(_vpsf_result, dict) and _vpsf_result.get('ul_used_analytical_fallback'):
                _n_sites_csv = None

            _csv_row = _pp_build_csv_row(
                grb_name=target_name,
                header=header,
                filter_band=filter_band,
                n_frames=_n_frames_csv,
                detected=bool(final_output_dict['detected']),
                mag=final_output_dict['cal_mag'],
                mag_err=final_output_dict['cal_mag_err'],
                ul_3sig=_ul3_csv if np.isfinite(_ul3_csv) else None,
                ul_3sig_err=None,
                ul_5sig=_ul5_csv if np.isfinite(_ul5_csv) else None,
                ul_5sig_err=None,
                fwhm_px=fwhm,
                sky_mean=float(_sky_mean_csv),
                sky_std=float(_sky_std_csv),
                zp=zp,
                zp_err=zp_err,
                instrument_cfg=_INSTRUMENT_CFG,
                n_sky_sites=_n_sites_csv,
                n_sky_pix=int(clean_fits_data.size),
            )
            if _CTX is not None and _CTX.get('dirs'):
                _run_root_csv = Path(_CTX['dirs']['root']).parent
                _summary_csv_path = _run_root_csv / '05_photometry' / 'photometry_summary.csv'
            else:
                _summary_csv_path = Path(PLOTS_DIR) / 'photometry_summary.csv'
            _pp_upsert_csv(_summary_csv_path, _csv_row)
            _artifacts_map['photometry_summary_csv'] = str(_summary_csv_path)
            print(f"  [Output] 19-col CSV summary → {_summary_csv_path}")
    except Exception as _csve:
        print(f"  ⚠️ Could not export 19-col photometry_summary.csv: {_csve}")

    try:
        _all_disc = _pp_discover_run_artifacts(PLOTS_DIR, engine='daophot', filter_band=filter_band)
        for _ak, _av in _artifacts_map.items():
            if _av and isinstance(_av, str) and _av.endswith('.png') and os.path.exists(_av):
                _grp = 'finding_chart' if 'finding' in _ak or 'confirm' in _ak else (
                    'radial_profiles' if 'radial' in _ak or 'unresolved' in _ak else (
                        'subtraction' if 'psf_residual' in _ak else 'zp_psf'
                    )
                )
                if Path(_av).resolve() not in _all_disc[_grp]:
                    _all_disc[_grp].insert(0, Path(_av).resolve())
        _pp_write_markdown_report(final_output_dict, _reliability, _all_disc, _report_md)
        print(f"  [Output] Audit Report ({_reliability['verdict']}) → {_report_md}")
    except Exception as _re:
        print(f"  ⚠️ Could not write Markdown audit report: {_re}")

    return final_output_dict


# ============================================================
# RUN FULL DAOPHOT PIPELINE (Orchestrator)
# ============================================================

def run_daophot_pipeline(
    image_path            = STACKED_IMAGE,
    target_ra             = TARGET_RA,
    target_dec            = TARGET_DEC,
    target_name           = TARGET_NAME,
    filter_band           = FILTER_BAND,
    force_coords          = FORCE_COORDS,
    fwhm_override         = None,
    sky_override          = None,
    std_sky_override      = None,
    pipeline_mode         = PIPELINE_MODE,
    refine_target_coords  = False,
    initial_target_coords = None,
    refined_target_coords = None,
    manual_reject_stars   = None,
):
    """
    Convenience function that executes the full DAOPHOT II pipeline end-to-end:
    1. run_daophot_photometry (D0 - D7)
    2. calibrate_zero_point_daophot (D8)
    3. finalize_photometric_results (D9)
    """
    phot_data = run_daophot_photometry(
        image_path            = image_path,
        target_ra             = target_ra,
        target_dec            = target_dec,
        target_name           = target_name,
        filter_band           = filter_band,
        force_coords          = force_coords,
        fwhm_override         = fwhm_override,
        sky_override          = sky_override,
        std_sky_override      = std_sky_override,
        pipeline_mode         = pipeline_mode,
        refine_target_coords  = refine_target_coords,
        initial_target_coords = initial_target_coords,
        refined_target_coords = refined_target_coords,
    )

    zp, zp_err, zp_table = calibrate_zero_point_daophot(
        als_table           = phot_data['final_als_table'],
        wcs                 = phot_data['wcs'],
        image_shape         = phot_data['image_shape'],
        target_band         = filter_band,
        pipeline_mode       = pipeline_mode,
        image_path          = image_path,
        manual_reject_stars = manual_reject_stars,
        median_psf_chi      = phot_data.get('median_psf_chi'),
    )

    final_results = finalize_photometric_results(
        phot_data     = phot_data,
        zp            = zp,
        zp_err        = zp_err,
        zp_table      = zp_table,
        image_path    = image_path,
        target_name   = target_name,
        filter_band   = filter_band,
        pipeline_mode = pipeline_mode,
    )

    return final_results


# ============================================================
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# JUPYTER NOTEBOOK COPY-PASTE TEMPLATE
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# The following blocks are formatted with standard `# %%` markers. 
# If you are using VS Code or Spyder, you can run them directly. 
# Otherwise, copy and paste each block into a separate Jupyter cell.

# %% [markdown]
# # Pipeline execution
#
# ## Cell 0: Target pre-confirmation and WCS refinement
#
# When `TARGET_RA` and `TARGET_DEC` are set (GRB or transient mode), this cell generates a 3-panel cutout comparing your FITS frame against archival Pan-STARRS imaging and prints clickable Aladin, Legacy Survey, and Pan-STARRS links. If `ADOPT_REFINED_COORDS = True`, it snaps `TARGET_RA` and `TARGET_DEC` to the nearest detected peak. When `TARGET_RA = None` (galaxy or blind all-star reduction), this cell skips refinement automatically.

# %%
# CELL 0 : TARGET PRE-CONFIRMATION & WCS REFINEMENT
# =====================================================================
# 1. Click the online archival links (Legacy Survey, Pan-STARRS, Aladin).
# 2. Inspect the 3-panel side-by-side comparison:
#      Panel 1: Your FITS File (Wide Context)
#      Panel 2: Online Catalogue (Pre-Burst Archival: Pan-STARRS1)
#      Panel 3: Your FITS File (Zoomed Frame) with faint transparent marker (alpha=0.3)
# 3. Set ADOPT_REFINED_COORDS = False to keep your original GCN coordinates.

# Save initial coordinates before any potential refinement update
INITIAL_TARGET_RA  = TARGET_RA
INITIAL_TARGET_DEC = TARGET_DEC
REFINED_TARGET_RA  = None
REFINED_TARGET_DEC = None
REFINE_RESULT      = None

ADOPT_REFINED_COORDS = False  # Keep exact GCN coordinates for true forced photometry

if __name__ == '__main__':
    if TARGET_RA is not None and TARGET_DEC is not None:
        refine_result = confirm_and_refine_target(
            image_path           = STACKED_IMAGE,
            target_ra            = TARGET_RA,
            target_dec           = TARGET_DEC,
            target_name          = TARGET_NAME,
            search_radius_arcsec = 5.0,     # Search radius around GCN position (arcsec)
            cutout_size_arcsec   = 40.0,    # Field of view for context (arcsec)
            selected_candidate   = 1,       # 1 = closest peak, or choose #2, #3 from candidate list
            show_plot            = False,
            save_plot            = True,
        )
        REFINE_RESULT = refine_result
        if refine_result and refine_result.get('refined_ra') is not None:
            REFINED_TARGET_RA  = refine_result['refined_ra']
            REFINED_TARGET_DEC = refine_result['refined_dec']

        if PIPELINE_MODE == 'semi-auto' and refine_result is not None and os.path.exists(STACKED_IMAGE):
            with fits.open(STACKED_IMAGE) as _hd_tc:
                _tc_data = np.squeeze(_hd_tc[0].data).astype(float)
                _tc_wcs = get_wcs(_hd_tc[0].header, ASTROMETRY_REF_IMAGE)
            _tc_scale = float(proj_plane_pixel_scales(_tc_wcs)[0] * 3600.0)
            _tc_png = os.path.join(PLOTS_DIR, 'photometry', f"{TARGET_NAME}_pre_confirmation.png")
            _cfg_p = globals().get('_STAGE5_CFG_PATH') or (_CTX['config_path'] if _CTX is not None else None)
            _tc_choice = _pp_confirm_target_interactive(
                data=_tc_data,
                init_x=refine_result['init_x'],
                init_y=refine_result['init_y'],
                candidates=refine_result.get('candidates') or [],
                pix_scale=_tc_scale,
                online_img=refine_result.get('online_img'),
                target_name=TARGET_NAME,
                mode=PIPELINE_MODE,
                is_interactive=bool(_MPL_INFO.get('is_interactive', False)),
                save_path=_tc_png,
                config_path=_cfg_p,
            )
            if _tc_choice.get('adopt_refined'):
                _ch_ra, _ch_dec = _tc_wcs.wcs_pix2world(_tc_choice['chosen_x'], _tc_choice['chosen_y'], 0)
                REFINED_TARGET_RA, REFINED_TARGET_DEC = float(_ch_ra), float(_ch_dec)
                ADOPT_REFINED_COORDS = True

        if ADOPT_REFINED_COORDS and REFINED_TARGET_RA is not None:
            TARGET_RA  = REFINED_TARGET_RA
            TARGET_DEC = REFINED_TARGET_DEC
            print(f"  [Updated Target] TARGET_RA  = {TARGET_RA:.6f}°")
            print(f"  [Updated Target] TARGET_DEC = {TARGET_DEC:+.6f}°")
        else:
            print(f"  [Preserved Initial Target] TARGET_RA  = {TARGET_RA}")
            print(f"  [Preserved Initial Target] TARGET_DEC = {TARGET_DEC}")

# %% [markdown]
# ## Cell 0.5: Galaxy morphological segmentation preview
#
# Previews the 2D surface-brightness exclusion mask controlled by `GALAXY_SEG_*` in the top Configuration cell and reports what fraction of the frame is masked. Adjust `GALAXY_SEG_NSIGMA`, `GALAXY_SEG_FWHM`, and `GALAXY_SEG_DILATE_PIX` in Cell 1 so bright galaxy cores and HII knots are masked without wiping out outer-field foreground stars. For sparse GRB fields with no large galaxy, set `GALAXY_SEGMENTATION_ENABLE = False`.

# %%
# CELL 0.5: GALAXY MORPHOLOGICAL SEGMENTATION PREVIEW
# =====================================================================
# Parameters are configured in the top Configuration cell (GALAXY_SEG_*).

if __name__ == '__main__':
    if globals().get('GALAXY_SEGMENTATION_ENABLE', False):
        print("Generating Galaxy Morphological Segmentation Preview...")
        if PIPELINE_MODE == 'semi-auto' and os.path.exists(STACKED_IMAGE):
            with fits.open(STACKED_IMAGE) as _hd_gs:
                _gs_data = np.squeeze(_hd_gs[0].data).astype(float)
                _gs_hdr = _hd_gs[0].header

            def _recompute_gal_mask(nsigma, fwhm_s, min_area, dilate_pix, core_circle):
                m, _ = create_galaxy_segmentation_mask(
                    _gs_data, header=_gs_hdr, target_ra=TARGET_RA, target_dec=TARGET_DEC,
                    nsigma=nsigma, fwhm_smooth=fwhm_s, min_area=min_area, dilate_pix=dilate_pix,
                )
                if core_circle is not None and len(core_circle) == 3:
                    _yy, _xx = np.ogrid[:_gs_data.shape[0], :_gs_data.shape[1]]
                    m = m | (((_xx - float(core_circle[0]))**2 + (_yy - float(core_circle[1]))**2) <= float(core_circle[2])**2)
                return m

            _gs_png = os.path.join(PLOTS_DIR, 'zero_point', f"{TARGET_NAME}_galaxy_segmentation_preview.png")
            _cfg_p = globals().get('_STAGE5_CFG_PATH') or (_CTX['config_path'] if _CTX is not None else None)
            _tuned_gs, seg_preview_mask = _pp_refine_galaxy_segmentation(
                data=_gs_data,
                recompute_mask_fn=_recompute_gal_mask,
                init_params={
                    'nsigma': GALAXY_SEG_NSIGMA,
                    'fwhm': GALAXY_SEG_FWHM,
                    'min_area': GALAXY_SEG_MIN_AREA,
                    'dilate_pix': GALAXY_SEG_DILATE_PIX,
                    'core_circle': GALAXY_CORE_CIRCLE,
                },
                mode=PIPELINE_MODE,
                is_interactive=bool(_MPL_INFO.get('is_interactive', False)),
                save_path=_gs_png,
                config_path=_cfg_p,
                target_name=TARGET_NAME,
            )
            GALAXY_SEG_NSIGMA     = float(_tuned_gs['nsigma'])
            GALAXY_SEG_MIN_AREA   = int(_tuned_gs['min_area'])
            GALAXY_SEG_DILATE_PIX = int(_tuned_gs['dilate_pix'])
            GALAXY_CORE_CIRCLE    = _tuned_gs.get('core_circle')
        else:
            seg_preview_mask = plot_galaxy_segmentation_preview(
                image_path   = STACKED_IMAGE,
                target_ra    = TARGET_RA,
                target_dec   = TARGET_DEC,
                nsigma       = GALAXY_SEG_NSIGMA,
                fwhm_smooth  = GALAXY_SEG_FWHM,
                min_area     = GALAXY_SEG_MIN_AREA,
                dilate_pix   = GALAXY_SEG_DILATE_PIX,
                save_dir     = PLOTS_DIR,
                target_name  = TARGET_NAME
            )
    else:
        print("Galaxy segmentation is disabled (GALAXY_SEGMENTATION_ENABLE = False).")

# %% [markdown]
# ## Cell 1: Automated DAOPHOT PSF photometry and source extraction (`D0` to `D7`)
#
# Runs automatically when `PIPELINE_MODE = 'semi-auto'` (skipped in `'auto'` mode).
#
# Pipeline steps executed:
# 1. `D0`: Measure seeing `FWHM` and sky background on catalog-verified point sources.
# 2. `D1-D2`: Run DAOPHOT `FIND` and aperture `PHOT`.
# 3. `D3`: Select clean, isolated, unsaturated Milky Way foreground PSF stars using Gaia DR3 (`RUWE < 1.35`, `AEN < 1.0`, non-variable) and the `m(A1)-m(A2)` stellar concentration locus.
# 4. `D4`: Build the empirical PSF over `PSF_ITERATIONS` neighbor-subtraction passes (`PSF -> ALLSTAR(.nei) -> SUBSTAR -> PSF`), then run an ALLSTAR self-check on the PSF stars and rebuild once if any `CHI`/`SHARP` outliers remain.
# 5. `D5-D7`: Run full-frame `ALLSTAR` (`*.als`), match target coordinates, and run forced photometry if a requested target was missed.
#
# Before moving to Cell 2, inspect `*_psf_stars_grid.png` and `*_psf_residuals_grid.png` in `PLOTS_DIR/zero_point/`. Healthy PSF fits show median `CHI` near `1.0-2.0`, median `SHARP` near `0.0`, and clean residual cutouts without strong bullseyes or dipole patterns.

# %%
# CELL 1: RUN DAOPHOT PSF PHOTOMETRY & SOURCE EXTRACTION (D0-D7)
# =====================================================================
if __name__ == '__main__':
    if PIPELINE_MODE == 'semi-auto':
        phot_data = run_daophot_photometry(
            image_path            = STACKED_IMAGE,
            target_ra             = TARGET_RA,
            target_dec            = TARGET_DEC,
            target_name           = TARGET_NAME,
            filter_band           = FILTER_BAND,
            pipeline_mode         = PIPELINE_MODE,
            initial_target_coords = (INITIAL_TARGET_RA, INITIAL_TARGET_DEC) if 'INITIAL_TARGET_RA' in locals() else None,
            refined_target_coords = (REFINED_TARGET_RA, REFINED_TARGET_DEC) if 'REFINED_TARGET_RA' in locals() and REFINED_TARGET_RA is not None else None,
        )
        print("\n✓ PSF Fitting & Source Extraction complete!")
        print(f"  ALLSTAR stars fitted: {len(phot_data['final_als_table'])}")
    else:
        print("Skipping CELL 1 because PIPELINE_MODE is 'auto'.")

# %% [markdown]
# ## Cell 2: Zero-point calibration and tuning guide (`D8`)
#
# ### How to run and review
#
# 1. Run this cell to cross-match clean ALLSTAR detections against the reference catalog (`Pan-STARRS` DR2 or `DIRECT_VEGA`), filtered by Gaia DR3 foreground single-star and non-variability checks (`ZP_USE_GAIA_FILTER = True`).
# 2. Inspect the star map (`*_zp_star_map.png`) and printed table: Green = Used, Red = Auto-rejected, Magenta = Manually rejected, Orange = Sigma-clipped.
# 3. Exclude questionable stars by typing their `#` numbers at the prompt (when `MANUAL_REJECT_ZP_STARS = None`), or set `MANUAL_REJECT_ZP_STARS = [row#]` (or `'skip'` for no prompt) and re-run.
# 4. The final used stars (`# | ID | X(px) | Y(px) | RA(deg) | DEC(deg) | m_inst | MERR | m_ref(cat) | ZP_star | ΔZP | CHI | SHARP | Status`) are saved to `PLOTS_DIR/zero_point/{TARGET_NAME}_zp_calibration_stars_used.txt`.
#
# ### What a reliable zero point looks like
#
# - At least `5` clean Milky Way foreground stars (`3` minimum only when per-star scatter is tight).
# - Per-star residuals `|ΔZP| < 0.05 mag` and master uncertainty `ZP_err < 0.03 mag`.
# - Good PSF fit quality (`CHI < 2.5`, `|SHARP| < 0.5`, `MERR < 0.05`) and no monotonic trend in `ZP_star` vs. magnitude.
#
# Why foreground Milky Way stars are used even on galaxy frames: zero point depends only on telescope, filter, atmosphere, and detector. Bright objects inside nearby galaxies (`m_R = 15-18.5`) are mostly unresolved HII regions, star clusters, or variable supergiants, which bias both PSF magnitudes and catalog photometry.
#
# ### Case-by-case tuning and parameter relaxation
#
# | Symptom or observing case | Root cause | Parameters to adjust (in Configuration cell) |
# |---|---|---|
# | Fewer than 5 ZP stars on a sparse or high-latitude field | Few bright stars (`15-19.2` mag) inside a small FOV | Pipeline automatically extends to `ZP_FAINT_FALLBACK_MAG = 20.5` and tries `ZP_BACKUP_CATALOGS` (`Gaia`, `Pan-STARRS`, `SDSS`, `APASS`). You can also raise `REF_MAG_FAINT` (`19.2` to `20.5`), relax `REF_MAG_ERR_MAX` (`0.08` to `0.12`), or raise `ZP_MATCH_RADIUS_AS` (`2.0` to `3.0`). |
# | Large nearby galaxy filling the frame (such as M101) | Diffuse disk light biases Pan-STARRS DR2 catalog magnitudes (`-0.3` to `-0.6 mag`) | Switch to `CALIBRATION_SYSTEM = 'Gaia'` (space-based DR3 photometry is immune to galaxy background; keeps clean MW foreground stars via `0.3 < BP-RP < 1.8`). Use a core-only mask (`GALAXY_SEG_NSIGMA = 6.0-10.0`) and `VARIABLE_PSF = 1` if `SHARP` varies across the chip. |
# | High `CHI` (`> 2-3`) across bright ZP stars | Spatial PSF variation, inaccurate `GAIN`/`READ_NOISE`, or bright-end nonlinearity | First check `*_psf_residuals_grid.png`, verify `GAIN`/`READ_NOISE`, try `VARIABLE_PSF = 1` (re-run Cell 1), or lower `PSF_PEAK_FRAC_MAX` (`0.65` to `0.50`). Once the PSF is clean, relax `ZP_MAX_CHI` cautiously (`2.0` to `3.5-4.0`). |
# | Large `ΔZP` scatter (`> 0.10 mag`) or magnitude drift | Crowded/blended stars, extreme stellar colors, or bright saturation | Inspect `*_zp_star_map.png` and `*_zp_calibration.png`, exclude outliers in `MANUAL_REJECT_ZP_STARS`, narrow color bounds (`ZP_COLOR_GR_MIN`/`MAX` or `ZP_GAIA_BPRP_MIN`/`MAX`), raise `REF_MAG_BRIGHT` (`15.0` to `15.5`), and tighten `ZP_MAX_SCATTER_MAG` (`0.20` to `0.10-0.12`). |
# | Southern sky (`Dec < -30°`) | Outside Pan-STARRS DR2 footprint | Set `CALIBRATION_SYSTEM = 'Gaia'` (all-sky) or `'DIRECT_VEGA'` with `DIRECT_VEGA_CATALOG = 'APASS'`. |
# | Offline or Gaia TAP outage (`< 3` Gaia matches) | No network access to GAVO/AIP TAP | Pipeline automatically falls back to Pan-STARRS/shape cuts; set `ZP_USE_GAIA_FILTER = False` to suppress queries and review `CHI`/`SHARP` manually. |
#
# Parameters not to relax: keep `EDGE_EXCL_MARGIN_PIXELS >= 40-50`, always reject extended objects (`|SHARP| > 1.0`, Gaia `RUWE >= 1.35`, Pan-STARRS extended flag), and never keep confirmed variable stars (`phot_variable_flag == 'VARIABLE'` or `rMeanPSFMagStd > 0.5`).
#
# ### Note on point sources vs. small extended galaxies
#
# DAOPHOT PSF magnitudes and the resulting PSF zero point apply to point sources (GRB afterglows, supernovae, foreground and resolved stars). Extended small galaxies (such as resolved GRB hosts) are broader than the stellar PSF, so PSF fitting misses their outer light and underestimates total flux. Measure small galaxies with large or Kron apertures and calibrate those measurements using an aperture zero point (`m_ref - m_ap_total`) on clean foreground stars.

# %%
# CELL 2: ZERO-POINT CALIBRATION & INTERACTIVE STAR REVIEW (D8)
# =====================================================================
# Optional cell override (defaults to MANUAL_REJECT_ZP_STARS from top config):
# MANUAL_REJECT_ZP_STARS = [5]  # or 'skip' to accept all clean stars without prompt

if __name__ == '__main__':
    if PIPELINE_MODE == 'semi-auto':
        if 'phot_data' in locals() and phot_data is not None:
            zp, zp_err, zp_table = calibrate_zero_point_daophot(
                als_table           = phot_data['final_als_table'],
                wcs                 = phot_data['wcs'],
                image_shape         = phot_data['image_shape'],
                target_band         = FILTER_BAND,
                pipeline_mode       = PIPELINE_MODE,
                image_path          = STACKED_IMAGE,
                manual_reject_stars = MANUAL_REJECT_ZP_STARS
            )
            print(f"\n  Adopted Zero Point: {zp:.4f} ± {zp_err:.4f}")
            plot_calibration_diagnostics(STACKED_IMAGE, zp_table, zp, zp_err)
        else:
            print("Please run CELL 1 first to generate phot_data.")
    else:
        print("Skipping CELL 2 because PIPELINE_MODE is 'auto'.")

# %% [markdown]
# ## Cell 3: Apply zero point and generate final outputs (`D9`)
#
# Applies the adopted zero point from Cell 2 to produce final calibrated photometry in `semi-auto` mode. Writes `PLOTS_DIR/{TARGET_NAME}_pipeline.log`, DS9 `.reg` overlays, `CHI`/`SHARP` diagnostic plots, and either the calibrated target magnitude (when `TARGET_RA`/`TARGET_DEC` are set) or the full stellarity-filtered calibrated star catalog (when running blind/all-star mode).

# %%
# CELL 3: APPLY ZERO-POINT & GENERATE FINAL RESULTS (D9)
# =====================================================================
if __name__ == '__main__':
    if PIPELINE_MODE == 'semi-auto':
        if 'phot_data' in locals() and phot_data is not None and not np.isnan(zp):
            final_results = finalize_photometric_results(
                phot_data     = phot_data,
                zp            = zp,
                zp_err        = zp_err,
                zp_table      = zp_table,
                image_path    = STACKED_IMAGE,
                target_name   = TARGET_NAME,
                filter_band   = FILTER_BAND,
                pipeline_mode = PIPELINE_MODE
            )
            print("\nFinal Calibrated Magnitude:", final_results.get('cal_mag'))
        else:
            print("Please run CELL 2 first to calibrate zero point.")
    else:
        print("Skipping CELL 3 because PIPELINE_MODE is 'auto'.")

# %% [markdown]
# ## Fully automated run (`auto` mode)
#
# Executes `D0` through `D9` in a single call with no interactive prompts when `PIPELINE_MODE = 'auto'` (skipping Cells 1, 2, and 3). Use this for batch reductions or clean fields after validating parameters in `semi-auto` mode.

# %%
# FULLY AUTOMATED RUN
# =====================================================================
# Runs D0-D9 end-to-end with no interactive prompts when PIPELINE_MODE == 'auto'.

if __name__ == '__main__':
    if PIPELINE_MODE == 'auto':
        final_results = run_daophot_pipeline(
            image_path            = STACKED_IMAGE,
            target_ra             = TARGET_RA,
            target_dec            = TARGET_DEC,
            target_name           = TARGET_NAME,
            filter_band           = FILTER_BAND,
            pipeline_mode         = 'auto',
            initial_target_coords = (INITIAL_TARGET_RA, INITIAL_TARGET_DEC) if 'INITIAL_TARGET_RA' in locals() else None,
            refined_target_coords = (REFINED_TARGET_RA, REFINED_TARGET_DEC) if 'REFINED_TARGET_RA' in locals() and REFINED_TARGET_RA is not None else None,
            manual_reject_stars   = MANUAL_REJECT_ZP_STARS if 'MANUAL_REJECT_ZP_STARS' in locals() else None,
        )
        print("\nFinal Calibrated Magnitude:", final_results.get('cal_mag'))
    else:
        print("Skipping FULLY AUTOMATED RUN because PIPELINE_MODE is 'semi-auto'.")
