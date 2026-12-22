# Photometry Pipeline (`photpipe`)

Unified CCD optical photometry pipeline spanning raw frame reduction through PSF/Kron photometry and zero-point calibration, runnable from both a hybrid CLI/TUI (`photpipe`) and Jupytext-synced Jupyter notebooks (`stages/*.py` <-> `stages/*.ipynb`).

## Pipeline Stages & Dual-Environment Architecture

| Stage | Script (`stages/`) | Conda Env | Purpose |
| :--- | :--- | :--- | :--- |
| **1** | `stage1_preproc.py` | `pyraf` | Edge trimming, 3D cube slicing, MasterBias (shape-matched reuse), MasterFlat, BPM/donut masking, optional superflat & 2D illumination flattening |
| **2** | `stage2_cosmic_ray.py` | `astro_photometry` | Cosmic-ray removal (`astroscrappy` / L.A.Cosmic) using header/preset gain & read noise |
| **3** | `stage3_align_stack.py` | `pyraf` | Fractional-crop alignment (`astroalign`) and coaddition (`PyRAF imcombine`) with effective `GAIN`, `RDNOISE`, `NCOMBINE`, `COMBINE`, `FILTER` header propagation |
| **4** | `stage4_plate_solve.py` | `astro_photometry` | Plate solving (`ASTAP`, local `solve-field`, `ref_image`, online Astrometry.net) with configurable fallback order and `astropy.wcs.WCS` verification gate |
| **5** | `stage5_daophot.py` | `astro_photometry` + DAOPHOT II / ALLSTAR | PSF photometry (`D0`–`D9`), forced photometry, `u,g,r,i,z,B,V,R,I` filter- & Dec-aware catalog routing, `grb` / `resolved_galaxy` / `unresolved_galaxy` (Kron + CoG + `ZP_ap`) modes |

## Installation & Site Setup

1. Create/activate your `pyraf` and `astro_photometry` Conda environments (with `PyYAML`, `astropy`, `numpy`, `scipy`, `matplotlib`, `photutils`, `astroscrappy`, `astroquery`, `astroalign`, and `PySide6` or `tkinter` for interactive GUI windows).
2. Install `photpipe` in editable mode inside `astro_photometry`:
   ```bash
   pip install -e .
   ```
3. Copy the site template and fill in your local machine paths (`config/site.yaml` is gitignored):
   ```bash
   cp config/site.example.yaml config/site.yaml
   ```
4. Verify your setup:
   ```bash
   photpipe doctor
   ```

## Instrument Presets

Presets live in `config/instruments/`:
- `dot_imager_4k.yaml` (3.6m DOT 4K×4K CCD Imager)
- `dot_adfosc.yaml` (3.6m DOT ADFOSC Imaging)
- `dfot_2k.yaml` (1.3m DFOT 2K×2K CCD)
- `dfot_512.yaml` (1.3m DFOT 512×512 CCD)
- `custom_template.yaml` (blank template for adding your own telescope/CCD)

> **Note:** Observatory parameters marked `# TODO: verify from observatory docs` should be cross-checked against your instrument's current readout-mode calibration tables before science runs.

## Interactive Mode (`photpipe` / `photpipe run -i`)

Running bare `photpipe` in a terminal opens an interactive menu to start a new run, classify a raw night folder, run `doctor`, or resume/re-run an existing pipeline from recent-run history (`~/.config/photpipe/history.yaml`):

```bash
# Open top-level interactive menu
photpipe

# Interactive run/resume picker (shows DONE/PENDING status per filter & stage)
photpipe run -i

# Pass a run directory directly (auto-resolves to <dir>/run_config.yaml)
photpipe run --config /path/to/GRB261010A_run -i
```

Before executing, interactive mode prints the exact reproducible `photpipe run ...` CLI command and lets you run, dry-run, or adjust options.

## CLI Quickstart

```bash
# Interactive hub (5 items: init, run/resume, classify, doctor, exit)
photpipe

# Interactive setup wizard (frame discovery + unified Stage 5a DAOPHOT / 5b AutoPhOT workflows)
photpipe init

# Interactive resume/re-run launcher with 6-column status table (1:Preproc .. 4:WCS, 5a:DAOPHOT, 5b:AutoPhOT)
photpipe run -i

# Classify a mixed raw-night directory without modifying raw files
photpipe classify /path/to/raw_night --preset dot_imager_4k

# Preview execution plan without running anything
photpipe run --config run_config.yaml --dry-run

# Unified Stage 5 engine choices via --steps (1..4, 5a/daophot, 5b/autophot, both)
photpipe run --config run_config.yaml --steps 1,2,3,4              # Pre-photometry only (up to WCS)
photpipe run --config run_config.yaml --steps 1,2,3,4,5a           # Full pipeline — DAOPHOT
photpipe run --config run_config.yaml --steps 1,2,3,4,5b           # Full pipeline — AutoPhOT
photpipe run --config run_config.yaml --steps 1,2,3,4,both         # Full pipeline — Both engines
photpipe run --config run_config.yaml --steps 5a,5b --force        # Photometry-only comparison (DAOPHOT + AutoPhOT)

# Direct AutoPhOT CLI shortcut (on existing Stage 4 *_wcs.fits)
photpipe autophot --config run_config.yaml --subtract

# GRB point-source run (semi-auto interactive Matplotlib GUI; classifier.auto_confirm=true stays non-blocking)
photpipe run --config run_config.yaml --science-mode grb --mode semi-auto

# Resolved bright galaxy field (interactive segmentation sliders + Gaia ZP)
photpipe run --config run_config.yaml --science-mode resolved_galaxy --mode semi-auto

# Compact/unresolved host galaxy (SUBSTAR neighbor subtraction + Kron/CoG + ZP_ap)
photpipe run --config run_config.yaml --science-mode unresolved_galaxy --mode semi-auto

# Multi-filter mixed-night batch run (reuses shape-matched MasterBias across bands)
photpipe run --config run_config.yaml --filters all --mode auto

# Partial run starting directly at Stage 4/5 on an existing stacked FITS
photpipe run --config run_config.yaml --from-step 4 --stacked-image /path/to/stack.fits --solver astap

# Strict plate solver (no fallback) or explicit fallback chain
photpipe run --config run_config.yaml --steps 4 --solver astrometry_local --strict-solver
photpipe run --config run_config.yaml --steps 4 --fallback-order astap,astrometry_local,ref_image
```

## Output Directory Layout

Every run writes cleanly to `<work_dir>/<filter>/` (no CWD pollution):
```text
<work_dir>/
├── frames_manifest.yaml        # Classifier audit trail (mixed_night layout)
├── shared_bias/                # Shape-matched MasterBias reused across filters
└── <filter>/
    ├── run_config.yaml         # Effective config (updated when semi-auto widgets tune params)
    ├── 01_preproc/
    ├── 02_cosmic_ray/
    ├── 03_stack/
    ├── 04_astrometry/
    ├── 05_photometry/{work,output}/
    └── logs/
```

## Jupytext Notebook Workflow

All five scripts in `stages/` are paired with `.ipynb` notebooks in `py:percent` format with embedded outputs stripped for clean Git diffs. You can open any `stages/stage*.ipynb` directly in JupyterLab or VS Code — it auto-loads `./run_config.yaml` if present or falls back to inline notebook defaults. To sync after editing:

```bash
jupytext --sync stages/*.py
```
