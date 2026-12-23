# `photpipe`: Unified CCD Optical Photometry Pipeline

`photpipe` reduces raw CCD imaging frames through calibration, cosmic-ray cleaning, alignment, stacking, plate solving, PSF and aperture photometry, and zero-point calibration. You can run it from the terminal (`photpipe` interactive menu or non-interactive CLI flags) or from Jupytext-synced notebooks (`stages/*.ipynb`).

Key capabilities:
- **Stages 1 to 4 (Pre-photometry):** Bias/flat calibration, 3D FITS cube slicing, bad pixel and dust-donut masking, optional night-sky superflat and 2D illumination flattening, L.A.Cosmic cosmic-ray cleaning (`astroscrappy`), `astroalign` registration and stacking, and WCS plate solving (`ASTAP`, local Astrometry.net `solve-field`, reference-image WCS copy, or online Astrometry.net). Stages 1 and 3 use a pure-Python `numpy`/`astropy`/`ccdproc` backend automatically when PyRAF is not installed.
- **Stage 5a (DAOPHOT II / ALLSTAR) and Stage 5b (AutoPhOT):** Run either photometry engine or both on the same WCS-solved frames. Stage 5a supports `grb`, `resolved_galaxy`, and `unresolved_galaxy` (Kron + Curve of Growth + aperture ZP) modes, gated linear color-term ZP calibration, and empirical blank-sky virtual-PSF upper limits. Stage 5b runs AutoPhOT with optional SFFT template subtraction and fixed-coordinate GRB photometry.
- **Direct external FITS input:** Skip Stages 1 to 4 and run Stage 5a or 5b directly on any pre-reduced, WCS-calibrated FITS image via `--input-image` or `photometry.input_image`.
- **Pre-flight GUI and audit reports:** In `semi-auto` mode, a `tkinter` pre-flight inspector shows live FITS header detector values, hover tooltips, and all config keys before running (falling back automatically to a terminal prompt over headless SSH). Every Stage 5 run writes a Markdown reliability audit report (`*_report.md`) with diagnostic plots.

For deeper platform reference, see [docs/INSTALL.md](docs/INSTALL.md).

---

## Choose Your Setup

| Setup | What It Includes | Requirements | Best For |
| :--- | :--- | :--- | :--- |
| **Standard (Recommended)** | Core CLI + Stages 1 to 4 (pure Python) + Stage 5b (AutoPhOT + SExtractor/SCAMP/SWarp/SFFT) | Miniforge / Micromamba / Conda only. No containers, no `sudo`. | Most users on any Linux distro or HPC cluster |
| **Optional DAOPHOT II (`5a`)** | Standalone 32-bit (`i386`) `daophot` and `allstar` via `scripts/setup_daophot.sh` | User-supplied `dao2.zip` on `x86_64` Linux (`ubuntu:22.04` Distrobox on Arch/CachyOS/Fedora/Ubuntu 24.04+, native or Distrobox on Ubuntu 22.04, Apptainer `.sif` on HPC, or `--backend adopt` for an existing container) | Users who want DAOPHOT II PSF photometry alongside or instead of AutoPhOT |
| **Optional Legacy PyRAF** | IRAF `zerocombine`, `flatcombine`, `ccdproc`, `imcombine` in Stages 1 and 3 | Separate `pyraf` Conda env + `preproc.backend: pyraf` | Users reproducing older IRAF runs (not required for normal use) |

---

## Prerequisites

| Platform | Core + Stages 1 to 4 + AutoPhOT (`5b`) | Optional DAOPHOT II (`5a`, `x86_64` only) |
| :--- | :--- | :--- |
| **Ubuntu 22.04 LTS** | `scripts/install.sh` (rootless Conda) | `--backend native` or `--backend distrobox` |
| **Ubuntu 24.04+** | `scripts/install.sh` (avoids system Python PEP 668) | `--backend distrobox` or `--backend apptainer` (`libncurses5:i386` removed from 24.04 repos) |
| **Arch / CachyOS** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (default) |
| **Fedora / Immutable** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (default) |
| **Headless / HPC** | `scripts/install.sh` (rootless Conda, `--mode auto`) | `--backend apptainer` (`.sif` image, no root or Podman needed) |

- **Environment manager:** Install [Miniforge](https://github.com/conda-forge/miniforge) or [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) first if `conda`, `mamba`, or `micromamba` is not already on your `PATH`.
- **Disk space for star catalogs:** ASTAP star databases require ~250 MB (`D20`), ~500 MB (`D50`), or ~1.0 GB (`D80`). Astrometry.net index files vary by telescope field of view (~200 MB to ~5 GB) and are stored outside this repository in `~/.local/share/photpipe/`.
- **Architecture note:** Core `photpipe`, Stages 1 to 4, and AutoPhOT (`5b`) run on `x86_64` and `aarch64`. The pre-compiled `dao2.zip` binaries for Stage 5a are 32-bit x86 (`i386`) and require an `x86_64` Linux host.

---

## Step-by-Step Installation

### Step 1: Clone the repository

```bash
git clone <repo-url> Photometry_pipeline
cd Photometry_pipeline
```

### Step 2: Install Core + Pre-photometry (+ optional AutoPhOT)

`scripts/install.sh` uses `micromamba`, `mamba`, or `conda` and isolated `<env>/bin/python -m pip` exclusively, requires no `sudo`, and avoids PEP 668 `externally-managed-environment` errors across CachyOS/Arch, Ubuntu 24.04+, Debian 12+, Fedora, and HPC.

```bash
# Preview planned commands without changing anything
bash scripts/install.sh --with-autophot --dry-run

# Recommended: Core + Stages 1 to 4 + isolated AutoPhOT (5b) env + astap_cli
bash scripts/install.sh --with-autophot

# Core + Stages 1 to 4 only (skip AutoPhOT)
bash scripts/install.sh
```

Pass `--skip-astap` if you already have `astap` or `astap_cli` installed, or `--no-global-shim` to skip creating `~/.local/bin/photpipe`. By default, `install.sh` installs a rootless global launcher at `~/.local/bin/photpipe` so you can run `photpipe` from any directory without `conda activate` (see [docs/INSTALL.md](docs/INSTALL.md) for `PATH` setup in Fish, Bash, or Zsh). It also merges detected paths into `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` without overwriting existing custom keys.

### Step 3: Download astrometry catalogs

Download an ASTAP star database and/or FOV-scoped Astrometry.net index files into `~/.local/share/photpipe/`:

```bash
# Preview planned downloads
python scripts/download_catalogs.py --profile minimal --astap-db d80 --dry-run

# Minimal (recommended to start: ASTAP D80 only, ~1.13 GiB)
python scripts/download_catalogs.py --profile minimal --astap-db d80

# Full offline (ASTAP D80 + FOV-scoped Astrometry.net indices, ~10-13 GiB at 10' FOV)
python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 10

# Check progress or resume after Ctrl+C / network drop (HTTP Range resumes .part files)
python scripts/download_catalogs.py --status --fov-arcmin 10
python scripts/download_catalogs.py --profile astrometry-only --fov-arcmin 10
```

Press `Ctrl+C` anytime to pause cleanly and re-run the same command to resume; see [docs/INSTALL.md](docs/INSTALL.md) for upgrading `minimal` to `full` and `--force` options. All scripts resolve the repository root automatically, so you can run them from any working directory by path.

Picking an ASTAP database:
- `d80` (~1.13 GiB): deep small-FOV imagers (for example 3.6m DOT 4K or ADFOSC, 6' to 15' FOV).
- `d50` (~859 MiB): medium-FOV telescopes (15' to 45' FOV).
- `d20` (~381 MiB): fast wide-FOV cameras (>45' FOV).
- **Optional online plate-solving fallback (`nova.astrometry.net`):** Run `photpipe configure-astrometry-key` (hidden prompt, stored in OS keyring or `chmod 600` `~/.astropy/config/astroquery.cfg`), or export `PHOTPIPE_ASTROMETRY_API_KEY` on HPC/CI. Keep unpublished transient/ToO frames on local `ASTAP` or `solve-field`, because `nova.astrometry.net` job logs (including solved RA/Dec) are accessible to anyone who knows the job ID.

### Step 4: Activate the environment and run `photpipe doctor`

```bash
conda activate astro_photometry   # or: micromamba activate astro_photometry
photpipe doctor
```

If `conda activate` fails in a fresh Bash, Zsh, or Fish shell, initialize your shell once (`conda init bash`, `conda init zsh`, or `conda init fish`, or `mamba shell init --shell <shell>`) and open a new terminal. You can also run commands without changing your shell using `mamba run -n astro_photometry photpipe doctor` (or `conda run` / `micromamba run`).

A healthy standard installation shows `PASS` for `Config` and all `Required` rows (`Core Python Env`, `tkinter (GUI)`, `ASTAP + Star DB`, `solve-field + indices`). Any optional engine you did not install (`AutoPhOT`, `Env: pyraf`, `DAOPHOT / ALLSTAR`) appears as `OPTIONAL` or `INFO`, which is normal and does not block running the installed stages.

### Step 5 (Optional): Set up standalone DAOPHOT II (`5a`)

Because DAOPHOT II is distributed under Peter Stetson's license, this repository never includes `dao2.zip` binaries or bakes them into container images. Supply your own `dao2.zip` bundle and run `scripts/setup_daophot.sh`:

```bash
# Arch / CachyOS / Fedora / Ubuntu 24.04+ (ubuntu:22.04 Distrobox)
bash scripts/setup_daophot.sh --backend distrobox --dao2-zip /path/to/dao2.zip

# Ubuntu 22.04 LTS native i386 (no container needed)
bash scripts/setup_daophot.sh --backend native --dao2-zip /path/to/dao2.zip

# HPC cluster (Apptainer .sif built from containers/Containerfile)
bash scripts/setup_daophot.sh --backend apptainer --dao2-zip /path/to/dao2.zip

# Adopt an existing working Distrobox container without rebuilding
bash scripts/setup_daophot.sh --backend adopt --container <existing-box-name>
```

Additional options:
- `--debs-dir <dir>`: install `gcc-3.4-base_3.4.6-6ubuntu5_i386.deb` and `libg2c0_3.4.6-6ubuntu5_i386.deb` offline instead of downloading from `old-releases.ubuntu.com`.
- `--skip-sha256`: bypass SHA-256 verification on the legacy `.deb` files (prints a warning; only use if a mirror changes).
- `--dry-run`: print planned steps without modifying containers or `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml`.

After setup completes, run `photpipe doctor` to confirm the live non-interactive STDIN smoke test passes for both `daophot` and `allstar`.

---

## Quick Start: First Reduction

### Interactive menus

```bash
# Launch the top-level menu (init, run/resume, classify, doctor, exit)
photpipe

# Create a new run_config.yaml interactively
photpipe init

# Resume or re-run an existing pipeline with per-filter DONE/PENDING status
photpipe run -i
```

### Practical CLI examples

```bash
# Preview the execution plan without running any stage
photpipe run --config run_config.yaml --dry-run

# Full pipeline across all detected filters using the pure-Python Stage 1 & 3 backend + AutoPhOT (5b)
photpipe run --config run_config.yaml --filters all --steps 1,2,3,4,5b --preproc-backend python --mode auto

# Run Stages 1 to 4 + both DAOPHOT (5a) and AutoPhOT (5b) in semi-auto mode
photpipe run --config run_config.yaml --steps 1,2,3,4,both --mode semi-auto

# Run photometry directly on an existing WCS-calibrated FITS image (skipping Stages 1 to 4)
photpipe run --config run_config.yaml --steps 5a,5b --input-image /path/to/target_{filter}_wcs.fits --mode auto

# Force re-running Stage 5a in unresolved_galaxy mode
photpipe run --config run_config.yaml --steps 5a --science-mode unresolved_galaxy --force

# Direct AutoPhOT CLI shortcut with template subtraction
photpipe autophot --config run_config.yaml --subtract
```

In `semi-auto` mode, `photpipe` opens the pre-flight `tkinter` config inspector and interactive Matplotlib review windows when a display is available, and falls back to a terminal prompt automatically over headless SSH. In `auto` mode, every stage runs unattended with tee'd log files.

---

## Output Layout and Reports

Each run writes under `<work_dir>` without cluttering the current working directory:

```text
<work_dir>/
├── frames_manifest.yaml                  # Auto-classified frame list (mixed_night layout)
├── shared_bias/                          # Shape-matched MasterBias reused across filters
├── 05_photometry/
│   └── photometry_summary.csv            # Consolidated 19-col Stage 5a (DAOPHOT) CSV across filters (mode/coord-gated)
├── autophot_direct/                      # Staged AutoPhOT (5b) inputs + autophot_run.log (or autophot_subtract/)
├── autophot_direct_REDUCED/              # Stage 5b outputs (or autophot_subtract_REDUCED/)
│   ├── LightCurve_Output.csv
│   ├── photometry_summary.csv            # Consolidated 19-col Stage 5b (AutoPhOT) CSV (mode/coord-gated)
│   ├── autophot_run.log
│   ├── <stem>_autophot_pipeline.log
│   ├── <stem>_autophot_summary.json
│   ├── <stem>_autophot_report.md
│   └── <stem>/                           # Per-image AutoPhOT plots, Calib_<stem>.csv, and internal logs
└── <filter>/
    ├── run_config.yaml                   # Effective per-filter config
    ├── 01_preproc/                       # stage1_trim_check.png + bias/, flats/, science/ (t*.fits when trimmed, Master*, BPM, fb_*.fits)
    ├── 02_cosmic_ray/                    # cfb_*.fits
    ├── 03_stack/                         # <target>_<filter>_stack.fits
    ├── 04_astrometry/                    # <target>_<filter>_wcs.fits, finding chart PNG/PDF, solver_tmp/
    ├── 05_photometry/
    │   └── <science_mode>/               # grb | unresolved_galaxy | resolved_galaxy
    │       ├── run_config.yaml           # Mode-specific config snapshot
    │       ├── work/                     # DAOPHOT intermediates (img.fits, .coo, .als, .psf)
    │       └── output/
    │           ├── <target>_pipeline.log
    │           ├── <target>_<filter>_summary.json
    │           ├── <target>_<filter>_<mode>_report.md
    │           ├── fwhm/
    │           ├── zero_point/           # ZP & color-term diagnostic PNGs
    │           └── photometry/           # Target PSF residual, radial profile, PSF map, finding chart PNGs
    └── logs/                             # Timestamped pipeline and per-stage logs
```

Note: `photometry_summary.csv` is written when `science_mode` is `grb` or `unresolved_galaxy`, or whenever target coordinates are supplied (upserted by `(GRBname, Filter, UTC(DATE-OBS))`). In standalone Stage 5a notebook runs without a `run_config.yaml`, it falls back to `<PLOTS_DIR>/photometry_summary.csv`.

---

## Config Precedence and Environment Overrides

Machine-local paths are resolved in this order:

1. `--site <path>` CLI flag
2. `$PHOTPIPE_SITE_CONFIG`
3. `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` (recommended; written by `scripts/install.sh` and `scripts/setup_daophot.sh`)
4. `<repo>/config/site.yaml` (legacy repo-local override, gitignored)
5. Built-in defaults plus `PATH` and `~/.local/share/photpipe/` auto-discovery

Supported environment-variable overrides:
- Python environments: `PHOTPIPE_CONDA_EXE`, `PHOTPIPE_ASTRO_PYTHON`, `PHOTPIPE_AUTOPHOT_PYTHON`, `PHOTPIPE_PYRAF_PYTHON`, `PHOTPIPE_PREPROC_BACKEND`
- Plate solving: `PHOTPIPE_ASTAP_BIN`, `PHOTPIPE_ASTAP_DB_DIR`, `PHOTPIPE_SOLVE_FIELD_BIN`, `PHOTPIPE_ASTROMETRY_INDEX_DIR`, `ASTROMETRY_API_KEY`
- Stage 5a DAOPHOT II: `PHOTPIPE_DAOPHOT_BACKEND`, `PHOTPIPE_DAOPHOT_CONTAINER`, `PHOTPIPE_DAOPHOT_SIF`, `PHOTPIPE_DAOPHOT_BIN_DIR`, `PHOTPIPE_DAOPHOT_BIN`, `PHOTPIPE_ALLSTAR_BIN`, `PHOTPIPE_OPT_TEMPLATE_DIR`

Instrument presets live in `config/instruments/` (`dot_imager_4k.yaml`, `dot_adfosc.yaml`, `dfot_2k.yaml`, `dfot_512.yaml`, and `custom_template.yaml`).

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `photpipe: command not found` | `astro_photometry` Conda env is not active | Run `conda activate astro_photometry` (or `micromamba activate astro_photometry`) |
| Distrobox / Podman fails on Ubuntu 24.04+ | AppArmor sets `apparmor_restrict_unprivileged_userns=1` | Enable a rootless Podman AppArmor profile, or use `--backend apptainer` for Stage 5a |
| `subuid=MISSING` in `photpipe doctor` | User lacks rootless UID/GID ranges in `/etc/subuid` | Run `sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $USER` and log out/in |
| Headless SSH session (`DISPLAY=unset`) | No X11/Wayland server | Run with `--mode auto`; `semi-auto` also falls back to a terminal prompt automatically |
| `libg2c.so.0`, `libncurses.so.5`, or `exec format error` in Stage 5a | Missing 32-bit `i386` runtime libs, or non-`x86_64` host | On `x86_64`, re-run `bash scripts/setup_daophot.sh --dao2-zip <path>`; on ARM/`aarch64`, use Stage 5b (AutoPhOT) |
| `ASTAP + Star DB` or `solve-field + indices` warning in `doctor` | Star catalogs not downloaded yet | Run `python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10` |
| `preproc.backend='pyraf'` fails with PyRAF missing | Explicit `pyraf` requested on a PyRAF-free machine | Pass `--preproc-backend python` or set `preproc.backend: auto` in `run_config.yaml` |

---

## Contributing, Tests, and Notebooks

- **Run the unit test suite:**
  ```bash
  python -m unittest discover -s tests -v
  ```
- **Sync Jupytext notebooks:** All stage scripts in `stages/stage*.py` are paired with `stages/stage*.ipynb` (`py:percent` format, outputs stripped). After editing any stage script, run:
  ```bash
  jupytext --sync stages/stage*.py
  ```
