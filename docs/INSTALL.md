# `photpipe` Installation Guide (From Scratch)

This guide takes you from a clean Linux installation to a working optical CCD reduction with `photpipe`. All core and AutoPhOT packages install rootlessly through `conda-forge` (`micromamba`, `mamba`, or `conda`), so you do not need `sudo` or system Python changes for standard operation.

---

## 1. Choose Your Setup

| Setup | Included Stages & Tools | Requirements | Best For |
| :--- | :--- | :--- | :--- |
| **Standard (Recommended)** | Core CLI + Pre-photometry (Stages 1 to 4, pure-Python backend) + AutoPhOT (Stage `5b` with SExtractor, SCAMP, SWarp, SFFT) | Miniforge / Micromamba / Conda only. No containers, no `sudo`. | Most users on any Linux distribution or HPC server |
| **Core + Pre-photometry Only** | Core CLI + Stages 1 to 4 (omit `--with-autophot`) | Single `astro_photometry` Conda environment | Users who only need calibrated stacks, WCS plate solving, or external photometry |
| **+ Standalone DAOPHOT II (`5a`, optional)** | 32-bit `i386` `daophot` and `allstar` via `scripts/setup_daophot.sh` | User-supplied `dao2.zip` on `x86_64` Linux (`ubuntu:22.04` Distrobox, native Ubuntu 22.04, Apptainer `.sif`, or `--backend adopt`) | Users who want DAOPHOT II PSF / Kron photometry alongside or instead of AutoPhOT |
| **+ Legacy PyRAF (optional)** | IRAF `zerocombine`, `flatcombine`, `ccdproc`, `imcombine` for Stages 1 and 3 | Separate `pyraf` Conda environment + `preproc.backend: pyraf` | Reproducing older IRAF workflows (not needed for normal runs) |

---

## 2. Supported Operating Systems, Architecture, and Disk Space

| Platform | Core + Stages 1 to 4 + AutoPhOT (`5b`) | Optional DAOPHOT II (`5a`, `x86_64` only) |
| :--- | :--- | :--- |
| **Ubuntu 22.04 LTS** | `scripts/install.sh` (rootless Conda) | `--backend native` or `--backend distrobox` |
| **Ubuntu 24.04+** | `scripts/install.sh` (avoids system Python PEP 668) | `--backend distrobox` or `--backend apptainer` (`libncurses5:i386` was removed from 24.04 repos; check AppArmor userns below) |
| **Arch / CachyOS / Manjaro** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (recommended) |
| **Fedora & Immutable (Silverblue, Bazzite, SteamOS)** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (recommended) |
| **Shared Servers / HPC** | `scripts/install.sh` (rootless Conda, run with `--mode auto`) | `--backend apptainer` (`.sif` image, no root or Podman daemon needed) |

- **Architecture:** Core `photpipe`, Stages 1 to 4 (pure Python), `solve-field`, and AutoPhOT (`5b`) work on both `x86_64` and `aarch64`. The pre-compiled `dao2.zip` binaries (Stage 5a) and the pre-built `astap_cli` tarball require `x86_64` Linux. On `aarch64`, use `solve-field` for Stage 4 and AutoPhOT (`5b`) for Stage 5.
- **Approximate disk space:**
  - Miniforge + `astro_photometry` core environment: ~2.0 GB
  - Optional `autophot` environment (`--with-autophot`): ~2.5 GB
  - ASTAP star database: ~250 MB (`d20`), ~500 MB (`d50`), or ~1.0 GB (`d80`)
  - Astrometry.net FOV-scoped index files: ~200 MB to ~5 GB (depends on `--fov-arcmin`)
  - Optional `ubuntu:22.04` Distrobox or Apptainer image for Stage 5a: ~350 MB

---

## 3. Step 0: Install Prerequisites (Git and Miniforge / Micromamba)

Install `git`, `curl`, and `ca-certificates` if they are not already present:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y git curl ca-certificates unzip

# Arch / CachyOS / Manjaro
sudo pacman -S --needed git curl ca-certificates unzip

# Fedora
sudo dnf install -y git curl ca-certificates unzip
```

Next, install **Miniforge** (includes `conda` and `mamba`, configured for `conda-forge` by default, with no `sudo` required):

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh"
```

Accept the prompt to initialize your shell (or run `~/miniforge3/bin/conda init`), open a new terminal, and verify:

```bash
conda --version
```

If you prefer **Micromamba** on a minimal server or HPC node, follow the official [Micromamba installation guide](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) and verify `micromamba --version`. Using Miniforge or Micromamba keeps all Python packages isolated from `/usr/bin/python3`, avoiding Ubuntu 24.04+ PEP 668 `externally-managed-environment` errors and bundling `tk` so the pre-flight GUI works without `python3-tk`.

---

## 4. Step 1: Clone the Repository

```bash
git clone https://github.com/Yashandyash30/Photometry_pipeline.git
cd Photometry_pipeline
```

To pin to a specific tagged release instead of the latest `master` commit:

```bash
git checkout v1.1-portable
```

---

## 5. Step 2: Run the Rootless Installer (`scripts/install.sh`)

Preview what the installer will do before modifying anything:

```bash
bash scripts/install.sh --with-autophot --dry-run
```

Then run either the recommended full install (Core + Stages 1 to 4 + Stage 5b AutoPhOT) or Core-only:

```bash
# Recommended: Core + Pre-photometry (Stages 1 to 4) + AutoPhOT (Stage 5b)
bash scripts/install.sh --with-autophot

# Minimal: Core + Pre-photometry (Stages 1 to 4) only
bash scripts/install.sh
```

What `scripts/install.sh` does:
1. Creates or updates `astro_photometry` from `envs/environment.yml` (Python 3.11, `numpy`, `scipy`, `astropy`, `matplotlib`, `photutils`, `astroquery`, `astroalign`, `astroscrappy`, `ccdproc`, `tk`, `astrometry` / `solve-field`, CLI packages, and editable `photpipe`).
2. When `--with-autophot` is passed, creates or updates the isolated `autophot` environment from `envs/environment-autophot.yml` (Python 3.12, `astromatic-source-extractor`, `astromatic-scamp`, `astromatic-swarp`, `fftw`, `pyfftw`, `numba`, `autophot==1.5.14`, `sfft==1.7.3`, `sip_tpv==1.1`).
3. On `x86_64` Linux, downloads headless `astap_cli` into `~/.local/bin/astap_cli` if neither `astap_cli` nor `astap` is already installed (pass `--skip-astap` to skip this step).
4. Writes or merges detected paths into `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` while preserving any existing custom keys.

### Manual Conda alternative

If you prefer creating environments directly without the shell wrapper:

```bash
conda env create -f envs/environment.yml
conda activate astro_photometry
pip install --no-deps -e .
conda env create -f envs/environment-autophot.yml   # optional (Stage 5b)
```

---

## 6. Step 3: Download Astrometry Catalogs (`scripts/download_catalogs.py`)

Plate solving (Stage 4) needs an ASTAP star database, Astrometry.net index files, or both. Catalogs are stored in `~/.local/share/photpipe/` (outside the git repository).

Preview the planned downloads first:

```bash
conda activate astro_photometry
python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10 --dry-run
```

Then download the catalogs matching your telescope field of view:

```bash
# Narrow-FOV 1m to 4m class imagers (~5' to 15' FOV, e.g. 3.6m DOT or 1.3m DFOT)
python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10

# Medium/wide-FOV telescopes (~30' to 60' FOV)
python scripts/download_catalogs.py --astap-db d50 --fov-arcmin 40

# Skip ASTAP (Astrometry.net indices only), or force re-download of existing catalogs
python scripts/download_catalogs.py --astap-db none --fov-arcmin 10
python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10 --force
```

Both `scripts/install.sh` and `scripts/download_catalogs.py` work from any current working directory when invoked by path. Existing files are skipped automatically unless `--force` is passed.

ASTAP database guide:
- `d80` (~1.13 GiB): deep catalog (80M stars), recommended for small fields (<15').
- `d50` (~859 MiB): balanced catalog (50M stars) for medium fields (15' to 45').
- `d20` (~381 MiB): fast catalog (20M stars) for wide fields (>45').

Using `--fov-arcmin` downloads only the 4200-series Astrometry.net quad scales relevant to your camera instead of the entire ~30 GB sky archive. Use `--data-dir <path>` if you want to store catalogs on a shared scratch volume.

### Optional: Online `nova.astrometry.net` API key

Local `ASTAP` and `solve-field` run first and work completely offline. If you want optional online fallback via `nova.astrometry.net`, configure an API key (never stored in `machine.yaml` or `site.yaml`):

```bash
# Interactive hidden prompt (saves to OS keyring, or falls back to chmod 600 ~/.astropy/config/astroquery.cfg)
photpipe configure-astrometry-key

# Explicit storage target, status check (never prints the key), or removal
photpipe configure-astrometry-key --storage config
photpipe configure-astrometry-key --status
photpipe configure-astrometry-key --clear

# Headless / HPC / CI alternative via environment variable
export PHOTPIPE_ASTROMETRY_API_KEY="<your-key>"
```

Privacy note: even with `publicly_visible='n'` and source-list upload (`force_image_upload=False`), `nova.astrometry.net` job logs (including solved RA/Dec) are accessible to anyone who knows the job ID. Keep unpublished transient or Target-of-Opportunity (ToO) frames on local `ASTAP` / `solve-field`.

---

## 7. Step 4: Activate the Environment and Verify (`photpipe doctor`)

Activate the core environment (no manual symlinks required):

```bash
conda activate astro_photometry   # or: micromamba activate astro_photometry
which photpipe
photpipe doctor
```

If `conda activate` reports that your shell is not initialized (common in Fish, Zsh, or freshly installed Bash), run the shell init once and open a new terminal:

```bash
conda init bash        # or: conda init zsh / conda init fish
# (For Micromamba/Mamba: micromamba shell init --shell fish)
```

Or run any command without modifying your shell config:

```bash
mamba run -n astro_photometry photpipe doctor   # or: conda run / micromamba run
```

`photpipe doctor` groups checks into five sections:
- **Config:** Shows which `machine.yaml` or `site.yaml` file was loaded and its source (`explicit`, `env`, `xdg`, `repo_site`, or fallback).
- **Required:** Verifies the `Core Python Env` (including `ccdproc`, `astroalign`, `astroscrappy`), `tkinter (GUI)`, `ASTAP + Star DB`, `solve-field + indices` (including `image2pnm` importability), and `Display / Headless`.
- **Optional: 5b:** Verifies `AutoPhOT Python Env` (`autophot`, `sfft`, `sip_tpv`) and `AutoPhOT Binaries` (`source-extractor`/`sex`, `scamp`, `swarp`) when installed; prints `OPTIONAL` if you skipped `--with-autophot`.
- **Optional: PyRAF & Optional: 5a:** Reports `Env: pyraf`, `DAOPHOT / ALLSTAR`, `Container Runtime`, and `OPT Templates`. Any optional engine you did not install prints `OPTIONAL` or `INFO` rather than `FAIL`.
- **Dev:** Reports `jupytext` (only needed if you edit `stages/stage*.py` and sync notebooks).

Every `FAIL` or `WARN` prints a suggested fix command below the table.

---

## 8. Step 5 (Optional): Install Standalone DAOPHOT II (`5a`)

Standalone DAOPHOT II is distributed under Peter Stetson's license, so this repository does not bundle `dao2.zip` binaries or bake them into container images. If you want Stage 5a, obtain your own `dao2.zip` bundle (`daophot`, `allstar`, `ndaomatch`, `ndaomaster`).

Why `ubuntu:22.04` is used: classic pre-compiled `dao2.zip` binaries are 32-bit `i386` executables linked against legacy GCC 3.4 Fortran (`libg2c.so.0`) and `libncurses5:i386`. Ubuntu 22.04 still provides `libc6:i386` and `libncurses5:i386` directly, and accepts the two legacy `i386` `.deb` packages (`gcc-3.4-base_3.4.6-6ubuntu5_i386.deb` and `libg2c0_3.4.6-6ubuntu5_i386.deb`). You do not need any `~/.bashrc` aliases or manual `.opt` setup: `templates/opt/{daophot,photo,allstar}.opt` are already included in the repository.

### Container prerequisites (for `--backend distrobox`)

Install Podman and Distrobox on your host:

```bash
# Ubuntu 24.04+
sudo apt update && sudo apt install -y podman distrobox

# Arch / CachyOS / Manjaro
sudo pacman -S --needed podman distrobox

# Fedora
sudo dnf install -y podman distrobox
```

Check rootless `/etc/subuid` and Ubuntu 24.04+ AppArmor user-namespace restrictions before running Distrobox:

```bash
grep "^$USER:" /etc/subuid /etc/subgid
cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo "not restricted"
```

If `/etc/subuid` has no entry for your user:

```bash
sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 "$USER"
```

Log out and back in for the new subuid range to take effect. On Ubuntu 24.04+, if `apparmor_restrict_unprivileged_userns` prints `1` and rootless Podman fails, configure an AppArmor profile for rootless Podman or use `--backend apptainer`.

### Run `scripts/setup_daophot.sh`

Preview any command first with `--dry-run`:

```bash
# 1. Distrobox (ubuntu:22.04) — recommended on Arch, CachyOS, Fedora, immutable distros, and Ubuntu 24.04+
bash scripts/setup_daophot.sh --backend distrobox --dao2-zip /path/to/dao2.zip

# 2. Native i386 (Ubuntu 22.04 LTS only — no container required)
bash scripts/setup_daophot.sh --backend native --dao2-zip /path/to/dao2.zip

# 3. HPC / Apptainer (.sif image)
# Optional: pre-build from containers/Containerfile (add --build-arg WITH_DS9=1 to include saods9)
podman build -t photpipe-daophot:22.04 -f containers/Containerfile .
apptainer build ~/.local/share/photpipe/photpipe-daophot.sif containers-storage:localhost/photpipe-daophot:22.04
bash scripts/setup_daophot.sh --backend apptainer \
  --sif ~/.local/share/photpipe/photpipe-daophot.sif \
  --dao2-zip /path/to/dao2.zip

# 4. Adopt an existing working Distrobox container without rebuilding
bash scripts/setup_daophot.sh --backend adopt --container <existing-box-name>
```

Offline and checksum options:
- `--debs-dir /path/to/debs`: use local copies of `gcc-3.4-base_3.4.6-6ubuntu5_i386.deb` and `libg2c0_3.4.6-6ubuntu5_i386.deb` instead of downloading from `old-releases.ubuntu.com`.
- `--skip-sha256`: skip SHA-256 verification on the legacy `.deb` packages (prints a warning; use only as a last resort if an upstream mirror changes).

`scripts/setup_daophot.sh` unpacks both flat (`daophot`) and nested (`dao2/dao2/daophot`) zip layouts into `~/.local/share/photpipe/daophot/` (or `--bin-dir`), runs a live non-interactive STDIN smoke test with `templates/opt/*.opt`, and merges `daophot.*` into `~/.config/photpipe/machine.yaml`.

Verify Stage 5a afterward:

```bash
conda activate astro_photometry
photpipe doctor
```

Confirm that `DAOPHOT / ALLSTAR` and `Container Runtime` both show `PASS`.

---

## 9. Step 6 (Optional): Legacy PyRAF Notes

Stages 1 and 3 run completely PyRAF-free when `preproc.backend` is `python` or `auto` (on any machine without PyRAF). You only need a separate `pyraf` Conda environment if you explicitly set `preproc.backend: pyraf` (or `--preproc-backend pyraf`) to run IRAF `zerocombine`, `flatcombine`, `ccdproc`, and `imcombine`. If you already have a `pyraf` environment, point `envs.pyraf_python` in `~/.config/photpipe/machine.yaml` (or set `PHOTPIPE_PYRAF_PYTHON`) to its Python binary. Note that IRAF CL splits paths on whitespace, so avoid spaces in working-directory paths when using the PyRAF backend.

---

## 10. Step 7: Machine Configuration Reference

`photpipe` resolves machine-local configuration in this precedence order:

1. `--site <path>` CLI flag
2. `$PHOTPIPE_SITE_CONFIG`
3. `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` (recommended; managed by `install.sh` and `setup_daophot.sh`)
4. `<repo>/config/site.yaml` (legacy repo-local file, gitignored)
5. Built-in defaults plus `PATH` and `~/.local/share/photpipe/` auto-discovery

### Annotated `~/.config/photpipe/machine.yaml`

```yaml
envs:
  conda_exe: "mamba"                          # micromamba | mamba | conda
  astro_env: "astro_photometry"
  autophot_env: "autophot"
  pyraf_env: "pyraf"
  astro_python: null                          # optional direct path; falls back to active sys.executable
  autophot_python: null                       # optional direct path to autophot env python
  pyraf_python: null                          # optional direct path to pyraf env python

astrometry:
  astap_bin: null                             # null = auto-discover astap_cli -> astap
  astap_db_dir: null                          # null = auto-discover ~/.local/share/photpipe/astap -> /opt/astap
  solve_field_bin: "solve-field"
  astrometry_index_dir: null                  # null = auto-discover ~/.local/share/photpipe/astrometry_indices
  astrometry_net_api_key: null                # optional; falls back to ASTROMETRY_API_KEY

daophot:
  backend: "auto"                             # auto | distrobox | apptainer | native | custom
  container_name: "photpipe-daophot"
  sif_path: null                              # Apptainer .sif path for HPC
  bin_dir: null                               # null = ~/.local/share/photpipe/daophot
  daophot_bin: "daophot"
  allstar_bin: "allstar"
  opt_template_dir: "templates/opt"
```

### Environment-variable overrides

| Variable | Overrides |
| :--- | :--- |
| `PHOTPIPE_SITE_CONFIG` | Active machine config path |
| `PHOTPIPE_CONDA_EXE` | `envs.conda_exe` |
| `PHOTPIPE_ASTRO_PYTHON` / `PHOTPIPE_AUTOPHOT_PYTHON` / `PHOTPIPE_PYRAF_PYTHON` | Direct Python binary for each env role |
| `PHOTPIPE_PREPROC_BACKEND` | Stages 1 and 3 backend (`auto`, `python`, `pyraf`) |
| `PHOTPIPE_ASTAP_BIN` / `PHOTPIPE_ASTAP_DB_DIR` | `astrometry.astap_bin` / `astap_db_dir` |
| `PHOTPIPE_SOLVE_FIELD_BIN` / `PHOTPIPE_ASTROMETRY_INDEX_DIR` | `astrometry.solve_field_bin` / `astrometry_index_dir` |
| `PHOTPIPE_ASTROMETRY_API_KEY` | Optional `nova.astrometry.net` API key (env > keyring > `~/.astropy/config/astroquery.cfg`; not stored in `machine.yaml`) |
| `PHOTPIPE_DAOPHOT_BACKEND` / `PHOTPIPE_DAOPHOT_CONTAINER` / `PHOTPIPE_DAOPHOT_SIF` | Stage 5a backend, Distrobox name, Apptainer `.sif` |
| `PHOTPIPE_DAOPHOT_BIN_DIR` / `PHOTPIPE_DAOPHOT_BIN` / `PHOTPIPE_ALLSTAR_BIN` / `PHOTPIPE_OPT_TEMPLATE_DIR` | Stage 5a binary directory, executable paths, `.opt` template dir |

---

## 11. Step 8: Run Your First Reduction End-to-End

From a directory containing raw FITS frames (or anywhere with `--config`):

```bash
conda activate astro_photometry

# Option A: Open the interactive hub (init, run/resume, classify, doctor, exit)
photpipe

# Option B: Create a run_config.yaml interactively
photpipe init

# Option C: Resume or re-run an existing pipeline with per-filter status
photpipe run -i
```

### Non-interactive CLI examples

```bash
# Dry-run to inspect the resolved execution plan
photpipe run --config run_config.yaml --dry-run

# Full pipeline across all detected filters (pure-Python Stages 1 to 4 + AutoPhOT 5b)
photpipe run --config run_config.yaml --filters all --steps 1,2,3,4,5b --preproc-backend python --mode auto

# Run Stages 1 to 4 + both DAOPHOT (5a) and AutoPhOT (5b) in semi-auto mode
photpipe run --config run_config.yaml --steps 1,2,3,4,both --mode semi-auto

# Run photometry directly on an already-reduced, WCS-calibrated external FITS image
photpipe run --config run_config.yaml --steps 5a,5b --input-image /path/to/target_{filter}_wcs.fits --mode auto

# Re-run Stage 5a in unresolved_galaxy mode even if outputs exist
photpipe run --config run_config.yaml --steps 5a --science-mode unresolved_galaxy --force
```

### `semi-auto` vs `auto` mode

- **`semi-auto`:** Opens the `tkinter` Pre-Flight Config & FITS Header Inspector before Pre-photometry and before Photometry (showing hover tooltips, live `Effective GAIN`, `Effective RDNOISE`, and `DAOPHOT RE (ADU)` previews) plus interactive Matplotlib review plots. Over headless SSH (`DISPLAY` and `WAYLAND_DISPLAY` unset), the pre-flight inspector falls back automatically to a terminal summary prompt.
- **`auto`:** Runs unattended from start to finish and tees all stdout/stderr into `<work_dir>/<filter>/logs/`.

### Output directory layout

```text
<work_dir>/
├── frames_manifest.yaml                  # Classified frame manifest (mixed_night layout)
├── shared_bias/                          # Shape-matched MasterBias reused across bands
├── autophot_direct/                      # AutoPhOT staged inputs (or autophot_subtract/)
├── autophot_direct_REDUCED/              # AutoPhOT CSV, plots, and *_autophot_report.md
└── <filter>/
    ├── run_config.yaml
    ├── 01_preproc/                       # MasterBias, MasterFlat, NormMasterFlat, BPM, fb_*.fits
    ├── 02_cosmic_ray/                    # cfb_*.fits
    ├── 03_stack/                         # <target>_<filter>_stack.fits
    ├── 04_astrometry/                    # <target>_<filter>_wcs.fits + finding chart PNG/PDF
    ├── 05_photometry/<science_mode>/     # grb | unresolved_galaxy | resolved_galaxy
    │   ├── work/                         # DAOPHOT intermediates
    │   └── output/                       # *_pipeline.log, *_summary.json, *_report.md, fwhm/, zero_point/, photometry/
    └── logs/
```

---

## 12. Step 9: Updating, Running Tests, and Uninstalling

### Updating

```bash
cd Photometry_pipeline
git pull
# Re-run install.sh if dependencies changed (or refresh the editable package only):
conda activate astro_photometry
pip install --no-deps -e .
```

### Running the unit test suite and syncing notebooks

```bash
conda activate astro_photometry
python -m unittest discover -s tests -v

# Contributors editing stages/stage*.py: sync paired notebooks (outputs stripped)
jupytext --sync stages/stage*.py
```

### Uninstalling

Remove the components you installed:

```bash
# Conda environments
conda env remove -n astro_photometry
conda env remove -n autophot              # if installed

# User config, catalogs, and unpacked dao2 binaries
rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/photpipe"
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/photpipe"
rm -f "$HOME/.local/bin/astap_cli"        # if installed by install.sh

# Optional Distrobox container
distrobox rm --force photpipe-daophot
```

---

## 13. Step 10: Troubleshooting

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `photpipe: command not found` | Core Conda env is not active | Run `conda activate astro_photometry` (or `micromamba activate astro_photometry`) |
| `error: externally-managed-environment` (PEP 668) on Ubuntu 24.04+ | Running `pip` against system `/usr/bin/python3` | Always install via `bash scripts/install.sh` or inside the `astro_photometry` Conda env |
| Distrobox / Podman fails on Ubuntu 24.04+ | Kernel sets `apparmor_restrict_unprivileged_userns=1` | Enable a rootless Podman AppArmor profile, or use `--backend apptainer` for Stage 5a |
| `subuid=MISSING` in `photpipe doctor` | Missing user range in `/etc/subuid` or `/etc/subgid` | Run `sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 "$USER"` and log out/in |
| Headless SSH (`DISPLAY=unset`) or missing `tkinter` | No X11/Wayland server or missing `tk` package | Run with `--mode auto` (or use `semi-auto` terminal fallback); install `tk` via `conda install -c conda-forge tk` |
| `libg2c.so.0`, `libncurses.so.5`, `ld-linux.so.2`, or `exec format error` in Stage 5a | Missing 32-bit `i386` runtime libraries, or running on non-`x86_64` (ARM) host | On `x86_64`, re-run `bash scripts/setup_daophot.sh --dao2-zip <path>`; on `aarch64`, use Stage 5b (AutoPhOT) |
| `ASTAP + Star DB` or `solve-field + indices` warning, or `image2pnm` error | Star catalogs missing or `solve-field` invoked outside env | Run `python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10` and check `photpipe doctor` |
| `preproc.backend='pyraf'` fails with PyRAF not found | Explicit `pyraf` backend requested without a PyRAF env | Pass `--preproc-backend python` or set `preproc.backend: auto` in `run_config.yaml` |
| Changes in `config/site.yaml` seem ignored | `~/.config/photpipe/machine.yaml` takes precedence over repo `config/site.yaml` | Edit `~/.config/photpipe/machine.yaml` (or pass `--site <path>`) and verify active path with `photpipe doctor` |
