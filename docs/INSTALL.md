# Installing `photpipe` on Linux (Cross-Distro & Headless/HPC)

`photpipe` installs **rootlessly** via `conda-forge` (`micromamba` / `mamba` / `conda`) so it works identically on **Ubuntu 22.04 LTS**, **Ubuntu 24.04+**, **Arch / CachyOS**, **Fedora**, and **headless/HPC servers** without touching system Python (immune to Ubuntu 24.04 PEP 668 `externally-managed-environment` and AppArmor userns restrictions).

## Quick Start (Stages 1–4 Pre-Photometry + Optional AutoPhOT 5b)

Stages 1–4 (bias/flat calibration, L.A.Cosmic CR removal, `astroalign` + stacking, and plate solving) and Stage 5b (AutoPhOT) run **100% PyRAF-free and container-free** on any Linux distro via Conda (`preproc.backend: auto` automatically selects the pure-Python `numpy`/`astropy`/`ccdproc` backend when PyRAF is not installed).

```bash
# 1. Install Core + Stages 1–4 (plus astap_cli into ~/.local/bin)
bash scripts/install.sh

# Or include Stage 5b (AutoPhOT + SExtractor/SCAMP/SWarp/SFFT) in an isolated env:
bash scripts/install.sh --with-autophot

# 2. Download star catalogs into ~/.local/share/photpipe/ (outside git)
python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10

# 3. Verify installation
conda activate astro_photometry
photpipe doctor
```

## Manual Environment Creation

```bash
# Core + Pre-photometry (Python 3.11 + tk + Astrometry.net solve-field)
micromamba env create -f envs/environment.yml

# Optional Stage 5b (AutoPhOT 1.5.14 + SFFT + Astromatic binaries)
micromamba env create -f envs/environment-autophot.yml
```

## Configuration Precedence

`photpipe` resolves machine-local paths in this order:
1. `--site <path>` CLI flag
2. `$PHOTPIPE_SITE_CONFIG`
3. `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` *(written automatically by `scripts/install.sh`)*
4. `<repo>/config/site.yaml` *(legacy repo-local override, gitignored)*
5. Built-in defaults + `PATH` / `~/.local/share/photpipe/` auto-discovery

Environment-variable overrides are also honored: `PHOTPIPE_ASTRO_PYTHON`, `PHOTPIPE_AUTOPHOT_PYTHON`, `PHOTPIPE_ASTAP_BIN`, `PHOTPIPE_ASTAP_DB_DIR`, `PHOTPIPE_SOLVE_FIELD_BIN`, `PHOTPIPE_ASTROMETRY_INDEX_DIR`, `ASTROMETRY_API_KEY`.

## Distro & HPC Notes

- **Ubuntu 22.04 / 24.04+**: Do not `pip install` into `/usr/bin/python3` (PEP 668 blocks it on 24.04). Using `envs/environment.yml` bundles `tk` via `conda-forge`, so `semi-auto` pre-flight GUIs work without `sudo apt install python3-tk`.
- **Arch / CachyOS / Fedora**: All C binaries (`solve-field`, `source-extractor`/`sex`, `scamp`, `swarp`, `fftw`) come from `conda-forge`; `astap_cli` is installed as a standalone binary in `~/.local/bin/astap_cli` (x86_64 Linux).
- **Headless / HPC servers**: Run `photpipe run --mode auto ...`. `astap_cli` requires no GUI libraries, and full `astap` automatically runs with `QT_QPA_PLATFORM=offscreen` when `DISPLAY`/`WAYLAND_DISPLAY` are unset.
- **Optional / Deferred Engines (PyRAF)**: PyRAF is strictly optional — Stages 1 & 3 work out of the box via the pure-Python backend (`preproc.backend: auto` or `python`, or `--preproc-backend python`).

## Stage 5a — Standalone DAOPHOT II / ALLSTAR (Optional, x86_64 Linux)

`photpipe` does **not** redistribute proprietary DAOPHOT II binaries (`dao2.zip`). Provide your own `dao2.zip` bundle and run the one-command setup helper:

```bash
# Arch / CachyOS / Fedora / Immutable distros (default: ubuntu:22.04 Distrobox)
bash scripts/setup_daophot.sh --backend distrobox --dao2-zip /path/to/dao2.zip

# Ubuntu 22.04 LTS (native i386 option — no container needed)
bash scripts/setup_daophot.sh --backend native --dao2-zip /path/to/dao2.zip

# HPC clusters (Apptainer .sif built from containers/Containerfile)
bash scripts/setup_daophot.sh --backend apptainer --dao2-zip /path/to/dao2.zip

# Adopt an already-configured Distrobox container (e.g. astro-box)
bash scripts/setup_daophot.sh --backend adopt --container astro-box
```

- **Offline / Air-gapped installs**: Pass `--debs-dir <dir>` containing `gcc-3.4-base_3.4.6-6ubuntu5_i386.deb` and `libg2c0_3.4.6-6ubuntu5_i386.deb` (SHA-256 verified by default; `--skip-sha256` opts out with a warning).
- **Ubuntu 24.04+**: `libncurses5:i386` was dropped from default 24.04 repos, so the `ubuntu:22.04` container is recommended. If `/proc/sys/kernel/apparmor_restrict_unprivileged_userns` is `1`, configure an AppArmor profile for rootless Podman or use `--backend apptainer`.
- **Optional DS9 inside container**: Build `containers/Containerfile` with `--build-arg WITH_DS9=1` (default `WITH_DS9=0`).
- **Verify**: Run `photpipe doctor` — runs a live non-interactive STDIN smoke test on both `daophot` and `allstar` and checks container/architecture prerequisites.
