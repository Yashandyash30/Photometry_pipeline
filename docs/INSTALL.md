# `photpipe` Installation Guide (From Scratch)

Follow **Steps 0 through 5** in order to reach a clean, zero-`WARN` `photpipe doctor` check on any Linux machine. All required packages and AutoPhOT install rootlessly via `conda-forge` (`micromamba`, `mamba`, or `conda`), with no `sudo` or system Python changes.

---

## Quick Overview & Setup Map

| Track | Steps | Disk Space | What You Get |
| :--- | :--- | :--- | :--- |
| **Core Pipeline (Required, zero `WARN`s)** | Steps 0 to 5 | ~3.2 GB (`minimal` ASTAP D80) or ~12 to 16 GB (`full` at 10' FOV) | Core CLI, pure-Python Stages 1 to 4 (calibration, CR removal, alignment, stacking, WCS plate solving), `tkinter` pre-flight GUI, `~/.config/photpipe/machine.yaml` |
| **Optional A: AutoPhOT (`5b`)** | Pass `--with-autophot` in Step 2 (or add later) | +2.5 GB | Isolated `autophot` env with SExtractor, SCAMP, SWarp, SFFT template subtraction |
| **Optional B: DAOPHOT II (`5a`)** | Optional Add-on B (`x86_64` only) | +350 MB | Standalone 32-bit `i386` `daophot` + `allstar` using your own `dao2.zip` |
| **Optional C: Legacy PyRAF** | Optional Add-on C | +1.5 GB | Optional IRAF backend (`preproc.backend: pyraf`); not needed for normal runs |
| **Optional D: Online `nova.astrometry.net` Key** | Optional Add-on D | 0 MB | Optional online WCS fallback via `photpipe configure-astrometry-key` |

Uninstalled optional add-ons appear as `OPTIONAL` or `INFO` in `photpipe doctor`, never as `WARN` or `FAIL`.

---

## Supported Operating Systems, Architecture, and Disk Space

| Platform | Core + Stages 1 to 4 + AutoPhOT (`5b`) | Optional DAOPHOT II (`5a`, `x86_64` only) |
| :--- | :--- | :--- |
| **Ubuntu 22.04 LTS** | `scripts/install.sh` (rootless Conda) | `--backend native` or `--backend distrobox` |
| **Ubuntu 24.04+** | `scripts/install.sh` (avoids system Python PEP 668) | `--backend distrobox` or `--backend apptainer` (check AppArmor userns below) |
| **Arch / CachyOS / Manjaro** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (recommended) |
| **Fedora & Immutable (Silverblue, Bazzite, SteamOS)** | `scripts/install.sh` (rootless Conda) | `--backend distrobox` (recommended) |
| **Shared Servers / HPC** | `scripts/install.sh` (rootless Conda, run with `--mode auto`) | `--backend apptainer` (`.sif`, no root or Podman daemon) |

- **Architecture:** Core `photpipe`, Stages 1 to 4, `solve-field`, and AutoPhOT (`5b`) work on both `x86_64` and `aarch64`. Pre-built `astap_cli` and 32-bit `dao2.zip` binaries require `x86_64` Linux. On `aarch64`, use `solve-field` for Stage 4 and AutoPhOT (`5b`) for Stage 5.

---

## Step 0: Install Prerequisites (Git and Miniforge / Micromamba)

Install `git`, `curl`, `ca-certificates`, and `unzip` if missing:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y git curl ca-certificates unzip

# Arch / CachyOS / Manjaro
sudo pacman -S --needed git curl ca-certificates unzip

# Fedora
sudo dnf install -y git curl ca-certificates unzip
```

Install **Miniforge** (includes `conda` and `mamba`, configured for `conda-forge`, no `sudo` needed):

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
bash "Miniforge3-Linux-$(uname -m).sh"
```

Accept the shell initialization prompt, open a new terminal, and **verify**:

```bash
conda --version    # or: mamba --version / micromamba --version
```

Using Miniforge or Micromamba avoids Ubuntu 24.04+ PEP 668 `externally-managed-environment` errors and bundles `tk` so the `semi-auto` pre-flight GUI works without system `python3-tk`.

---

## Step 1: Clone the Repository

```bash
git clone https://github.com/Yashandyash30/Photometry_pipeline.git
cd Photometry_pipeline
```

To check out a tagged release instead of `master`:

```bash
git checkout v1.1-portable
```

> **Note (`master` recommended):** `master` includes newer cross-Linux PEP 668 `pip` isolation, catalog download profiles/HTTP Range resume, AutoPhOT GitHub tarball installation, and `photpipe configure-astrometry-key` updates that are not in the older `v1.1-portable` tag. Stay on `master` unless you specifically need that historical baseline.

**Verify:**

```bash
ls scripts/install.sh scripts/download_catalogs.py envs/environment.yml
```

---

## Step 2: Run the Rootless Installer (`scripts/install.sh`)

Running `scripts/install.sh` satisfies four `photpipe doctor` checks automatically:
1. Creates or updates `astro_photometry` from `envs/environment.yml` and installs `photpipe` editable via the environment's own `"$ENV_PREFIX/bin/python" -m pip install --no-deps -e .` (isolated from host `pip.conf`, `PYTHONPATH`, and system Python, so PEP 668 distros such as CachyOS/Arch, Ubuntu 24.04+, Debian 12+, Fedora, and immutable Linux never hit `externally-managed-environment` errors and never need `sudo` or `--break-system-packages`).
2. Installs headless `astap_cli` into `~/.local/bin/astap_cli` on `x86_64` Linux (unless `--skip-astap` is passed or `astap` is already present).
3. Writes or merges `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` (eliminating the `machine/site.yaml` fallback `WARN` while preserving any existing custom keys).
4. With `--with-autophot`, also creates or updates the isolated `autophot` (Stage `5b`) environment and installs `Astro-Sean/autophot`, `sfft==1.7.3`, and `sip_tpv==1.1` via that environment's isolated `python -m pip`.

At the end of an interactive terminal run (after the core install finishes), `scripts/install.sh` asks one optional `[y/N]` question (default **No**) offering to run `photpipe configure-astrometry-key`. It automatically skips prompting on non-TTY/headless/CI runs, `--dry-run`, `--non-interactive`, or if an API key is already configured.

Supported flags: `--with-autophot`, `--skip-astap`, `--no-global-shim`, `--non-interactive`, `--dry-run`.

Preview first with `--dry-run`, then run the installer (safe to re-run; existing environments are updated in place):

```bash
# Preview planned commands
bash scripts/install.sh --with-autophot --dry-run

# Standard install (Core + Stages 1 to 4 + Stage 5b AutoPhOT)
bash scripts/install.sh --with-autophot

# Core + Stages 1 to 4 only (skip AutoPhOT)
bash scripts/install.sh
```

### Manual Conda fallback

Always invoke `python -m pip` inside the Conda environment (never bare `pip`, which can resolve to system `/usr/bin/pip` on PEP 668 distros):

```bash
conda env create -f envs/environment.yml
conda run -n astro_photometry python -m pip install --no-deps -e .

# Optional (Stage 5b AutoPhOT): install Astro-Sean/autophot from GitHub tarball (PyPI `autophot` is unrelated)
conda env create -f envs/environment-autophot.yml
conda run -n autophot python -m pip install \
  "https://github.com/Astro-Sean/autophot/archive/f3b8eaae64ca9f5dfc13014e510365d5446c04ea.tar.gz" \
  "sfft==1.7.3" "sip_tpv==1.1"
```

**Verify:**

```bash
ls -la "${XDG_CONFIG_HOME:-$HOME/.config}/photpipe/machine.yaml" "$HOME/.local/bin/astap_cli"
```

---

## Step 3: Make `photpipe` Globally Callable (No `conda activate` Needed)

By default, `photpipe` is installed inside `envs/astro_photometry/bin/` so its packages stay isolated from system Python (avoiding Ubuntu 24.04 PEP 668 errors and requiring no `sudo`). To save you from activating the Conda environment every time, `scripts/install.sh` automatically creates a rootless launcher at `~/.local/bin/photpipe` (pass `--no-global-shim` to skip it if you prefer activating manually).

### Ensure `~/.local/bin` is on your `PATH`

If `photpipe` is not found in a new terminal, add `~/.local/bin` to your shell `PATH` once:

```bash
# Fish
fish_add_path ~/.local/bin

# Bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc

# Zsh
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

### Manual launcher creation (if you installed manually via `envs/environment.yml` or used `--no-global-shim`)

```bash
ENV_BIN="$(conda run -n astro_photometry python -c 'import pathlib, sys; print(pathlib.Path(sys.executable).resolve().parent)')"
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/photpipe" <<EOF
#!/usr/bin/env bash
# photpipe global launcher
export PATH="$ENV_BIN:\$PATH"
exec "$ENV_BIN/photpipe" "\$@"
EOF
chmod +x "$HOME/.local/bin/photpipe"
```

*(Optional multi-user single machine: `sudo ln -sf ~/.local/bin/photpipe /usr/local/bin/photpipe`.)*

### Verify (in a new terminal without activating `astro_photometry`)

```bash
which photpipe
photpipe --help
```

### Activating the environment for repo scripts or notebooks

You still only need `conda activate astro_photometry` (or `mamba run -n astro_photometry ...`) when running standalone repository scripts like `scripts/download_catalogs.py` or Jupyter notebooks:

```bash
conda activate astro_photometry   # or: mamba activate astro_photometry / micromamba activate astro_photometry
```

If activation fails in a fresh Fish, Zsh, or Bash shell (`CondaError: Run 'conda init'`), initialize your shell once (`conda init bash`, `conda init zsh`, or `conda init fish`, or `mamba shell init --shell fish`) and open a new terminal, or use `mamba run -n astro_photometry ...`.

---

## Step 4: Download Local Plate-Solving Catalogs (`scripts/download_catalogs.py`)

Catalogs install into `~/.local/share/photpipe/` (outside the git repository). Both `scripts/install.sh` and `scripts/download_catalogs.py` work from any working directory when invoked by path.

### Choose a catalog profile

| Profile | Command | Download Size | Recommended When |
| :--- | :--- | :--- | :--- |
| **Option A: Minimal (Recommended to start)** | `python scripts/download_catalogs.py --profile minimal --astap-db d80` | ~1.13 GiB (`d80`), ~859 MiB (`d50`), ~381 MiB (`d20`) | Fast setup; local ASTAP solves most fields in <1 s (`d80` for <15' FOV, `d50` for 15' to 45', `d20` for >45') |
| **Option B: Full Offline** | `python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 10` | ~11.0 GiB total (~15 GB free recommended) | Offline backup with ASTAP D80 (~1.13 GiB) plus local `solve-field` from ~10' through wide-field/finder frames (`4202`–`4210`, 183 files, ~9.85 GiB: `4202` ~4.8, `4203` ~2.5, `4204` ~1.3, `4205` ~0.65, `4206`–`4210` ~0.60 GiB) |
| **Option C: Astrometry.net Only** | `python scripts/download_catalogs.py --profile astrometry-only --fov-arcmin 10` | ~9.3 GiB at 10' FOV | ASTAP is already installed and you only want `solve-field` index tiles (`4202`–`4205`) |

> **Narrow-FOV note (3.6m DOT 4K Imager, ~6.8' FOV):** Local `solve-field` needs the `4201` index series (`2.8'`–`4.0'` quads, ~8.4 GiB extra) for ~6.8' frames—pass `--fov-arcmin 6.8` to `scripts/download_catalogs.py` to include `4201` automatically (or rely on `astap_cli` + `d80` on hosts with glibc >= 2.34).
>
> **Sub-2' instrument footnote (e.g. 3.6m DOT TIRCAM2, `86.5" × 86.5"`, ~1.44' FOV):** Option B cannot cover sub-`2'` fields because standard Astrometry.net `4200`-series indices stop at `4200` (`~2.0'`–`2.8'`). Those instruments require custom-built indices (for example Gaia/2MASS via `build-astrometry-index`) or manual/reference-image WCS matching (`--solver ref_image`).

Want to skip local catalog downloads altogether and rely on online solving? Jump to **[Optional D: Online `nova.astrometry.net` API Key](#optional-d-online-novaastrometrynet-api-key)** to configure `photpipe configure-astrometry-key`.

### Preview and check progress anytime

```bash
# Preview URLs, sizes, and complete/partial/pending counts without downloading
python scripts/download_catalogs.py --profile minimal --astap-db d80 --dry-run
python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 10 --dry-run

# Inspect installed catalogs and partial .part files (read-only, no network)
python scripts/download_catalogs.py --status --fov-arcmin 10
```

### Pause, Resume Later, and Upgrade Minimal to Full

- **Safe pause:** Press `Ctrl+C` at any time. `download_catalogs.py` flushes and keeps the open `.part` file plus all completed `.fits` tiles, prints the exact resume command, and exits cleanly (status `130`).
- **Resume an interrupted download:** Re-run the exact same command. Existing ASTAP files and valid `index-*.fits` tiles are skipped automatically, and any `.part` file resumes via HTTP `Range` (`206 Partial Content`) from its saved byte offset:
  ```bash
  python scripts/download_catalogs.py --profile minimal --astap-db d80
  # or:
  python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 10
  ```
- **Upgrade later from `minimal` to `full`:** Run the `--profile full` command (or `--profile astrometry-only --fov-arcmin 10`). Already-extracted ASTAP D80 files are skipped automatically without re-downloading 1.13 GiB.
- **Force clean re-download:** Pass `--force` to clear stale `.part` files and re-download everything.
- **Manual `curl` resume fallback (if a SourceForge mirror drops repeatedly):**
  ```bash
  curl -fSL -C - -A "curl/8.0" \
    "https://sourceforge.net/projects/astap-program/files/star_databases/d80_star_database.deb/download" \
    -o "$HOME/.local/share/photpipe/astap/d80_star_database.deb.part"
  ```
  Then re-run `python scripts/download_catalogs.py --profile minimal --astap-db d80` to finish and extract it.

**Verify (zero missing files and zero leftover `.part` files):**

```bash
python scripts/download_catalogs.py --status --fov-arcmin 10
```

---

## Step 5: Zero-`WARN` Checkpoint (`photpipe doctor`)

Run `photpipe doctor`:

```bash
photpipe doctor
```

After completing Steps 0 through 4 (`minimal` or `full`), **`Config` and every `Required` row pass with zero `WARN`s** (with `minimal`, `ASTAP + Star DB` is `PASS` and `solve-field + indices` shows `WARN` only until you add Astrometry.net indices; with `full`, every `Required` row is `PASS`):

```text
Section          Check                          Status    Details
Config           machine/site.yaml              PASS      ~/.config/photpipe/machine.yaml (source=xdg)
Required         Core Python Env                PASS      .../envs/astro_photometry/bin/python | pkgs OK
Required         tkinter (GUI)                  PASS      Tk 8.6 (semi-auto pre-flight GUI ready)
Required         ASTAP + Star DB                PASS      bin=.../astap_cli | db=.../astap (1476 files: D80)
Required         solve-field + indices          PASS      bin=.../solve-field | image2pnm OK | indices=156
Required         Display / Headless             PASS      DISPLAY=... (or INFO on headless SSH)
Optional: 5b     AutoPhOT (Stage 5b)            OPTIONAL  Not configured (or PASS if --with-autophot used)
Optional: PyRAF  Env: pyraf                     OPTIONAL  Stages 1 & 3 work out of the box via pure-Python
Optional: 5a     DAOPHOT / ALLSTAR              OPTIONAL  Not installed (optional; setup via setup_daophot.sh)
Optional: 5a     Container Runtime              INFO      arch=x86_64, ...
Optional         Online Astrometry.net API Key  OPTIONAL  not configured (local ASTAP/solve-field work offline)
```

### If you see a `WARN` or `FAIL`

| Row | Fix |
| :--- | :--- |
| `machine/site.yaml` (`WARN`) | Re-run Step 2 (`bash scripts/install.sh`) to generate `~/.config/photpipe/machine.yaml` |
| `ASTAP + Star DB` (`WARN`) | Confirm `~/.local/bin/astap_cli` from Step 2 and run Step 4 (`--profile minimal --astap-db d80`) |
| `solve-field + indices` (`WARN` / `FAIL`) | Run Step 4 with `--profile astrometry-only --fov-arcmin 10` (or rely on ASTAP if `ASTAP + Star DB` is `PASS`) |
| `tkinter (GUI)` (`WARN`) | Run `conda install -n astro_photometry -c conda-forge tk` |

---

## Optional Add-ons

### Optional A: AutoPhOT (Stage `5b`)

If you skipped `--with-autophot` in Step 2, add it anytime:

```bash
bash scripts/install.sh --with-autophot
photpipe doctor
```

### Optional B: Standalone DAOPHOT II (Stage `5a`, BYO `dao2.zip`, `x86_64` only)

DAOPHOT II is licensed by Peter Stetson, so this repository does not bundle `dao2.zip` or bake proprietary binaries into container images. `templates/opt/{daophot,photo,allstar}.opt` are already included in this repo, and no `~/.bashrc` aliases are required.

Install Podman + Distrobox for `--backend distrobox`:

```bash
# Ubuntu 24.04+
sudo apt update && sudo apt install -y podman distrobox
# Arch / CachyOS / Manjaro
sudo pacman -S --needed podman distrobox
# Fedora
sudo dnf install -y podman distrobox
```

Check `/etc/subuid` and Ubuntu 24.04+ AppArmor userns before creating a Distrobox container:

```bash
grep "^$USER:" /etc/subuid /etc/subgid
cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo "not restricted"
```

If `/etc/subuid` has no entry for `$USER`, run `sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 "$USER"` and log out/in. On Ubuntu 24.04+, if `apparmor_restrict_unprivileged_userns` is `1` and rootless Podman fails, enable a rootless Podman AppArmor profile or use `--backend apptainer`.

Run `scripts/setup_daophot.sh` for your backend:

```bash
# Arch / CachyOS / Fedora / Immutable / Ubuntu 24.04+ (ubuntu:22.04 Distrobox)
bash scripts/setup_daophot.sh --backend distrobox --dao2-zip /path/to/dao2.zip

# Ubuntu 22.04 LTS native i386 (no container needed)
bash scripts/setup_daophot.sh --backend native --dao2-zip /path/to/dao2.zip

# HPC / Apptainer (.sif built from containers/Containerfile; pass --build-arg WITH_DS9=1 to include saods9)
podman build -t photpipe-daophot:22.04 -f containers/Containerfile .
apptainer build ~/.local/share/photpipe/photpipe-daophot.sif containers-storage:localhost/photpipe-daophot:22.04
bash scripts/setup_daophot.sh --backend apptainer \
  --sif ~/.local/share/photpipe/photpipe-daophot.sif \
  --dao2-zip /path/to/dao2.zip

# Adopt an existing working Distrobox container
bash scripts/setup_daophot.sh --backend adopt --container <existing-box-name>
```

Pass `--debs-dir /path/to/debs` for offline `gcc-3.4-base_3.4.6-6ubuntu5_i386.deb` + `libg2c0_3.4.6-6ubuntu5_i386.deb` installs (`--skip-sha256` opts out of SHA-256 verification with a warning). Re-run `photpipe doctor` to confirm `DAOPHOT / ALLSTAR` and `Container Runtime` pass.

### Optional C: Legacy PyRAF

Stages 1 and 3 run PyRAF-free via `preproc.backend: auto` / `python`. Only set `preproc.backend: pyraf` (or `--preproc-backend pyraf`) if you maintain a separate `pyraf` environment (`envs.pyraf_python` in `machine.yaml` or `PHOTPIPE_PYRAF_PYTHON`). Avoid spaces in working-directory paths when using PyRAF.

### Optional D: Online `nova.astrometry.net` API Key

Local `ASTAP` and `solve-field` run first and work offline. You can get a free API key from `https://nova.astrometry.net/api_help` to enable optional online fallback via `nova.astrometry.net` (never stored in `machine.yaml` or `site.yaml`):

```bash
# Interactive hidden prompt (saves to OS keyring, or falls back to chmod 600 ~/.astropy/config/astroquery.cfg)
photpipe configure-astrometry-key

# Explicit storage, status check (never prints the key), or removal
photpipe configure-astrometry-key --storage config
photpipe configure-astrometry-key --status
photpipe configure-astrometry-key --clear

# Headless / HPC / CI alternative
export PHOTPIPE_ASTROMETRY_API_KEY="<your-key>"
```

- **When you are asked:** Stages 1–5 never pause to prompt for an API key mid-run. Key setup is only offered optionally at the end of an interactive `scripts/install.sh` run, or invoked manually with `photpipe configure-astrometry-key`.
- **How Stage 4 uses it:** `astrometry_online` is already the final entry in the default `plate_solve.fallback_order` (`["astap", "astrometry_local", "ref_image", "astrometry_online"]`). Under default `plate_solve.solver: auto`, Stage 4 automatically falls back to `nova.astrometry.net` only if the earlier local solvers fail and a key is configured (otherwise it logs an `INFO` message and skips online solving cleanly). You can also select it directly with `--solver astrometry_online` (or `plate_solve.solver: astrometry_online`).

Privacy note: even with `publicly_visible='n'` and source-list upload (`force_image_upload=False`), `nova.astrometry.net` job logs (including solved RA/Dec) are accessible to anyone who knows the job ID. Keep unpublished transient or Target-of-Opportunity (ToO) frames on local `ASTAP` / `solve-field`.

---

## First Reduction Quick Start

```bash
conda activate astro_photometry

# Interactive hub (init, run/resume, classify, doctor, exit)
photpipe

# Or non-interactive CLI examples:
photpipe run --config run_config.yaml --dry-run
photpipe run --config run_config.yaml --filters all --steps 1,2,3,4,5b --preproc-backend python --mode auto
photpipe run --config run_config.yaml --steps 1,2,3,4,both --mode semi-auto
photpipe run --config run_config.yaml --steps 5a,5b --input-image /path/to/target_{filter}_wcs.fits --mode auto
photpipe run --config run_config.yaml --steps 5a --science-mode unresolved_galaxy --force
```

`semi-auto` opens the `tkinter` Pre-Flight Config & FITS Header Inspector (with hover tooltips and live `Effective GAIN` / `DAOPHOT RE (ADU)` preview) and falls back automatically to a terminal prompt over headless SSH. `auto` runs unattended and writes logs under `<work_dir>/<filter>/logs/`.

---

## Machine Configuration Precedence

1. `--site <path>` CLI flag
2. `$PHOTPIPE_SITE_CONFIG`
3. `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml` (recommended; managed by `install.sh` and `setup_daophot.sh`)
4. `<repo>/config/site.yaml` (legacy repo-local override, gitignored)
5. Built-in defaults plus `PATH` and `~/.local/share/photpipe/` auto-discovery

Key environment-variable overrides: `PHOTPIPE_CONDA_EXE`, `PHOTPIPE_ASTRO_PYTHON`, `PHOTPIPE_AUTOPHOT_PYTHON`, `PHOTPIPE_PYRAF_PYTHON`, `PHOTPIPE_PREPROC_BACKEND`, `PHOTPIPE_ASTAP_BIN`, `PHOTPIPE_ASTAP_DB_DIR`, `PHOTPIPE_SOLVE_FIELD_BIN`, `PHOTPIPE_ASTROMETRY_INDEX_DIR`, `PHOTPIPE_ASTROMETRY_API_KEY`, `PHOTPIPE_DAOPHOT_BACKEND`, `PHOTPIPE_DAOPHOT_CONTAINER`, `PHOTPIPE_DAOPHOT_SIF`, `PHOTPIPE_DAOPHOT_BIN_DIR`, `PHOTPIPE_DAOPHOT_BIN`, `PHOTPIPE_ALLSTAR_BIN`, `PHOTPIPE_OPT_TEMPLATE_DIR`.

---

## Updating an Existing Installation

Follow these steps whenever new commits are pushed to `origin/master`.

### 1. Pull the latest commits cleanly

```bash
cd ~/Photometry_pipeline   # or wherever you cloned the repository
git status --short
git pull --ff-only origin master
git log -3 --oneline
```

- `--ff-only` stops if your local branch has diverged from `origin/master`, preventing accidental merge commits.
- If `git status --short` shows local edits to tracked files, stash them before pulling and re-apply afterward if still needed:
  ```bash
  git stash push -u -m "local-changes"
  git pull --ff-only origin master
  git stash pop
  ```

### 2. Refresh the editable install, scripts, and environment

- **Fast code or metadata refresh** (when dependencies and system helpers did not change):
  ```bash
  conda run -n astro_photometry python -m pip install --no-deps -e .
  ```
  Keep `--no-deps` before `-e`. If `astro_photometry` is already active in your shell, `python -m pip install --no-deps -e .` works directly. If a global `pip.conf` or `PIP_REQUIRE_VIRTUALENV=1` interferes, run `bash scripts/install.sh` instead so `pip` runs in an isolated environment.

- **Full script, shim, and dependency refresh** (recommended whenever `scripts/install.sh`, `envs/environment.yml`, launcher shims, or `astap_cli` probes change):
  ```bash
  bash scripts/install.sh                  # Core + Stages 1 to 4
  bash scripts/install.sh --with-autophot  # Include Stage 5b AutoPhOT if used on this host
  ```
  Add `--non-interactive` for headless or scripted updates, or `--skip-astap` / `--no-global-shim` if you manage those separately. Re-running `scripts/install.sh` updates Conda packages in place, refreshes the editable install and `~/.local/bin/photpipe` shim, and re-runs the `astap_cli` glibc probe while preserving custom keys in `~/.config/photpipe/machine.yaml`, your science data directories, and any saved `nova.astrometry.net` API key.

- **Other scripts under `scripts/`:**
  - `scripts/download_catalogs.py`: run only if you want to inspect or add plate-solving catalogs (see Step 3 below).
  - `scripts/setup_daophot.sh`: re-run only if you use optional Stage `5a` DAOPHOT II and container or runtime definitions changed.
  - `scripts/audit_run.py`: standalone post-run photometry audit helper; no refresh step is needed on update.

### 3. Sync plate-solving catalogs if FOV coverage changed (optional)

Check what is already installed before downloading anything:

```bash
conda run -n astro_photometry python scripts/download_catalogs.py --status --fov-arcmin 10
# Or for narrow ~6.8' fields (3.6m DOT 4K / older-glibc hosts):
conda run -n astro_photometry python scripts/download_catalogs.py --status --fov-arcmin 6.8
```

Run the downloader only when new index series are missing:

```bash
# General 10' through wide-field (4202-4210) + ASTAP D80
conda run -n astro_photometry python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 10

# Narrow ~6.8' DOT 4K / older-glibc hosts (adds 4201)
conda run -n astro_photometry python scripts/download_catalogs.py --profile full --astap-db d80 --fov-arcmin 6.8
```

Completed files are skipped automatically and interrupted `.part` files resume via HTTP Range unless you pass `--force`.

### 4. Verify after updating

```bash
# Check environments, binaries, catalogs, and config
photpipe doctor

# Optional: dry-run against an existing run_config.yaml
photpipe run --config /path/to/run_config.yaml --dry-run

# Optional: run the full unit test suite
conda run -n astro_photometry python -m unittest discover -s tests -v
```

On older-`glibc` hosts (for example Ubuntu 21.04 with glibc 2.33), `photpipe doctor` reports the `astap_cli` glibc mismatch clearly and Stage 4 falls back to `astrometry_local` (`solve-field`).

> **Multiple machines:** Repeat the pull and refresh steps on each laptop, workstation, or server running `photpipe`. Commits pushed from a development machine are pulled onto client hosts rather than pushed directly.

---

## Tests and Uninstalling

```bash
# Run full unit test suite (and sync notebooks after editing stages/stage*.py)
conda run -n astro_photometry python -m unittest discover -s tests -v
jupytext --sync stages/stage*.py

# Uninstall
conda env remove -n astro_photometry
conda env remove -n autophot              # if installed
rm -rf "${XDG_CONFIG_HOME:-$HOME/.config}/photpipe" "${XDG_DATA_HOME:-$HOME/.local/share}/photpipe" "$HOME/.local/bin/astap_cli" "$HOME/.local/bin/photpipe"
distrobox rm --force photpipe-daophot     # if created
```

---

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Compressed file ended before the end-of-stream marker was reached` | Interrupted/truncated archive download | Re-run `python scripts/download_catalogs.py --profile minimal --astap-db d80` (HTTP Range resumes `.part` and verifies `Content-Length` before extracting), or pass `--force` |
| `CondaError: Run 'conda init' before 'conda activate'` | Fresh Bash/Zsh/Fish shell not initialized | Run `conda init fish` (or `bash`/`zsh`) and open a new terminal, or use `mamba run -n astro_photometry photpipe doctor` |
| `solve-field + indices` shows partial count (e.g. `indices=18`) | Interrupted full catalog download | Check `python scripts/download_catalogs.py --status --fov-arcmin 10` and resume with `--profile astrometry-only --fov-arcmin 10` |
| `machine/site.yaml` shows `WARN` (fallback) or `astap_cli` missing | Skipped `scripts/install.sh` | Run `bash scripts/install.sh` (safe to re-run; writes `~/.config/photpipe/machine.yaml` and `~/.local/bin/astap_cli`) |
| `photpipe: command not found` | `~/.local/bin/photpipe` missing or `~/.local/bin` not on `PATH` | Re-run `bash scripts/install.sh` (creates `~/.local/bin/photpipe`), add `~/.local/bin` to `PATH` (Step 3), or run `conda activate astro_photometry` |
| `error: externally-managed-environment` (PEP 668 on CachyOS/Arch, Ubuntu 24.04+, Debian 12+, Fedora) | System `/usr/bin/pip` was picked up instead of the Conda env's `python -m pip` | Run `bash scripts/install.sh` (or `conda run -n astro_photometry python -m pip ...`); never use `sudo pip` or `--break-system-packages` |
| `Could not find an activated virtualenv (required)` | Global `PIP_REQUIRE_VIRTUALENV=1` or `~/.config/pip/pip.conf` leaked into Conda `pip` | Use `bash scripts/install.sh` (isolates `PIP_REQUIRE_VIRTUALENV=0 PIP_USER=0 PIP_CONFIG_FILE=/dev/null`), or prefix manual calls with `PIP_REQUIRE_VIRTUALENV=0 PIP_CONFIG_FILE=/dev/null` |
| Distrobox fails on Ubuntu 24.04+ or `subuid=MISSING` | AppArmor `apparmor_restrict_unprivileged_userns=1` or missing `/etc/subuid` | Configure `/etc/subuid` (`usermod --add-subuids`), enable rootless Podman AppArmor profile, or use `--backend apptainer` |
| `libg2c.so.0`, `libncurses.so.5`, `ld-linux.so.2`, or `exec format error` | Missing 32-bit `i386` runtime or ARM host | On `x86_64`, run `bash scripts/setup_daophot.sh --dao2-zip <path>`; on `aarch64`, use Stage `5b` (AutoPhOT) |
| `preproc.backend='pyraf'` fails | PyRAF not installed | Pass `--preproc-backend python` or set `preproc.backend: auto` |
