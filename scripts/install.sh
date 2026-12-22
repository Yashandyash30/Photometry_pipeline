#!/usr/bin/env bash
# Rootless cross-Linux bootstrap installer for photpipe (Core + Pre-photometry + optional AutoPhOT 5b).
# Uses micromamba / mamba / conda (never touches system Python -> safe on Ubuntu 24.04 PEP 668 & HPC).
set -euo pipefail

WITH_AUTOPHOT=0
DRY_RUN=0
SKIP_ASTAP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-autophot) WITH_AUTOPHOT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-astap) SKIP_ASTAP=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/install.sh [--with-autophot] [--skip-astap] [--dry-run]

Options:
  --with-autophot   Also create the isolated `autophot` (Stage 5b) environment.
  --skip-astap      Skip downloading astap_cli into ~/.local/bin/astap_cli.
  --dry-run         Print planned commands without modifying environments or files.
EOF
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XDG_CFG="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
MACHINE_CFG="$XDG_CFG/photpipe/machine.yaml"
LOCAL_BIN="$HOME/.local/bin"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

# 1. Locate micromamba / mamba / conda
CONDA_BIN=""
for cand in micromamba mamba conda; do
  if command -v "$cand" >/dev/null 2>&1; then
    CONDA_BIN="$(command -v "$cand")"
    break
  fi
done
if [[ -z "$CONDA_BIN" ]]; then
  echo "ERROR: micromamba, mamba, or conda not found on PATH." >&2
  echo "Install Miniforge (recommended, no sudo required):" >&2
  echo "  curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-\$(uname -m).sh" >&2
  echo "  bash Miniforge3-Linux-\$(uname -m).sh" >&2
  echo "Or install Micromamba: https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html" >&2
  exit 1
fi
echo "[1/4] Using environment manager: $CONDA_BIN"

# 2. Create or update core astro_photometry environment
CORE_ENV_YML="$REPO_ROOT/envs/environment.yml"
echo "[2/4] Setting up core environment (astro_photometry) from $CORE_ENV_YML"
if "$CONDA_BIN" env list 2>/dev/null | grep -qE '(^|[[:space:]])astro_photometry([[:space:]]|$)'; then
  run_cmd "$CONDA_BIN" env update -n astro_photometry -f "$CORE_ENV_YML"
else
  run_cmd "$CONDA_BIN" env create -f "$CORE_ENV_YML"
fi
echo "      Installing photpipe in editable mode (--no-deps) into astro_photometry..."
run_cmd "$CONDA_BIN" run -n astro_photometry python -m pip install --no-deps -e "$REPO_ROOT"

# 3. Optional isolated AutoPhOT (Stage 5b) environment
if [[ "$WITH_AUTOPHOT" -eq 1 ]]; then
  AP_ENV_YML="$REPO_ROOT/envs/environment-autophot.yml"
  echo "[3/4] Setting up optional AutoPhOT environment (autophot) from $AP_ENV_YML"
  if "$CONDA_BIN" env list 2>/dev/null | grep -qE '(^|[[:space:]])autophot([[:space:]]|$)'; then
    run_cmd "$CONDA_BIN" env update -n autophot -f "$AP_ENV_YML"
  else
    run_cmd "$CONDA_BIN" env create -f "$AP_ENV_YML"
  fi
else
  echo "[3/4] Skipping optional AutoPhOT env (re-run with --with-autophot to install)."
fi

# 4. Optional rootless astap_cli install into ~/.local/bin (x86_64 Linux only)
if [[ "$SKIP_ASTAP" -eq 0 ]]; then
  if command -v astap_cli >/dev/null 2>&1 || command -v astap >/dev/null 2>&1 || [[ -x /opt/astap/astap ]]; then
    echo "[4/4] ASTAP already available; skipping astap_cli download."
  else
    ARCH="$(uname -m)"
    if [[ "$ARCH" != "x86_64" ]]; then
      echo "[WARN] astap_cli prebuilt tarball is x86_64 only (detected arch=$ARCH). Skipping ASTAP download; use solve-field or install ASTAP manually."
    else
      echo "[4/4] Installing headless astap_cli into $LOCAL_BIN/astap_cli"
      ASTAP_URL="https://sourceforge.net/projects/astap-program/files/linux_installer/astap_command-line_version_Linux_amd64.zip/download"
      run_cmd mkdir -p "$LOCAL_BIN"
      if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "[dry-run] curl -fsSL '$ASTAP_URL' -o /tmp/astap_cli.zip && unzip -o /tmp/astap_cli.zip -d '$LOCAL_BIN' && chmod +x '$LOCAL_BIN/astap_cli'"
      else
        TMP_ZIP="$(mktemp /tmp/astap_cli_XXXXXX.zip)"
        curl -fsSL "$ASTAP_URL" -o "$TMP_ZIP"
        unzip -o "$TMP_ZIP" -d "$LOCAL_BIN" >/dev/null
        chmod +x "$LOCAL_BIN/astap_cli" 2>/dev/null || true
        rm -f "$TMP_ZIP"
      fi
    fi
  fi
else
  echo "[4/4] Skipping astap_cli (--skip-astap)."
fi

# 5. Write/merge ~/.config/photpipe/machine.yaml (preserving existing pyraf/daophot/custom keys)
echo "Updating machine config: $MACHINE_CFG"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Merge detected env/binary paths into $MACHINE_CFG"
else
  mkdir -p "$(dirname "$MACHINE_CFG")"
  "$CONDA_BIN" run -n astro_photometry python - "$MACHINE_CFG" "$CONDA_BIN" "$XDG_DATA" <<'PYEOF'
import os, shutil, sys
from pathlib import Path
import yaml

cfg_path = Path(sys.argv[1])
conda_bin = sys.argv[2]
xdg_data = Path(sys.argv[3])

existing = {}
if cfg_path.is_file():
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict):
        existing = loaded

envs = existing.setdefault("envs", {})
envs["conda_exe"] = conda_bin
envs.setdefault("astro_env", "astro_photometry")
envs["astro_python"] = sys.executable

# Detect sibling autophot python if present
sib_ap = Path(sys.executable).resolve().parent.parent.parent / envs.get("autophot_env", "autophot") / "bin" / "python"
if sib_ap.is_file():
    envs["autophot_python"] = str(sib_ap)

astro = existing.setdefault("astrometry", {})
if not astro.get("astap_bin"):
    for cand in (Path.home() / ".local/bin/astap_cli", shutil.which("astap_cli"), Path("/opt/astap/astap"), shutil.which("astap")):
        if cand and Path(str(cand)).is_file():
            astro["astap_bin"] = str(cand)
            break
if not astro.get("astap_db_dir"):
    for cand in (xdg_data / "photpipe/astap", Path("/opt/astap")):
        if cand.is_dir():
            astro["astap_db_dir"] = str(cand)
            break
if not astro.get("solve_field_bin"):
    sf = Path(sys.executable).resolve().parent / "solve-field"
    astro["solve_field_bin"] = str(sf) if sf.is_file() else "solve-field"
if not astro.get("astrometry_index_dir"):
    for cand in (xdg_data / "photpipe/astrometry_indices", Path.home() / "astrometry_data", Path("/usr/share/astrometry")):
        if cand.is_dir():
            astro["astrometry_index_dir"] = str(cand)
            break

cfg_path.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
print(f"Wrote {cfg_path}")
PYEOF
fi

echo "Done! Next steps:"
echo "  1. Activate the environment:  conda activate astro_photometry   # (or: micromamba activate astro_photometry)"
echo "  2. Download star catalogs:    python scripts/download_catalogs.py --astap-db d80 --fov-arcmin 10"
echo "  3. Verify setup:              photpipe doctor"
echo "  4. Launch interactive menu:   photpipe"
