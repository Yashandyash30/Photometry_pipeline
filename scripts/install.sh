#!/usr/bin/env bash
# Rootless cross-Linux bootstrap installer for photpipe (Core + Pre-photometry + optional AutoPhOT 5b).
# Uses micromamba / mamba / conda and isolated `<env>/bin/python -m pip` (never touches system Python -> safe on PEP 668 distros & HPC).
set -euo pipefail

# Verified Astro-Sean/autophot source tarball (v1.5.16 on master; PyPI `autophot` is an unrelated package)
AUTOPHOT_TARBALL_URL="https://github.com/Astro-Sean/autophot/archive/f3b8eaae64ca9f5dfc13014e510365d5446c04ea.tar.gz"

WITH_AUTOPHOT=0
DRY_RUN=0
SKIP_ASTAP=0
NO_GLOBAL_SHIM=0
NON_INTERACTIVE=0

resolve_env_python() {
  local env_name="$1"
  local py_path=""
  if [[ -n "${CONDA_BIN:-}" ]]; then
    py_path="$("$CONDA_BIN" run -n "$env_name" python -c 'import pathlib, sys; print(pathlib.Path(sys.executable).resolve())' 2>/dev/null || true)"
    if [[ -z "$py_path" || ! -x "$py_path" ]]; then
      local prefix
      prefix="$("$CONDA_BIN" env list 2>/dev/null | awk -v n="$env_name" '$1==n {print $NF; exit}' || true)"
      if [[ -n "$prefix" && -x "$prefix/bin/python" ]]; then
        py_path="$prefix/bin/python"
      fi
    fi
  fi
  if [[ -n "$py_path" ]]; then
    echo "$py_path"
  else
    echo "<env:${env_name}>/bin/python"
  fi
}

run_env_pip() {
  local env_python="$1"
  shift
  if [[ "${DRY_RUN:-0}" -eq 1 ]]; then
    echo "[dry-run] env -u PYTHONPATH -u PYTHONUSERBASE PYTHONNOUSERSITE=1 PIP_REQUIRE_VIRTUALENV=0 PIP_USER=0 PIP_CONFIG_FILE=/dev/null $env_python -m pip $*"
    return 0
  fi

  case "$env_python" in
    /usr/bin/*|/bin/*|/usr/local/bin/*)
      echo "ERROR: Refusing to run pip with system Python ($env_python). Expected a Conda/Mamba environment interpreter." >&2
      return 1
      ;;
  esac
  if [[ ! -x "$env_python" ]]; then
    echo "ERROR: Environment Python interpreter is not executable: $env_python" >&2
    return 1
  fi
  if ! env -u PYTHONPATH -u PYTHONUSERBASE PYTHONNOUSERSITE=1 "$env_python" -c "import pip" >/dev/null 2>&1; then
    echo "ERROR: pip is missing inside environment interpreter: $env_python" >&2
    echo "Install pip into that environment first (e.g. 'conda install -n <env> -c conda-forge pip') rather than using system pip." >&2
    return 1
  fi

  env -u PYTHONPATH -u PYTHONUSERBASE \
    PYTHONNOUSERSITE=1 \
    PIP_REQUIRE_VIRTUALENV=0 \
    PIP_USER=0 \
    PIP_CONFIG_FILE=/dev/null \
    "$env_python" -m pip "$@"
}

if [[ "${PHOTPIPE_INSTALL_SOURCE_ONLY:-0}" == "1" ]]; then
  return 0 2>/dev/null || exit 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-autophot) WITH_AUTOPHOT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --skip-astap) SKIP_ASTAP=1; shift ;;
    --no-global-shim) NO_GLOBAL_SHIM=1; shift ;;
    --non-interactive) NON_INTERACTIVE=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: bash scripts/install.sh [--with-autophot] [--skip-astap] [--no-global-shim] [--non-interactive] [--dry-run]

Options:
  --with-autophot    Also create/update the isolated `autophot` (Stage 5b) environment.
  --skip-astap       Skip downloading astap_cli into ~/.local/bin/astap_cli.
  --no-global-shim   Skip creating the global ~/.local/bin/photpipe launcher.
  --non-interactive  Skip the optional end-of-install nova.astrometry.net API key prompt.
  --dry-run          Print planned commands without modifying environments or files.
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
CONDA_NAME=""
for cand in micromamba mamba conda; do
  if command -v "$cand" >/dev/null 2>&1; then
    CONDA_BIN="$(command -v "$cand")"
    CONDA_NAME="$cand"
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

env_exists() {
  local name="$1"
  "$CONDA_BIN" env list 2>/dev/null | grep -qE "(^|[[:space:]])${name}([[:space:]]|$)"
}

# 2. Create or update core astro_photometry environment (idempotent, preserves extra user packages)
CORE_ENV_YML="$REPO_ROOT/envs/environment.yml"
echo "[2/4] Setting up core environment (astro_photometry) from $CORE_ENV_YML"
if env_exists "astro_photometry"; then
  run_cmd "$CONDA_BIN" env update -n astro_photometry -f "$CORE_ENV_YML"
else
  run_cmd "$CONDA_BIN" env create -f "$CORE_ENV_YML"
fi
echo "      Installing photpipe in editable mode (--no-deps) into astro_photometry..."
CORE_PYTHON="$(resolve_env_python astro_photometry)"
run_env_pip "$CORE_PYTHON" install --no-deps -e "$REPO_ROOT"

# 3. Optional isolated AutoPhOT (Stage 5b) environment
if [[ "$WITH_AUTOPHOT" -eq 1 ]]; then
  AP_ENV_YML="$REPO_ROOT/envs/environment-autophot.yml"
  echo "[3/4] Setting up optional AutoPhOT environment (autophot) from $AP_ENV_YML"
  if env_exists "autophot"; then
    run_cmd "$CONDA_BIN" env update -n autophot -f "$AP_ENV_YML"
  else
    run_cmd "$CONDA_BIN" env create -f "$AP_ENV_YML"
  fi
  echo "      Installing Astro-Sean/autophot, sfft, and sip_tpv into autophot via isolated env python -m pip..."
  AUTOPHOT_PYTHON="$(resolve_env_python autophot)"
  run_env_pip "$AUTOPHOT_PYTHON" install "$AUTOPHOT_TARBALL_URL" "sfft==1.7.3" "sip_tpv==1.1"
else
  echo "[3/4] Skipping optional AutoPhOT env (re-run with --with-autophot to install)."
fi

# 4. Optional rootless astap_cli install into ~/.local/bin (x86_64 Linux only)
install_astap_cli() {
  local url="https://sourceforge.net/projects/astap-program/files/linux_installer/astap_command-line_version_Linux_amd64.zip/download"
  echo "[4/4] Installing headless astap_cli into $LOCAL_BIN/astap_cli"
  run_cmd mkdir -p "$LOCAL_BIN"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] curl -fsSL -A 'curl/8.0' --retry 3 --retry-delay 2 '$url' -o <tmp.zip> && extract astap_cli -> '$LOCAL_BIN/astap_cli'"
    return 0
  fi

  local tmp_dir tmp_pkg extracted_bin
  tmp_dir="$(mktemp -d /tmp/photpipe_astap_XXXXXX)"
  trap 'rm -rf "$tmp_dir"' RETURN
  tmp_pkg="$tmp_dir/astap_cli_download.zip"

  curl -fsSL -A "curl/8.0" --retry 3 --retry-delay 2 "$url" -o "$tmp_pkg"

  # Reject HTML error/CAPTCHA pages masquerading as an archive
  if head -c 256 "$tmp_pkg" | grep -qiE '<!doctype html|<html'; then
    echo "[WARN] Downloaded astap_cli payload appears to be HTML rather than an archive; skipping astap_cli install." >&2
    return 0
  fi

  local magic_hex
  magic_hex="$(od -An -tx1 -N4 "$tmp_pkg" | tr -d ' \n')"
  if [[ "$magic_hex" == "504b0304" ]]; then
    unzip -qo "$tmp_pkg" -d "$tmp_dir/unpacked"
    extracted_bin="$(find "$tmp_dir/unpacked" -type f -name "astap_cli" | head -n 1 || true)"
  elif [[ "$magic_hex" == "7f454c46" ]]; then
    extracted_bin="$tmp_pkg"
  else
    mkdir -p "$tmp_dir/unpacked"
    tar -xf "$tmp_pkg" -C "$tmp_dir/unpacked" 2>/dev/null || true
    extracted_bin="$(find "$tmp_dir/unpacked" -type f -name "astap_cli" | head -n 1 || true)"
  fi

  if [[ -n "$extracted_bin" && -f "$extracted_bin" ]]; then
    cp -f "$extracted_bin" "$LOCAL_BIN/astap_cli"
    chmod +x "$LOCAL_BIN/astap_cli"
    echo "      Installed $LOCAL_BIN/astap_cli"
  else
    echo "[WARN] Could not locate astap_cli inside downloaded archive; install manually or rely on solve-field." >&2
  fi
}

probe_astap_glibc() {
  local bin_path="$1"
  if [[ "$DRY_RUN" -eq 1 || -z "$bin_path" || ! -x "$bin_path" ]]; then
    return 0
  fi
  local out
  out="$(QT_QPA_PLATFORM=offscreen "$bin_path" -h 2>&1 || true)"
  if echo "$out" | grep -qE "GLIBC_[0-9.]+'? not found"; then
    local host_glibc req_glibc
    host_glibc="$(ldd --version 2>&1 | head -n 1 || echo "unknown")"
    req_glibc="$(echo "$out" | grep -oE "GLIBC_[0-9.]+" | head -n 1 || echo "newer GLIBC")"
    echo "[WARN] $bin_path requires $req_glibc, which is not available on this host ($host_glibc)." >&2
    echo "       Stage 4 will skip astap and use astrometry_local (solve-field), or you can run astap_cli in a container with newer glibc." >&2
  fi
}

if [[ "$SKIP_ASTAP" -eq 0 ]]; then
  if command -v astap_cli >/dev/null 2>&1 || [[ -x "$LOCAL_BIN/astap_cli" ]] || command -v astap >/dev/null 2>&1 || [[ -x /opt/astap/astap ]]; then
    echo "[4/4] ASTAP already available; skipping astap_cli download."
  else
    ARCH="$(uname -m)"
    if [[ "$ARCH" != "x86_64" ]]; then
      echo "[WARN] astap_cli prebuilt archive is x86_64 only (detected arch=$ARCH). Skipping ASTAP download; use solve-field or install ASTAP manually."
    else
      install_astap_cli
    fi
  fi
  if [[ -x "$LOCAL_BIN/astap_cli" ]]; then
    probe_astap_glibc "$LOCAL_BIN/astap_cli"
  elif command -v astap_cli >/dev/null 2>&1; then
    probe_astap_glibc "$(command -v astap_cli)"
  fi
else
  echo "[4/4] Skipping astap_cli (--skip-astap)."
fi

# 5. Write/merge ~/.config/photpipe/machine.yaml (preserving existing pyraf/daophot/custom keys)
echo "Updating machine config: $MACHINE_CFG"
ENV_BIN=""
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Merge detected env/binary paths into $MACHINE_CFG"
  ENV_BIN="$("$CONDA_BIN" run -n astro_photometry python -c 'import pathlib, sys; print(pathlib.Path(sys.executable).resolve().parent)' 2>/dev/null || echo "<astro_photometry>/bin")"
else
  mkdir -p "$(dirname "$MACHINE_CFG")"
  ENV_BIN="$("$CONDA_BIN" run -n astro_photometry python - "$MACHINE_CFG" "$CONDA_BIN" "$XDG_DATA" <<'PYEOF'
import shutil, sys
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
print(Path(sys.executable).resolve().parent)
PYEOF
)"
  echo "      Wrote $MACHINE_CFG"
fi

# 6. Install rootless global launcher (~/.local/bin/photpipe)
install_global_shim() {
  local shim_path="$LOCAL_BIN/photpipe"
  if [[ "$NO_GLOBAL_SHIM" -eq 1 ]]; then
    echo "Skipping global launcher (--no-global-shim)."
    return 0
  fi

  # Safety guard: never clobber an unrelated user file at ~/.local/bin/photpipe
  if [[ -L "$shim_path" ]]; then
    local link_target
    link_target="$(readlink "$shim_path" 2>/dev/null || true)"
    if [[ "$link_target" != */photpipe ]]; then
      echo "[WARN] $shim_path is a symlink to '$link_target' (not photpipe); skipping global launcher." >&2
      return 0
    fi
  elif [[ -e "$shim_path" ]]; then
    if ! grep -q '^# photpipe global launcher$' "$shim_path" 2>/dev/null; then
      echo "[WARN] Existing file at $shim_path lacks '# photpipe global launcher' marker; skipping to avoid overwriting." >&2
      return 0
    fi
  fi

  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] Install global launcher $shim_path -> $ENV_BIN/photpipe"
    return 0
  fi

  mkdir -p "$LOCAL_BIN"
  rm -f "$shim_path"
  cat > "$shim_path" <<EOF
#!/usr/bin/env bash
# photpipe global launcher
export PATH="$ENV_BIN:\$PATH"
exec "$ENV_BIN/photpipe" "\$@"
EOF
  chmod +x "$shim_path"
  echo "Installed global launcher: $shim_path -> $ENV_BIN/photpipe"
}

install_global_shim

USER_SHELL="$(basename "${SHELL:-bash}")"
case "$USER_SHELL" in
  fish|zsh|bash) ;;
  *) USER_SHELL="bash" ;;
esac

if [[ "$CONDA_NAME" == "micromamba" ]]; then
  INIT_CMD="micromamba shell init --shell $USER_SHELL"
  ACTIVATE_CMD="micromamba activate astro_photometry"
elif [[ "$CONDA_NAME" == "mamba" ]]; then
  INIT_CMD="mamba shell init --shell $USER_SHELL   # (or: conda init $USER_SHELL)"
  ACTIVATE_CMD="mamba activate astro_photometry"
else
  INIT_CMD="conda init $USER_SHELL"
  ACTIVATE_CMD="conda activate astro_photometry"
fi

echo ""
echo "Done! Next steps (detected shell: $USER_SHELL):"
if [[ "$NO_GLOBAL_SHIM" -eq 0 ]]; then
  echo "  0. Global command:            photpipe is callable from any directory via $LOCAL_BIN/photpipe (no conda activate needed)."
  if [[ ":$PATH:" != *":$LOCAL_BIN:"* ]]; then
    echo "     NOTE: $LOCAL_BIN is not currently in your PATH. Add it once for $USER_SHELL:"
    if [[ "$USER_SHELL" == "fish" ]]; then
      echo "       fish_add_path ~/.local/bin"
    elif [[ "$USER_SHELL" == "zsh" ]]; then
      echo "       echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
    else
      echo "       echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc && source ~/.bashrc"
    fi
  fi
fi
echo "  1. (For repo scripts/notebooks) Activate env: $ACTIVATE_CMD"
echo "     (If activation fails in $USER_SHELL, initialize once: $INIT_CMD, then open a new terminal)"
echo "     (Zero-shell-change alternative: $CONDA_NAME run -n astro_photometry photpipe doctor)"
echo "  2. Download star catalogs:"
echo "     Minimal (ASTAP D80 only, ~1.13 GiB — recommended to start):"
echo "       $CONDA_NAME run -n astro_photometry python \"$REPO_ROOT/scripts/download_catalogs.py\" --profile minimal --astap-db d80"
echo "     Full offline (ASTAP D80 + Astrometry.net indices, ~10-13 GiB at 10' FOV):"
echo "       $CONDA_NAME run -n astro_photometry python \"$REPO_ROOT/scripts/download_catalogs.py\" --profile full --astap-db d80 --fov-arcmin 10"
echo "  3. Verify setup:              photpipe doctor"
echo "  4. Launch interactive menu:   photpipe"
echo "  5. (Optional) Online WCS key: photpipe configure-astrometry-key   # only needed if skipping local catalogs or enabling online fallback"

prompt_optional_astrometry_key() {
  if [[ "$DRY_RUN" -eq 1 || "$NON_INTERACTIVE" -eq 1 ]]; then
    return 0
  fi
  local ci_lc="${CI:-}"
  ci_lc="${ci_lc,,}"
  if [[ -n "$ci_lc" && "$ci_lc" != "0" && "$ci_lc" != "false" ]]; then
    return 0
  fi
  if [[ ! -t 0 || ! -t 1 ]]; then
    return 0
  fi
  if [[ -z "${ENV_BIN:-}" || ! -x "$ENV_BIN/photpipe" ]]; then
    return 0
  fi

  local key_status
  key_status="$("$ENV_BIN/photpipe" configure-astrometry-key --status 2>/dev/null || true)"
  if [[ "$key_status" != *"not configured"* && "$key_status" == *"configured"* ]]; then
    return 0
  fi

  echo ""
  local reply=""
  local read_rc=0
  trap 'echo ""; echo "Skipped. Core installation is complete; run '\''photpipe configure-astrometry-key'\'' anytime later."; trap - INT; return 0' INT
  read -r -p "Optional: configure a nova.astrometry.net API key for online WCS fallback now? [y/N] " reply || read_rc=$?
  trap - INT
  if [[ "$read_rc" -eq 0 ]]; then
    case "$reply" in
      [Yy]|[Yy][Ee][Ss])
        "$ENV_BIN/photpipe" configure-astrometry-key || \
          echo "Warning: skipped API key configuration; run 'photpipe configure-astrometry-key' later."
        ;;
      *)
        echo "Skipped. You can run 'photpipe configure-astrometry-key' anytime later."
        ;;
    esac
  else
    echo ""
    echo "Skipped. You can run 'photpipe configure-astrometry-key' anytime later."
  fi
}

prompt_optional_astrometry_key
