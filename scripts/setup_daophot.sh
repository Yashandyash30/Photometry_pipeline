#!/usr/bin/env bash
# Setup helper for Stage 5a (32-bit i386 DAOPHOT II / ALLSTAR) across Linux distros & HPC.
# Never commits or redistributes proprietary dao2.zip binaries.
set -euo pipefail

BACKEND="auto"
DAO2_ZIP=""
DEBS_DIR=""
CONTAINER_NAME="photpipe-daophot"
SIF_PATH=""
BIN_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/photpipe/daophot"
SKIP_SHA256=0
DRY_RUN=0

GCC34_DEB="gcc-3.4-base_3.4.6-6ubuntu5_i386.deb"
GCC34_URL="https://old-releases.ubuntu.com/ubuntu/pool/universe/g/gcc-3.4/${GCC34_DEB}"
GCC34_SHA256="05576e98305bd7a2af56b855054939fc895ab58d2ea61587126a9e589f563d0a"

LIBG2C_DEB="libg2c0_3.4.6-6ubuntu5_i386.deb"
LIBG2C_URL="https://old-releases.ubuntu.com/ubuntu/pool/universe/g/gcc-3.4/${LIBG2C_DEB}"
LIBG2C_SHA256="9b644d483d6f58208eb2e57404e9649a0ddf4fccdde89ea07eff874d3904ddfb"

usage() {
  cat <<'EOF'
Usage: bash scripts/setup_daophot.sh [options]

Options:
  --backend <mode>      auto | distrobox | apptainer | native | adopt (default: auto)
  --dao2-zip <path>     Path to user-supplied dao2.zip (required unless --backend adopt)
  --debs-dir <dir>      Optional offline dir containing gcc-3.4-base & libg2c0 i386 .debs
  --container <name>    Distrobox container name (default: photpipe-daophot)
  --sif <path>          Apptainer .sif image path (default: ~/.local/share/photpipe/photpipe-daophot.sif)
  --bin-dir <dir>       Install dir for unpacked dao2 binaries (default: ~/.local/share/photpipe/daophot)
  --skip-sha256         Skip SHA-256 verification of legacy .deb downloads (prints warning)
  --dry-run             Print planned actions without mutating system, containers, or config
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --dao2-zip) DAO2_ZIP="$2"; shift 2 ;;
    --debs-dir) DEBS_DIR="$2"; shift 2 ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    --sif) SIF_PATH="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --skip-sha256) SKIP_SHA256=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XDG_CFG="${XDG_CONFIG_HOME:-$HOME/.config}"
XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
MACHINE_CFG="$XDG_CFG/photpipe/machine.yaml"
SIF_PATH="${SIF_PATH:-$XDG_DATA/photpipe/photpipe-daophot.sif}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

# 1. Architecture guard (32-bit i386 dao2 binaries require x86_64 Linux)
ARCH="$(uname -m)"
if [[ "$ARCH" != "x86_64" ]]; then
  echo "ERROR: Pre-compiled dao2.zip binaries are 32-bit x86 (i386) and require an x86_64 Linux host (detected: $ARCH)." >&2
  echo "       On ARM/aarch64 hosts, use Stage 5b (AutoPhOT) instead." >&2
  exit 1
fi

# 2. Resolve 'auto' backend
if [[ "$BACKEND" == "auto" ]]; then
  if command -v apptainer >/dev/null 2>&1 || command -v singularity >/dev/null 2>&1; then
    BACKEND="apptainer"
  elif command -v distrobox >/dev/null 2>&1; then
    BACKEND="distrobox"
  elif [[ -f /etc/os-release ]] && grep -q 'VERSION_ID="22.04"' /etc/os-release; then
    BACKEND="native"
  else
    BACKEND="distrobox"
  fi
fi
echo "[1/5] Selected backend: $BACKEND (arch=$ARCH)"

if [[ "$BACKEND" != "adopt" && -z "$DAO2_ZIP" ]]; then
  echo "ERROR: --dao2-zip <path> is required for --backend $BACKEND." >&2
  exit 2
fi
if [[ -n "$DAO2_ZIP" && ! -f "$DAO2_ZIP" && "$DRY_RUN" -eq 0 ]]; then
  echo "ERROR: --dao2-zip file not found: $DAO2_ZIP" >&2
  exit 1
fi

# 3. Pre-flight host checks for Distrobox
if [[ "$BACKEND" == "distrobox" ]]; then
  if [[ -r /proc/sys/kernel/apparmor_restrict_unprivileged_userns ]]; then
    if [[ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns)" == "1" ]]; then
      echo "[WARN] Ubuntu 24.04+ AppArmor restricts unprivileged user namespaces (apparmor_restrict_unprivileged_userns=1)." >&2
      echo "       If podman/distrobox fails, configure an AppArmor profile for rootless podman or use --backend apptainer." >&2
    fi
  fi
  if [[ -f /etc/subuid ]] && ! grep -q "^${USER}:" /etc/subuid; then
    echo "[WARN] No /etc/subuid entry for user '$USER'. Rootless podman/distrobox requires:" >&2
    echo "       sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $USER" >&2
  fi
fi

# 4. Unpack dao2.zip cleanly (supports flat, dao2/, and dao2/dao2/ layouts)
unpack_dao2_zip() {
  local zip_path="$1"
  local dest_dir="$2"
  echo "[2/5] Unpacking $(basename "$zip_path") -> $dest_dir"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] unzip '$zip_path' into temp dir, locate daophot/allstar/ndaomatch/ndaomaster, copy & chmod +x into '$dest_dir'"
    return 0
  fi
  local tmp_u
  tmp_u="$(mktemp -d /tmp/photpipe_dao2_XXXXXX)"
  trap 'rm -rf "$tmp_u"' RETURN
  unzip -qo "$zip_path" -d "$tmp_u"

  local dao_found
  dao_found="$(find "$tmp_u" -type f -name daophot | head -n 1 || true)"
  if [[ -z "$dao_found" ]]; then
    echo "ERROR: Could not find 'daophot' executable inside $zip_path" >&2
    exit 1
  fi
  local src_dir
  src_dir="$(dirname "$dao_found")"
  mkdir -p "$dest_dir"
  for tool in daophot allstar ndaomatch ndaomaster allframe; do
    if [[ -f "$src_dir/$tool" ]]; then
      cp -f "$src_dir/$tool" "$dest_dir/$tool"
      chmod +x "$dest_dir/$tool"
    fi
  done
  for optf in "$src_dir"/*.opt; do
    [[ -f "$optf" ]] && cp -f "$optf" "$dest_dir/"
  done
  echo "  Installed binaries in $dest_dir: $(ls "$dest_dir" | tr '\n' ' ')"
}

fetch_and_verify_debs() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  local g_deb="$out_dir/$GCC34_DEB"
  local l_deb="$out_dir/$LIBG2C_DEB"

  if [[ -n "$DEBS_DIR" ]]; then
    cp -f "$DEBS_DIR/$GCC34_DEB" "$g_deb"
    cp -f "$DEBS_DIR/$LIBG2C_DEB" "$l_deb"
  else
    curl -fsSL "$GCC34_URL" -o "$g_deb"
    curl -fsSL "$LIBG2C_URL" -o "$l_deb"
  fi

  if [[ "$SKIP_SHA256" -eq 1 ]]; then
    echo "[WARN] --skip-sha256 enabled: skipping SHA-256 verification of legacy .deb packages!" >&2
  else
    echo "${GCC34_SHA256}  ${g_deb}" | sha256sum -c -
    echo "${LIBG2C_SHA256}  ${l_deb}" | sha256sum -c -
  fi
}

if [[ "$BACKEND" != "adopt" ]]; then
  unpack_dao2_zip "$DAO2_ZIP" "$BIN_DIR"
else
  echo "[2/5] Adopting existing container '$CONTAINER_NAME' (skipping dao2.zip unpack)."
fi

# 5. Provision runtime backend
echo "[3/5] Provisioning backend '$BACKEND'..."
case "$BACKEND" in
  distrobox)
    if ! command -v distrobox >/dev/null 2>&1; then
      echo "ERROR: distrobox not found on PATH." >&2; exit 1
    fi
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] distrobox create --name '$CONTAINER_NAME' --image ubuntu:22.04 --yes"
      echo "[dry-run] install libc6:i386 libncurses5:i386 + gcc-3.4-base + libg2c0 inside '$CONTAINER_NAME'"
    else
      if ! distrobox list --no-color | awk -F'|' '{gsub(/ /,"",$2); print $2}' | grep -qx "$CONTAINER_NAME"; then
        distrobox create --name "$CONTAINER_NAME" --image ubuntu:22.04 --yes
      fi
      TMP_DEBS="$(mktemp -d /tmp/photpipe_debs_XXXXXX)"
      fetch_and_verify_debs "$TMP_DEBS"
      distrobox enter -T "$CONTAINER_NAME" -- bash -c "
        set -euo pipefail
        sudo dpkg --add-architecture i386
        sudo apt-get update
        sudo apt-get install -y --no-install-recommends libc6:i386 libncurses5:i386
        sudo dpkg -i '$TMP_DEBS/$GCC34_DEB' '$TMP_DEBS/$LIBG2C_DEB'
      "
      rm -rf "$TMP_DEBS"
    fi
    ;;
  apptainer)
    APP_EXE="$(command -v apptainer || command -v singularity || true)"
    if [[ -z "$APP_EXE" && "$DRY_RUN" -eq 0 ]]; then
      echo "ERROR: Neither apptainer nor singularity found on PATH." >&2; exit 1
    fi
    APP_EXE="${APP_EXE:-apptainer}"
    echo "  Building/checking Apptainer image -> $SIF_PATH"
    run_cmd mkdir -p "$(dirname "$SIF_PATH")"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] podman build -t photpipe-daophot:22.04 -f '$REPO_ROOT/containers/Containerfile' '$REPO_ROOT' && $APP_EXE build '$SIF_PATH' containers-storage:localhost/photpipe-daophot:22.04"
    elif [[ ! -f "$SIF_PATH" ]]; then
      if command -v podman >/dev/null 2>&1; then
        podman build -t photpipe-daophot:22.04 -f "$REPO_ROOT/containers/Containerfile" "$REPO_ROOT"
        "$APP_EXE" build "$SIF_PATH" containers-storage:localhost/photpipe-daophot:22.04
      else
        echo "ERROR: $SIF_PATH does not exist and podman is unavailable to build from containers/Containerfile. Pre-build the .sif or pass --sif <existing.sif>." >&2
        exit 1
      fi
    fi
    ;;
  native)
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[dry-run] sudo dpkg --add-architecture i386 && sudo apt-get update && sudo apt-get install -y libc6:i386 libncurses5:i386"
      echo "[dry-run] fetch & verify $GCC34_DEB + $LIBG2C_DEB && sudo dpkg -i ..."
    else
      TMP_DEBS="$(mktemp -d /tmp/photpipe_debs_XXXXXX)"
      fetch_and_verify_debs "$TMP_DEBS"
      sudo dpkg --add-architecture i386
      sudo apt-get update
      sudo apt-get install -y --no-install-recommends libc6:i386 libncurses5:i386
      sudo dpkg -i "$TMP_DEBS/$GCC34_DEB" "$TMP_DEBS/$LIBG2C_DEB"
      rm -rf "$TMP_DEBS"
    fi
    ;;
  adopt)
    if [[ "$DRY_RUN" -eq 0 ]] && ! distrobox list --no-color | awk -F'|' '{gsub(/ /,"",$2); print $2}' | grep -qx "$CONTAINER_NAME"; then
      echo "ERROR: Distrobox container '$CONTAINER_NAME' not found." >&2
      exit 1
    fi
    ;;
  *)
    echo "ERROR: Unsupported --backend '$BACKEND'." >&2; exit 2 ;;
esac

# 6. Live STDIN smoke test inside temp dir pre-populated with templates/opt/*.opt
echo "[4/5] Running non-interactive STDIN smoke test..."
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Stage templates/opt/*.opt in temp dir and pipe 'EX' -> daophot and '\\n\\n' -> allstar"
else
  SMOKE_DIR="$(mktemp -d /tmp/photpipe_dao_smoke_XXXXXX)"
  cp -f "$REPO_ROOT"/templates/opt/*.opt "$SMOKE_DIR/" 2>/dev/null || true
  if [[ "$BACKEND" == "distrobox" ]]; then
    (cd "$SMOKE_DIR" && printf 'EX\n' | timeout 30 distrobox enter -T "$CONTAINER_NAME" -- "$BIN_DIR/daophot" >/dev/null)
    (cd "$SMOKE_DIR" && printf '\n\n' | timeout 30 distrobox enter -T "$CONTAINER_NAME" -- "$BIN_DIR/allstar" >/dev/null || true)
  elif [[ "$BACKEND" == "apptainer" ]]; then
    APP_EXE="$(command -v apptainer || command -v singularity)"
    (cd "$SMOKE_DIR" && printf 'EX\n' | timeout 30 "$APP_EXE" exec --pwd "$SMOKE_DIR" --bind "$SMOKE_DIR:$SMOKE_DIR" --bind "$BIN_DIR:$BIN_DIR:ro" "$SIF_PATH" "$BIN_DIR/daophot" >/dev/null)
  elif [[ "$BACKEND" == "native" ]]; then
    (cd "$SMOKE_DIR" && printf 'EX\n' | timeout 30 "$BIN_DIR/daophot" >/dev/null)
  elif [[ "$BACKEND" == "adopt" ]]; then
    (cd "$SMOKE_DIR" && printf 'EX\n' | timeout 30 distrobox enter -T "$CONTAINER_NAME" -- bash -c '~/dao2/daophot' >/dev/null)
  fi
  rm -rf "$SMOKE_DIR"
  echo "  Smoke test passed!"
fi

# 7. Merge daophot.* into ~/.config/photpipe/machine.yaml (preserving existing keys)
echo "[5/5] Updating $MACHINE_CFG"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Merge daophot.backend=$BACKEND, container_name=$CONTAINER_NAME, bin_dir=$BIN_DIR into $MACHINE_CFG"
else
  mkdir -p "$(dirname "$MACHINE_CFG")"
  PY_EXE="$(command -v python3 || command -v python)"
  "$PY_EXE" - "$MACHINE_CFG" "$BACKEND" "$CONTAINER_NAME" "$SIF_PATH" "$BIN_DIR" <<'PYEOF'
import sys
from pathlib import Path
import yaml

cfg_path = Path(sys.argv[1])
backend, cname, sif_p, bin_dir = sys.argv[2:6]

existing = {}
if cfg_path.is_file():
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict):
        existing = loaded

dao = existing.setdefault("daophot", {})
if backend == "adopt":
    dao["backend"] = "distrobox"
    dao["container_name"] = cname
    dao["daophot_bin"] = "~/dao2/daophot"
    dao["allstar_bin"] = "~/dao2/allstar"
elif backend == "distrobox":
    dao["backend"] = "distrobox"
    dao["container_name"] = cname
    dao["bin_dir"] = bin_dir
    dao["daophot_bin"] = "daophot"
    dao["allstar_bin"] = "allstar"
elif backend == "apptainer":
    dao["backend"] = "apptainer"
    dao["sif_path"] = sif_p
    dao["bin_dir"] = bin_dir
    dao["daophot_bin"] = "daophot"
    dao["allstar_bin"] = "allstar"
elif backend == "native":
    dao["backend"] = "native"
    dao["bin_dir"] = bin_dir
    dao["daophot_bin"] = "daophot"
    dao["allstar_bin"] = "allstar"

cfg_path.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")
print(f"Wrote {cfg_path}")
PYEOF
fi

echo "Done! Next steps:"
echo "  1. Activate core env:  conda activate astro_photometry"
echo "  2. Verify Stage 5a:    photpipe doctor"
