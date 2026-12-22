"""Cross-distro runtime, config, Python-env, binary, and data-dir resolver.

Deliberately uses ONLY Python stdlib + PyYAML so every stage script,
`photpipe.config`, `photpipe.astrometry`, `photpipe.runner`, and `photpipe.cli`
can import it without pulling CLI or scientific dependencies.
"""

from __future__ import annotations

import configparser
import copy
import getpass
import glob
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"

ASTAP_BIN_ALIASES: tuple[str, ...] = ("astap_cli", "astap")
SEXTRACTOR_BIN_ALIASES: tuple[str, ...] = ("source-extractor", "sex", "sextractor")
ASTAP_DB_GLOBS: tuple[str, ...] = ("*.1476", "*.290")


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved Python interpreter/environment invocation descriptor."""

    cmd_prefix: list[str]
    env_prefix: Path | None
    bin_dir: Path | None
    env_name: str
    method: str  # "direct_python" | "active_python" | "conda_run"
    found: bool


def user_config_dir() -> Path:
    """Return XDG user config directory for photpipe."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "photpipe"


def user_data_dir() -> Path:
    """Return XDG user data directory for photpipe (star catalogs, indices)."""
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "photpipe"


def default_machine_config_path() -> Path:
    """Default XDG path for machine-local photpipe configuration."""
    return user_config_dir() / "machine.yaml"


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply PHOTPIPE_* and ASTROMETRY_API_KEY environment variable overrides."""
    envs = cfg.setdefault("envs", {})
    astro = cfg.setdefault("astrometry", {})
    dao = cfg.setdefault("daophot", {})

    env_map = [
        ("PHOTPIPE_CONDA_EXE", envs, "conda_exe"),
        ("PHOTPIPE_ASTRO_PYTHON", envs, "astro_python"),
        ("PHOTPIPE_AUTOPHOT_PYTHON", envs, "autophot_python"),
        ("PHOTPIPE_PYRAF_PYTHON", envs, "pyraf_python"),
        ("PHOTPIPE_ASTAP_BIN", astro, "astap_bin"),
        ("PHOTPIPE_ASTAP_DB_DIR", astro, "astap_db_dir"),
        ("PHOTPIPE_SOLVE_FIELD_BIN", astro, "solve_field_bin"),
        ("PHOTPIPE_ASTROMETRY_INDEX_DIR", astro, "astrometry_index_dir"),
        ("PHOTPIPE_DAOPHOT_BACKEND", dao, "backend"),
        ("PHOTPIPE_DAOPHOT_CONTAINER", dao, "container_name"),
        ("PHOTPIPE_DAOPHOT_SIF", dao, "sif_path"),
        ("PHOTPIPE_DAOPHOT_BIN_DIR", dao, "bin_dir"),
        ("PHOTPIPE_DAOPHOT_BIN", dao, "daophot_bin"),
        ("PHOTPIPE_ALLSTAR_BIN", dao, "allstar_bin"),
        ("PHOTPIPE_OPT_TEMPLATE_DIR", dao, "opt_template_dir"),
    ]
    for env_key, section, cfg_key in env_map:
        val = os.environ.get(env_key)
        if val is not None and val.strip() != "":
            section[cfg_key] = val.strip()

    if not astro.get("astrometry_net_api_key") and os.environ.get("ASTROMETRY_API_KEY"):
        astro["astrometry_net_api_key"] = os.environ["ASTROMETRY_API_KEY"]

    # Resolve relative opt_template_dir against REPO_ROOT
    opt_dir = dao.get("opt_template_dir")
    if opt_dir and not os.path.isabs(str(opt_dir)):
        dao["opt_template_dir"] = str((REPO_ROOT / str(opt_dir)).resolve())

    return cfg


def locate_machine_config(site_path: str | Path | None = None) -> tuple[Path | None, str]:
    """Locate active machine/site config file using standard precedence.

    Precedence:
      1. Explicit `site_path` (`--site`)
      2. `$PHOTPIPE_SITE_CONFIG`
      3. `${XDG_CONFIG_HOME:-~/.config}/photpipe/machine.yaml`
      4. `<repo>/config/site.yaml`
      5. `<repo>/config/site.example.yaml` (template fallback)
      6. `None` (built-in defaults only)
    """
    if site_path is not None:
        p = Path(site_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Site config not found: {p}")
        return p.resolve(), "explicit"

    env_cfg = os.environ.get("PHOTPIPE_SITE_CONFIG")
    if env_cfg and env_cfg.strip():
        p = Path(env_cfg.strip()).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"PHOTPIPE_SITE_CONFIG file not found: {p}")
        return p.resolve(), "env"

    xdg_cfg = default_machine_config_path()
    if xdg_cfg.is_file():
        return xdg_cfg.resolve(), "xdg"

    repo_site = CONFIG_DIR / "site.yaml"
    if repo_site.is_file():
        return repo_site.resolve(), "repo_site"

    repo_example = CONFIG_DIR / "site.example.yaml"
    if repo_example.is_file():
        return repo_example.resolve(), "example"

    return None, "default"


def load_machine_config(
    site_path: str | Path | None = None,
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load machine/site config merged over defaults and env-var overrides."""
    base_defaults: dict[str, Any] = copy.deepcopy(dict(defaults)) if defaults is not None else {
        "envs": {
            "conda_exe": "conda",
            "pyraf_env": "pyraf",
            "astro_env": "astro_photometry",
            "autophot_env": "autophot",
            "pyraf_python": None,
            "astro_python": None,
            "autophot_python": None,
        },
        "daophot": {
            "backend": "auto",
            "container_name": "photpipe-daophot",
            "sif_path": None,
            "bin_dir": None,
            "daophot_bin": "daophot",
            "allstar_bin": "allstar",
            "opt_template_dir": "templates/opt",
        },
        "astrometry": {
            "astap_bin": None,
            "astap_db_dir": None,
            "solve_field_bin": "solve-field",
            "astrometry_index_dir": None,
            "astrometry_net_api_key": None,
        },
    }

    cfg_path, source = locate_machine_config(site_path)
    raw = _read_yaml_dict(cfg_path) if cfg_path is not None else {}
    cfg = _deep_merge(base_defaults, raw)
    cfg = _apply_env_overrides(cfg)
    cfg["_config_path"] = str(cfg_path) if cfg_path is not None else None
    cfg["_config_source"] = source
    return cfg


def _find_conda_executable(configured: str | None) -> str | None:
    cands: list[str] = []
    if configured:
        cands.append(str(configured))
    for name in ("micromamba", "mamba", "conda"):
        if name not in cands:
            cands.append(name)
    for c in cands:
        p = Path(c).expanduser()
        if p.is_absolute() and p.is_file():
            return str(p)
        found = shutil.which(c)
        if found:
            return found
    return None


def _conda_env_python_from_root(base_root: Path, env_name: str) -> Path | None:
    cand = base_root / "envs" / env_name / "bin" / "python"
    return cand if cand.is_file() else None


def resolve_python_env(role: str, cfg: Mapping[str, Any]) -> ResolvedEnv:
    """Resolve Python interpreter for env role ('astro' | 'autophot' | 'pyraf')."""
    envs = cfg.get("envs") or {}
    if role == "pyraf":
        direct = envs.get("pyraf_python")
        env_name = str(envs.get("pyraf_env") or "pyraf")
    elif role == "astro":
        direct = envs.get("astro_python")
        env_name = str(envs.get("astro_env") or "astro_photometry")
    elif role == "autophot":
        direct = envs.get("autophot_python")
        env_name = str(envs.get("autophot_env") or "autophot")
    else:
        raise ValueError(f"Unknown env_role: {role}")

    # 1. Explicit direct python path (from config or PHOTPIPE_<ROLE>_PYTHON)
    if direct:
        p = Path(str(direct)).expanduser()
        if p.is_file():
            py_path = p.resolve()
            return ResolvedEnv(
                cmd_prefix=[str(py_path)],
                env_prefix=py_path.parent.parent,
                bin_dir=py_path.parent,
                env_name=env_name,
                method="direct_python",
                found=True,
            )

    # 2. Sibling env next to configured astro_python or current sys.executable
    probe_anchors: list[Path] = []
    if envs.get("astro_python"):
        probe_anchors.append(Path(str(envs["astro_python"])).expanduser())
    probe_anchors.append(Path(sys.executable))
    for anchor in probe_anchors:
        try:
            # Expect <root>/envs/<other>/bin/python -> parent.parent.parent is <root>/envs
            envs_dir = anchor.resolve().parent.parent.parent
            if envs_dir.name == "envs":
                cand = envs_dir / env_name / "bin" / "python"
                if cand.is_file():
                    return ResolvedEnv(
                        cmd_prefix=[str(cand)],
                        env_prefix=cand.parent.parent,
                        bin_dir=cand.parent,
                        env_name=env_name,
                        method="direct_python",
                        found=True,
                    )
        except Exception:
            pass

    # 3. Auto-discover from conda / mamba / micromamba installation prefix
    conda_found = _find_conda_executable(envs.get("conda_exe"))
    if conda_found:
        conda_bin = Path(conda_found)
        for base_root in (conda_bin.parent.parent, conda_bin.parent.parent.parent):
            cand = _conda_env_python_from_root(base_root, env_name)
            if cand is not None:
                return ResolvedEnv(
                    cmd_prefix=[str(cand)],
                    env_prefix=cand.parent.parent,
                    bin_dir=cand.parent,
                    env_name=env_name,
                    method="direct_python",
                    found=True,
                )

    # 4. For core 'astro' role, fall back to active sys.executable (pip/venv installs)
    if role == "astro":
        active = Path(sys.executable).resolve()
        return ResolvedEnv(
            cmd_prefix=[str(active)],
            env_prefix=active.parent.parent,
            bin_dir=active.parent,
            env_name=env_name,
            method="active_python",
            found=active.is_file(),
        )

    # 5. Conda/mamba run fallback (deferred/uninstalled optional envs)
    conda_exe = conda_found or str(envs.get("conda_exe") or "conda")
    return ResolvedEnv(
        cmd_prefix=[conda_exe, "run", "-n", env_name, "--no-capture-output", "python"],
        env_prefix=None,
        bin_dir=None,
        env_name=env_name,
        method="conda_run",
        found=False,
    )


def resolve_command(
    aliases: str | Sequence[str],
    configured: str | Path | None = None,
    extra_dirs: Sequence[str | Path] = (),
    env_role: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> list[str] | None:
    """Resolve an executable or multi-word wrapper command (e.g. distrobox/apptainer)."""
    if configured:
        cfg_str = str(configured).strip()
        if cfg_str:
            parts = shlex.split(cfg_str)
            if len(parts) > 1:
                head = parts[0]
                if Path(head).expanduser().is_file() or shutil.which(head):
                    return parts
                return None
            p = Path(cfg_str).expanduser()
            if p.is_file():
                return [str(p)]
            w = shutil.which(cfg_str)
            if w:
                return [w]

    alias_list = [aliases] if isinstance(aliases, str) else [str(a) for a in aliases]
    search_dirs: list[Path] = []
    if env_role and cfg is not None:
        renv = resolve_python_env(env_role, cfg)
        if renv.bin_dir and renv.bin_dir.is_dir():
            search_dirs.append(renv.bin_dir)
    for d in extra_dirs:
        dp = Path(d).expanduser()
        if dp.is_dir():
            search_dirs.append(dp)

    for alias in alias_list:
        for d in search_dirs:
            cand = d / alias
            if cand.is_file() and os.access(cand, os.X_OK):
                return [str(cand)]
        w = shutil.which(alias)
        if w:
            return [w]
    return None


def resolve_binary(
    aliases: str | Sequence[str],
    configured: str | Path | None = None,
    extra_dirs: Sequence[str | Path] = (),
    env_role: str | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> Path | None:
    """Resolve a single binary path across configured value, env bin dir, extra dirs, and PATH."""
    cmd = resolve_command(
        aliases=aliases,
        configured=configured,
        extra_dirs=extra_dirs,
        env_role=env_role,
        cfg=cfg,
    )
    if cmd and len(cmd) == 1:
        return Path(cmd[0])
    return None


def count_astap_db_files(db_dir: str | Path | None) -> tuple[int, list[str]]:
    """Count ASTAP star database files (*.1476, *.290) and return detected catalog tags."""
    if not db_dir:
        return 0, []
    p = Path(db_dir).expanduser()
    if not p.is_dir():
        return 0, []
    files: list[Path] = []
    for pat in ASTAP_DB_GLOBS:
        files.extend(p.glob(pat))
    tags = sorted({f.name.split("_", 1)[0].upper() for f in files if "_" in f.name})
    return len(files), tags


def resolve_data_dir(kind: str, cfg: Mapping[str, Any]) -> Path | None:
    """Resolve data directory for 'astap_db', 'astrometry_indices', or 'opt_templates'."""
    astro = cfg.get("astrometry") or {}
    dao = cfg.get("daophot") or {}

    if kind == "astap_db":
        if astro.get("astap_db_dir"):
            explicit_db = Path(str(astro["astap_db_dir"])).expanduser()
            if explicit_db.is_dir():
                return explicit_db
        candidates: list[Path] = [
            user_data_dir() / "astap",
            Path("/opt/astap"),
            Path("/usr/share/astap"),
            Path("/usr/local/share/astap"),
        ]
        first_existing: Path | None = None
        for c in candidates:
            if c.is_dir():
                if first_existing is None:
                    first_existing = c
                cnt, _ = count_astap_db_files(c)
                if cnt > 0:
                    return c
        return first_existing

    if kind == "astrometry_indices":
        if astro.get("astrometry_index_dir"):
            explicit_idx = Path(str(astro["astrometry_index_dir"])).expanduser()
            if explicit_idx.is_dir():
                return explicit_idx
        candidates = [
            user_data_dir() / "astrometry_indices",
            Path.home() / "astrometry_data",
            Path("/usr/share/astrometry"),
            Path("/usr/local/share/astrometry"),
        ]
        first_existing = None
        for c in candidates:
            if c.is_dir():
                if first_existing is None:
                    first_existing = c
                if any(c.glob("index-*.fits")):
                    return c
        return first_existing

    if kind == "opt_templates":
        raw = dao.get("opt_template_dir")
        if raw:
            p = Path(str(raw)).expanduser()
            if not p.is_absolute():
                p = (REPO_ROOT / p).resolve()
            if p.is_dir():
                return p
        fallback = REPO_ROOT / "templates" / "opt"
        return fallback if fallback.is_dir() else None

    raise ValueError(f"Unknown data dir kind: {kind}")


def detect_host_glibc_version() -> str | None:
    """Return host glibc version string (e.g. '2.31') from `ldd --version`, or None."""
    import re
    import subprocess

    try:
        proc = subprocess.run(["ldd", "--version"], capture_output=True, text=True, timeout=5)
        first = ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines()[0]
        m = re.search(r"(\d+\.\d+)", first)
        return m.group(1) if m else None
    except Exception:
        return None


def probe_astap_binary(bin_path: str | Path | None) -> dict[str, Any]:
    """Smoke-probe `astap_cli` / `astap` for glibc/linker compatibility without solving."""
    import re
    import subprocess

    if bin_path is None:
        return {
            "ok": False,
            "glibc_incompatible": False,
            "missing_glibc": None,
            "host_glibc": None,
            "detail": "not found",
        }
    env = os.environ.copy()
    if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        proc = subprocess.run([str(bin_path), "-h"], capture_output=True, text=True, timeout=5, env=env)
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        m = re.search(r"(GLIBC_\d+\.\d+)'?\s+not found", combined)
        if m:
            host_glibc = detect_host_glibc_version()
            req_sym = m.group(1)
            return {
                "ok": False,
                "glibc_incompatible": True,
                "missing_glibc": req_sym,
                "host_glibc": host_glibc,
                "detail": f"incompatible with host glibc {host_glibc or 'unknown'} (missing {req_sym})",
            }
        return {
            "ok": True,
            "glibc_incompatible": False,
            "missing_glibc": None,
            "host_glibc": None,
            "detail": "ok",
        }
    except Exception as exc:
        return {
            "ok": False,
            "glibc_incompatible": False,
            "missing_glibc": None,
            "host_glibc": None,
            "detail": str(exc),
        }


def resolve_astap(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve ASTAP binary (preferring astap_cli) and star database directory."""
    astro = cfg.get("astrometry") or {}
    extra_dirs = (
        Path.home() / ".local" / "bin",
        user_data_dir() / "astap",
        Path("/opt/astap"),
        Path("/usr/local/bin"),
    )
    bin_path = resolve_binary(
        ASTAP_BIN_ALIASES,
        configured=astro.get("astap_bin"),
        extra_dirs=extra_dirs,
    )
    db_dir = resolve_data_dir("astap_db", cfg)
    db_count, db_tags = count_astap_db_files(db_dir)
    return {
        "bin_path": bin_path,
        "db_dir": db_dir,
        "db_count": db_count,
        "db_tags": db_tags,
    }


def build_solve_field_env(
    solve_field_bin: str | Path,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess env for `solve-field` so `image2pnm` finds its owning Python & `astrometry` pkg."""
    env = dict(os.environ if base_env is None else base_env)
    sf_path = Path(solve_field_bin).expanduser().resolve()
    bin_dir = sf_path.parent
    prefix_dir = bin_dir.parent

    # Prepend owning bin dir so `#!/usr/bin/env python3` in image2pnm uses the env's python3
    old_path = env.get("PATH", "")
    path_parts = [p for p in old_path.split(os.pathsep) if p]
    if str(bin_dir) not in path_parts:
        path_parts.insert(0, str(bin_dir))
    env["PATH"] = os.pathsep.join(path_parts)

    # Also expose site-packages / lib/python on PYTHONPATH for conda-forge astrometry packages
    extra_py: list[str] = []
    for pat in (
        str(prefix_dir / "lib" / "python*" / "site-packages"),
        str(prefix_dir / "lib" / "python"),
    ):
        for hit in sorted(glob.glob(pat)):
            if os.path.isdir(hit):
                extra_py.append(hit)
    if extra_py:
        old_pp = env.get("PYTHONPATH", "")
        pp_parts = [p for p in old_pp.split(os.pathsep) if p]
        for ep in reversed(extra_py):
            if ep not in pp_parts:
                pp_parts.insert(0, ep)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    return env


def resolve_preproc_backend(
    run_cfg: Mapping[str, Any],
    site_cfg: Mapping[str, Any],
) -> tuple[str, str]:
    """Resolve Stage 1 & 3 execution backend and env role -> `(backend_name, env_role)`.

    - `"python"` -> `("python", "astro")` (pure-Python numpy/astropy/ccdproc)
    - `"pyraf"`  -> `("pyraf", "pyraf")` (fails fast if PyRAF env is unavailable)
    - `"auto"`   -> `("pyraf", "pyraf")` if a PyRAF env is installed, else `("python", "astro")`
    """
    pre_cfg = run_cfg.get("preproc") or {}
    raw = str(pre_cfg.get("backend") or os.environ.get("PHOTPIPE_PREPROC_BACKEND") or "auto").strip().lower()
    if raw not in ("auto", "python", "pyraf"):
        raise ValueError(f"Unsupported preproc.backend '{raw}'. Choose from: auto, python, pyraf.")

    if raw == "python":
        return "python", "astro"

    pyraf_env = resolve_python_env("pyraf", site_cfg)
    if raw == "pyraf":
        if not pyraf_env.found:
            raise RuntimeError(
                "preproc.backend='pyraf' was explicitly requested, but no PyRAF Python environment was found. "
                "Re-run with `--preproc-backend python` (or set `preproc.backend: auto` in run_config.yaml) "
                "to use the pure-Python backend."
            )
        return "pyraf", "pyraf"

    # auto: preserve PyRAF when installed, otherwise seamlessly use pure-Python
    if pyraf_env.found:
        return "pyraf", "pyraf"
    return "python", "astro"


def _ensure_distrobox_no_tty(argv: list[str]) -> list[str]:
    """Insert `-T` after `distrobox enter` if neither `-T` nor `--no-tty` is present."""
    if len(argv) >= 2 and Path(argv[0]).name == "distrobox" and argv[1] == "enter":
        dash_idx = argv.index("--") if "--" in argv else len(argv)
        enter_flags = argv[2:dash_idx]
        if "-T" not in enter_flags and "--no-tty" not in enter_flags:
            return argv[:2] + ["-T"] + argv[2:]
    return list(argv)


def _distrobox_container_exists(container_name: str) -> bool:
    """Return True if a Distrobox container named `container_name` exists."""
    dbx = shutil.which("distrobox")
    if not dbx or not container_name:
        return False
    try:
        proc = subprocess.run(
            [dbx, "list", "--no-color"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return False
        for line in proc.stdout.splitlines()[1:]:
            cols = [c.strip() for c in line.split("|")]
            if len(cols) >= 2 and cols[1] == container_name:
                return True
    except Exception:
        return False
    return False


def resolve_daophot_command(
    tool: str,
    site_cfg: Mapping[str, Any],
    work_dir: str | Path | None = None,
) -> tuple[list[str], str]:
    """Resolve DAOPHOT II / ALLSTAR execution argv list and backend name.

    Returns `(argv, resolved_backend)` where `argv` is safe for `subprocess.run(..., shell=False)`
    and `resolved_backend` is one of `'custom' | 'distrobox' | 'apptainer' | 'native' | 'missing'`.
    """
    tool_l = str(tool).strip().lower()
    if tool_l not in ("daophot", "allstar"):
        raise ValueError(f"Unsupported DAOPHOT tool '{tool}'. Expected 'daophot' or 'allstar'.")

    dao = site_cfg.get("daophot") or {}
    backend = str(dao.get("backend") or "auto").strip().lower()
    if backend not in ("auto", "distrobox", "apptainer", "native", "custom"):
        raise ValueError(
            f"Unsupported daophot.backend '{backend}'. Choose from: auto, distrobox, apptainer, native, custom."
        )

    configured = str(dao.get(f"{tool_l}_bin") or tool_l).strip()
    parts = shlex.split(configured) if configured else [tool_l]
    is_multi = len(parts) > 1

    container_name = str(dao.get("container_name") or "photpipe-daophot").strip()
    sif_raw = dao.get("sif_path")
    bin_dir = Path(str(dao["bin_dir"])).expanduser() if dao.get("bin_dir") else (user_data_dir() / "daophot")

    def _inner_bin() -> str:
        if configured.startswith("~/") or os.path.isabs(configured):
            return configured
        return str(bin_dir / tool_l)

    def _build_distrobox(dbx_exe: str) -> list[str]:
        inner = _inner_bin()
        if inner.startswith("~/"):
            return [dbx_exe, "enter", "-T", container_name, "--", "bash", "-c", inner]
        return [dbx_exe, "enter", "-T", container_name, "--", inner]

    def _build_apptainer(app_exe: str, sif_p: Path) -> list[str]:
        inner = _inner_bin()
        cmd = [app_exe, "exec"]
        if work_dir is not None:
            wd = Path(work_dir).expanduser().resolve()
            cmd += ["--pwd", str(wd), "--bind", f"{wd}:{wd}"]
        bdir_res = bin_dir.expanduser().resolve()
        if not inner.startswith("~/"):
            bind_src = Path(inner).expanduser().resolve().parent if os.path.isabs(inner) else bdir_res
            cmd += ["--bind", f"{bind_src}:{bind_src}:ro"]
        cmd += [str(sif_p), inner]
        return cmd

    def _resolve_native() -> list[str] | None:
        cand_dir = bin_dir / tool_l
        if cand_dir.is_file() and os.access(cand_dir, os.X_OK):
            return [str(cand_dir.resolve())]
        if configured and not is_multi:
            p = Path(configured).expanduser()
            if p.is_file() and os.access(p, os.X_OK):
                return [str(p.resolve())]
            w = shutil.which(configured)
            if w:
                return [w]
        w_tool = shutil.which(tool_l)
        if w_tool:
            return [w_tool]
        return None

    # 1. Explicit custom (or multi-token configured command in auto mode -> preserves astro-box)
    if backend == "custom" or (backend == "auto" and is_multi):
        if not parts:
            return [], "missing"
        return _ensure_distrobox_no_tty(parts), "custom"

    # 2. Explicit apptainer
    if backend == "apptainer":
        app_exe = shutil.which("apptainer") or shutil.which("singularity")
        sif_p = Path(str(sif_raw)).expanduser().resolve() if sif_raw else None
        if not app_exe or sif_p is None or not sif_p.is_file():
            return [], "missing"
        return _build_apptainer(app_exe, sif_p), "apptainer"

    # 3. Explicit distrobox
    if backend == "distrobox":
        dbx_exe = shutil.which("distrobox")
        if not dbx_exe:
            return [], "missing"
        return _build_distrobox(dbx_exe), "distrobox"

    # 4. Explicit native
    if backend == "native":
        nat = _resolve_native()
        return (nat, "native") if nat else ([], "missing")

    # 5. Auto precedence: apptainer -> distrobox -> native -> missing
    app_exe = shutil.which("apptainer") or shutil.which("singularity")
    if app_exe and sif_raw:
        sif_p = Path(str(sif_raw)).expanduser().resolve()
        if sif_p.is_file():
            return _build_apptainer(app_exe, sif_p), "apptainer"

    dbx_exe = shutil.which("distrobox")
    if dbx_exe and _distrobox_container_exists(container_name):
        return _build_distrobox(dbx_exe), "distrobox"

    nat = _resolve_native()
    if nat:
        return nat, "native"

    return [], "missing"


def _has_subid_entry(path: Path, user: str, uid_str: str) -> bool | None:
    if not path.is_file():
        return None
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            head = s.split(":", 1)[0].strip()
            if head in (user, uid_str):
                return True
        return False
    except Exception:
        return None


def check_container_runtime() -> dict[str, Any]:
    """Probe host container/architecture prerequisites for Stage 5a (DAOPHOT II)."""
    arch = platform.machine()
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USER", "")
    uid_str = str(os.getuid()) if hasattr(os, "getuid") else ""

    apparmor_path = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
    apparmor_restricted: bool | None = None
    if apparmor_path.is_file():
        try:
            val = apparmor_path.read_text(encoding="utf-8").strip()
            apparmor_restricted = (val == "1")
        except Exception:
            apparmor_restricted = None

    return {
        "arch": arch,
        "is_x86_64": arch.lower() in ("x86_64", "amd64"),
        "podman": shutil.which("podman"),
        "docker": shutil.which("docker"),
        "distrobox": shutil.which("distrobox"),
        "apptainer": shutil.which("apptainer") or shutil.which("singularity"),
        "subuid_ok": _has_subid_entry(Path("/etc/subuid"), user, uid_str),
        "subgid_ok": _has_subid_entry(Path("/etc/subgid"), user, uid_str),
        "apparmor_userns_restricted": apparmor_restricted,
    }


_ASTROQUERY_KEYRING_SERVICE = "astroquery:astrometry_net"


def _astroquery_cfg_candidates() -> list[Path]:
    """Return candidate astroquery.cfg paths without importing astropy at module import time."""
    paths: list[Path] = []
    try:
        import astropy.config as _acfg  # lazy import

        p = Path(_acfg.get_config_dir()) / "astroquery.cfg"
        paths.append(p)
    except Exception:
        pass
    default_p = Path.home() / ".astropy" / "config" / "astroquery.cfg"
    if default_p not in paths:
        paths.append(default_p)
    return paths


def _read_key_from_astroquery_cfg(cfg_path: Path) -> str | None:
    if not cfg_path.is_file():
        return None
    cp = configparser.ConfigParser()
    try:
        cp.read(cfg_path, encoding="utf-8")
    except Exception:
        return None
    if cp.has_section("astrometry_net") and cp.has_option("astrometry_net", "api_key"):
        val = (cp.get("astrometry_net", "api_key") or "").strip()
        if val:
            return val
    return None


def _write_astroquery_cfg_secure(cfg_path: Path, cp: configparser.ConfigParser) -> None:
    """Atomically write astroquery.cfg with 0o600 permissions so secrets are never world-readable."""
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".astroquery_", suffix=".tmp", dir=str(cfg_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            cp.write(fh)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, cfg_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_astrometry_api_key() -> tuple[str | None, str]:
    """Resolve optional nova.astrometry.net API key without reading machine.yaml/site.yaml.

    Precedence:
      1. Env var `PHOTPIPE_ASTROMETRY_API_KEY` -> `"env:PHOTPIPE_ASTROMETRY_API_KEY"`
      2. OS keyring (`astroquery:astrometry_net`) -> `"keyring"`
      3. Astroquery config (`~/.astropy/config/astroquery.cfg`) -> `"astroquery.cfg"`
      4. `(None, "missing")`
    """
    env_val = (os.environ.get("PHOTPIPE_ASTROMETRY_API_KEY") or "").strip()
    if env_val:
        return env_val, "env:PHOTPIPE_ASTROMETRY_API_KEY"

    try:
        import keyring  # type: ignore[import-not-found]

        for user_arg in ("", None):
            try:
                kr_val = keyring.get_password(_ASTROQUERY_KEYRING_SERVICE, user_arg)
            except Exception:
                kr_val = None
            if kr_val and str(kr_val).strip():
                return str(kr_val).strip(), "keyring"
    except Exception:
        pass

    for cfg_p in _astroquery_cfg_candidates():
        val = _read_key_from_astroquery_cfg(cfg_p)
        if val:
            return val, "astroquery.cfg"

    return None, "missing"


def save_astrometry_api_key(key: str, storage: str = "auto") -> str:
    """Save nova.astrometry.net API key to OS keyring or chmod-600 astroquery.cfg."""
    clean = (key or "").strip()
    if not clean:
        raise ValueError("Astrometry.net API key cannot be empty.")

    mode = str(storage or "auto").strip().lower()
    if mode not in ("auto", "keyring", "config"):
        raise ValueError(f"Unsupported storage '{storage}'. Choose from: auto, keyring, config.")

    if mode in ("auto", "keyring"):
        try:
            import keyring  # type: ignore[import-not-found]

            keyring.set_password(_ASTROQUERY_KEYRING_SERVICE, None, clean)
            return "keyring"
        except Exception as exc:
            if mode == "keyring":
                raise RuntimeError(f"OS keyring backend unavailable: {exc}") from exc

    cfg_path = _astroquery_cfg_candidates()[0]
    cp = configparser.ConfigParser()
    if cfg_path.is_file():
        cp.read(cfg_path, encoding="utf-8")
    if not cp.has_section("astrometry_net"):
        cp.add_section("astrometry_net")
    cp.set("astrometry_net", "api_key", clean)
    _write_astroquery_cfg_secure(cfg_path, cp)
    return f"astroquery.cfg ({cfg_path})"


def clear_astrometry_api_key() -> dict[str, Any]:
    """Remove saved nova.astrometry.net API key from keyring and astroquery.cfg."""
    cleared_keyring = False
    try:
        import keyring  # type: ignore[import-not-found]

        for user_arg in ("", None):
            try:
                keyring.delete_password(_ASTROQUERY_KEYRING_SERVICE, user_arg)
                cleared_keyring = True
            except Exception:
                pass
    except Exception:
        pass

    cleared_configs: list[str] = []
    for cfg_p in _astroquery_cfg_candidates():
        if not cfg_p.is_file():
            continue
        cp = configparser.ConfigParser()
        try:
            cp.read(cfg_p, encoding="utf-8")
        except Exception:
            continue
        if cp.has_section("astrometry_net") and cp.has_option("astrometry_net", "api_key"):
            cp.remove_option("astrometry_net", "api_key")
            _write_astroquery_cfg_secure(cfg_p, cp)
            cleared_configs.append(str(cfg_p))

    env_still_set = bool((os.environ.get("PHOTPIPE_ASTROMETRY_API_KEY") or "").strip())
    return {
        "cleared_keyring": cleared_keyring,
        "cleared_configs": cleared_configs,
        "env_still_set": env_still_set,
    }
