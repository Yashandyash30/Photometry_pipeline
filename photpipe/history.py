"""Recent-run history tracking and run_config.yaml discovery.

Uses only stdlib + PyYAML (no CLI dependencies).
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

from photpipe.config import load_run_config


def get_history_path(override: str | Path | None = None) -> Path:
    """Return path to ~/.config/photpipe/history.yaml (or PHOTPIPE_HISTORY_FILE)."""
    if override is not None:
        return Path(override).expanduser().resolve()
    env_p = os.environ.get("PHOTPIPE_HISTORY_FILE")
    if env_p:
        return Path(env_p).expanduser().resolve()
    return Path.home() / ".config" / "photpipe" / "history.yaml"


def resolve_config_path(path: str | Path) -> Path:
    """Resolve a run directory directly to <dir>/run_config.yaml, or return file path."""
    p = Path(path).expanduser()
    if p.is_dir():
        return (p / "run_config.yaml").resolve()
    return p.resolve()


def load_history(
    path: str | Path | None = None,
    existing_only: bool = False,
) -> list[dict[str, Any]]:
    """Load recent-run entries from history.yaml."""
    hpath = get_history_path(path)
    if not hpath.is_file():
        return []
    try:
        data = yaml.safe_load(hpath.read_text(encoding="utf-8"))
    except Exception:
        return []
    entries = data if isinstance(data, list) else []
    out: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict) or not item.get("config_path"):
            continue
        if existing_only and not Path(item["config_path"]).is_file():
            continue
        out.append(item)
    return out


def record_run_history(
    config_path: str | Path,
    run_cfg: Mapping[str, Any],
    filters: list[str] | None = None,
    max_entries: int = 12,
    path: str | Path | None = None,
) -> Path:
    """Insert or update a run entry in history.yaml, deduplicating and pruning to max_entries."""
    hpath = get_history_path(path)
    cfg_abs = str(resolve_config_path(config_path))
    target_name = str((run_cfg.get("target") or {}).get("name") or "Target")
    preset = str((run_cfg.get("instrument") or {}).get("preset") or "unknown")
    flts = list(filters) if filters else [str(run_cfg.get("filter") or "r")]

    entry = {
        "config_path": cfg_abs,
        "target_name": target_name,
        "preset": preset,
        "filters": flts,
        "last_used": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    existing = [e for e in load_history(hpath, existing_only=False) if e.get("config_path") != cfg_abs]
    updated = [entry] + existing[: max(0, int(max_entries) - 1)]

    hpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = hpath.with_suffix(hpath.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(updated, fh, sort_keys=False, default_flow_style=False)
    os.replace(tmp, hpath)
    return hpath


def discover_run_configs(
    cwd: str | Path | None = None,
    history_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Discover run_config.yaml in CWD (+ 1-level child dirs) merged with valid history entries."""
    base = Path(cwd).expanduser().resolve() if cwd is not None else Path.cwd().resolve()
    candidates: list[Path] = []
    cwd_cfg = base / "run_config.yaml"
    if cwd_cfg.is_file():
        candidates.append(cwd_cfg)
    try:
        for child in sorted(base.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                sub_cfg = child / "run_config.yaml"
                if sub_cfg.is_file():
                    candidates.append(sub_cfg)
    except OSError:
        pass

    seen: set[str] = set()
    results: list[dict[str, Any]] = []

    for cp in candidates:
        abs_s = str(cp.resolve())
        if abs_s in seen:
            continue
        seen.add(abs_s)
        try:
            rc = load_run_config(cp)
            results.append({
                "config_path": abs_s,
                "target_name": str((rc.get("target") or {}).get("name") or "Target"),
                "preset": str((rc.get("instrument") or {}).get("preset") or "unknown"),
                "filters": [str(rc.get("filter") or "r")],
                "source": "local",
            })
        except Exception:
            continue

    for item in load_history(history_path, existing_only=True):
        abs_s = str(Path(item["config_path"]).resolve())
        if abs_s in seen:
            continue
        seen.add(abs_s)
        entry = dict(item)
        entry["config_path"] = abs_s
        entry["source"] = "history"
        results.append(entry)

    return results
