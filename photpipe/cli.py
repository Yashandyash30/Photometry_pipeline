"""Unified CLI + interactive TUI for photpipe (Typer + Rich + Questionary)."""

from __future__ import annotations

import copy
import datetime
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import questionary
import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from photpipe.astrometry import build_solver_queue
from photpipe.catalogs import route_catalog_chain
from photpipe.classifier import (
    classify_raw_directory,
    load_frames_manifest,
    scan_raw_dir_filters_and_cubes,
    write_frames_manifest,
)
from photpipe.config import (
    CANONICAL_FILTERS,
    CONFIG_DIR,
    REPO_ROOT,
    SCIENCE_MODES,
    STAGE_NAMES,
    default_run_config,
    list_instrument_presets,
    load_instrument_preset,
    load_run_config,
    load_site_config,
    resolve_run_config_paths,
    resolve_stage5_input_image,
    resolve_stage_dirs,
    save_run_config,
)
from photpipe.history import (
    discover_run_configs,
    record_run_history,
    resolve_config_path,
)
from photpipe.runner import (
    PER_FILTER_STAGES,
    STAGE_SPECS,
    build_execution_plan,
    execute_stage,
    parse_stage_selection,
    prepare_and_run_autophot,
    resolve_env_command,
    run_preflight_review,
    stage_output_status,
)

app = typer.Typer(
    name="photpipe",
    help="Unified CCD Photometry Pipeline (PyRAF, astroscrappy, astroalign, Plate-Solving, DAOPHOT II).",
    add_completion=False,
)
console = Console()


def discover_filter_metadata(base_cfg: dict, instrument_cfg: dict | None = None) -> dict:
    """Return science frame counts, flat-only bands, and existing stack/WCS readiness."""
    work_root = Path(base_cfg.get("work_dir", "./runs/default")).expanduser().resolve()
    science_counts: dict[str, int] = {}
    flat_bands: set[str] = set()

    mpath = work_root / "frames_manifest.yaml"
    if mpath.is_file():
        try:
            man = load_frames_manifest(mpath)
            for flt, files in (man.get("science") or {}).items():
                if files:
                    science_counts[str(flt)] = max(science_counts.get(str(flt), 0), len(files))
            for flt, files in (man.get("flats") or {}).items():
                if files:
                    flat_bands.add(str(flt))
        except Exception:
            pass

    raw_dir = base_cfg.get("raw_dir")
    if raw_dir and Path(raw_dir).is_dir():
        try:
            scan = scan_raw_dir_filters_and_cubes(raw_dir, instrument_cfg)
            for flt, cnt in (scan.get("science_counts") or {}).items():
                if cnt > 0:
                    science_counts[str(flt)] = max(science_counts.get(str(flt), 0), int(cnt))
            for flt in scan.get("flat_only_filters") or []:
                flat_bands.add(str(flt))
        except Exception:
            pass

    wcs_ready: dict[str, bool] = {}
    stack_ready: dict[str, bool] = {}
    existing_output_bands: set[str] = set()
    if work_root.is_dir():
        for child in sorted(work_root.iterdir()):
            if child.is_dir() and child.name in CANONICAL_FILTERS:
                flt = child.name
                has_wcs = any((child / "04_astrometry").glob("*_wcs.fits")) if (child / "04_astrometry").is_dir() else False
                has_stk = any((child / "03_stack").glob("*_stack.fits")) if (child / "03_stack").is_dir() else False
                has_p5 = any((child / "05_photometry").rglob("*summary*.json")) if (child / "05_photometry").is_dir() else False
                wcs_ready[flt] = has_wcs
                stack_ready[flt] = has_stk
                if has_wcs or has_stk or has_p5:
                    existing_output_bands.add(flt)

    valid_bands = sorted(set(science_counts.keys()) | existing_output_bands)
    flat_only = sorted(f for f in flat_bands if f not in valid_bands)
    return {
        "valid_bands": valid_bands,
        "science_counts": science_counts,
        "flat_only": flat_only,
        "wcs_ready": wcs_ready,
        "stack_ready": stack_ready,
    }


def inspect_run_status(base_cfg: dict, instrument_cfg: dict | None = None) -> tuple[list[str], dict[str, dict[str, bool]]]:
    """Detect available filters (science frames or existing stack/WCS outputs) and DONE/PENDING status."""
    meta = discover_filter_metadata(base_cfg, instrument_cfg=instrument_cfg)
    filters_found: list[str] = list(meta["valid_bands"])

    if not filters_found:
        cfg_flts = base_cfg.get("filters")
        if isinstance(cfg_flts, list) and cfg_flts:
            filters_found = [str(f) for f in cfg_flts]
        else:
            filters_found = [str(base_cfg.get("filter") or "r")]

    matrix: dict[str, dict[str, bool]] = {}
    for flt in filters_found:
        f_cfg = copy.deepcopy(base_cfg)
        f_cfg["filter"] = flt
        dirs = resolve_stage_dirs(f_cfg, filter_band=flt)
        matrix[flt] = {}
        for st in STAGE_NAMES:
            exists, _, _ = stage_output_status(st, f_cfg, dirs)
            matrix[flt][st] = bool(exists)
    return filters_found, matrix


_SCI_SHORT = {"grb": "grb", "resolved_galaxy": "resolved", "unresolved_galaxy": "unresolved"}


def inspect_stage5_mode_tags(base_cfg: dict, flt: str) -> dict[str, list[str]]:
    """Return completed sub-modes for Stage 5a (science_mode) and Stage 5b (direct/sub)."""
    done_5a: list[str] = []
    for sm in SCIENCE_MODES:
        m_cfg = copy.deepcopy(base_cfg)
        m_cfg["filter"] = flt
        m_cfg["science_mode"] = sm
        dirs_m = resolve_stage_dirs(m_cfg, filter_band=flt, science_mode=sm)
        ok, _, _ = stage_output_status("photometry", m_cfg, dirs_m)
        if ok:
            done_5a.append(_SCI_SHORT.get(sm, sm))

    done_5b: list[str] = []
    for sub_flag, tag in ((False, "direct"), (True, "sub")):
        m_cfg = copy.deepcopy(base_cfg)
        m_cfg["filter"] = flt
        m_cfg.setdefault("autophot", {})["subtract"] = sub_flag
        dirs_m = resolve_stage_dirs(m_cfg, filter_band=flt)
        ok, _, _ = stage_output_status("autophot", m_cfg, dirs_m)
        if ok:
            done_5b.append(tag)

    return {"photometry": done_5a, "autophot": done_5b}


def _render_stage_status_table(
    target_name: str,
    matrix: dict[str, dict[str, bool]],
    mode_tags: dict[str, dict[str, list[str]]] | None = None,
) -> None:
    tbl = Table(title=f"Stage Completion Status — {target_name}", show_lines=True)
    tbl.add_column("Filter", style="cyan bold")
    for st in STAGE_NAMES:
        tbl.add_column(str(STAGE_SPECS[st]["label"]), justify="center")
    for flt, st_map in matrix.items():
        row = [flt]
        tags_f = (mode_tags or {}).get(flt) or {}
        for st in STAGE_NAMES:
            if st in ("photometry", "autophot") and tags_f.get(st):
                row.append(f"[green]DONE ({', '.join(tags_f[st])})[/green]")
            else:
                row.append("[green]DONE[/green]" if st_map.get(st) else "[yellow]PENDING[/yellow]")
        tbl.add_row(*row)
    console.print(tbl)


def format_equivalent_cli_command(
    config_path: Path,
    filters_sel: list[str],
    stages_sel: list[str],
    mode: str | None,
    force: bool,
    solver: str | None = None,
    catalog: str | None = None,
    science_mode: str | None = None,
    autophot_catalog: str | None = None,
    autophot_subtract: bool = False,
    autophot_template: str | None = None,
) -> str:
    """Build the exact reproducible `photpipe run ...` CLI command string."""
    parts = ["photpipe", "run", "--config", shlex.quote(str(config_path))]
    if filters_sel:
        parts += ["--filters", ",".join(filters_sel)]
    if stages_sel:
        nums = ",".join(str(STAGE_SPECS[s]["num"]) for s in stages_sel)
        parts += ["--steps", nums]
    if force:
        parts.append("--force")
    if mode and "photometry" in stages_sel:
        parts += ["--mode", mode]
    if science_mode:
        parts += ["--science-mode", science_mode]
    if solver:
        parts += ["--solver", solver]
    if catalog:
        parts += ["--catalog", catalog]
    if "autophot" in stages_sel:
        if autophot_catalog and autophot_catalog != "auto":
            parts += ["--autophot-catalog", autophot_catalog]
        if autophot_subtract:
            parts.append("--autophot-subtract")
        if autophot_template:
            parts += ["--autophot-template", shlex.quote(str(autophot_template))]
    return " ".join(parts)


def _find_cwd_configs() -> list[Path]:
    """Return deduplicated run_config.yaml paths in CWD or ./runs/*/."""
    found: list[Path] = []
    seen: set[Path] = set()
    cands = [Path.cwd() / "run_config.yaml"]
    runs_dir = Path.cwd() / "runs"
    if runs_dir.is_dir():
        cands.extend(sorted(runs_dir.glob("*/run_config.yaml")))
    for p in cands:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
    return found


def _pick_run_config_path(initial_config: Path | None = None) -> Path:
    """Resolve initial_config, auto-select single local config, or prompt user to pick."""
    if initial_config is not None:
        chosen_cfg_path = resolve_config_path(initial_config)
        if not chosen_cfg_path.is_file():
            console.print(f"[red]Config not found: {chosen_cfg_path}[/red]")
            raise typer.Exit(1)
        return chosen_cfg_path

    local_cfgs = _find_cwd_configs()
    if len(local_cfgs) == 1:
        console.print(f"[dim]Auto-selected config: {local_cfgs[0]}[/dim]")
        return local_cfgs[0]

    discovered = discover_run_configs()
    choices = []
    for item in discovered:
        tag = "[local]" if item.get("source") == "local" else "[recent]"
        label = f"{tag} {item['target_name']} | {item['preset']} | {item['config_path']}"
        choices.append(questionary.Choice(label, value=item["config_path"]))
    choices.append(questionary.Choice("Enter custom path...", value="__CUSTOM__"))

    sel = questionary.select("Select run_config.yaml:", choices=choices).ask()
    if sel is None:
        raise typer.Exit(0)
    if sel == "__CUSTOM__":
        raw_p = questionary.path("Path to run_config.yaml (or run directory):").ask()
        if not raw_p:
            raise typer.Exit(0)
        return resolve_config_path(raw_p)
    return resolve_config_path(sel)


_SCIENCE_MODE_CHOICES = (
    ("grb", "GRB / Transient (grb)"),
    ("unresolved_galaxy", "Unresolved Galaxy (unresolved_galaxy)"),
    ("resolved_galaxy", "Resolved Galaxy (resolved_galaxy)"),
)

_PRE4_STAGES = ("preproc", "cosmic_ray", "stack", "plate_solve")


def _prompt_daophot_science_mode(default: str = "grb") -> str:
    """Explicit 3-option DAOPHOT (5a) science mode selector."""
    choices = [questionary.Choice(title=label, value=val) for val, label in _SCIENCE_MODE_CHOICES]
    valid_vals = [val for val, _ in _SCIENCE_MODE_CHOICES]
    def_val = default if default in valid_vals else "grb"
    sel = questionary.select(
        "DAOPHOT (5a) science mode:",
        choices=choices,
        default=def_val,
    ).ask()
    if sel is None:
        raise typer.Exit(0)
    return str(sel)


def _prompt_prephotometry_submenu(
    is_init: bool,
    status_matrix: dict[str, dict[str, bool]] | None = None,
    filters_sel: list[str] | None = None,
) -> list[str]:
    """Checkbox submenu for Stages 1-4."""
    while True:
        choices = []
        done_flags = {}
        if not is_init and status_matrix and filters_sel:
            for s in _PRE4_STAGES:
                done_flags[s] = all(status_matrix.get(f, {}).get(s, False) for f in filters_sel)
        all_pre_done = bool(done_flags) and all(done_flags.values())

        for s in _PRE4_STAGES:
            lbl = f"{STAGE_SPECS[s]['label']} ({s})"
            if is_init:
                checked = True
            else:
                is_done = done_flags.get(s, False)
                lbl = f"{lbl} [{'DONE' if is_done else 'PENDING'}]"
                checked = True if all_pre_done else (not is_done)
            choices.append(questionary.Choice(lbl, value=s, checked=checked))

        sel = questionary.checkbox("Pre-photometry steps (Stages 1–4):", choices=choices).ask()
        if sel is None:
            raise typer.Exit(0)
        if sel:
            return list(sel)
        console.print("[yellow]Select at least 1 pre-photometry stage.[/yellow]")


def _prompt_photometry_submenu(
    is_init: bool,
    base_cfg: dict | None = None,
    status_matrix: dict[str, dict[str, bool]] | None = None,
    filters_sel: list[str] | None = None,
) -> tuple[list[str], str | None, bool, str | None, str]:
    """Engine + mode + subtraction + execution mode submenu for Stage 5."""
    cfg = base_cfg or {}
    ap_cfg = cfg.get("autophot") or {}
    cur_sci = str(cfg.get("science_mode", "grb"))
    cur_sub = bool(ap_cfg.get("subtract", False))
    cur_tmpl = ap_cfg.get("template")
    cfg_eng = str(cfg.get("photometry_engine", "daophot"))

    while True:
        eng_choices = []
        for eng_k, eng_lbl in (("photometry", "DAOPHOT (5a)"), ("autophot", "AutoPhOT (5b)")):
            if is_init:
                checked = eng_k == "photometry"
                lbl = eng_lbl
            else:
                is_done = bool(status_matrix and filters_sel and all(status_matrix.get(f, {}).get(eng_k, False) for f in filters_sel))
                lbl = f"{eng_lbl} [{'DONE' if is_done else 'PENDING'}]"
                if cfg_eng == "both":
                    checked = True
                elif cfg_eng == "autophot":
                    checked = eng_k == "autophot"
                else:
                    checked = eng_k == "photometry"
            eng_choices.append(questionary.Choice(lbl, value=eng_k, checked=checked))

        engines = questionary.checkbox("Photometry engine(s):", choices=eng_choices).ask()
        if engines is None:
            raise typer.Exit(0)
        if engines:
            break
        console.print("[yellow]Select at least 1 photometry engine.[/yellow]")

    sci_mode: str | None = None
    if "photometry" in engines:
        sci_mode = _prompt_daophot_science_mode(default=cur_sci)

    ap_sub = cur_sub
    ap_tmpl = str(cur_tmpl) if cur_tmpl else None
    if "autophot" in engines:
        sub_sel = questionary.select(
            "AutoPhOT (5b) mode:",
            choices=[
                questionary.Choice("Normal (Direct)", value=False),
                questionary.Choice("Template Subtraction (--subtract)", value=True),
            ],
            default=cur_sub,
        ).ask()
        if sub_sel is None:
            raise typer.Exit(0)
        ap_sub = bool(sub_sel)
        if ap_sub:
            tmpl_in = questionary.path(
                "Template FITS/dir (optional, blank = local templates/ or PS1):",
                default=str(ap_tmpl or ""),
            ).ask()
            ap_tmpl = tmpl_in.strip() or None if tmpl_in is not None else ap_tmpl

    def_exec = "semi-auto" if is_init else str(cfg.get("mode", "semi-auto"))
    if def_exec not in ("semi-auto", "auto"):
        def_exec = "semi-auto"
    exec_mode = questionary.select(
        "Photometry execution mode:",
        choices=["semi-auto", "auto"],
        default=def_exec,
    ).ask()
    if exec_mode is None:
        raise typer.Exit(0)

    return list(engines), sci_mode, ap_sub, ap_tmpl, str(exec_mode)


def _prompt_workflow_sections(
    is_init: bool,
    base_cfg: dict | None = None,
    status_matrix: dict[str, dict[str, bool]] | None = None,
    filters_sel: list[str] | None = None,
) -> tuple[list[str], str | None, bool, str | None, str]:
    """Symmetric 2-section workflow prompt -> pre-photometry & photometry submenus."""
    while True:
        if is_init:
            sec_choices = [
                questionary.Choice("Pre-photometry (Stages 1–4)", value="prephot", checked=True),
                questionary.Choice("Photometry (Stage 5)", value="phot", checked=True),
            ]
        else:
            pre_done_cnt = sum(
                1 for s in _PRE4_STAGES
                if status_matrix and filters_sel and all(status_matrix.get(f, {}).get(s, False) for f in filters_sel)
            )
            pre_pending = pre_done_cnt < 4
            cfg_eng = str((base_cfg or {}).get("photometry_engine", "daophot"))
            phot_keys = ["autophot"] if cfg_eng == "autophot" else (["photometry", "autophot"] if cfg_eng == "both" else ["photometry"])
            phot_done = bool(status_matrix and filters_sel and all(status_matrix.get(f, {}).get(k, False) for f in filters_sel for k in phot_keys))
            phot_pending = not phot_done
            all_done = (not pre_pending) and (not phot_pending)

            pre_tag = "all done" if not pre_pending else f"{pre_done_cnt}/4 done"
            phot_tag = "all done" if phot_done else "pending"
            sec_choices = [
                questionary.Choice(f"Pre-photometry (Stages 1–4) [{pre_tag}]", value="prephot", checked=False if all_done else pre_pending),
                questionary.Choice(f"Photometry (Stage 5) [{phot_tag}]", value="phot", checked=True if all_done else phot_pending),
            ]

        sections = questionary.checkbox("Select pipeline section(s):", choices=sec_choices).ask()
        if sections is None:
            raise typer.Exit(0)
        if sections:
            break
        console.print("[yellow]Select at least 1 pipeline section.[/yellow]")

    stages_sel: list[str] = []
    if "prephot" in sections:
        stages_sel.extend(_prompt_prephotometry_submenu(is_init, status_matrix, filters_sel))

    sci_mode: str | None = None
    ap_sub = bool(((base_cfg or {}).get("autophot") or {}).get("subtract", False))
    ap_tmpl = ((base_cfg or {}).get("autophot") or {}).get("template")
    exec_mode = "auto" if is_init else str((base_cfg or {}).get("mode", "semi-auto"))
    if "phot" in sections:
        engines, sci_mode, ap_sub, ap_tmpl, exec_mode = _prompt_photometry_submenu(is_init, base_cfg, status_matrix, filters_sel)
        stages_sel.extend(engines)

    return stages_sel, sci_mode, ap_sub, ap_tmpl, exec_mode


def _parse_single_line_coords(raw: str) -> tuple[str | None, str | None]:
    """Parse 'RA Dec' (whitespace or comma separated) or single RA token."""
    s = (raw or "").strip()
    if not s:
        return None, None
    if "," in s:
        a, b = s.split(",", 1)
        return a.strip() or None, b.strip() or None
    parts = s.split()
    if len(parts) == 2:
        return parts[0], parts[1]
    if len(parts) == 6:
        return " ".join(parts[:3]), " ".join(parts[3:])
    if len(parts) > 2:
        return parts[0], " ".join(parts[1:])
    return s, None


def _prompt_target_coords_and_t0(
    stages_sel: list[str],
    sci_mode: str | None,
    ask_t0: bool = True,
    ra_default: str = "",
    dec_default: str = "",
    t0_default: str = "",
) -> tuple[str | None, str | None, str | None]:
    """Stage-aware coordinate & optional GRB T0 prompts."""
    raw_c = questionary.text(
        "Object / target coordinates (RA Dec) for WCS solving & photometry (blank = FITS header / blind):",
        default=f"{ra_default} {dec_default}".strip() if (ra_default and dec_default) else ra_default,
    ).ask()
    if raw_c is None:
        raise typer.Exit(0)
    ra_v, dec_v = _parse_single_line_coords(raw_c)
    if ra_v and not dec_v:
        dec_in = questionary.text("Target Dec (deg or ±DD:MM:SS):", default=dec_default).ask()
        if dec_in is None:
            raise typer.Exit(0)
        dec_v = dec_in.strip() or None

    t0_v: str | None = t0_default or None
    needs_t0 = (
        (sci_mode == "grb")
        or ("autophot" in stages_sel)
        or ("plate_solve" in stages_sel and "photometry" not in stages_sel)
    )
    if ask_t0 and needs_t0:
        t0_in = questionary.text("GRB T0 (YYYY-MM-DD HH:MM:SS or JD, optional):", default=t0_default).ask()
        if t0_in is None:
            raise typer.Exit(0)
        t0_v = t0_in.strip() or None
    return ra_v, dec_v, t0_v


def _prompt_selective_force(
    stages_sel: list[str],
    status_matrix: dict[str, dict[str, bool]],
    filters_sel: list[str],
) -> tuple[list[str], bool]:
    """Stage-aware selective force handler: 0 DONE -> skip, 1 DONE -> Re-run/Skip, 2+ DONE -> All/Pick/Skip."""
    done_stages = [
        s for s in stages_sel
        if any(status_matrix.get(f, {}).get(s, False) for f in filters_sel)
    ]
    if not done_stages:
        return list(stages_sel), False
    all_done_stages = {
        s for s in done_stages
        if all(status_matrix.get(f, {}).get(s, False) for f in filters_sel)
    }

    if len(done_stages) == 1:
        st = done_stages[0]
        lbl = STAGE_SPECS[st]["label"]
        ans = questionary.select(
            f"Already DONE in your selection: {lbl}",
            choices=[
                questionary.Choice(f"Re-run {lbl}", value="rerun"),
                questionary.Choice(f"Skip {lbl} (run pending only)", value="skip"),
            ],
            default="rerun",
        ).ask()
        if ans is None:
            raise typer.Exit(0)
        if ans == "rerun":
            return list(stages_sel), True
        # Only drop a stage globally if DONE on every selected filter; otherwise keep
        # it with force=False so runner.py skips completed filters and runs pending ones.
        return [s for s in stages_sel if s not in all_done_stages], False

    names = ", ".join(STAGE_SPECS[s]["label"] for s in done_stages)
    ans = questionary.select(
        f"Already DONE in your selection: {names}",
        choices=[
            questionary.Choice("Re-run ALL listed completed stages", value="all"),
            questionary.Choice("Pick which completed stages to re-run...", value="pick"),
            questionary.Choice("Skip ALL completed stages (pending only)", value="skip"),
        ],
        default="all",
    ).ask()
    if ans is None:
        raise typer.Exit(0)
    if ans == "all":
        return list(stages_sel), True
    if ans == "skip":
        return [s for s in stages_sel if s not in all_done_stages], False

    picked = questionary.checkbox(
        "Select completed stages to re-run:",
        choices=[questionary.Choice(STAGE_SPECS[s]["label"], value=s, checked=True) for s in done_stages],
    ).ask()
    if picked is None:
        raise typer.Exit(0)
    drop = (set(done_stages) - set(picked)) & all_done_stages
    return [s for s in stages_sel if s not in drop], len(picked) > 0


def _prompt_advanced_options(cfg: dict, cfg_path: Path | None = None, is_init: bool = False) -> bool:
    """Shared categorized looping Advanced Options submenu. Returns True if cfg was modified."""
    dirty = False
    while True:
        cat_choice = questionary.select(
            "Advanced Options:",
            choices=[
                "Paths & Discovery",
                "Target & Timing",
                "Astrometry & Solver",
                "DAOPHOT (5a) & Calibration",
                "AutoPhOT (5b)",
                "Open run_config.yaml in $EDITOR",
                "Done / Back",
            ],
            default="Done / Back",
        ).ask()
        if cat_choice in (None, "Done / Back"):
            return dirty

        if cat_choice == "Paths & Discovery":
            raw_in = questionary.path("Raw FITS directory:", default=str(cfg.get("raw_dir", "."))).ask()
            work_in = questionary.path("Run output work_dir:", default=str(cfg.get("work_dir", "./runs/target"))).ask()
            lay_in = questionary.select(
                "Frame discovery layout:",
                choices=[
                    questionary.Choice("Auto-classify frames (mixed_night)", value="mixed_night"),
                    questionary.Choice("Manual filename wildcards (per_filter)", value="per_filter"),
                ],
                default=str(cfg.get("layout", "mixed_night")),
            ).ask()
            sci_in = questionary.select(
                "Science input mode:",
                choices=["unstacked", "cube"],
                default=str((cfg.get("preproc") or {}).get("science_input_mode", "unstacked")),
            ).ask()
            bk_in = questionary.select(
                "Preproc/Stack backend (Stages 1 & 3):",
                choices=[
                    questionary.Choice("auto (PyRAF if installed, else pure-Python)", value="auto"),
                    questionary.Choice("python (PyRAF-free numpy/astropy/ccdproc)", value="python"),
                    questionary.Choice("pyraf (legacy IRAF/PyRAF)", value="pyraf"),
                ],
                default=str((cfg.get("preproc") or {}).get("backend", "auto")),
            ).ask()
            if raw_in:
                cfg["raw_dir"] = str(Path(raw_in).expanduser().resolve())
            if work_in:
                cfg["work_dir"] = str(Path(work_in).expanduser().resolve())
            if lay_in:
                cfg["layout"] = lay_in
            if sci_in:
                cfg.setdefault("preproc", {})["science_input_mode"] = sci_in
            if bk_in:
                cfg.setdefault("preproc", {})["backend"] = bk_in
            cur_inp_img = (cfg.get("photometry") or {}).get("input_image")
            cur_inp_str = "" if (cur_inp_img is None or isinstance(cur_inp_img, dict)) else str(cur_inp_img)
            inp_img_in = questionary.path(
                "Pre-reduced Stage 5 input_image (optional, supports {filter}):",
                default=cur_inp_str,
            ).ask()
            if inp_img_in is not None:
                if inp_img_in.strip():
                    cfg.setdefault("photometry", {})["input_image"] = inp_img_in.strip()
                elif not isinstance(cur_inp_img, dict):
                    cfg.setdefault("photometry", {})["input_image"] = None
            if cfg.get("layout") == "per_filter":
                pr = cfg.setdefault("preproc", {})
                pr["bias_pattern"] = questionary.text("Bias glob pattern:", default=str(pr.get("bias_pattern", "Bias_*.fit*"))).ask() or pr.get("bias_pattern", "Bias_*.fit*")
                pr["flat_pattern"] = questionary.text("Flat glob pattern:", default=str(pr.get("flat_pattern", "flat_{filter}_*.fit*"))).ask() or pr.get("flat_pattern", "flat_{filter}_*.fit*")
                pr["science_pattern"] = questionary.text("Science glob pattern:", default=str(pr.get("science_pattern", "*_{filter}_*.fit*"))).ask() or pr.get("science_pattern", "*_{filter}_*.fit*")
            if (cfg.get("preproc") or {}).get("science_input_mode") == "cube":
                pr = cfg.setdefault("preproc", {})
                pr["cube_pattern"] = questionary.text("3-D Cube glob pattern:", default=str(pr.get("cube_pattern", pr.get("science_pattern", "*_{filter}_*.fit*")))).ask() or pr.get("cube_pattern", "*_{filter}_*.fit*")
            dirty = True

        elif cat_choice == "Target & Timing":
            tgt = cfg.setdefault("target", {})
            if is_init:
                tgt["name"] = questionary.text("Target name:", default=str(tgt.get("name", "Target"))).ask() or tgt.get("name", "Target")
            ra_in = questionary.text("Target RA (deg or HH:MM:SS, blank for blind):", default=str(tgt.get("ra") or "")).ask()
            dec_in = questionary.text("Target Dec (deg or ±DD:MM:SS, blank for blind):", default=str(tgt.get("dec") or "")).ask()
            t0_in = questionary.text("GRB T0 (YYYY-MM-DD HH:MM:SS or JD, optional):", default=str(tgt.get("grb_t0") or "")).ask()
            if ra_in is not None:
                tgt["ra"] = ra_in.strip() or None
            if dec_in is not None:
                tgt["dec"] = dec_in.strip() or None
            if t0_in is not None:
                tgt["grb_t0"] = t0_in.strip() or None
            dirty = True

        elif cat_choice == "Astrometry & Solver":
            ps = cfg.setdefault("plate_solve", {})
            sol = questionary.select(
                "Plate solver:",
                choices=["auto", "astrometry_local", "astap", "astrometry_online", "ref_image"],
                default=str(ps.get("solver", "auto")),
            ).ask()
            if sol:
                ps["solver"] = sol
            ps["strict"] = bool(questionary.confirm("Disable fallback (strict solver)?", default=bool(ps.get("strict", False))).ask())
            rad_in = questionary.text("Search radius (deg):", default=str(ps.get("search_radius_deg", 2.0))).ask()
            if rad_in and rad_in.strip():
                try:
                    ps["search_radius_deg"] = float(rad_in.strip())
                except ValueError:
                    pass
            dirty = True

        elif cat_choice == "DAOPHOT (5a) & Calibration":
            ph = cfg.setdefault("photometry", {})
            zpc = ph.setdefault("zp", {})
            mode_in = questionary.select("DAOPHOT (5a) execution mode:", choices=["semi-auto", "auto"], default=str(cfg.get("mode", "semi-auto"))).ask()
            if mode_in:
                cfg["mode"] = mode_in
            cal_in = questionary.select(
                "DAOPHOT calibration catalog:",
                choices=["auto", "Pan-STARRS", "SDSS", "Gaia", "DIRECT_VEGA"],
                default=str(ph.get("calibration_system", "auto")),
            ).ask()
            if cal_in:
                ph["calibration_system"] = cal_in
            ph["adopt_refined_coords"] = bool(questionary.confirm("Adopt refined target centroid automatically?", default=bool(ph.get("adopt_refined_coords", False))).ask())
            ct_in = questionary.select(
                "Gated linear color-term fit (enable_color_term):",
                choices=["auto", "true", "false"],
                default=str(zpc.get("enable_color_term", "auto")).lower(),
            ).ask()
            if ct_in:
                zpc["enable_color_term"] = True if ct_in == "true" else (False if ct_in == "false" else "auto")
            fl_in = questionary.text("ZP systematic floor (mag):", default=str(zpc.get("zp_sys_floor", 0.001))).ask()
            if fl_in and fl_in.strip():
                try:
                    zpc["zp_sys_floor"] = float(fl_in.strip())
                except ValueError:
                    pass
            ns_in = questionary.text("Empirical blank-sky UL sites (ul_n_sky_sites):", default=str(ph.get("ul_n_sky_sites", 80))).ask()
            if ns_in and ns_in.strip():
                try:
                    ph["ul_n_sky_sites"] = int(ns_in.strip())
                except ValueError:
                    pass
            dirty = True

        elif cat_choice == "AutoPhOT (5b)":
            ap = cfg.setdefault("autophot", {})
            ap_cat = questionary.select(
                "AutoPhOT (5b) reference catalog:",
                choices=["auto", "panstarrs", "sdss", "gaia", "apass", "legacy"],
                default=str(ap.get("catalog", "auto")),
            ).ask()
            if ap_cat:
                ap["catalog"] = ap_cat
            ap["subtract"] = bool(questionary.confirm("Enable host-galaxy template subtraction?", default=bool(ap.get("subtract", False))).ask())
            tmpl_in = questionary.path("Template FITS/dir (blank = local templates/ or PS1):", default=str(ap.get("template") or "")).ask()
            if tmpl_in is not None:
                ap["template"] = tmpl_in.strip() or None
            ap["fixed_coords"] = bool(questionary.confirm("Lock/tighten PSF recentering (fixed_coords)?", default=bool(ap.get("fixed_coords", True))).ask())
            cut_in = questionary.text("Cutout crop size (arcmin, 0 = full frame):", default=str(ap.get("cutout_arcmin", 6.0))).ask()
            if cut_in and cut_in.strip():
                try:
                    ap["cutout_arcmin"] = float(cut_in.strip())
                except ValueError:
                    pass
            dirty = True

        elif cat_choice == "Open run_config.yaml in $EDITOR":
            editor_raw = os.environ.get("EDITOR") or os.environ.get("VISUAL") or shutil.which("nano") or shutil.which("vi") or "vi"
            editor_cmd = shlex.split(editor_raw) or ["vi"]
            reloaded = None
            if cfg_path is not None:
                save_run_config(cfg, cfg_path)
                try:
                    proc = subprocess.run([*editor_cmd, str(cfg_path)])
                    if proc.returncode != 0:
                        console.print(f"[yellow]Editor exited with code {proc.returncode}; keeping previous config.[/yellow]")
                    else:
                        reloaded = load_run_config(cfg_path)
                except (OSError, yaml.YAMLError) as exc:
                    console.print(f"[red]Failed to edit/reload config: {exc}[/red]")
            else:
                with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
                    yaml.safe_dump(cfg, tf, sort_keys=False)
                    tpath = Path(tf.name)
                try:
                    proc = subprocess.run([*editor_cmd, str(tpath)])
                    if proc.returncode != 0:
                        console.print(f"[yellow]Editor exited with code {proc.returncode}; keeping previous config.[/yellow]")
                    else:
                        parsed = yaml.safe_load(tpath.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            reloaded = parsed
                except (OSError, yaml.YAMLError) as exc:
                    console.print(f"[red]Failed to edit/reload config: {exc}[/red]")
                finally:
                    tpath.unlink(missing_ok=True)
            if isinstance(reloaded, dict):
                cfg.clear()
                cfg.update(reloaded)
                dirty = True


def _interactive_run_wizard(
    initial_config: Path | None = None,
    site: Path | None = None,
) -> None:
    """Hierarchical, minimal-keystroke Questionary launcher for running or resuming a pipeline."""
    chosen_cfg_path = _pick_run_config_path(initial_config)

    if not chosen_cfg_path.is_file():
        console.print(f"[red]Config not found: {chosen_cfg_path}[/red]")
        raise typer.Exit(1)

    base_cfg = load_run_config(chosen_cfg_path)
    try:
        _inst_for_scan = load_instrument_preset(
            base_cfg["instrument"]["preset"], readout_mode=base_cfg["instrument"].get("readout_mode")
        )
    except Exception:
        _inst_for_scan = None
    flt_meta = discover_filter_metadata(base_cfg, instrument_cfg=_inst_for_scan)
    avail_filters, status_matrix = inspect_run_status(base_cfg, instrument_cfg=_inst_for_scan)
    mode_tags = {flt: inspect_stage5_mode_tags(base_cfg, flt) for flt in avail_filters}
    _render_stage_status_table(str((base_cfg.get("target") or {}).get("name") or "Target"), status_matrix, mode_tags=mode_tags)
    if flt_meta["flat_only"]:
        console.print(f"[dim]Excluded bands with 0 science frames: {', '.join(flt_meta['flat_only'])} (flats only)[/dim]")

    while True:
        # 1. Pick Filter(s)
        flt_choices = []
        for f in avail_filters:
            n_sci = flt_meta["science_counts"].get(f, 0)
            if n_sci > 0:
                lbl = f"{f} ({n_sci} science)"
            elif flt_meta["wcs_ready"].get(f):
                lbl = f"{f} (WCS ready)"
            elif flt_meta["stack_ready"].get(f):
                lbl = f"{f} (stack ready)"
            else:
                lbl = f
            flt_choices.append(questionary.Choice(lbl, value=f, checked=True))
        flt_choices.append(questionary.Choice("Select another filter...", value="__OTHER__"))
        filters_sel = questionary.checkbox("Select filter(s) to run:", choices=flt_choices).ask()
        if not filters_sel:
            console.print("[yellow]No filters selected; cancelled.[/yellow]")
            raise typer.Exit(0)
        if "__OTHER__" in filters_sel:
            filters_sel = [f for f in filters_sel if f != "__OTHER__"]
            extra_flts = questionary.checkbox(
                "Pick additional filter band(s):",
                choices=[questionary.Choice(b, value=b) for b in CANONICAL_FILTERS if b not in filters_sel],
            ).ask() or []
            filters_sel.extend(extra_flts)
            if not filters_sel:
                console.print("[yellow]No filters selected; cancelled.[/yellow]")
                raise typer.Exit(0)

        # 2. Symmetric 2-section workflow -> submenus
        stages_sel, chosen_sci, ap_sub, ap_tmpl, exec_mode = _prompt_workflow_sections(
            is_init=False, base_cfg=base_cfg, status_matrix=status_matrix, filters_sel=filters_sel
        )

        # 3. Conditional empty-coords prompt if WCS/Photometry needs coords
        needs_coords = ("plate_solve" in stages_sel) or ("photometry" in stages_sel) or ("autophot" in stages_sel)
        tgt_cur = base_cfg.setdefault("target", {})
        if needs_coords and (not tgt_cur.get("ra") or not tgt_cur.get("dec")):
            ra_v, dec_v, _ = _prompt_target_coords_and_t0(stages_sel, chosen_sci, ask_t0=False)
            if ra_v or dec_v:
                tgt_cur["ra"] = ra_v
                tgt_cur["dec"] = dec_v
                save_run_config(base_cfg, chosen_cfg_path)

        # 4. Selective per-stage force handler
        orig_stages = list(stages_sel)
        stages_sel, force_sel = _prompt_selective_force(stages_sel, status_matrix, filters_sel)
        if not stages_sel:
            console.print("[yellow]No stages remaining after skipping completed stages; returning to section selection.[/yellow]")
            continue

        # 5. Optional Advanced menu (No by default)
        if chosen_sci and chosen_sci != base_cfg.get("science_mode"):
            base_cfg["science_mode"] = chosen_sci
        if "photometry" in stages_sel or "autophot" in stages_sel:
            base_cfg["mode"] = exec_mode
        if "autophot" in stages_sel:
            base_cfg.setdefault("autophot", {})["subtract"] = ap_sub
            base_cfg.setdefault("autophot", {})["template"] = ap_tmpl
        if questionary.confirm("Adjust advanced / target / catalog / solver options?", default=False).ask():
            if _prompt_advanced_options(base_cfg, cfg_path=chosen_cfg_path, is_init=False):
                save_run_config(base_cfg, chosen_cfg_path)

        has_5a = "photometry" in stages_sel
        has_5b = "autophot" in stages_sel
        mode_sel = str(base_cfg.get("mode", "semi-auto"))
        sci_ov = str(base_cfg.get("science_mode")) if has_5a else None
        ap_cfg = base_cfg.get("autophot") or {}
        ap_cat = str(ap_cfg.get("catalog", "auto"))
        ap_sub = bool(ap_cfg.get("subtract", False))
        ap_tmpl = ap_cfg.get("template")
        solver_ov = str((base_cfg.get("plate_solve") or {}).get("solver", "auto"))
        catalog_ov = str((base_cfg.get("photometry") or {}).get("calibration_system", "auto"))

        forced_list = [STAGE_SPECS[s]["label"] for s in stages_sel if force_sel and any(status_matrix.get(f, {}).get(s, False) for f in filters_sel)]
        pending_list = [STAGE_SPECS[s]["label"] for s in stages_sel if STAGE_SPECS[s]["label"] not in forced_list]
        tgt_cur = base_cfg.get("target") or {}
        equiv_cmd = format_equivalent_cli_command(
            chosen_cfg_path, filters_sel, stages_sel, mode_sel if has_5a else None, force_sel,
            solver=solver_ov if solver_ov != "auto" else None,
            catalog=catalog_ov if (has_5a and catalog_ov != "auto") else None,
            science_mode=sci_ov,
            autophot_catalog=ap_cat if has_5b else None,
            autophot_subtract=ap_sub if has_5b else False,
            autophot_template=str(ap_tmpl) if (has_5b and ap_sub and ap_tmpl) else None,
        )
        summary_lines = [
            f"[bold]Filters:[/bold] {', '.join(filters_sel)}",
            f"[bold]Re-running (forced):[/bold] {', '.join(forced_list) or 'None'}",
            f"[bold]Running (pending):[/bold] {', '.join(pending_list) or 'None'}",
            f"[bold]Target Coords:[/bold] {tgt_cur.get('ra') or 'blind'}, {tgt_cur.get('dec') or 'blind'}",
        ]
        if has_5a:
            summary_lines.append(f"[bold]DAOPHOT (5a):[/bold] science_mode={sci_ov}, mode={mode_sel}, catalog={catalog_ov}")
        if has_5b:
            summary_lines.append(f"[bold]AutoPhOT (5b):[/bold] subtract={ap_sub}, catalog={ap_cat}, template={ap_tmpl or 'auto'}")
        summary_lines.append(f"[bold green]{equiv_cmd}[/bold green]")
        console.print(Panel("\n".join(summary_lines), title="Pre-Run Summary & Equivalent CLI Command", border_style="cyan"))

        action = questionary.select(
            "Proceed?",
            choices=["Run now", "Dry-run first", "Change options", "Cancel"],
            default="Run now",
        ).ask()
        if action in (None, "Cancel"):
            raise typer.Exit(0)
        if action == "Change options":
            continue

        steps_arg = ",".join(str(STAGE_SPECS[s]["num"]) for s in stages_sel)
        filters_arg = ",".join(filters_sel)
        if action == "Dry-run first":
            _execute_run(
                config=chosen_cfg_path, site=site, mode=mode_sel if has_5a else None, science_mode=sci_ov,
                filters=filters_arg, steps=steps_arg, force=force_sel, dry_run=True,
                solver=solver_ov if solver_ov != "auto" else None,
                catalog=catalog_ov if (has_5a and catalog_ov != "auto") else None,
                autophot=has_5b, autophot_catalog=ap_cat, autophot_subtract=ap_sub,
                autophot_template=str(ap_tmpl) if ap_tmpl else None,
            )
            if not questionary.confirm("Launch this run now?", default=True).ask():
                raise typer.Exit(0)

        _execute_run(
            config=chosen_cfg_path, site=site, mode=mode_sel if has_5a else None, science_mode=sci_ov,
            filters=filters_arg, steps=steps_arg, force=force_sel, dry_run=False,
            solver=solver_ov if solver_ov != "auto" else None,
            catalog=catalog_ov if (has_5a and catalog_ov != "auto") else None,
            autophot=has_5b, autophot_catalog=ap_cat, autophot_subtract=ap_sub,
            autophot_template=str(ap_tmpl) if ap_tmpl else None,
        )
        return


def _interactive_hub() -> None:
    """Top-level interactive menu when bare `photpipe` is run in a TTY."""
    console.print(Panel.fit("[bold cyan]photpipe[/bold cyan] — Unified CCD Photometry Pipeline"))
    has_local_cfg = bool(_find_cwd_configs())
    choice = questionary.select(
        "What would you like to do?",
        choices=[
            questionary.Choice("Start a new run (init wizard)", value="init"),
            questionary.Choice("Run / Resume an existing pipeline", value="run"),
            questionary.Choice("Classify a raw night folder", value="classify"),
            questionary.Choice("Check environment (doctor)", value="doctor"),
            questionary.Choice("Exit", value="exit"),
        ],
        default="run" if has_local_cfg else "init",
    ).ask()
    if choice in (None, "exit"):
        raise typer.Exit(0)
    if choice == "init":
        init(output=Path("./run_config.yaml"))
    elif choice == "run":
        _interactive_run_wizard()
    elif choice == "classify":
        raw_p = questionary.path("Raw FITS directory to classify:", default=".").ask()
        if not raw_p:
            raise typer.Exit(0)
        preset = questionary.select("Instrument preset:", choices=list_instrument_presets(), default="dot_adfosc").ask()
        classify(raw_dir=Path(raw_p), preset=preset or "dot_adfosc", output=None, target_object=None, ra=None, dec=None)
    elif choice == "doctor":
        doctor(site=None)


@app.callback(invoke_without_command=True)
def main_callback(ctx: typer.Context) -> None:
    """Launch interactive hub on bare `photpipe` in TTY, or print help when non-TTY."""
    if ctx.invoked_subcommand is not None:
        return
    if sys.stdin.isatty():
        _interactive_hub()
    else:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


def _render_manifest_table(manifest: dict) -> None:
    tbl = Table(title=f"Frame Classification — {manifest.get('raw_dir', '')}", show_lines=True)
    tbl.add_column("Bucket", style="cyan bold")
    tbl.add_column("Group / Filter", style="magenta")
    tbl.add_column("Count", justify="right", style="green")
    tbl.add_column("Details", style="white")

    for shp, files in (manifest.get("bias") or {}).items():
        tbl.add_row("Bias", shp, str(len(files)), f"Shared across {shp} frames")
    for flt, files in (manifest.get("flats") or {}).items():
        tbl.add_row("Flats", flt, str(len(files)), ", ".join(Path(f).name for f in files[:3]) + (" ..." if len(files) > 3 else ""))
    for flt, files in (manifest.get("science") or {}).items():
        tbl.add_row("Science", flt, str(len(files)), ", ".join(Path(f).name for f in files[:3]) + (" ..." if len(files) > 3 else ""))

    excl = manifest.get("excluded") or []
    if excl:
        reasons = "; ".join(f"{e['name']} ({e['reason']})" for e in excl[:6])
        if len(excl) > 6:
            reasons += f" ... (+{len(excl) - 6} more)"
        tbl.add_row("Excluded", "-", str(len(excl)), reasons, style="yellow")
    console.print(tbl)


def _probe_env(env_role: str, site_cfg: dict, modules: list[str]) -> tuple[bool, str]:
    info = resolve_env_command(env_role, site_cfg)
    probe_code = (
        "import importlib, json; "
        f"mods={modules!r}; "
        "ok=[m for m in mods if _try(m)] if False else None\n"
    )
    probe_code = (
        "import importlib, json\n"
        f"mods = {modules!r}\n"
        "missing = []\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "    except Exception:\n"
        "        missing.append(m)\n"
        "gui = []\n"
        "for qt in ('PySide6', 'PyQt6', 'PyQt5'):\n"
        "    try:\n"
        "        importlib.import_module(qt); gui.append(f'QtAgg({qt})'); break\n"
        "    except Exception:\n"
        "        pass\n"
        "try:\n"
        "    import tkinter; gui.append('TkAgg')\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps({'missing': missing, 'gui': gui}))\n"
    )
    cmd = list(info["cmd_prefix"]) + ["-c", probe_code]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            return False, f"{info['method']} failed (rc={proc.returncode})"
        import json
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        gui_str = ", ".join(res["gui"]) if res["gui"] else "Agg only"
        if res["missing"]:
            return False, f"{info['cmd_prefix'][0]} | missing: {', '.join(res['missing'])} | GUI: {gui_str}"
        return True, f"{info['cmd_prefix'][0]} ({info['method']}) | pkgs OK | GUI: {gui_str}"
    except Exception as exc:
        return False, f"probe error: {exc}"


def _diagnose_daophot_failure(output: str, backend: str) -> tuple[str, str]:
    low = output.lower()
    if "libg2c.so.0" in low:
        return (
            "missing libg2c.so.0 (legacy i386 Fortran runtime)",
            "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>   # installs gcc-3.4-base + libg2c0:i386",
        )
    if "libncurses.so.5" in low:
        return (
            "missing libncurses.so.5 (i386)",
            "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>   # installs libncurses5:i386 in ubuntu:22.04",
        )
    if "exec format error" in low:
        return (
            "exec format error (dao2 binaries require x86_64 host with i386 support)",
            "Use Stage 5b (AutoPhOT) on ARM/non-x86_64 hosts, or run Stage 5a on x86_64 Linux.",
        )
    if "no such file or directory" in low and ("ld-linux" in low or "daophot" in low or "allstar" in low):
        return (
            f"binary or i386 loader (ld-linux.so.2) missing under backend={backend}",
            "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>",
        )
    tail = output.strip().splitlines()[-1] if output.strip() else "no output"
    return tail[-140:], "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>"


def _probe_daophot_bin(tool: str, site_cfg: dict) -> tuple[bool, str, str, str | None]:
    """Run a non-interactive STDIN smoke test for `daophot` or `allstar` with shell=False.

    Returns `(ok, backend, detail, fix_hint)`.
    """
    from photpipe.runtime import resolve_daophot_command, resolve_data_dir

    opt_dir = resolve_data_dir("opt_templates", site_cfg)
    with tempfile.TemporaryDirectory(prefix="photpipe_dao_probe_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        if opt_dir and opt_dir.is_dir():
            for opt_name in ("daophot.opt", "allstar.opt", "photo.opt"):
                src_opt = opt_dir / opt_name
                if src_opt.is_file():
                    shutil.copy2(src_opt, tmp_p / opt_name)

        argv, backend = resolve_daophot_command(tool, site_cfg, work_dir=tmp_p)
        if not argv or backend == "missing":
            return (
                False,
                "missing",
                "not configured",
                "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>",
            )

        stdin_txt = "EX\n" if tool == "daophot" else "\n\n"
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                input=stdin_txt,
                capture_output=True,
                text=True,
                cwd=str(tmp_p),
                timeout=30,
            )
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            markers = ("Command:", "OPT", "ALLSTAR", "DAOPHOT", "Good bye")
            if proc.returncode == 0 or any(m.lower() in out.lower() for m in markers):
                return True, backend, f"OK [{backend}] ({' '.join(argv[:4])})", None
            reason, fix = _diagnose_daophot_failure(out, backend)
            return False, backend, f"rc={proc.returncode} [{backend}]: {reason}", fix
        except FileNotFoundError:
            return False, backend, f"executable not found: {argv[0]}", "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>"
        except subprocess.TimeoutExpired:
            return False, backend, f"timed out after 30s [{backend}]", "Check container startup (`distrobox enter -T <box> -- true`)"
        except Exception as exc:
            return False, backend, f"error [{backend}]: {exc}", "bash scripts/setup_daophot.sh --dao2-zip <path-to-dao2.zip>"


def _probe_solve_field_image2pnm(sf_bin: Path) -> tuple[bool, str]:
    """Verify image2pnm helper next to solve-field imports astrometry cleanly."""
    from photpipe.runtime import build_solve_field_env

    img2pnm = sf_bin.resolve().parent / "image2pnm"
    if not img2pnm.is_file():
        return True, "image2pnm not bundled (system package)"
    try:
        proc = subprocess.run(
            [str(img2pnm), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            env=build_solve_field_env(sf_bin),
        )
        if proc.returncode == 0:
            return True, "image2pnm OK"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()[-1] if (proc.stderr or proc.stdout) else f"rc={proc.returncode}"
        return False, f"image2pnm failed: {err}"
    except Exception as exc:
        return False, f"image2pnm probe error: {exc}"


def _probe_tkinter(site_cfg: dict) -> tuple[bool, str]:
    info = resolve_env_command("astro", site_cfg)
    try:
        proc = subprocess.run(
            list(info["cmd_prefix"]) + ["-c", "import tkinter; print(tkinter.TkVersion)"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            ver = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
            return True, f"Tk {ver} (semi-auto pre-flight GUI ready)"
        return False, "tkinter missing (install `tk` via conda-forge or `python3-tk`)"
    except Exception as exc:
        return False, f"probe error: {exc}"


@app.command()
def doctor(
    site: Optional[Path] = typer.Option(None, "--site", help="Path to machine.yaml / site.yaml"),
) -> None:
    """Verify Core, Pre-photometry (Stages 2 & 4), AutoPhOT (5b), and optional deferred engines."""
    from photpipe.runtime import (
        SEXTRACTOR_BIN_ALIASES,
        check_container_runtime,
        default_machine_config_path,
        resolve_astap,
        resolve_astrometry_api_key,
        resolve_binary,
        resolve_data_dir,
    )

    tbl = Table(title="photpipe doctor — Environment & Tool Diagnostics", show_lines=True)
    tbl.add_column("Section", style="dim")
    tbl.add_column("Check", style="cyan bold")
    tbl.add_column("Status", justify="center")
    tbl.add_column("Details")

    remediations: list[str] = []

    def _add(section: str, name: str, status: str, detail: str, fix: str | None = None) -> None:
        badges = {
            "PASS": "[green]PASS[/green]",
            "WARN": "[yellow]WARN[/yellow]",
            "FAIL": "[red]FAIL[/red]",
            "OPTIONAL": "[cyan]OPTIONAL[/cyan]",
            "INFO": "[blue]INFO[/blue]",
        }
        tbl.add_row(section, name, badges.get(status, status), detail)
        if fix and status in ("FAIL", "WARN"):
            remediations.append(f"  - [{name}] {fix}")

    # ── 1. Config ───────────────────────────────────────────────────────────
    try:
        site_cfg = load_site_config(site)
        cfg_src = site_cfg.get("_config_source", "default")
        cfg_p = site_cfg.get("_config_path")
        if cfg_src in ("explicit", "env", "xdg", "repo_site"):
            _add("Config", "machine/site.yaml", "PASS", f"{cfg_p} (source={cfg_src})")
        else:
            _add(
                "Config",
                "machine/site.yaml",
                "WARN",
                f"Using fallback ({cfg_src}); create {default_machine_config_path()}",
                fix="bash scripts/install.sh   # or copy config/site.example.yaml to ~/.config/photpipe/machine.yaml",
            )
    except Exception as exc:
        _add("Config", "machine/site.yaml", "FAIL", str(exc))
        console.print(tbl)
        raise typer.Exit(1)

    # ── 2. Required: Core & Pre-Photometry (Stages 1-4 pure-Python) ─────────
    ok_astro, det_astro = _probe_env(
        "astro",
        site_cfg,
        ["numpy", "scipy", "astropy", "matplotlib", "photutils", "ccdproc", "astroscrappy", "astroquery", "astroalign", "typer", "rich", "questionary"],
    )
    _add(
        "Required",
        "Core Python Env",
        "PASS" if ok_astro else "FAIL",
        det_astro,
        fix="micromamba env create -f envs/environment.yml   # or: pip install -e .",
    )

    ok_tk, det_tk = _probe_tkinter(site_cfg)
    _add(
        "Required",
        "tkinter (GUI)",
        "PASS" if ok_tk else "WARN",
        det_tk,
        fix="conda install -c conda-forge tk   # (or sudo apt install python3-tk)",
    )

    astap_info = resolve_astap(site_cfg)
    from photpipe.runtime import probe_astap_binary
    astap_probe = probe_astap_binary(astap_info["bin_path"])
    astap_ok = astap_info["bin_path"] is not None and astap_probe["ok"] and astap_info["db_count"] > 0
    tags_str = ",".join(astap_info["db_tags"]) if astap_info["db_tags"] else "none"
    if astap_probe["glibc_incompatible"]:
        astap_detail = (
            f"bin={astap_info['bin_path']} | {astap_probe['detail']} "
            f"(Stage 4 will skip astap and use astrometry_local/solve-field) | "
            f"db={astap_info['db_dir'] or 'not found'} ({astap_info['db_count']} files: {tags_str})"
        )
        astap_fix = "Use solve-field (astrometry_local) on this host, or run astap_cli inside a container with newer glibc"
    else:
        astap_detail = f"bin={astap_info['bin_path'] or 'not found'} | db={astap_info['db_dir'] or 'not found'} ({astap_info['db_count']} files: {tags_str})"
        astap_fix = "python scripts/download_catalogs.py --astap-db d80   # and install astap_cli into ~/.local/bin/"
    _add(
        "Required",
        "ASTAP + Star DB",
        "PASS" if astap_ok else "WARN",
        astap_detail,
        fix=astap_fix,
    )

    astro_cfg = site_cfg.get("astrometry") or {}
    sf_path = resolve_binary("solve-field", configured=astro_cfg.get("solve_field_bin"), env_role="astro", cfg=site_cfg)
    idx_dir = resolve_data_dir("astrometry_indices", site_cfg)
    idx_count = len(list(idx_dir.glob("index-*.fits"))) if idx_dir and idx_dir.is_dir() else 0
    if sf_path is not None:
        ok_pnm, det_pnm = _probe_solve_field_image2pnm(sf_path)
    else:
        ok_pnm, det_pnm = False, "solve-field not found"
    sf_ok = sf_path is not None and ok_pnm and idx_count > 0
    # Require at least one working local plate solver (ASTAP or solve-field)
    sf_status = "PASS" if sf_ok else ("WARN" if astap_ok else "FAIL")
    _add(
        "Required",
        "solve-field + indices",
        sf_status,
        f"bin={sf_path or 'not found'} | {det_pnm} | indices={idx_count} ({idx_dir or 'unset'})",
        fix="conda install -c conda-forge astrometry && python scripts/download_catalogs.py --fov-arcmin 10",
    )

    disp_vals = {k: os.environ.get(k) for k in ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR")}
    has_disp = bool(disp_vals["DISPLAY"] or disp_vals["WAYLAND_DISPLAY"])
    _add(
        "Required",
        "Display / Headless",
        "PASS" if has_disp else "INFO",
        (", ".join(f"{k}={v or 'unset'}" for k, v in disp_vals.items())) + ("" if has_disp else " (headless OK for auto mode & astap_cli)"),
    )

    # ── 3. Optional: AutoPhOT (Stage 5b) ────────────────────────────────────
    ap_env = resolve_env_command("autophot", site_cfg)
    if ap_env.get("found"):
        ok_ap, det_ap = _probe_env("autophot", site_cfg, ["autophot", "sfft", "sip_tpv"])
        _add(
            "Optional: 5b",
            "AutoPhOT Python Env",
            "PASS" if ok_ap else "WARN",
            det_ap,
            fix="micromamba env create -f envs/environment-autophot.yml",
        )
        sex_bin = resolve_binary(SEXTRACTOR_BIN_ALIASES, env_role="autophot", cfg=site_cfg)
        scamp_bin = resolve_binary("scamp", env_role="autophot", cfg=site_cfg)
        swarp_bin = resolve_binary("swarp", env_role="autophot", cfg=site_cfg)
        ap_bins_ok = all(b is not None for b in (sex_bin, scamp_bin, swarp_bin))
        _add(
            "Optional: 5b",
            "AutoPhOT Binaries",
            "PASS" if ap_bins_ok else "WARN",
            f"sex={sex_bin.name if sex_bin else 'MISSING'}, scamp={'OK' if scamp_bin else 'MISSING'}, swarp={'OK' if swarp_bin else 'MISSING'}",
            fix="conda install -n autophot -c conda-forge astromatic-source-extractor astromatic-scamp astromatic-swarp",
        )
    else:
        _add(
            "Optional: 5b",
            "AutoPhOT (Stage 5b)",
            "OPTIONAL",
            "Not configured (optional; install via `bash scripts/install.sh --with-autophot`)",
        )

    # ── 4. Optional / Deferred: PyRAF (Optional Stages 1 & 3) & DAOPHOT (5a)
    pyraf_env = resolve_env_command("pyraf", site_cfg)
    if pyraf_env.get("found"):
        ok_pyraf, det_pyraf = _probe_env("pyraf", site_cfg, ["pyraf", "astropy", "astroalign", "yaml"])
        _add("Optional: PyRAF", "Env: pyraf", "PASS" if ok_pyraf else "WARN", det_pyraf)
    else:
        _add(
            "Optional: PyRAF",
            "Env: pyraf",
            "OPTIONAL",
            "Not installed — Stages 1 & 3 work out of the box via pure-Python (`preproc.backend: auto|python`)",
        )

    ok_dao, bk_dao, det_dao, fix_dao = _probe_daophot_bin("daophot", site_cfg)
    ok_als, bk_als, det_als, fix_als = _probe_daophot_bin("allstar", site_cfg)
    if bk_dao == "missing" and bk_als == "missing":
        _add(
            "Optional: 5a",
            "DAOPHOT / ALLSTAR",
            "OPTIONAL",
            "Not installed (optional; setup via `bash scripts/setup_daophot.sh --dao2-zip <path>`)",
        )
    else:
        _add(
            "Optional: 5a",
            "DAOPHOT / ALLSTAR",
            "PASS" if (ok_dao and ok_als) else "WARN",
            f"daophot: {det_dao} | allstar: {det_als}",
            fix=fix_dao or fix_als,
        )

    crt = check_container_runtime()
    crt_parts = [
        f"arch={crt['arch']}",
        f"podman={'OK' if crt['podman'] else 'no'}",
        f"docker={'OK' if crt['docker'] else 'no'}",
        f"distrobox={'OK' if crt['distrobox'] else 'no'}",
        f"apptainer={'OK' if crt['apptainer'] else 'no'}",
    ]
    if crt["subuid_ok"] is not None:
        crt_parts.append(f"subuid={'OK' if crt['subuid_ok'] else 'MISSING'}")
    if crt["apparmor_userns_restricted"] is not None:
        crt_parts.append(f"apparmor_userns={'RESTRICTED' if crt['apparmor_userns_restricted'] else 'ok'}")

    dao_bk_cfg = str((site_cfg.get("daophot") or {}).get("backend") or "auto").lower()
    crt_status = "INFO"
    crt_fix: str | None = None
    if dao_bk_cfg in ("distrobox", "custom") or bk_dao in ("distrobox", "custom"):
        if not crt["is_x86_64"]:
            crt_status = "WARN"
            crt_fix = "32-bit dao2 binaries require x86_64 Linux; use Stage 5b (AutoPhOT) on this host."
        elif crt["apparmor_userns_restricted"]:
            crt_status = "WARN"
            crt_fix = "Ubuntu 24.04 AppArmor blocks unprivileged userns; enable rootless podman profile or use `--backend native|apptainer`."
        elif crt["subuid_ok"] is False:
            crt_status = "WARN"
            crt_fix = "Configure rootless subuid/subgid: `sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 $USER`"
        elif crt["distrobox"] and (crt["podman"] or crt["docker"]):
            crt_status = "PASS"
    elif dao_bk_cfg == "apptainer" or bk_dao == "apptainer":
        crt_status = "PASS" if (crt["apptainer"] and crt["is_x86_64"]) else "WARN"
        if not crt["apptainer"]:
            crt_fix = "Load Apptainer module (`module load apptainer`) or install apptainer."
    _add("Optional: 5a", "Container Runtime", crt_status, ", ".join(crt_parts), fix=crt_fix)

    opt_dir = resolve_data_dir("opt_templates", site_cfg)
    opt_files = ["daophot.opt", "photo.opt", "allstar.opt"]
    missing_opt = [f for f in opt_files if not (opt_dir and (opt_dir / f).is_file())]
    _add("Optional: 5a", "OPT Templates", "PASS" if not missing_opt else "OPTIONAL", f"{opt_dir} (all 3 present)" if not missing_opt else f"Missing: {missing_opt}")

    api_key, api_src = resolve_astrometry_api_key()
    if api_key:
        _add(
            "Optional",
            "Online Astrometry.net API Key",
            "PASS",
            f"configured (source={api_src})",
        )
    else:
        _add(
            "Optional",
            "Online Astrometry.net API Key",
            "OPTIONAL",
            "not configured — local ASTAP/solve-field work offline; run 'photpipe configure-astrometry-key' to enable optional online fallback",
        )

    jup_bin = shutil.which("jupytext")
    _add("Dev", "Jupytext", "PASS" if jup_bin else "OPTIONAL", jup_bin or "not found on PATH (only needed for notebook sync)")

    console.print(tbl)
    if remediations:
        console.print("\n[bold yellow]Suggested fixes:[/bold yellow]")
        for line in remediations:
            console.print(line)


@app.command(name="configure-astrometry-key")
def configure_astrometry_key(
    storage: str = typer.Option("auto", "--storage", help="Where to save key: auto | keyring | config"),
    clear: bool = typer.Option(False, "--clear", help="Remove saved Astrometry.net API key from keyring and astroquery.cfg"),
    status: bool = typer.Option(False, "--status", help="Show whether an Astrometry.net API key is configured (never prints key)"),
) -> None:
    """Interactively configure, inspect, or clear the optional nova.astrometry.net API key."""
    import getpass
    from photpipe.runtime import (
        clear_astrometry_api_key,
        resolve_astrometry_api_key,
        save_astrometry_api_key,
    )

    if status:
        key, src = resolve_astrometry_api_key()
        if key:
            console.print(f"[green]Astrometry.net API key: configured (source={src})[/green]")
        else:
            console.print("[yellow]Astrometry.net API key: not configured[/yellow]")
        return

    if clear:
        res = clear_astrometry_api_key()
        removed = []
        if res["cleared_keyring"]:
            removed.append("keyring")
        removed.extend(res["cleared_configs"])
        if removed:
            console.print(f"[green]Cleared Astrometry.net API key from: {', '.join(removed)}[/green]")
        else:
            console.print("[yellow]No stored Astrometry.net API key found in keyring or astroquery.cfg.[/yellow]")
        if res["env_still_set"]:
            console.print(
                "[yellow]Note: PHOTPIPE_ASTROMETRY_API_KEY is still exported in this shell. "
                "Run `unset PHOTPIPE_ASTROMETRY_API_KEY` to clear it.[/yellow]"
            )
        return

    console.print("Get a free API key at: [cyan]https://nova.astrometry.net/api_help[/cyan]")
    console.print(
        "[dim]Privacy note: Even with publicly_visible='n' and source-list upload, nova.astrometry.net "
        "job logs (including solved RA/Dec) are accessible to anyone who knows the job ID. "
        "Keep unpublished transient/ToO frames on local ASTAP / solve-field.[/dim]"
    )
    try:
        raw_key = getpass.getpass("Astrometry.net API key (input hidden): ")
    except (EOFError, KeyboardInterrupt):
        console.print("\n[yellow]Cancelled.[/yellow]")
        raise typer.Exit(0)

    try:
        dest = save_astrometry_api_key(raw_key, storage=storage)
    except Exception as exc:
        console.print(f"[red]Failed to save API key: {exc}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Saved Astrometry.net API key to {dest}.[/green]")


@app.command()
def classify(
    raw_dir: Path = typer.Argument(..., help="Directory containing raw FITS frames"),
    preset: str = typer.Option("dot_imager_4k", "--preset", help="Instrument preset name"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output frames_manifest.yaml path"),
    target_object: Optional[str] = typer.Option(None, "--target-object", help="Optional OBJECT substring filter"),
    ra: Optional[str] = typer.Option(None, "--ra", help="Optional target RA for proximity filter"),
    dec: Optional[str] = typer.Option(None, "--dec", help="Optional target Dec for proximity filter"),
) -> None:
    """Classify a mixed raw-night FITS folder and write frames_manifest.yaml."""
    inst = load_instrument_preset(preset)
    rcfg = default_run_config("grb")
    rcfg["raw_dir"] = str(raw_dir)
    rcfg["layout"] = "mixed_night"
    rcfg["target"]["ra"] = ra
    rcfg["target"]["dec"] = dec
    rcfg["classifier"]["target_match_object"] = target_object

    manifest = classify_raw_directory(raw_dir, rcfg, inst)
    _render_manifest_table(manifest)

    out_path = output or (Path(raw_dir).resolve() / "frames_manifest.yaml")
    write_frames_manifest(manifest, out_path)
    console.print(f"[green]Manifest written -> {out_path}[/green]")


@app.command()
def init(
    output: Path = typer.Option(Path("./run_config.yaml"), "--output", "-o", help="Path to write run_config.yaml"),
) -> None:
    """Interactive wizard to generate run_config.yaml."""
    console.print(Panel.fit("[bold cyan]photpipe init[/bold cyan] — Interactive Run Configuration Wizard"))

    presets = list_instrument_presets()
    preset = questionary.select("Telescope / Instrument preset:", choices=presets).ask()
    if preset is None:
        raise typer.Exit(1)
    inst_raw = load_instrument_preset(preset)
    raw_yaml = load_instrument_preset(preset)
    modes_yaml = list((yaml.safe_load(Path(raw_yaml["source_path"]).read_text(encoding="utf-8"))["modes"]).keys())
    if len(modes_yaml) == 1:
        readout_mode = modes_yaml[0]
    else:
        readout_mode = questionary.select("Readout / binning mode:", choices=modes_yaml, default=inst_raw["default_mode"]).ask()

    target_name = questionary.text("Target name:", default=Path.cwd().name or "Target").ask() or "Target"
    target_slug = target_name.strip().replace(" ", "_")

    raw_dir_in = questionary.path("Raw FITS directory:", default=".").ask() or "."
    raw_dir = str(Path(raw_dir_in).expanduser().resolve())
    work_dir = str((Path.cwd() / "runs" / target_slug).resolve())
    layout = "mixed_night"

    inst_loaded = load_instrument_preset(preset, readout_mode)
    raw_scan = scan_raw_dir_filters_and_cubes(raw_dir, inst_loaded)
    sci_input_mode = "cube" if raw_scan["has_cubes"] else "unstacked"
    if raw_scan["has_cubes"]:
        console.print(f"[cyan]Auto-detected {len(raw_scan['cube_files'])} 3-D FITS cube(s) (NAXIS=3) in {raw_dir} -> science_input_mode=cube.[/cyan]")

    # Silently run mixed_night FITS frame classifier and write frames_manifest.yaml
    detected_science_counts: dict[str, int] = dict(raw_scan.get("science_counts") or {})
    manifest: dict | None = None
    tmp_cfg = default_run_config("grb")
    tmp_cfg["raw_dir"] = raw_dir
    try:
        manifest = classify_raw_directory(raw_dir, tmp_cfg, inst_loaded)
        detected_science_counts = {
            str(f): len(files) for f, files in sorted((manifest.get("science") or {}).items()) if files
        }
        mpath = Path(work_dir) / "frames_manifest.yaml"
        write_frames_manifest(manifest, mpath)
        if detected_science_counts:
            summary_s = ", ".join(f"{f} ({n})" for f, n in detected_science_counts.items())
            console.print(f"[green]Detected science bands:[/green] {summary_s}")
    except Exception:
        pass
    detected_filters: list[str] = sorted(detected_science_counts.keys())

    if detected_filters:
        flt_choices_init = [
            questionary.Choice(f"{f} ({detected_science_counts[f]} science frames)", value=f, checked=True)
            for f in detected_filters
        ]
        selected_filters = questionary.checkbox(
            "Select filter(s) to configure and run:",
            choices=flt_choices_init,
        ).ask() or list(detected_filters)
        flt = selected_filters[0]
    else:
        flt = questionary.select("Primary filter band:", choices=list(CANONICAL_FILTERS), default="r").ask() or "r"
        selected_filters = [flt]

    # Shared symmetric 2-section workflow
    stages_enabled, chosen_sci, ap_sub, ap_tmpl, exec_mode = _prompt_workflow_sections(is_init=True)
    has_5a = "photometry" in stages_enabled
    has_5b = "autophot" in stages_enabled
    phot_engine = "both" if (has_5a and has_5b) else ("daophot" if has_5a else ("autophot" if has_5b else "none"))
    science_mode = chosen_sci or "grb"
    mode = exec_mode

    # Stage-aware Target / WCS coordinates & optional GRB T0
    needs_coords = ("plate_solve" in stages_enabled) or has_5a or has_5b
    target_ra, target_dec, grb_t0 = (None, None, None)
    if needs_coords:
        target_ra, target_dec, grb_t0 = _prompt_target_coords_and_t0(stages_enabled, chosen_sci, ask_t0=True)

    # Photometry-only pre-reduced FITS detection / prompt
    input_image_val: Any = None
    pre_enabled = any(s in stages_enabled for s in ("preproc", "cosmic_ray", "stack", "plate_solve"))
    if not pre_enabled and (has_5a or has_5b):
        per_band_inp: dict[str, str] = {}
        sci_map = (manifest.get("science") or {}) if isinstance(manifest, dict) else {}
        for f in selected_filters:
            sci_files = [str(p) for p in (sci_map.get(f) or [])]
            if len(sci_files) == 1:
                console.print(f"[green]Detected pre-reduced {f}-band FITS:[/green] {sci_files[0]}")
                per_band_inp[f] = sci_files[0]
            else:
                ans = questionary.path(
                    f"Pre-reduced WCS FITS for {f}-band (optional, blank for auto):",
                    default=sci_files[0] if sci_files else "",
                ).ask()
                if ans and ans.strip():
                    per_band_inp[f] = ans.strip()
        if len(selected_filters) == 1:
            input_image_val = per_band_inp.get(selected_filters[0])
        elif per_band_inp:
            input_image_val = per_band_inp

    rcfg = default_run_config(science_mode)
    rcfg["work_dir"] = work_dir
    rcfg["raw_dir"] = raw_dir
    rcfg["layout"] = layout
    rcfg["mode"] = mode
    rcfg["photometry_engine"] = phot_engine
    rcfg["filter"] = flt
    rcfg["filters"] = list(selected_filters)
    rcfg["stages_enabled"] = stages_enabled
    rcfg["classifier"]["auto_confirm"] = True
    rcfg["instrument"]["preset"] = preset
    rcfg["instrument"]["readout_mode"] = readout_mode
    rcfg["target"] = {"name": target_name, "ra": target_ra, "dec": target_dec, "grb_t0": grb_t0}
    rcfg["preproc"]["science_input_mode"] = sci_input_mode
    if input_image_val is not None:
        rcfg["photometry"]["input_image"] = input_image_val
    rcfg["autophot"] = {
        "subtract": ap_sub,
        "catalog": "auto",
        "detection_limit": 3.0,
        "template": ap_tmpl,
        "fixed_coords": True,
        "cutout_arcmin": 6.0,
    }
    rcfg = resolve_run_config_paths(rcfg, Path.cwd())

    if questionary.confirm("Configure advanced options?", default=False).ask():
        _prompt_advanced_options(rcfg, cfg_path=None, is_init=True)
        rcfg = resolve_run_config_paths(rcfg, Path.cwd())

    while True:
        out_path = save_run_config(rcfg, output)
        record_run_history(out_path, rcfg, filters=selected_filters)
        tgt_r = rcfg.get("target") or {}
        console.print(
            Panel(
                f"[bold]Target:[/bold] {tgt_r.get('name')} ({tgt_r.get('ra') or 'blind'}, {tgt_r.get('dec') or 'blind'})\n"
                f"[bold]Filters:[/bold] {', '.join(rcfg.get('filters') or selected_filters)}\n"
                f"[bold]Stages:[/bold] {', '.join(rcfg.get('stages_enabled') or stages_enabled)}\n"
                f"[bold]Engine / Mode:[/bold] {rcfg.get('photometry_engine')} / {rcfg.get('science_mode')} ({rcfg.get('mode')})\n"
                f"[bold]Config:[/bold] {out_path}",
                title="Saved run_config.yaml",
                border_style="green",
            )
        )
        next_act = questionary.select(
            "Next step:",
            choices=["Run pipeline now", "Dry-run now", "Change options", "Exit"],
            default="Dry-run now",
        ).ask()
        if next_act in (None, "Exit"):
            return
        if next_act == "Change options":
            _prompt_advanced_options(rcfg, cfg_path=out_path, is_init=True)
            continue
        flts_arg = ",".join(rcfg.get("filters") or selected_filters)
        _execute_run(config=out_path, filters=flts_arg, dry_run=(next_act == "Dry-run now"))
        return


def _print_dry_run_plan(
    run_cfg: dict,
    inst_cfg: dict,
    plan: list[dict],
    flt: str,
) -> None:
    ps = run_cfg["plate_solve"]
    solver_q = build_solver_queue(ps["solver"], ps["fallback_order"], ps["strict"])
    t_dec = None
    try:
        t_dec = float(run_cfg["target"]["dec"]) if run_cfg["target"].get("dec") is not None else None
    except (TypeError, ValueError):
        t_dec = None
    cat_q = route_catalog_chain(
        flt,
        dec_deg=t_dec,
        calibration_system=run_cfg["photometry"]["calibration_system"],
        direct_vega_catalog=run_cfg["photometry"]["direct_vega_catalog"],
        science_mode=run_cfg["science_mode"],
    )

    console.print(
        Panel(
            f"[bold]Target:[/bold] {run_cfg['target']['name']}  |  "
            f"[bold]Filter:[/bold] {flt}  |  "
            f"[bold]Mode:[/bold] {run_cfg['mode']} / {run_cfg['science_mode']}\n"
            f"[bold]Instrument:[/bold] {inst_cfg['name']} ({inst_cfg['active_mode']}, {inst_cfg['effective_pixel_scale_arcsec']:.3f}\"/px, det_mode={run_cfg['instrument']['detector_params_mode']})\n"
            f"[bold]Plate Solver Queue:[/bold] {' -> '.join(solver_q)} (strict={ps['strict']})\n"
            f"[bold]Catalog Route:[/bold] {' -> '.join(c if not v else f'{c}({v})' for c, v in cat_q)}",
            title=f"DRY-RUN EXECUTION PLAN ({flt})",
            border_style="cyan",
        )
    )

    tbl = Table(show_lines=True)
    tbl.add_column("#", justify="right", style="cyan")
    tbl.add_column("Stage", style="bold")
    tbl.add_column("Env (Method)")
    tbl.add_column("Action", justify="center")
    tbl.add_column("Input -> Output")

    for step in plan:
        act = "[yellow]SKIP[/yellow]" if step["will_skip"] else "[green]RUN[/green]"
        tbl.add_row(
            step["num"],
            step["stage"],
            f"{step['env_name']} ({step['method']})",
            act,
            f"{step['input']}\n  -> {step['output']}",
        )
    console.print(tbl)


@app.command()
def run(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to run_config.yaml or run directory"),
    interactive: bool = typer.Option(False, "--interactive", "-i", help="Launch interactive run/resume menu"),
    site: Optional[Path] = typer.Option(None, "--site", help="Path to site.yaml"),
    preset: Optional[str] = typer.Option(None, "--preset", help="Override instrument preset"),
    mode: Optional[str] = typer.Option(None, "--mode", help="semi-auto | auto"),
    science_mode: Optional[str] = typer.Option(None, "--science-mode", help="grb | resolved_galaxy | unresolved_galaxy"),
    filter_band: Optional[str] = typer.Option(None, "--filter", help="Single filter band override"),
    filters: Optional[str] = typer.Option(None, "--filters", help="Multi-filter list (e.g. 'g,r,i,z' or 'all')"),
    steps: Optional[str] = typer.Option(None, "--steps", help="Comma-separated steps (1..4, 5/5a/daophot, 5b/autophot, both)"),
    from_step: Optional[str] = typer.Option(None, "--from-step", help="Start at stage (name or 1..5a/5b)"),
    to_step: Optional[str] = typer.Option(None, "--to-step", help="Stop after stage (name or 1..5a/5b)"),
    force: bool = typer.Option(False, "--force", help="Rerun stages even if outputs already exist"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print resolved execution plan without running stages"),
    solver: Optional[str] = typer.Option(None, "--solver", help="auto | astap | astrometry_local | ref_image | astrometry_online"),
    fallback_order: Optional[str] = typer.Option(None, "--fallback-order", help="Comma-separated solver fallback order"),
    strict_solver: bool = typer.Option(False, "--strict-solver", help="Disable fallback from explicit solver"),
    astrometry_ref: Optional[Path] = typer.Option(None, "--astrometry-ref", help="Reference WCS FITS for ref_image solver"),
    skip_plate_solve: bool = typer.Option(False, "--skip-plate-solve", help="Skip Stage 4 plate solving"),
    force_plate_solve: bool = typer.Option(False, "--force-plate-solve", help="Force re-solving even if WCS exists"),
    stacked_image: Optional[Path] = typer.Option(None, "--stacked-image", help="Existing stacked FITS (for starting at Stage 4/5)"),
    wcs_image: Optional[Path] = typer.Option(None, "--wcs-image", help="Existing WCS-solved FITS (for starting at Stage 5)"),
    input_image: Optional[str] = typer.Option(None, "--input-image", help="Pre-reduced WCS-solved FITS for Stage 5 (supports {filter} placeholder)"),
    cr_cleaned_dir: Optional[Path] = typer.Option(None, "--cr-cleaned-dir", help="Existing cfb_*.fit* dir (for starting at Stage 3)"),
    catalog: Optional[str] = typer.Option(None, "--catalog", help="Calibration catalog override (auto/Pan-STARRS/SDSS/Gaia/DIRECT_VEGA)"),
    autophot: bool = typer.Option(False, "--autophot", help="Run pre-photometry (Stages 1-4) and chain directly into AutoPhOT (5b)"),
    autophot_catalog: Optional[str] = typer.Option(None, "--autophot-catalog", help="AutoPhOT catalog (auto/panstarrs/sdss/gaia/apass/legacy)"),
    autophot_subtract: Optional[bool] = typer.Option(None, "--autophot-subtract/--no-autophot-subtract", help="Enable AutoPhOT template subtraction"),
    autophot_template: Optional[str] = typer.Option(None, "--autophot-template", help="Local reference template FITS/dir for AutoPhOT"),
    preproc_backend: Optional[str] = typer.Option(None, "--preproc-backend", help="Stages 1 & 3 backend: auto | python | pyraf"),
) -> None:
    """Execute the photometry pipeline across selected stages and filter(s)."""
    has_overrides = any(
        v is not None and v is not False
        for v in (
            preset, mode, science_mode, filter_band, filters, steps, from_step, to_step,
            force, dry_run, solver, fallback_order, strict_solver, astrometry_ref,
            skip_plate_solve, force_plate_solve, stacked_image, wcs_image, input_image, cr_cleaned_dir, catalog,
            autophot, autophot_catalog, autophot_subtract, autophot_template, preproc_backend,
        )
    )
    if interactive or (config is None and not has_overrides and sys.stdin.isatty()):
        _interactive_run_wizard(initial_config=config, site=site)
        return

    _execute_run(
        config=config, site=site, preset=preset, mode=mode, science_mode=science_mode,
        filter_band=filter_band, filters=filters, steps=steps, from_step=from_step,
        to_step=to_step, force=force, dry_run=dry_run, solver=solver,
        fallback_order=fallback_order, strict_solver=strict_solver,
        astrometry_ref=astrometry_ref, skip_plate_solve=skip_plate_solve,
        force_plate_solve=force_plate_solve, stacked_image=stacked_image,
        wcs_image=wcs_image, input_image=input_image, cr_cleaned_dir=cr_cleaned_dir, catalog=catalog,
        autophot=autophot, autophot_catalog=autophot_catalog, autophot_subtract=autophot_subtract,
        autophot_template=autophot_template, preproc_backend=preproc_backend,
    )


def _execute_run(
    config: Optional[Path] = None,
    site: Optional[Path] = None,
    preset: Optional[str] = None,
    mode: Optional[str] = None,
    science_mode: Optional[str] = None,
    filter_band: Optional[str] = None,
    filters: Optional[str] = None,
    steps: Optional[str] = None,
    from_step: Optional[str] = None,
    to_step: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
    solver: Optional[str] = None,
    fallback_order: Optional[str] = None,
    strict_solver: bool = False,
    astrometry_ref: Optional[Path] = None,
    skip_plate_solve: bool = False,
    force_plate_solve: bool = False,
    stacked_image: Optional[Path] = None,
    wcs_image: Optional[Path] = None,
    input_image: Optional[str] = None,
    cr_cleaned_dir: Optional[Path] = None,
    catalog: Optional[str] = None,
    autophot: bool = False,
    autophot_catalog: Optional[str] = None,
    autophot_subtract: Optional[bool] = None,
    autophot_template: Optional[str] = None,
    preproc_backend: Optional[str] = None,
) -> None:
    if autophot and steps is None and to_step is None:
        to_step = "4"
    resolved_config = resolve_config_path(config if config is not None else Path("./run_config.yaml"))
    base_cfg = load_run_config(resolved_config)
    site_cfg = load_site_config(site)

    # Apply CLI overrides
    if preset:
        base_cfg["instrument"]["preset"] = preset
    if mode:
        base_cfg["mode"] = mode
    if science_mode:
        base_cfg["science_mode"] = science_mode
    if filter_band:
        base_cfg["filter"] = filter_band
    if solver:
        base_cfg["plate_solve"]["solver"] = solver
    if fallback_order:
        base_cfg["plate_solve"]["fallback_order"] = [s.strip() for s in fallback_order.split(",") if s.strip()]
    if strict_solver:
        base_cfg["plate_solve"]["strict"] = True
    if astrometry_ref:
        base_cfg["plate_solve"]["astrometry_ref_image"] = str(Path(astrometry_ref).expanduser().resolve())
    if stacked_image:
        base_cfg["inputs"]["stacked_image"] = str(Path(stacked_image).expanduser().resolve())
    if wcs_image:
        base_cfg["inputs"]["wcs_image"] = str(Path(wcs_image).expanduser().resolve())
    if input_image:
        base_cfg.setdefault("photometry", {})["input_image"] = str(Path(input_image).expanduser().resolve())
    if cr_cleaned_dir:
        base_cfg["inputs"]["cr_cleaned_dir"] = str(Path(cr_cleaned_dir).expanduser().resolve())
    if catalog:
        base_cfg["photometry"]["calibration_system"] = catalog
    if autophot_template:
        base_cfg.setdefault("autophot", {})["template"] = autophot_template
    if preproc_backend:
        base_cfg.setdefault("preproc", {})["backend"] = preproc_backend.strip().lower()

    inst_cfg = load_instrument_preset(
        base_cfg["instrument"]["preset"], readout_mode=base_cfg["instrument"].get("readout_mode")
    )

    selected_stages = parse_stage_selection(
        steps=steps,
        from_step=from_step,
        to_step=to_step,
        enabled_default=base_cfg.get("stages_enabled"),
        skip_plate_solve=skip_plate_solve,
    )
    if autophot and "autophot" not in selected_stages:
        selected_stages.append("autophot")
    if not selected_stages:
        console.print("[yellow]No stages selected to run.[/yellow]")
        raise typer.Exit(0)

    run_autophot_step = "autophot" in selected_stages
    per_filter_stages = [s for s in selected_stages if s in PER_FILTER_STAGES]

    # Determine filter list (single vs multi-filter mixed_night)
    cfg_filters = base_cfg.get("filters")
    if isinstance(cfg_filters, list) and cfg_filters:
        filter_list: list[str] = [str(f) for f in cfg_filters]
    else:
        filter_list = [str(base_cfg["filter"])]
    manifest = None
    manifest_path = Path(base_cfg["work_dir"]).expanduser().resolve() / "frames_manifest.yaml"

    if base_cfg.get("layout") == "mixed_night" or filters is not None:
        raw_p = Path(base_cfg["raw_dir"]).expanduser().resolve()
        if manifest_path.is_file() and not force:
            manifest = load_frames_manifest(manifest_path)
        elif raw_p.is_dir():
            manifest = classify_raw_directory(raw_p, base_cfg, inst_cfg)
            if not dry_run:
                write_frames_manifest(manifest, manifest_path)

        if manifest is not None:
            _render_manifest_table(manifest)
            # Decoupled from Stage 5 `mode`: only pause for confirmation when classifier.auto_confirm is False
            auto_confirm = bool((base_cfg.get("classifier") or {}).get("auto_confirm", True))
            if not dry_run and not auto_confirm:
                if not questionary.confirm(f"Proceed with manifest ({manifest_path})?", default=True).ask():
                    console.print("[yellow]Aborted by user. Edit frames_manifest.yaml and re-run.[/yellow]")
                    raise typer.Exit(0)

        if filters is not None:
            if filters.strip().lower() == "all":
                if manifest and manifest.get("science"):
                    filter_list = sorted(manifest["science"].keys())
                else:
                    raise typer.BadParameter("--filters all requires classified science frames in raw_dir/manifest.")
            else:
                filter_list = [f.strip() for f in filters.split(",") if f.strip()]

    stage_extra_args: dict[str, list[str]] = {}
    if force_plate_solve:
        stage_extra_args["plate_solve"] = ["--force-plate-solve"]

    for flt in filter_list:
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg["filter"] = flt
        if manifest is not None:
            run_cfg["classifier"]["frames_manifest"] = str(manifest_path)

        dirs = resolve_stage_dirs(run_cfg, filter_band=flt)
        per_filter_cfg_path = dirs["run_config"]
        if not dry_run:
            save_run_config(run_cfg, per_filter_cfg_path)
            if "photometry" in per_filter_stages:
                save_run_config(run_cfg, dirs["photometry_run_config"])
        cfg_for_plan = per_filter_cfg_path if per_filter_cfg_path.is_file() else resolved_config

        plan = build_execution_plan(
            run_cfg=run_cfg,
            site_cfg=site_cfg,
            config_path=cfg_for_plan,
            selected_stages=selected_stages if dry_run else per_filter_stages,
            force=force,
            stage_extra_args=stage_extra_args,
        )

        if dry_run:
            _print_dry_run_plan(run_cfg, inst_cfg, plan, flt)
            continue

        if not per_filter_stages:
            if run_autophot_step and str(run_cfg.get("mode", "auto")).strip().lower() == "semi-auto":
                try:
                    _res_img = resolve_stage5_input_image(run_cfg, band=flt)
                except FileNotFoundError:
                    _res_img = None
                _act, run_cfg, _ = run_preflight_review(
                    run_cfg=run_cfg, band=flt, phase="photometry",
                    resolved_image=_res_img, cfg_path=per_filter_cfg_path, dry_run=dry_run,
                )
                if _act == "cancel":
                    console.print("[yellow]Run cancelled during pre-flight photometry review.[/yellow]")
                    raise typer.Exit(0)
                base_cfg.update({k: copy.deepcopy(v) for k, v in run_cfg.items() if k != "filter"})
            continue

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        plog = dirs["logs"] / f"pipeline_{ts}.log"
        console.print(f"\n[bold cyan]=== Running filter '{flt}' ({run_cfg['mode']} / {run_cfg['science_mode']}) ===[/bold cyan]")

        active_cfg_path = per_filter_cfg_path
        prephot_reviewed = False
        phot_reviewed = False
        idx = 0
        while idx < len(plan):
            step = plan[idx]
            if step["will_skip"]:
                console.print(f"  [yellow]SKIP[/yellow] Stage {step['num']} ({step['stage']}): {step['skip_reason']}")
                idx += 1
                continue

            st_name = step["stage"]
            if st_name in ("preproc", "cosmic_ray", "stack", "plate_solve") and not prephot_reviewed:
                prephot_reviewed = True
                _act, run_cfg, active_cfg_path = run_preflight_review(
                    run_cfg=run_cfg, band=flt, phase="prephotometry",
                    cfg_path=active_cfg_path, dry_run=dry_run,
                )
                if _act == "cancel":
                    console.print("[yellow]Run cancelled during pre-flight pre-photometry review.[/yellow]")
                    raise typer.Exit(0)
                if _act in ("save_and_run", "run_once") and active_cfg_path is not None:
                    plan = build_execution_plan(
                        run_cfg=run_cfg, site_cfg=site_cfg, config_path=active_cfg_path,
                        selected_stages=per_filter_stages, force=force, stage_extra_args=stage_extra_args,
                    )
                    step = plan[idx]
            elif st_name == "photometry" and not phot_reviewed:
                phot_reviewed = True
                try:
                    _res_img = resolve_stage5_input_image(run_cfg, band=flt)
                except FileNotFoundError:
                    _res_img = None
                _act, run_cfg, active_cfg_path = run_preflight_review(
                    run_cfg=run_cfg, band=flt, phase="photometry",
                    resolved_image=_res_img, cfg_path=active_cfg_path, dry_run=dry_run,
                )
                if _act == "cancel":
                    console.print("[yellow]Run cancelled during pre-flight photometry review.[/yellow]")
                    raise typer.Exit(0)
                if _act in ("save_and_run", "run_once") and active_cfg_path is not None:
                    if run_autophot_step:
                        base_cfg.update({k: copy.deepcopy(v) for k, v in run_cfg.items() if k != "filter"})
                    plan = build_execution_plan(
                        run_cfg=run_cfg, site_cfg=site_cfg, config_path=active_cfg_path,
                        selected_stages=per_filter_stages, force=force, stage_extra_args=stage_extra_args,
                    )
                    step = plan[idx]

            btag = f" [backend={step['backend']}]" if step.get("backend") else ""
            console.print(f"  [green]RUN [/green] Stage {step['num']} ({step['stage']}) via {step['env_name']}{btag}...")
            res = execute_stage(
                step_plan=step,
                site_cfg=site_cfg,
                config_path=active_cfg_path,
                mode=run_cfg["mode"],
                logs_dir=dirs["logs"],
                pipeline_log_path=plog,
            )
            if res["returncode"] != 0:
                console.print(
                    f"[bold red]Stage {step['num']} ({step['stage']}) failed with exit code {res['returncode']} "
                    f"(log: {res['log_file']})[/bold red]"
                )
                raise typer.Exit(res["returncode"])
            console.print(f"  [green]DONE[/green] Stage {step['num']} ({step['stage']}) in {res['elapsed_sec']:.1f}s")
            idx += 1

    if run_autophot_step:
        console.print("\n[bold cyan]=== Stage 5b: AutoPhOT ===[/bold cyan]")
        ap_res = prepare_and_run_autophot(
            run_cfg=base_cfg,
            site_cfg=site_cfg,
            filters=filter_list,
            catalog=autophot_catalog,
            subtract=autophot_subtract,
            dry_run=dry_run,
        )
        _render_autophot_result(ap_res, base_cfg, dry_run=dry_run)
        if not dry_run and ap_res["returncode"] != 0:
            raise typer.Exit(ap_res["returncode"])

    if not dry_run:
        record_run_history(resolved_config, base_cfg, filters=filter_list)
        console.print("\n[bold green]Pipeline run complete![/bold green]")


def _render_autophot_result(ap_res: dict, run_cfg: dict, dry_run: bool = False) -> None:
    import csv
    import yaml

    tgt = run_cfg.get("target") or {}
    ra_s = f"{ap_res['ra_deg']:.6f}" if ap_res.get("ra_deg") is not None else "unset"
    dec_s = f"{ap_res['dec_deg']:+.6f}" if ap_res.get("dec_deg") is not None else "unset"
    wcs_names = ", ".join(p.name for p in ap_res["wcs_files"]) or "(resolved after Stage 4)"
    console.print(f"[bold cyan]AutoPhOT work dir:[/bold cyan] {ap_res['ap_work']}")
    console.print(f"[bold cyan]Target:[/bold cyan] {tgt.get('name', 'Target')} ({ra_s}, {dec_s})")
    console.print(f"[bold cyan]WCS files ({len(ap_res['wcs_files'])}):[/bold cyan] {wcs_names}")
    if dry_run:
        console.print(yaml.safe_dump(ap_res["ap_input"], sort_keys=False))
        return
    if ap_res.get("error"):
        console.print(f"[bold red]ERROR: {ap_res['error']}[/bold red]")
        return
    lc_csv = Path(ap_res["lc_csv"])
    if lc_csv.is_file():
        tbl = Table(title="AutoPhOT Summary")
        for col in ("Band", "Detected", "PSF Mag", "3σ Limit", "5σ Limit", "ZP Err", "FWHM"):
            tbl.add_column(col)
        with open(lc_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                mag = f"{float(r['mag_psf']):.2f}±{float(r['mag_psf_err']):.2f}" if r.get("is_detection") == "True" else "—"
                l3 = f"{float(r['limiting_mag_3s2n']):.2f}" if r.get("limiting_mag_3s2n") not in ("", "NaN", None) else "NaN"
                l5 = f"{float(r['limiting_mag_5s2n']):.2f}" if r.get("limiting_mag_5s2n") not in ("", "NaN", None) else "NaN"
                zpe = f"±{float(r['zp_psf_err']):.3f}" if r.get("zp_psf_err") not in ("", "NaN", None) else "—"
                fwhm = f"{float(r['image_fwhm']):.2f}px" if r.get("image_fwhm") not in ("", "NaN", None) else "—"
                tbl.add_row(str(r.get("filter", "")), str(r.get("is_detection", "")), mag, l3, l5, zpe, fwhm)
        console.print(tbl)
        console.print(f"[green]CSV:[/green] {lc_csv}")


@app.command("autophot")
def run_autophot_cmd(
    config: str = typer.Option("./run_config.yaml", "--config", "-c", help="Path to run_config.yaml or run directory."),
    site: Optional[str] = typer.Option(None, "--site", help="Path to config/site.yaml."),
    filters: Optional[str] = typer.Option(None, "--filters", help="Comma-separated filters to include (default: all solved bands)."),
    catalog: str = typer.Option("auto", "--catalog", help="AutoPhOT catalog (auto, panstarrs, sdss, gaia, apass, legacy)."),
    subtract: bool = typer.Option(False, "--subtract", help="Enable host-galaxy template subtraction (downloads archival templates unless --template is given)."),
    template: Optional[Path] = typer.Option(None, "--template", help="Local reference template FITS file or directory (used with --subtract)."),
    fixed_coords: Optional[bool] = typer.Option(None, "--fixed-coords/--free-coords", help="Lock/tighten PSF recentering (default: on for grb mode)."),
    cutout_arcmin: Optional[float] = typer.Option(None, "--cutout-arcmin", help="Crop staged FITS around target in arcmin (default: 6.0 with --subtract; 0 disables)."),
    detection_limit: float = typer.Option(3.0, "--detection-limit", help="Forced-photometry S/N detection threshold."),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", help="AutoPhOT work dir (default: <work_dir>/autophot_direct or autophot_subtract)."),
    input_image: Optional[str] = typer.Option(None, "--input-image", help="Pre-reduced WCS-solved FITS (supports {filter} placeholder)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show staged files and input.yml without running AutoPhOT."),
) -> None:
    """Direct CLI shortcut: run AutoPhOT (Stage 5b) on Stage 4 or pre-reduced WCS-solved FITS files."""
    resolved_cfg = resolve_config_path(config)
    run_cfg = load_run_config(resolved_cfg)
    site_cfg = load_site_config(site)
    if input_image:
        run_cfg.setdefault("photometry", {})["input_image"] = str(Path(input_image).expanduser().resolve())

    work_root = Path(run_cfg["work_dir"]).expanduser().resolve()
    if filters:
        flt_list: list[str] | None = [f.strip() for f in filters.split(",") if f.strip()]
    elif resolved_cfg.resolve().parent.parent == work_root and run_cfg.get("filter"):
        flt_list = [str(run_cfg["filter"]).strip()]
    else:
        flt_list = None

    try:
        ap_res = prepare_and_run_autophot(
            run_cfg=run_cfg,
            site_cfg=site_cfg,
            filters=flt_list,
            catalog=catalog,
            subtract=subtract or (template is not None),
            detection_limit=detection_limit,
            out_dir=out_dir,
            template=template,
            fixed_coords=fixed_coords,
            cutout_arcmin=cutout_arcmin,
            dry_run=dry_run,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(1)

    _render_autophot_result(ap_res, run_cfg, dry_run=dry_run)
    if not dry_run and ap_res["returncode"] != 0:
        raise typer.Exit(ap_res["returncode"])


if __name__ == "__main__":
    app()
