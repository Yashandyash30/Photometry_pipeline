"""Two-environment stage orchestrator for photpipe (pyraf + astro_photometry).

Handles direct env Python resolution (preferred for clean TTY), Wayland/X11 GUI
env forwarding, selective step execution, skip-if-exists resume, and dry-run plans.
"""

from __future__ import annotations

import csv
import datetime
import glob
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import yaml

from photpipe.config import (
    DEFAULT_STAGE_NAMES,
    REPO_ROOT,
    STAGE_NAMES,
    find_stage_fits_fallback,
    load_instrument_preset,
    resolve_detector_params,
    resolve_stage5_input_image,
    resolve_stage_dirs,
    save_run_config,
)

STAGE_SPECS: dict[str, dict[str, str | None]] = {
    "preproc":     {"num": "1",  "label": "1:Preproc",   "env": "pyraf",    "script": "stages/stage1_preproc.py"},
    "cosmic_ray":  {"num": "2",  "label": "2:CR",        "env": "astro",    "script": "stages/stage2_cosmic_ray.py"},
    "stack":       {"num": "3",  "label": "3:Stack",     "env": "pyraf",    "script": "stages/stage3_align_stack.py"},
    "plate_solve": {"num": "4",  "label": "4:WCS",       "env": "astro",    "script": "stages/stage4_plate_solve.py"},
    "photometry":  {"num": "5a", "label": "5a:DAOPHOT",  "env": "astro",    "script": "stages/stage5_daophot.py"},
    "autophot":    {"num": "5b", "label": "5b:AutoPhOT", "env": "autophot", "script": None},
}

PER_FILTER_STAGES = ("preproc", "cosmic_ray", "stack", "plate_solve", "photometry")

STAGE_ALIASES: dict[str, str] = {
    "1": "preproc",
    "preproc": "preproc",
    "2": "cosmic_ray",
    "cosmic_ray": "cosmic_ray",
    "cr": "cosmic_ray",
    "3": "stack",
    "stack": "stack",
    "4": "plate_solve",
    "plate_solve": "plate_solve",
    "wcs": "plate_solve",
    "5": "photometry",
    "5a": "photometry",
    "daophot": "photometry",
    "photometry": "photometry",
    "5b": "autophot",
    "autophot": "autophot",
}

NUM_TO_STAGE: dict[str, str] = {str(spec["num"]): name for name, spec in STAGE_SPECS.items()}
GUI_ENV_KEYS = ("DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "XAUTHORITY", "QT_QPA_PLATFORM")


def _normalize_stage_token(tok: str) -> list[str]:
    t = str(tok).strip().lower()
    if t == "both":
        return ["photometry", "autophot"]
    if t in STAGE_ALIASES:
        return [STAGE_ALIASES[t]]
    raise ValueError(
        f"Unknown stage '{tok}'. Expected one of 1..4, 5/5a/daophot, 5b/autophot, both, or {list(STAGE_NAMES)}."
    )


def parse_stage_selection(
    steps: str | None = None,
    from_step: str | None = None,
    to_step: str | None = None,
    enabled_default: list[str] | None = None,
    skip_plate_solve: bool = False,
) -> list[str]:
    """Resolve ordered list of stages from CLI flags or run_config.stages_enabled."""
    if steps:
        raw: list[str] = []
        for tok in steps.split(","):
            if tok.strip():
                raw.extend(_normalize_stage_token(tok))
        selected = [s for s in STAGE_NAMES if s in raw]
    else:
        base_raw: list[str] = []
        for tok in (enabled_default if enabled_default is not None else list(DEFAULT_STAGE_NAMES)):
            base_raw.extend(_normalize_stage_token(tok))
        selected = [s for s in STAGE_NAMES if s in base_raw]
        if from_step:
            start_s = _normalize_stage_token(from_step)[0]
            idx0 = STAGE_NAMES.index(start_s)
            selected = [s for s in selected if STAGE_NAMES.index(s) >= idx0]
        if to_step:
            end_s = _normalize_stage_token(to_step)[-1]
            idx1 = STAGE_NAMES.index(end_s)
            selected = [s for s in selected if STAGE_NAMES.index(s) <= idx1]

    if skip_plate_solve and "plate_solve" in selected:
        selected = [s for s in selected if s != "plate_solve"]
    return selected


def resolve_env_command(env_role: str, site_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve direct Python path (preferred) or conda/mamba run fallback for env_role ('pyraf'|'astro'|'autophot')."""
    from photpipe.runtime import resolve_python_env

    renv = resolve_python_env(env_role, site_cfg)
    return {
        "cmd_prefix": list(renv.cmd_prefix),
        "env_prefix": renv.env_prefix,
        "bin_dir": renv.bin_dir,
        "env_name": renv.env_name,
        "method": renv.method,
        "found": renv.found,
    }


def build_stage_env(
    env_role: str,
    site_cfg: Mapping[str, Any],
    config_path: str | Path,
    stage_name: str,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment preserving GUI/Wayland vars, PYTHONPATH, and env PATH."""
    env = dict(os.environ if base_env is None else base_env)

    # Prepend REPO_ROOT to PYTHONPATH
    existing_pp = env.get("PYTHONPATH", "")
    repo_str = str(REPO_ROOT)
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if repo_str not in parts:
        parts.insert(0, repo_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)

    env["PHOTPIPE_RUN_CONFIG"] = str(Path(config_path).resolve())

    resolved = resolve_env_command(env_role, site_cfg)
    if resolved["env_prefix"] is not None:
        env_prefix = Path(resolved["env_prefix"])
        env["CONDA_PREFIX"] = str(env_prefix)
        env["PATH"] = str(env_prefix / "bin") + os.pathsep + env.get("PATH", "")

    # Ensure Wayland/X11 GUI vars are preserved if present in base_env
    for key in GUI_ENV_KEYS:
        if base_env is not None and key in base_env:
            env[key] = base_env[key]

    # Headless ASTAP safeguard: force Qt offscreen when no DISPLAY/WAYLAND_DISPLAY is active
    if stage_name == "plate_solve" and not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        env.setdefault("QT_QPA_PLATFORM", "offscreen")

    return env


def stage_output_status(
    stage_name: str,
    run_cfg: Mapping[str, Any],
    dirs: Mapping[str, Path],
) -> tuple[bool, str, str]:
    """Return (output_exists, input_desc, output_desc) for a stage."""
    tname = str((run_cfg.get("target") or {}).get("name") or "target").replace(" ", "_")
    flt = str(run_cfg.get("filter") or "r")
    inputs = run_cfg.get("inputs") or {}

    if stage_name == "preproc":
        out_glob = str(dirs["preproc"] / "science" / "fb_*.fit*")
        exists = len(glob.glob(out_glob)) > 0
        return exists, str(run_cfg.get("raw_dir", ".")), str(dirs["preproc"] / "science")

    if stage_name == "cosmic_ray":
        out_glob = str(dirs["cosmic_ray"] / "cfb_*.fit*")
        exists = len(glob.glob(out_glob)) > 0
        return exists, str(dirs["preproc"] / "science"), str(dirs["cosmic_ray"])

    if stage_name == "stack":
        in_dir = str(inputs.get("cr_cleaned_dir") or dirs["cosmic_ray"])
        out_file = dirs["stack"] / f"{tname}_{flt}_stack.fits"
        if out_file.is_file():
            return True, in_dir, str(out_file)
        stk_fb = find_stage_fits_fallback(dirs["stack"], flt, "stack")
        if stk_fb is not None:
            return True, in_dir, str(stk_fb)
        return False, in_dir, str(out_file)

    if stage_name == "plate_solve":
        in_file = str(inputs.get("stacked_image") or (dirs["stack"] / f"{tname}_{flt}_stack.fits"))
        out_file = dirs["astrometry"] / f"{tname}_{flt}_wcs.fits"
        if out_file.is_file():
            return True, in_file, str(out_file)
        wcs_fb = find_stage_fits_fallback(dirs["astrometry"], flt, "wcs")
        if wcs_fb is not None:
            return True, in_file, str(wcs_fb)
        return False, in_file, str(out_file)

    if stage_name == "photometry":
        wcs_def = dirs["astrometry"] / f"{tname}_{flt}_wcs.fits"
        try:
            in_file = str(resolve_stage5_input_image(run_cfg, band=flt))
        except FileNotFoundError:
            in_file = str(wcs_def)
        out_file = dirs["photometry_output"] / f"{tname}_{flt}_summary.json"
        return out_file.is_file(), in_file, str(out_file)

    if stage_name == "autophot":
        work_root = dirs["root"].parent
        wcs_def = dirs["astrometry"] / f"{tname}_{flt}_wcs.fits"
        try:
            in_file = str(resolve_stage5_input_image(run_cfg, band=flt))
        except FileNotFoundError:
            in_file = str(wcs_def)
        sub_val = bool((run_cfg.get("autophot") or {}).get("subtract", False))
        ap_name = "autophot_subtract" if sub_val else "autophot_direct"
        red_dir = work_root / f"{ap_name}_REDUCED"
        lc_csv = red_dir / "LightCurve_Output.csv"
        exists = False
        if lc_csv.is_file():
            try:
                with lc_csv.open(encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        if str(row.get("filter") or "").strip() == flt:
                            exists = True
                            break
            except Exception:
                exists = False
        if not exists and ((red_dir / Path(in_file).stem).is_dir() or (red_dir / f"{tname}_{flt}_wcs").is_dir()):
            exists = True
        return exists, in_file, str(lc_csv)

    raise ValueError(f"Unknown stage: {stage_name}")


def build_execution_plan(
    run_cfg: Mapping[str, Any],
    site_cfg: Mapping[str, Any],
    config_path: str | Path,
    selected_stages: list[str],
    force: bool = False,
    stage_extra_args: Mapping[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered execution plan for dry-run display or live execution."""
    from photpipe.runtime import resolve_preproc_backend

    dirs = resolve_stage_dirs(run_cfg)
    plan: list[dict[str, Any]] = []
    extra_map = stage_extra_args or {}

    for stage_name in selected_stages:
        spec = STAGE_SPECS[stage_name]
        backend_name: str | None = None
        if stage_name in ("preproc", "stack"):
            backend_name, env_role = resolve_preproc_backend(run_cfg, site_cfg)
        else:
            env_role = str(spec["env"])
        env_info = resolve_env_command(env_role, site_cfg)
        if spec["script"] is not None:
            script_abs = str((REPO_ROOT / str(spec["script"])).resolve())
            cmd = list(env_info["cmd_prefix"]) + [script_abs, "--config", str(Path(config_path).resolve())]
        else:
            cmd = list(env_info["cmd_prefix"]) + ["-c", "AutomatedPhotometry(input.yml)"]
        if stage_name in extra_map:
            cmd.extend(extra_map[stage_name])

        exists, in_desc, out_desc = stage_output_status(stage_name, run_cfg, dirs)
        will_skip = exists and not force
        plan.append({
            "stage": stage_name,
            "num": str(spec["num"]),
            "label": str(spec["label"]),
            "env_role": env_role,
            "env_name": env_info["env_name"],
            "method": env_info["method"],
            "backend": backend_name,
            "cmd": cmd,
            "input": in_desc,
            "output": out_desc,
            "will_skip": will_skip,
            "skip_reason": "output_exists (pass --force to rerun)" if will_skip else "",
        })
    return plan


def execute_stage(
    step_plan: Mapping[str, Any],
    site_cfg: Mapping[str, Any],
    config_path: str | Path,
    mode: str,
    logs_dir: Path,
    pipeline_log_path: Path,
) -> dict[str, Any]:
    """Execute one stage subprocess with TTY handoff (semi-auto) or tee'd logging (auto)."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    stage_name = step_plan["stage"]
    env = build_stage_env(step_plan["env_role"], site_cfg, config_path, stage_name=stage_name)
    if step_plan.get("backend"):
        env["PHOTPIPE_PREPROC_BACKEND"] = str(step_plan["backend"])
    cmd = step_plan["cmd"]

    t0 = time.monotonic()
    ts_start = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stage_log = logs_dir / f"stage{step_plan['num']}_{stage_name}.log"

    # Run child stages inside the per-filter run directory (NEVER REPO_ROOT)
    stage_cwd = Path(config_path).expanduser().resolve().parent
    stage_cwd.mkdir(parents=True, exist_ok=True)

    with pipeline_log_path.open("a", encoding="utf-8") as plog:
        btag = f" | backend={step_plan['backend']}" if step_plan.get("backend") else ""
        plog.write(f"\n[{ts_start}] START Stage {step_plan['num']} ({stage_name}) | env={step_plan['env_name']}{btag}\n")
        plog.write(f"  CWD: {stage_cwd}\n")
        plog.write(f"  CMD: {' '.join(cmd)}\n")

    if str(mode).lower() == "semi-auto":
        # Inherit TTY directly so Matplotlib GUI windows and input() prompts work reliably
        proc = subprocess.run(cmd, env=env, cwd=str(stage_cwd))
        rc = int(proc.returncode)
    else:
        with stage_log.open("w", encoding="utf-8") as slog:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=str(stage_cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                slog.write(line)
            rc = int(proc.wait())

    elapsed = time.monotonic() - t0
    ts_end = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with pipeline_log_path.open("a", encoding="utf-8") as plog:
        plog.write(f"[{ts_end}] END Stage {step_plan['num']} ({stage_name}) | rc={rc} | elapsed={elapsed:.1f}s\n")

    return {"stage": stage_name, "returncode": rc, "elapsed_sec": elapsed, "log_file": str(stage_log)}


def resolve_autophot_catalog(
    catalog: str | None,
    filters: list[str] | set[str],
    dec_deg: float | None = None,
) -> str:
    """Resolve 'auto' to an AutoPhOT catalog name based on filter set and declination."""
    c = str(catalog or "auto").strip().lower()
    if c and c != "auto":
        return c
    fset = {str(f).strip() for f in filters if str(f).strip()}
    if fset and fset <= {"u"}:
        return "sdss"
    if dec_deg is not None and dec_deg <= -30.0:
        return "gaia"
    return "panstarrs"


def _crop_fits_cutout(
    src: Path,
    dst: Path,
    ra_deg: float | None,
    dec_deg: float | None,
    cutout_arcmin: float | None,
) -> bool:
    """Crop a WCS FITS around (ra_deg, dec_deg) to cutout_arcmin x cutout_arcmin.

    Preserves photometric/observatory header cards and updates WCS cleanly.
    Returns True if cropped, False if copied verbatim (already smaller or disabled).
    """
    if not cutout_arcmin or cutout_arcmin <= 0 or ra_deg is None or dec_deg is None:
        shutil.copy2(src, dst)
        return False

    import numpy as np
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS
    from astropy.wcs.utils import proj_plane_pixel_scales

    try:
        with fits.open(src) as hdul:
            data = np.squeeze(hdul[0].data)
            hdr = hdul[0].header.copy()
    except Exception:
        shutil.copy2(src, dst)
        return False

    w = WCS(hdr, naxis=2)
    if not w.has_celestial:
        shutil.copy2(src, dst)
        return False

    px_scale_arcsec = float(np.mean(proj_plane_pixel_scales(w)) * 3600.0)
    ny, nx = data.shape[-2], data.shape[-1]
    fov_x_arcmin = (nx * px_scale_arcsec) / 60.0
    fov_y_arcmin = (ny * px_scale_arcsec) / 60.0
    if fov_x_arcmin <= cutout_arcmin * 1.02 and fov_y_arcmin <= cutout_arcmin * 1.02:
        shutil.copy2(src, dst)
        return False

    pos = SkyCoord(ra_deg * u.deg, dec_deg * u.deg, frame="icrs")
    cut = Cutout2D(
        data,
        position=pos,
        size=(cutout_arcmin * u.arcmin, cutout_arcmin * u.arcmin),
        wcs=w,
        mode="trim",
    )
    # Remove old WCS/SIP cards before inserting updated cutout WCS
    for k in list(hdr.keys()):
        if any(
            k.startswith(pref)
            for pref in ("CRPIX", "CRVAL", "CD1_", "CD2_", "PC1_", "PC2_", "CDELT", "CROTA", "A_", "B_", "AP_", "BP_", "PV")
        ):
            hdr.pop(k, None)
    hdr.update(cut.wcs.to_header(relax=True))
    fits.PrimaryHDU(data=cut.data, header=hdr).writeto(dst, overwrite=True, output_verify="silentfix")
    return True


def _ensure_staged_fits_headers(
    staged_fits: Path,
    band: str,
    run_cfg: Mapping[str, Any],
    inst_cfg: Mapping[str, Any] | None = None,
) -> None:
    """Fill missing FILTER/GAIN/RDNOISE/EXPTIME on a staged FITS copy without mutating the source."""
    from astropy.io import fits

    try:
        with fits.open(staged_fits) as hdul:
            hdr = hdul[0].header.copy()
            data = hdul[0].data
    except Exception:
        return

    changed = False
    if not str(hdr.get("FILTER") or "").strip():
        hdr["FILTER"] = (str(band), "photpipe fallback from run_config")
        changed = True

    det = resolve_detector_params(run_cfg, inst_cfg or {}, header=hdr)
    phot_cfg = run_cfg.get("photometry") or {}
    if phot_cfg.get("gain_override") is not None:
        hdr["GAIN"] = (float(phot_cfg["gain_override"]), "manual_override")
        changed = True
    if phot_cfg.get("rdnoise_override") is not None:
        hdr["RDNOISE"] = (float(phot_cfg["rdnoise_override"]), "manual_override")
        changed = True
    if phot_cfg.get("saturate_override") is not None:
        hdr["SATURATE"] = (float(phot_cfg["saturate_override"]), "manual_override")
        changed = True
    if phot_cfg.get("n_combine_override") is not None:
        hdr["NCOMBINE"] = (max(1, int(phot_cfg["n_combine_override"])), "manual_override")
        changed = True

    for key, val, comment in (
        ("GAIN", float(det["gain"]), "photpipe fallback (e-/ADU)"),
        ("RDNOISE", float(det["rdnoise"]), "photpipe fallback (e-)"),
        ("EXPTIME", 1.0, "photpipe fallback (s)"),
    ):
        raw_v = hdr.get(key)
        needs_fill = raw_v is None or str(raw_v).strip() == ""
        if not needs_fill:
            try:
                float(raw_v)
            except (TypeError, ValueError):
                needs_fill = True
        if needs_fill:
            hdr[key] = (val, comment)
            changed = True

    if changed:
        fits.PrimaryHDU(data=data, header=hdr).writeto(staged_fits, overwrite=True, output_verify="silentfix")


def prepare_and_run_autophot(
    run_cfg: Mapping[str, Any],
    site_cfg: Mapping[str, Any],
    filters: list[str] | None = None,
    catalog: str | None = None,
    subtract: bool | None = None,
    detection_limit: float | None = None,
    out_dir: str | Path | None = None,
    template: str | Path | None = None,
    fixed_coords: bool | None = None,
    cutout_arcmin: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage selected Stage 4 *_wcs.fits and execute AutoPhOT via the autophot env."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    from photpipe.runtime import resolve_binary

    env_info = resolve_env_command("autophot", site_cfg)
    if env_info["method"] in ("direct_python", "active_python"):
        ap_py = Path(env_info["cmd_prefix"][0])
        ap_bin = ap_py.parent
    else:
        ap_py = None
        ap_bin = None
    inspect_exe = resolve_binary(
        ("autophot-inspect-telescope", "autophot-inspect"),
        env_role="autophot",
        cfg=site_cfg,
    )

    work_root = Path(run_cfg["work_dir"]).expanduser().resolve()
    wanted = {f.strip() for f in filters if f.strip()} if filters else None
    if wanted:
        cand_bands = sorted(wanted)
    else:
        found_bands = {p.parent.parent.name for p in sorted(work_root.glob("*/04_astrometry/*_wcs.fit*"))}
        cfg_flts = run_cfg.get("filters")
        if isinstance(cfg_flts, list) and cfg_flts:
            found_bands.update(str(f) for f in cfg_flts)
        elif run_cfg.get("filter"):
            found_bands.add(str(run_cfg["filter"]))
        cand_bands = sorted(found_bands)

    band_files: list[tuple[str, Path]] = []
    seen_paths: set[Path] = set()
    for band in cand_bands:
        try:
            resolved_p = resolve_stage5_input_image(run_cfg, band=band)
            if resolved_p not in seen_paths:
                band_files.append((band, resolved_p))
                seen_paths.add(resolved_p)
        except FileNotFoundError:
            continue

    wcs_files: list[Path] = [p for _, p in band_files]
    selected_bands = {b for b, _ in band_files} or (wanted or {str(run_cfg.get("filter") or "r")})

    tgt = run_cfg.get("target") or {}
    ra_raw, dec_raw = tgt.get("ra"), tgt.get("dec")
    ra_deg: float | None = None
    dec_deg: float | None = None
    if ra_raw is not None and dec_raw is not None:
        try:
            ra_deg, dec_deg = float(ra_raw), float(dec_raw)
        except (TypeError, ValueError):
            sc = SkyCoord(str(ra_raw), str(dec_raw), unit=(u.hourangle, u.deg))
            ra_deg, dec_deg = float(sc.ra.deg), float(sc.dec.deg)

    ap_cfg = run_cfg.get("autophot") or {}
    sub_val = bool(ap_cfg.get("subtract", False)) if subtract is None else bool(subtract)
    det_lim = float(ap_cfg.get("detection_limit", 3.0)) if detection_limit is None else float(detection_limit)
    tmpl_src = template if template is not None else ap_cfg.get("template")
    if fixed_coords is None:
        fixed_val = bool(ap_cfg.get("fixed_coords", str(run_cfg.get("science_mode", "grb")) == "grb"))
    else:
        fixed_val = bool(fixed_coords)
    if cutout_arcmin is None:
        cut_val: float | None = float(ap_cfg.get("cutout_arcmin", 6.0)) if sub_val else None
    else:
        cut_val = float(cutout_arcmin) if float(cutout_arcmin) > 0 else None

    # selected_bands already resolved above from band_files / wanted
    cat_resolved = resolve_autophot_catalog(
        catalog if catalog is not None else ap_cfg.get("catalog", "auto"),
        selected_bands,
        dec_deg=dec_deg,
    )
    needs_transform = bool(selected_bands & {"U", "B", "V", "R", "I"}) and cat_resolved in {"panstarrs", "sdss", "legacy"}
    cat_block: dict[str, Any] = {"use_catalog": cat_resolved}
    if needs_transform:
        cat_block["allow_filter_transformations"] = True

    phot_block: dict[str, Any] = {"detection_limit": det_lim}
    if fixed_val:
        phot_block.update({
            "fitting_xy_bounds": 0.5,
            "fitting_xy_bounds_target_arcsec": 0.4,
            "fitting_xy_bounds_hold_px": 0.3,
            "detection_max_offset_arcsec": 0.6,
        })

    sub_block: dict[str, Any] = {"do_subtraction": sub_val}
    if sub_val:
        sub_block["method"] = "sfft"
        sub_block["download_templates"] = tmpl_src is None

    ap_name = "autophot_subtract" if sub_val else "autophot_direct"
    ap_work = Path(out_dir).expanduser().resolve() if out_dir else (work_root / ap_name)
    ap_input = {
        "default_input": {
            "fits_dir": str(ap_work),
            "wdir": str(ap_work),
            "target_name": "Transient",
            "target_ra": round(ra_deg, 6) if ra_deg is not None else None,
            "target_dec": round(dec_deg, 6) if dec_deg is not None else None,
            "wcs": {"redo_wcs": False},
            "catalog": cat_block,
            "photometry": phot_block,
            "template_subtraction": sub_block,
        }
    }
    red_dir = ap_work.parent / f"{ap_work.name}_REDUCED"
    lc_csv = red_dir / "LightCurve_Output.csv"

    result: dict[str, Any] = {
        "ap_work": ap_work,
        "wcs_files": wcs_files,
        "ap_input": ap_input,
        "lc_csv": lc_csv,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "catalog": cat_resolved,
        "subtract": sub_val,
        "fixed_coords": fixed_val,
        "cutout_arcmin": cut_val,
        "template": str(tmpl_src) if tmpl_src else None,
        "subtraction_verified": None,
        "error": None,
        "returncode": 0,
    }
    if dry_run:
        return result

    if not wcs_files:
        raise FileNotFoundError(
            f"No Stage 5 input FITS found under {work_root} for filters={sorted(selected_bands)} "
            "(pass --input-image or run Stages 1-4)."
        )
    if ra_deg is None or dec_deg is None:
        raise ValueError("target.ra and target.dec must be set in run_config.yaml for AutoPhOT.")

    inst_cfg: dict[str, Any] = {}
    inst_block = run_cfg.get("instrument") or {}
    if inst_block.get("preset"):
        try:
            inst_cfg = load_instrument_preset(
                str(inst_block["preset"]),
                readout_mode=inst_block.get("readout_mode"),
            )
        except Exception:
            inst_cfg = {}

    ap_work.mkdir(parents=True, exist_ok=True)
    selected_names = {src.name for src in wcs_files}
    for old_f in ap_work.iterdir():
        if old_f.is_file() and old_f.suffix.lower() in (".fit", ".fits", ".fts") and old_f.name not in selected_names:
            old_f.unlink()
    for band, src in band_files:
        dst = ap_work / src.name
        _crop_fits_cutout(src, dst, ra_deg, dec_deg, cut_val)
        _ensure_staged_fits_headers(dst, band=band, run_cfg=run_cfg, inst_cfg=inst_cfg)

    # Stage local user-supplied template(s) into <ap_work>/templates/<band>_template/ (AutoPhOT convention)
    if sub_val and tmpl_src is not None:
        from astropy.io import fits as _ap_fits
        tp = Path(tmpl_src).expanduser().resolve()
        tmpl_files: list[Path] = []
        if tp.is_file():
            tmpl_files = [tp]
        elif tp.is_dir():
            tmpl_files = [
                tf for tf in sorted(tp.rglob("*"))
                if tf.is_file() and tf.suffix.lower() in (".fit", ".fits", ".fts")
            ]
            if not tmpl_files:
                raise FileNotFoundError(f"No FITS template files found in --template directory: {tp}")
        else:
            raise FileNotFoundError(f"Template path not found: {tp}")

        fallback_band = next(iter(sorted(selected_bands)), "r")
        tmpl_cut_val = (float(cut_val) + 1.5) if (cut_val is not None and cut_val > 0) else cut_val
        for tf in tmpl_files:
            band_tag = fallback_band
            try:
                thdr = _ap_fits.getheader(tf, 0)
                tflt = str(thdr.get("FILTER") or thdr.get("FILTER1") or "").strip()
                if tflt:
                    band_tag = tflt
            except Exception:
                pass
            band_dir = ap_work / "templates" / f"{band_tag}_template"
            band_dir.mkdir(parents=True, exist_ok=True)
            _crop_fits_cutout(tf, band_dir / tf.name, ra_deg, dec_deg, tmpl_cut_val)

    (ap_work / "input.yml").write_text(yaml.safe_dump(ap_input, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    if ap_bin is not None:
        env["PATH"] = f"{ap_bin}:{env.get('PATH', '')}"
        env["CONDA_PREFIX"] = str(ap_bin.parent)

    # Pre-flight sip_tpv check when --subtract is enabled and any staged FITS uses TAN-SIP
    if sub_val:
        from astropy.io import fits as _ap_fits_chk
        has_sip = False
        staged_fits = [
            p for p in ap_work.iterdir()
            if p.is_file() and p.suffix.lower() in (".fit", ".fits", ".fts")
        ]
        for sf in staged_fits + list((ap_work / "templates").rglob("*.fit*") if (ap_work / "templates").is_dir() else []):
            try:
                if str(_ap_fits_chk.getheader(sf, 0).get("CTYPE1", "")).upper().endswith("-SIP"):
                    has_sip = True
                    break
            except Exception:
                pass
        if has_sip:
            chk = subprocess.run(
                list(env_info["cmd_prefix"]) + ["-c", "import sip_tpv"],
                env=env, capture_output=True, text=True,
            )
            if chk.returncode != 0:
                pip_hint = str(ap_bin / "pip") if ap_bin else "pip"
                print(
                    f"[WARNING] Staged FITS uses TAN-SIP WCS but 'sip_tpv' is missing in the autophot env. "
                    f"SWarp may ignore SIP distortion! Install it with: {pip_hint} install sip_tpv"
                )

    if inspect_exe is not None and inspect_exe.is_file():
        subprocess.run([str(inspect_exe), ".", "--wdir", "."], cwd=str(ap_work), env=env, check=True)
    else:
        print("[WARNING] autophot-inspect-telescope not found in autophot env; proceeding directly with AutoPhOT.")

    driver_code = (
        "import yaml; from autophot import AutomatedPhotometry; "
        "ap = AutomatedPhotometry(); cfg = ap.load(); "
        "u = yaml.safe_load(open('input.yml'))['default_input']; "
        "[cfg[k].update(v) if isinstance(v, dict) and isinstance(cfg.get(k), dict) else cfg.__setitem__(k, v) for k, v in u.items()]; "
        "ap.run_photometry(cfg)"
    )
    import sys

    cmd = list(env_info["cmd_prefix"]) + ["-c", driver_code]
    ap_log = ap_work / "autophot_run.log"
    ts_start = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(ap_work), env=env, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    ts_end = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    raw_out = getattr(proc, "stdout", None)
    raw_err = getattr(proc, "stderr", None)
    out_txt = raw_out if isinstance(raw_out, str) else ""
    err_txt = raw_err if isinstance(raw_err, str) else ""
    if out_txt:
        print(out_txt, end="" if out_txt.endswith("\n") else "\n")
    if err_txt:
        print(err_txt, end="" if err_txt.endswith("\n") else "\n", file=sys.stderr)
    with ap_log.open("a", encoding="utf-8") as lfh:
        lfh.write(f"\n[{ts_start}] START AutoPhOT ({ap_name})\n")
        lfh.write(f"  CWD: {ap_work}\n")
        lfh.write(f"  CMD: {' '.join(cmd)}\n")
        if out_txt:
            lfh.write(out_txt + ("" if out_txt.endswith("\n") else "\n"))
        if err_txt:
            lfh.write(err_txt + ("" if err_txt.endswith("\n") else "\n"))
        lfh.write(f"[{ts_end}] END AutoPhOT | rc={int(proc.returncode)} | elapsed={elapsed:.1f}s\n")
    if red_dir.is_dir():
        try:
            shutil.copy2(ap_log, red_dir / "autophot_run.log")
        except Exception:
            pass
    result["run_log"] = str(ap_log)
    result["returncode"] = int(proc.returncode)

    # Hard post-run verification: refuse silent fallback to unsubtracted stacks when --subtract is True
    if sub_val and result["returncode"] == 0:
        diff_hits = []
        if red_dir.is_dir():
            for fp in red_dir.rglob("*.fits"):
                low = fp.name.lower()
                if any(tok in low for tok in ("diff", "sub", "sfft", "hotpants", "zogy", "template")):
                    diff_hits.append(fp)
        result["subtraction_verified"] = len(diff_hits) > 0
        if not diff_hits:
            result["returncode"] = 2
            result["error"] = (
                "Template subtraction was enabled (--subtract), but AutoPhOT produced ZERO "
                "difference/subtracted FITS files. Refusing to report unsubtracted photometry."
            )

    if red_dir.is_dir() and result["returncode"] == 0:
        try:
            from photpipe.report import audit_autophot_reduced_dir
            t_name = str((run_cfg.get("target") or {}).get("name") or "Transient")
            sci_m = str(run_cfg.get("science_mode", "grb"))
            result["reports"] = audit_autophot_reduced_dir(
                red_dir,
                target_name=t_name,
                target_ra=ra_deg,
                target_dec=dec_deg,
                subtract_requested=sub_val,
                mode=sci_m,
                run_cfg=run_cfg,
                instrument_cfg=inst_cfg,
            )
        except Exception as _rep_exc:
            print(f"[WARNING] AutoPhOT audit report generation failed: {_rep_exc}")

    return result


def run_preflight_review(
    run_cfg: Mapping[str, Any],
    band: str,
    phase: str,
    resolved_image: Path | None = None,
    cfg_path: str | Path | None = None,
    dry_run: bool = False,
) -> tuple[str, dict[str, Any], Path | None]:
    """Run Pre-Flight Config & FITS Header Inspector in semi-auto mode only.

    Bypasses completely when `dry_run=True` or `mode != 'semi-auto'`.
    Returns `(action, effective_cfg, effective_cfg_path)` where `action` is
    `'bypass'`, `'save_and_run'`, `'run_once'`, or `'cancel'`.
    """
    import copy
    import tempfile

    cfg_out = copy.deepcopy(dict(run_cfg))
    cfg_p = Path(cfg_path).expanduser().resolve() if cfg_path is not None else None
    if dry_run or str(cfg_out.get("mode", "auto")).strip().lower() != "semi-auto":
        return "bypass", cfg_out, cfg_p

    from photpipe.gui import review_run_config_gui

    action, updated_cfg = review_run_config_gui(
        cfg=cfg_out,
        band=band,
        phase=phase,
        resolved_image=resolved_image,
        cfg_path=cfg_p,
    )
    if action == "cancel":
        return "cancel", cfg_out, cfg_p

    if action == "save_and_run":
        if cfg_p is not None:
            save_run_config(updated_cfg, cfg_p)
        return "save_and_run", updated_cfg, cfg_p

    if action == "run_once":
        dirs = resolve_stage_dirs(updated_cfg, filter_band=band)
        eph_dir = dirs["logs"]
        eph_dir.mkdir(parents=True, exist_ok=True)
        eph_path = eph_dir / f"_ephemeral_{phase}_run_config.yaml"
        try:
            save_run_config(updated_cfg, eph_path)
        except Exception:
            tmp_f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False, encoding="utf-8")
            tmp_f.close()
            eph_path = Path(tmp_f.name)
            save_run_config(updated_cfg, eph_path)
        return "run_once", updated_cfg, eph_path

    return "cancel", cfg_out, cfg_p
