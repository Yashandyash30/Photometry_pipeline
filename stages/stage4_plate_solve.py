# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python (Astro Photometry)
#     language: python
#     name: astro_photometry
# ---

# %% [markdown]
# # Stage 4 — Plate Solving & WCS Verification
#
# Solves astrometric WCS for the stacked FITS image using an explicit primary
# solver (`astap`, `astrometry_local`, `ref_image`, `astrometry_online`, or `auto`)
# with a configurable fallback chain and `astropy.wcs.WCS` verification gate.

# %%
import argparse
import glob
import os
import sys
from pathlib import Path

# Ensure repo root is importable for photpipe.*
_REPO_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (_REPO_ROOT / "photpipe").is_dir() and (_REPO_ROOT.parent / "photpipe").is_dir():
    _REPO_ROOT = _REPO_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from photpipe.astrometry import plate_solve_image
from photpipe.config import (
    default_run_config,
    load_instrument_preset,
    load_site_config,
    load_stage_context,
)

# =====================================================================
# 1. CONFIGURATION (Standalone defaults; overridden by run_config.yaml)
# =====================================================================
INPUT_STACKED_IMAGE = "stacked_science.fits"
OUTPUT_WCS_IMAGE = "stacked_science_wcs.fits"
SOLVER = "auto"
FALLBACK_ORDER = ["astap", "astrometry_local", "ref_image", "astrometry_online"]
STRICT_SOLVER = False
ASTROMETRY_REF_IMAGE = None
FORCE_PLATE_SOLVE = False

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--config", default=None)
_parser.add_argument("--site", default=None)
_parser.add_argument("--solver", default=None)
_parser.add_argument("--fallback-order", default=None, help="Comma-separated solver list")
_parser.add_argument("--strict-solver", action="store_true", default=False)
_parser.add_argument("--astrometry-ref", default=None)
_parser.add_argument("--force-plate-solve", action="store_true", default=False)
_args, _ = _parser.parse_known_args()

_cfg_path = _args.config or os.environ.get("PHOTPIPE_RUN_CONFIG")
if not _cfg_path and Path("./run_config.yaml").is_file():
    _cfg_path = str(Path("./run_config.yaml").resolve())

_CTX = load_stage_context(_cfg_path, _args.site) if _cfg_path else None
if _CTX is not None:
    run_cfg = _CTX["run_cfg"]
    site_cfg = _CTX["site_cfg"]
    instrument_cfg = _CTX["instrument_cfg"]
    _dirs = _CTX["dirs"]
    _inputs = run_cfg.get("inputs") or {}
    _tname = str((run_cfg.get("target") or {}).get("name") or "target").replace(" ", "_")
    _flt = str(run_cfg.get("filter") or "r")

    if _inputs.get("stacked_image"):
        INPUT_STACKED_IMAGE = str(_inputs["stacked_image"])
    else:
        _default_stack = _dirs["stack"] / f"{_tname}_{_flt}_stack.fits"
        if _default_stack.is_file():
            INPUT_STACKED_IMAGE = str(_default_stack)
        else:
            _cands = sorted(glob.glob(str(_dirs["stack"] / "*_stack.fit*")))
            INPUT_STACKED_IMAGE = _cands[0] if _cands else str(_default_stack)

    OUTPUT_WCS_IMAGE = str(_dirs["astrometry"] / f"{_tname}_{_flt}_wcs.fits")
    print(f"[Stage 4] Loaded config: {_CTX['config_path']}")
else:
    run_cfg = default_run_config("grb")
    run_cfg["plate_solve"]["solver"] = SOLVER
    run_cfg["plate_solve"]["fallback_order"] = list(FALLBACK_ORDER)
    run_cfg["plate_solve"]["strict"] = STRICT_SOLVER
    run_cfg["plate_solve"]["astrometry_ref_image"] = ASTROMETRY_REF_IMAGE
    site_cfg = load_site_config(_args.site)
    instrument_cfg = load_instrument_preset(run_cfg["instrument"]["preset"])
    print("[Stage 4] Standalone mode (using inline configuration).")

# Apply optional CLI flag overrides
if _args.solver:
    run_cfg["plate_solve"]["solver"] = _args.solver
if _args.fallback_order:
    run_cfg["plate_solve"]["fallback_order"] = [
        s.strip() for s in _args.fallback_order.split(",") if s.strip()
    ]
if _args.strict_solver:
    run_cfg["plate_solve"]["strict"] = True
if _args.astrometry_ref:
    run_cfg["plate_solve"]["astrometry_ref_image"] = _args.astrometry_ref
if _args.force_plate_solve:
    FORCE_PLATE_SOLVE = True

# %%
# =====================================================================
# 2. EXECUTE PLATE SOLVING & WCS VERIFICATION
# =====================================================================
print(f"[Stage 4] Input  : {INPUT_STACKED_IMAGE}")
print(f"[Stage 4] Output : {OUTPUT_WCS_IMAGE}")
print(
    f"[Stage 4] Solver : {run_cfg['plate_solve']['solver']} "
    f"(strict={run_cfg['plate_solve']['strict']}, "
    f"fallback={run_cfg['plate_solve']['fallback_order']})"
)

result = plate_solve_image(
    input_fits=INPUT_STACKED_IMAGE,
    output_fits=OUTPUT_WCS_IMAGE,
    run_cfg=run_cfg,
    site_cfg=site_cfg,
    instrument_cfg=instrument_cfg,
    force=FORCE_PLATE_SOLVE,
)

ver = result["verification"]
print(f"[Stage 4] Solved via: {result['solver']}")
print(f"[Stage 4] Verified pixel scale: {ver['pixel_scale_arcsec']:.4f}\"/px")
if ver.get("target_xy") is not None:
    tx, ty = ver["target_xy"]
    print(f"[Stage 4] Target pixel coords: X={tx:.2f}, Y={ty:.2f} (in_bounds={ver['target_in_bounds']})")
    if not ver["target_in_bounds"]:
        print("  ⚠️  WARNING: Target coordinates project outside the image bounds!")

for att in result["attempts"]:
    print(f"  - {att['solver']}: {att['status']} ({att['detail']})")

# Optional publication-ready finding chart (PNG + PDF) saved in 04_astrometry/
_ps_cfg = run_cfg.get("plate_solve") or {}
_tgt = run_cfg.get("target") or {}
if _ps_cfg.get("save_finding_chart", True) and _tgt.get("ra") is not None and _tgt.get("dec") is not None:
    try:
        from photpipe.finding_chart import generate_finding_chart
        _fc = generate_finding_chart(
            fits_path=result["output_fits"],
            target_ra=_tgt["ra"],
            target_dec=_tgt["dec"],
            target_name=str(_tgt.get("name") or "Target"),
            grb_t0=_tgt.get("grb_t0"),
            host_ra=_tgt.get("host_ra"),
            host_dec=_tgt.get("host_dec"),
            fov_arcsec=float(_ps_cfg.get("finding_chart_fov_arcsec", 50.0)),
            science_mode=str(run_cfg.get("science_mode") or "grb"),
        )
        print(f"[Stage 4] Finding chart -> {_fc['png']} & {_fc['pdf']}")
    except Exception as _fc_exc:
        print(f"[Stage 4] ⚠️ Finding chart skipped: {_fc_exc}")

print(f"[Stage 4] Complete -> {result['output_fits']}")
