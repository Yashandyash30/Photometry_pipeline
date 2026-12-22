#!/usr/bin/env python3
"""Standalone reliability auditor and Markdown report generator for completed 5a/5b runs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from astropy.coordinates import SkyCoord
import astropy.units as u
import yaml

from photpipe.reliability import evaluate_detection_reliability
from photpipe.report import (
    audit_autophot_reduced_dir,
    discover_run_artifacts,
    write_markdown_report,
)


def _parse_ra_dec(ra_raw: Any, dec_raw: Any) -> tuple[float | None, float | None]:
    if ra_raw is None or dec_raw is None:
        return None, None
    try:
        return float(ra_raw), float(dec_raw)
    except (TypeError, ValueError):
        sc = SkyCoord(str(ra_raw), str(dec_raw), unit=(u.hourangle, u.deg))
        return float(sc.ra.deg), float(sc.dec.deg)


def _audit_daophot_summary(sum_json: Path, out_dir: Path | None, mode_override: str | None) -> dict[str, Any]:
    data = json.loads(sum_json.read_text(encoding="utf-8"))
    out_root = sum_json.parent
    mode = mode_override or str(data.get("science_mode") or out_root.parent.name or "grb")
    band = str(data.get("filter_band") or out_root.parent.parent.parent.name or "")
    target = str(data.get("target_name") or sum_json.stem.replace(f"_{band}_summary", ""))

    vpsf = data.get("virtual_psf") or {}
    ug = data.get("unresolved_galaxy") or {}
    fwhm_px = data.get("fwhm")
    fwhm_as = data.get("fwhm_arcsec") or (float(fwhm_px) * 0.4 if fwhm_px else float("nan"))
    dist_px = data.get("dist_pix")
    delta_as = float(dist_px) * 0.4 if (dist_px is not None and math.isfinite(float(dist_px))) else float("nan")

    metrics = {
        "detected": bool(data.get("detected", False)),
        "free_detected": bool(data.get("detected", False)) and data.get("detect_type") != "Forced Photometry",
        "subtract_requested": False,
        "subtraction_applied": False,
        "fwhm_arcsec": fwhm_as,
        "delta_pos_arcsec": delta_as,
        "forced_snr": vpsf.get("snr", float("nan")),
        "cutout_res_rms_ratio": vpsf.get("cutout_res_rms_ratio", float("nan")),
        "chi": data.get("chi", float("nan")),
        "sharp": data.get("sharp", float("nan")),
        "cal_mag": data.get("cal_mag", float("nan")),
        "ul_3sig_cal": vpsf.get("ul_3sig_cal", float("nan")),
        "n_neg_bleed_px": vpsf.get("n_neg_bleed_px", 0),
        "n_psf_stars": data.get("n_psf_stars"),
        "n_sky_sites_used": vpsf.get("n_sky_sites_used"),
        "ul_used_analytical_fallback": vpsf.get("ul_used_analytical_fallback", False),
        "sky_med": data.get("sky"),
        "sat_val": data.get("sat_val"),
        "zp_err": data.get("zp_err", float("nan")),
        "flags": ug.get("flags", []) if isinstance(ug, dict) else [],
    }
    rel = data.get("reliability") or evaluate_detection_reliability(metrics, mode=mode, engine="daophot")
    arts = discover_run_artifacts(out_root, engine="daophot", filter_band=band)

    data.setdefault("engine", "daophot")
    data.setdefault("target_name", target)
    data.setdefault("filter_band", band)
    data.setdefault("fwhm_arcsec", fwhm_as)
    data["reliability"] = rel

    dest = out_dir.expanduser().resolve() if out_dir else out_root
    dest.mkdir(parents=True, exist_ok=True)
    md_path = dest / f"{target}_{band}_{mode}_report.md"
    write_markdown_report(data, rel, arts, md_path)
    return {"engine": "daophot", "band": band, "mode": mode, "verdict": rel["verdict"], "report_md": str(md_path)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit completed photpipe 5a/5b runs and generate Markdown reports.")
    ap.add_argument("--run-dir", required=True, help="Run root, 05_photometry/<mode>/output, or autophot_*_REDUCED dir")
    ap.add_argument("--out-dir", default=None, help="Optional scratch directory for reports (non-destructive)")
    ap.add_argument("--mode", default=None, help="Override science_mode (grb, resolved_galaxy, unresolved_galaxy)")
    ap.add_argument("--subtract-requested", action="store_true", help="Flag AutoPhOT audit as subtraction-requested")
    args = ap.parse_args(argv)

    rdir = Path(args.run_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None

    cfg: dict[str, Any] = {}
    for cand in (rdir / "run_config.yaml", rdir.parent / "run_config.yaml"):
        if cand.is_file():
            cfg = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            break

    tgt = cfg.get("target") or {}
    t_name = str(tgt.get("name") or rdir.name)
    ra_deg, dec_deg = _parse_ra_dec(tgt.get("ra"), tgt.get("dec"))
    mode_def = args.mode or str(cfg.get("science_mode") or "grb")

    results: list[dict[str, Any]] = []

    # Discover DAOPHOT *_summary.json
    for sj in sorted(rdir.rglob("*_summary.json")):
        if sj.name.endswith("_autophot_summary.json"):
            continue
        sub_out = (out_dir / f"daophot_{sj.parent.parent.parent.parent.name}_{sj.parent.parent.name}") if out_dir else None
        results.append(_audit_daophot_summary(sj, sub_out, args.mode))

    # Discover AutoPhOT LightCurve_Output.csv / out.csv
    ap_csvs = sorted(set(list(rdir.rglob("LightCurve_Output.csv")) + list(rdir.rglob("out.csv"))))
    seen_red: set[Path] = set()
    for cp in ap_csvs:
        red = cp.parent.resolve()
        if red in seen_red:
            continue
        seen_red.add(red)
        sub_req = args.subtract_requested or ("subtract" in red.name.lower())
        sub_out = (out_dir / red.name) if out_dir else None
        ap_res = audit_autophot_reduced_dir(
            red,
            target_name=t_name,
            target_ra=ra_deg,
            target_dec=dec_deg,
            subtract_requested=sub_req,
            mode=mode_def,
            out_dir=sub_out,
        )
        for item in ap_res:
            results.append({
                "engine": "autophot",
                "band": item["filter"],
                "mode": mode_def,
                "verdict": item["reliability"]["verdict"],
                "report_md": item["report_md"],
            })

    if not results:
        print(f"No DAOPHOT *_summary.json or AutoPhOT LightCurve_Output.csv found under {rdir}")
        return 1

    for r in results:
        print(f"[{r['engine']}:{r['band']}:{r['mode']}] {r['verdict']} -> {r['report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
