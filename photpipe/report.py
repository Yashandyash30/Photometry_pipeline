"""Visual Markdown report generator and artifact discovery for DAOPHOT (5a) and AutoPhOT (5b).

Free of CLI-only dependencies (typer/rich/questionary).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


def _fmt_num(val: Any, fmt: str = ".3f", default: str = "N/A") -> str:
    try:
        v = float(val)
        return format(v, fmt) if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _collect_existing(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            out.append(rp)
    return out


def discover_run_artifacts(
    run_dir: str | Path,
    engine: str = "daophot",
    filter_band: str | None = None,
    stem: str | None = None,
) -> dict[str, list[Path]]:
    """Discover existing PNG diagnostic artifacts under a DAOPHOT or AutoPhOT run folder."""
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        return {"finding_chart": [], "subtraction": [], "radial_profiles": [], "zp_psf": []}

    if engine == "autophot":
        base = root / stem if (stem and (root / stem).is_dir()) else root
        sub_pats = [
            "*Template*.png", "*Diff*.png", "*SFFT*.png", "*HOTPANTS*.png",
            "aligned_sci_*/Matched_Sources*.png", "aligned_sci_*/Mag_Fit*.png",
            "PSF_Target_*.png", "Aperture_Target_*.png",
        ]
        rad_pats = ["Optimum_Aperture_*.png", "Completeness_*.png", "Background_*.png"]
        zp_pats = [
            "Zeropoint_*.png", "PSF_Image_*.png", "PSF_Sources_*.png",
            "FWHM_vs_InstMag_*.png", "WCS_vs_PSF_Offset_*.png",
            "Linearity_*.png", "Saturation_*.png", "Source_Check_*.png",
        ]
        return {
            "finding_chart": _collect_existing(root.rglob("*finding_chart*.png")),
            "subtraction": _collect_existing(p for pat in sub_pats for p in sorted(base.rglob(pat))),
            "radial_profiles": _collect_existing(p for pat in rad_pats for p in sorted(base.rglob(pat))),
            "zp_psf": _collect_existing(p for pat in zp_pats for p in sorted(base.rglob(pat))),
        }

    # DAOPHOT (5a)
    fc_pats = ["*finding_chart*.png", "*_confirmation.png", "*_pre_confirmation.png"]
    sub_pats = ["*_target_psf_residual.png", "*_psf_residuals_grid.png", "*_galaxy_seg_mask*.png", "*_unresolved_galaxy_diag.png"]
    rad_pats = ["*_radial_aperture_profile.png", "*_unresolved_galaxy_diag.png"]
    zp_pats = [
        "*_psf_model_and_map.png", "*_psf_stars_grid.png", "*_psf_residuals_grid.png",
        "*_chi_sharp.png", "*_fwhm_stars.png", "*_zp_color_diag.png",
        "*_zp_star_map.png", "*_zp_calibration_used_only.png", "*_zp_calibration.png",
    ]
    return {
        "finding_chart": _collect_existing(p for pat in fc_pats for p in sorted(root.rglob(pat))),
        "subtraction": _collect_existing(p for pat in sub_pats for p in sorted(root.rglob(pat))),
        "radial_profiles": _collect_existing(p for pat in rad_pats for p in sorted(root.rglob(pat))),
        "zp_psf": _collect_existing(p for pat in zp_pats for p in sorted(root.rglob(pat))),
    }


def _normalize_artifact_groups(artifacts: Mapping[str, Any]) -> dict[str, list[Path]]:
    """Accept either categorized dict[str, list[Path]] or flat DAOPHOT _artifacts_map."""
    if any(k in artifacts for k in ("finding_chart", "subtraction", "radial_profiles", "zp_psf")):
        return {
            k: _collect_existing(Path(p) for p in (artifacts.get(k) or []) if p)
            for k in ("finding_chart", "subtraction", "radial_profiles", "zp_psf")
        }

    def _p(key: str) -> list[Path]:
        v = artifacts.get(key)
        return _collect_existing([Path(v)]) if v else []

    return {
        "finding_chart": _p("finding_chart_png") + _p("pre_confirmation_png"),
        "subtraction": _p("target_psf_residual_png") + _p("unresolved_galaxy_diag_png"),
        "radial_profiles": _p("radial_aperture_profile_png") + _p("unresolved_galaxy_diag_png"),
        "zp_psf": _p("psf_model_and_map_png") + _p("zp_color_diag_png") + _p("zp_star_map_png"),
    }


def write_markdown_report(
    summary_data: Mapping[str, Any],
    reliability: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    out_md_path: str | Path,
) -> Path:
    """Write portable visual Markdown report alongside log/JSON outputs."""
    out_p = Path(out_md_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    verdict = str(reliability.get("verdict", "UNKNOWN"))
    rec = str(reliability.get("recommended_result", ""))
    checks = list(reliability.get("checks") or [])

    target = summary_data.get("target_name", "Target")
    band = summary_data.get("filter_band", summary_data.get("filter", ""))
    mode = summary_data.get("science_mode", "grb")
    engine = summary_data.get("engine", "daophot")

    lines: list[str] = [
        f"# Photometry Audit Report — {target} ({band}-band, {engine} / {mode})",
        "",
        f"> **Verdict: `{verdict}`**",
        f"> {rec}",
        "",
        "## Reliability Checks",
        "",
    ]
    if checks:
        lines.extend([
            "| Code | Severity | Value | Threshold | Message |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for c in checks:
            lines.append(
                f"| `{c.get('code')}` | **{c.get('severity')}** | `{c.get('value')}` | `{c.get('threshold')}` | {c.get('message')} |"
            )
    else:
        lines.append("All reliability checks passed with no warnings.")
    lines.append("")

    # Observing & Image Quality
    lines.extend([
        "## Observing & Image Quality",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Engine / Mode | `{engine}` / `{mode}` |",
        f"| Filter | `{band}` |",
        f"| FWHM | {_fmt_num(summary_data.get('fwhm'), '.2f')} px ({_fmt_num(summary_data.get('fwhm_arcsec'), '.2f')}\") |",
        f"| Sky / Sky Std | {_fmt_num(summary_data.get('sky'), '.1f')} / {_fmt_num(summary_data.get('std_sky'), '.2f')} ADU |",
        f"| Detected | `{summary_data.get('detected')}` |",
        "",
    ])

    # ZP & Color-Term Summary
    ct = summary_data.get("zp_color_fit") or {}
    lines.extend([
        "## Zero Point & Color-Term Calibration",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| Master ZP | {_fmt_num(summary_data.get('zp'), '.4f')} ± {_fmt_num(summary_data.get('zp_err'), '.4f')} |",
        f"| ZP_const | {_fmt_num(ct.get('zp_const'), '.4f')} ± {_fmt_num(ct.get('zp_const_err'), '.4f')} |",
        f"| Color Term | `{ct.get('color_name') or 'N/A'}` slope = {_fmt_num(ct.get('color_term'), '+.4f')} (applied=`{ct.get('used_color_term', False)}`, gate=`{ct.get('gate_reason', 'N/A')}`) |",
        f"| ZP Sys Floor | {_fmt_num(ct.get('sys_floor', 0.001), '.4f')} mag |",
        "",
    ])

    # Photometry & Upper Limits Comparison
    vpsf = summary_data.get("virtual_psf") or {}
    ug = summary_data.get("unresolved_galaxy") or {}
    lines.extend([
        "## Photometry & Upper Limits Summary",
        "",
        "| Measurement | Value | Notes |",
        "| :--- | :--- | :--- |",
        f"| Primary Calibrated Mag | {_fmt_num(summary_data.get('cal_mag'), '.3f')} ± {_fmt_num(summary_data.get('cal_mag_err'), '.3f')} | CHI={_fmt_num(summary_data.get('chi'), '.2f')}, SHARP={_fmt_num(summary_data.get('sharp'), '+.3f')} |",
        f"| Virtual-PSF Forced | {_fmt_num(vpsf.get('flux'), '+.1f')} ± {_fmt_num(vpsf.get('flux_err'), '.1f')} ADU (SNR={_fmt_num(vpsf.get('snr'), '+.2f')}σ) | mag={_fmt_num(vpsf.get('m_cal'), '.3f')} ± {_fmt_num(vpsf.get('m_cal_err'), '.3f')} |",
        f"| Empirical 3σ / 5σ UL | > {_fmt_num(vpsf.get('ul_3sig_cal', summary_data.get('ul_3sig_cal')), '.3f')} / > {_fmt_num(vpsf.get('ul_5sig_cal', summary_data.get('ul_5sig_cal')), '.3f')} | N_sites={vpsf.get('n_sky_sites_used', 'N/A')} |",
    ])
    if ug:
        lines.append(
            f"| Unresolved Galaxy Kron / CoG | Kron={_fmt_num(ug.get('primary_kron_cal_mag'), '.3f')} / CoG={_fmt_num(ug.get('cog_cal_mag'), '.3f')} | flags={ug.get('flags', [])} |"
        )
    lines.append("")

    # Visual Diagnostics
    groups = _normalize_artifact_groups(artifacts)
    sections = [
        ("finding_chart", "1. Finding Chart"),
        ("subtraction", "2. Galaxy / Template Subtraction Diagnostics"),
        ("radial_profiles", "3. Mag / Flux vs. Distance / Aperture Profiles"),
        ("zp_psf", "4. PSF & Zero Point Calibration"),
    ]
    lines.append("## Visual Diagnostics\n")
    any_img = False
    for key, title in sections:
        imgs = groups.get(key) or []
        if not imgs:
            continue
        any_img = True
        lines.append(f"### {title}\n")
        for img_p in imgs:
            rel = os.path.relpath(img_p, start=out_p.parent).replace(os.sep, "/")
            lines.append(f"**`{img_p.name}`**\n")
            lines.append(f"![{img_p.stem}]({rel})\n")
    if not any_img:
        lines.append("_No diagnostic PNGs found for this run._\n")

    out_p.write_text("\n".join(lines), encoding="utf-8")
    return out_p


def _parse_bool_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    return s in ("true", "1", "yes", "y", "t")


def audit_autophot_reduced_dir(
    red_dir: str | Path,
    target_name: str = "Transient",
    target_ra: float | None = None,
    target_dec: float | None = None,
    subtract_requested: bool = False,
    mode: str = "grb",
    out_dir: str | Path | None = None,
    pixel_scale: float = 0.4,
) -> list[dict[str, Any]]:
    """Parse AutoPhOT LightCurve_Output.csv / out.csv, run reliability audit, and write JSON + MD reports."""
    import csv
    import json
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from photpipe.reliability import evaluate_detection_reliability

    rdir = Path(red_dir).expanduser().resolve()
    csv_path = rdir / "LightCurve_Output.csv"
    if not csv_path.is_file():
        csv_path = rdir / "out.csv"
    if not csv_path.is_file():
        return []

    dest_dir = Path(out_dir).expanduser().resolve() if out_dir else rdir
    dest_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_stem = str(row.get("filename") or row.get("stem") or "autophot").strip()
            stem = Path(raw_stem).stem if Path(raw_stem).suffix.lower() in {".fit", ".fits", ".fts"} else raw_stem
            band = str(row.get("filter") or "").strip()
            is_det = _parse_bool_flag(row.get("is_detection"))
            sub_ok = _parse_bool_flag(row.get("preformsubtractioned"))

            def _num(k: str) -> float:
                try:
                    v = float(row.get(k, "nan"))
                    return v if math.isfinite(v) else float("nan")
                except (TypeError, ValueError):
                    return float("nan")

            fwhm_px = _num("fwhm_psf")
            if not math.isfinite(fwhm_px):
                fwhm_px = _num("image_fwhm")
            fwhm_as = fwhm_px * pixel_scale if math.isfinite(fwhm_px) else float("nan")

            delta_as = _num("separation")
            ra_fit, dec_fit = _num("ra"), _num("dec")
            if not math.isfinite(delta_as) and target_ra is not None and target_dec is not None and math.isfinite(ra_fit) and math.isfinite(dec_fit):
                c1 = SkyCoord(ra=float(target_ra) * u.deg, dec=float(target_dec) * u.deg)
                c2 = SkyCoord(ra=ra_fit * u.deg, dec=dec_fit * u.deg)
                delta_as = float(c1.separation(c2).arcsec)

            snr_psf = _num("snr_psf")
            if not math.isfinite(snr_psf):
                snr_psf = _num("snr")

            cal_mag = _num("mag_psf")
            cal_mag_err = _num("mag_psf_err")
            ul3 = _num("limiting_mag_3s2n")
            if not math.isfinite(ul3):
                ul3 = _num("limiting_mag")
            ul5 = _num("limiting_mag_5s2n")
            zp_v = _num("zp_psf")
            zp_e = _num("zp_psf_err")
            n_zp = row.get("zp_psf_nsrc")
            try:
                n_zp_i = int(float(n_zp)) if n_zp not in (None, "", "nan", "NaN") else None
            except (TypeError, ValueError):
                n_zp_i = None

            metrics = {
                "detected": is_det,
                "free_detected": is_det,
                "subtract_requested": subtract_requested,
                "subtraction_applied": sub_ok,
                "fwhm_arcsec": fwhm_as,
                "delta_pos_arcsec": delta_as,
                "forced_snr": snr_psf,
                "chi": _num("reduced_chi2"),
                "cal_mag": cal_mag,
                "ul_3sig_cal": ul3,
                "n_zp_stars": n_zp_i,
                "zp_err": zp_e,
            }
            rel = evaluate_detection_reliability(metrics, mode=mode, engine="autophot")
            arts = discover_run_artifacts(rdir, engine="autophot", filter_band=band, stem=stem)

            summary = {
                "engine": "autophot",
                "target_name": target_name,
                "filter_band": band,
                "science_mode": mode,
                "stem": stem,
                "fwhm": fwhm_px if math.isfinite(fwhm_px) else None,
                "fwhm_arcsec": fwhm_as if math.isfinite(fwhm_as) else None,
                "detected": is_det,
                "subtraction_applied": sub_ok,
                "cal_mag": cal_mag if math.isfinite(cal_mag) else None,
                "cal_mag_err": cal_mag_err if math.isfinite(cal_mag_err) else None,
                "snr_psf": snr_psf if math.isfinite(snr_psf) else None,
                "zp": zp_v if math.isfinite(zp_v) else None,
                "zp_err": zp_e if math.isfinite(zp_e) else None,
                "ul_3sig_cal": ul3 if math.isfinite(ul3) else None,
                "ul_5sig_cal": ul5 if math.isfinite(ul5) else None,
                "delta_pos_arcsec": delta_as if math.isfinite(delta_as) else None,
                "reliability": rel,
            }

            sum_json = dest_dir / f"{stem}_autophot_summary.json"
            sum_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            rep_md = dest_dir / f"{stem}_autophot_report.md"
            write_markdown_report(summary, rel, arts, rep_md)
            rows.append({"stem": stem, "filter": band, "reliability": rel, "summary_json": str(sum_json), "report_md": str(rep_md)})

    return rows
