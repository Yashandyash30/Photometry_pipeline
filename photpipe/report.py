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


STAGE5_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "GRBname",
    "UTC(DATE-OBS)",
    "Filter",
    "exposure(single frame)",
    "Frames (no)",
    "detection",
    "mag",
    "mag_err",
    "3sigma",
    "3sigma_err",
    "5sigma",
    "5sigma_err",
    "Gain(header)",
    "ReadN(header)",
    "fwhm",
    "skymean",
    "skystd",
    "ZP",
    "ZP_err",
)


_CSV_EXPORT_MODES = frozenset({"grb", "transient", "star", "point_source", "unresolved_galaxy"})


def should_export_photometry_summary(
    config: Mapping[str, Any] | None = None,
    *,
    science_mode: str | None = None,
    target_ra: Any = None,
    target_dec: Any = None,
    target_xy: tuple[Any, Any] | None = None,
) -> bool:
    """Return True when the consolidated 19-column `photometry_summary.csv` should be exported.

    Eligible when ANY of:
      - `science_mode` is GRB / transient / point-source or `unresolved_galaxy`, OR
      - valid target coordinates are present (RA/Dec in args or `config['target']`, or finite `(x, y)`).
    Returns False only for non-point/resolved-galaxy/field-only modes with no target coordinates.
    """
    cfg = config if isinstance(config, Mapping) else {}
    mode_val = str(science_mode if science_mode is not None else (cfg.get("science_mode") or "")).strip().lower()
    if mode_val in _CSV_EXPORT_MODES:
        return True

    tgt = cfg.get("target") if isinstance(cfg.get("target"), Mapping) else {}
    ra = target_ra if target_ra is not None else tgt.get("ra")
    dec = target_dec if target_dec is not None else tgt.get("dec")
    if ra is not None and dec is not None:
        ra_s, dec_s = str(ra).strip(), str(dec).strip()
        if ra_s and dec_s and ra_s.lower() not in ("none", "nan") and dec_s.lower() not in ("none", "nan"):
            return True

    xy = target_xy
    if xy is None and tgt.get("x") is not None and tgt.get("y") is not None:
        xy = (tgt.get("x"), tgt.get("y"))
    if xy is not None and len(xy) == 2:
        try:
            x_f, y_f = float(xy[0]), float(xy[1])
            if math.isfinite(x_f) and math.isfinite(y_f):
                return True
        except (TypeError, ValueError):
            pass

    return False


def normalize_date_obs_iso(raw_val: Any) -> str:
    """Normalize FITS DATE-OBS strings (including quoted DOT `2017-11-21\"T\"19:01:32.627`) into ISO UTC."""
    if raw_val is None:
        return ""
    s = str(raw_val).strip()
    if not s or s.upper() in ("UNKNOWN", "NONE", "N/A"):
        return ""
    s = s.replace('"T"', "T").replace("'T'", "T").strip().strip('"').strip("'")
    if len(s) >= 19 and s[4] == "-" and s[7] == "-" and s[10] == " ":
        s = s[:10] + "T" + s[11:]
    return s


def compute_limiting_mag_err(
    zp_err: float | None,
    n_sky_sites: int | None = None,
    n_sky_pix: int | None = None,
) -> float | None:
    """Propagate limiting-magnitude uncertainty from ZP_err and sky-sigma sampling uncertainty.

    Formula:
        sigma_lim = sqrt(ZP_err^2 + ((2.5 / ln(10)) * (delta_sigma / sigma))^2)
    where:
      - Empirical blank-sky MAD over N_sites >= 2: delta_sigma/sigma = 1.2533 / sqrt(2*(N_sites - 1))
      - Analytical sky std over N_sky_pix >= 10:   delta_sigma/sigma = 1.0 / sqrt(2*(N_sky_pix - 1))
    """
    k_mag = 2.5 / math.log(10.0)
    if n_sky_sites is not None and int(n_sky_sites) >= 2:
        rel_sig = 1.2533141373 / math.sqrt(2.0 * (int(n_sky_sites) - 1))
    else:
        npix = max(10, int(n_sky_pix)) if n_sky_pix is not None else 1000
        rel_sig = 1.0 / math.sqrt(2.0 * (npix - 1))
    sig_bkg_mag = k_mag * rel_sig
    zp_e = float(zp_err) if (zp_err is not None and math.isfinite(float(zp_err))) else 0.0
    return float(math.hypot(zp_e, sig_bkg_mag))


def extract_raw_header_gain_rdnoise(
    header: Mapping[str, Any] | None,
    instrument_cfg: Mapping[str, Any] | None = None,
    n_combine: int = 1,
) -> tuple[float | None, float | None]:
    """Read raw single-frame Gain and ReadN from FITS header via instrument header_map (None if absent)."""
    if header is None:
        return None, None
    from photpipe.config import DEFAULT_HEADER_MAP

    hmap = (instrument_cfg or {}).get("header_map") or DEFAULT_HEADER_MAP
    gain_keys = hmap.get("gain") or ["GAIN", "EGAIN", "CCDGAIN"]
    rn_keys = hmap.get("rdnoise") or ["RDNOISE", "READNOI", "READNOISE", "RON"]

    raw_g: float | None = None
    g_key_found: str | None = None
    for k in gain_keys:
        if k in header and header[k] is not None:
            try:
                v = float(header[k])
                if math.isfinite(v) and v > 0:
                    raw_g = v
                    g_key_found = k
                    break
            except (TypeError, ValueError):
                pass

    raw_rn: float | None = None
    rn_key_found: str | None = None
    for k in rn_keys:
        if k in header and header[k] is not None:
            try:
                v = float(header[k])
                if math.isfinite(v) and v >= 0:
                    raw_rn = v
                    rn_key_found = k
                    break
            except (TypeError, ValueError):
                pass

    # If Stage 3 stamped effective GAIN/RDNOISE on a combined stack, invert back to single-frame raw values
    comb = str(header.get("COMBINE") or "").strip().lower()
    if int(n_combine) > 1 and comb in ("average", "mean", "sum", "median"):
        g_cmt = str(header.comments[g_key_found]).lower() if (g_key_found and hasattr(header, "comments")) else ""
        rn_cmt = str(header.comments[rn_key_found]).lower() if (rn_key_found and hasattr(header, "comments")) else ""
        n_eff = (2.0 / 3.0) * float(n_combine) if comb == "median" else float(n_combine)
        if raw_g is not None and "effective" in g_cmt and comb in ("average", "mean", "median"):
            raw_g = raw_g / n_eff
        if raw_rn is not None and "effective" in rn_cmt:
            if comb in ("average", "mean", "median"):
                raw_rn = raw_rn * math.sqrt(n_eff)
            elif comb == "sum":
                raw_rn = raw_rn / math.sqrt(float(n_combine))

    return raw_g, raw_rn


def derive_single_frame_exptime(
    header: Mapping[str, Any] | None,
    n_combine: int = 1,
    instrument_cfg: Mapping[str, Any] | None = None,
) -> float | None:
    """Derive single-frame exposure time (s) from FITS header (dividing by N only on summed stacks)."""
    if header is None:
        return None
    from photpipe.config import DEFAULT_HEADER_MAP

    hmap = (instrument_cfg or {}).get("header_map") or DEFAULT_HEADER_MAP
    exp_keys = hmap.get("exptime") or ["EXPTIME", "EXPOSURE"]
    exp_val: float | None = None
    for k in exp_keys:
        if k in header and header[k] is not None:
            try:
                v = float(header[k])
                if math.isfinite(v) and v > 0:
                    exp_val = v
                    break
            except (TypeError, ValueError):
                pass
    if exp_val is None:
        return None
    comb = str(header.get("COMBINE") or "").strip().lower()
    if comb == "sum" and int(n_combine) > 1:
        return exp_val / float(n_combine)
    return exp_val


def build_stage5_csv_row(
    *,
    grb_name: str | None,
    header: Mapping[str, Any] | None,
    filter_band: str,
    n_frames: int,
    detected: bool,
    mag: float | None,
    mag_err: float | None,
    ul_3sig: float | None,
    ul_3sig_err: float | None,
    ul_5sig: float | None,
    ul_5sig_err: float | None,
    fwhm_px: float | None,
    sky_mean: float | None,
    sky_std: float | None,
    zp: float | None,
    zp_err: float | None,
    instrument_cfg: Mapping[str, Any] | None = None,
    n_sky_sites: int | None = None,
    n_sky_pix: int | None = None,
) -> dict[str, str]:
    """Build a formatted 19-column Stage 5 photometry summary row."""
    def _fmt(v: float | None, fmt: str = ".4f") -> str:
        if v is None:
            return ""
        try:
            fv = float(v)
            return format(fv, fmt) if math.isfinite(fv) else ""
        except (TypeError, ValueError):
            return ""

    name = str(grb_name or "").strip()
    if not name and header is not None:
        name = str(header.get("OBJECT") or header.get("OBJNAME") or "").strip()

    raw_date = None
    if header is not None:
        raw_date = header.get("DATE-OBS") or header.get("DATE")
    utc_iso = normalize_date_obs_iso(raw_date)

    n_f = max(1, int(n_frames))
    single_exp = derive_single_frame_exptime(header, n_combine=n_f, instrument_cfg=instrument_cfg)
    raw_g, raw_rn = extract_raw_header_gain_rdnoise(header, instrument_cfg=instrument_cfg, n_combine=n_f)

    e3 = ul_3sig_err
    if e3 is None and ul_3sig is not None and math.isfinite(float(ul_3sig)):
        e3 = compute_limiting_mag_err(zp_err, n_sky_sites=n_sky_sites, n_sky_pix=n_sky_pix)
    e5 = ul_5sig_err
    if e5 is None and ul_5sig is not None and math.isfinite(float(ul_5sig)):
        e5 = compute_limiting_mag_err(zp_err, n_sky_sites=n_sky_sites, n_sky_pix=n_sky_pix)

    is_det = bool(detected) and mag is not None and math.isfinite(float(mag))
    return {
        "GRBname": name,
        "UTC(DATE-OBS)": utc_iso,
        "Filter": str(filter_band).strip(),
        "exposure(single frame)": _fmt(single_exp, ".3f"),
        "Frames (no)": str(n_f),
        "detection": "Yes" if is_det else "No",
        "mag": _fmt(mag, ".4f") if is_det else "",
        "mag_err": _fmt(mag_err, ".4f") if is_det else "",
        "3sigma": _fmt(ul_3sig, ".4f"),
        "3sigma_err": _fmt(e3, ".4f") if (ul_3sig is not None and math.isfinite(float(ul_3sig))) else "",
        "5sigma": _fmt(ul_5sig, ".4f"),
        "5sigma_err": _fmt(e5, ".4f") if (ul_5sig is not None and math.isfinite(float(ul_5sig))) else "",
        "Gain(header)": _fmt(raw_g, ".4f"),
        "ReadN(header)": _fmt(raw_rn, ".4f"),
        "fwhm": _fmt(fwhm_px, ".3f"),
        "skymean": _fmt(sky_mean, ".3f"),
        "skystd": _fmt(sky_std, ".3f"),
        "ZP": _fmt(zp, ".4f"),
        "ZP_err": _fmt(zp_err, ".4f"),
    }


def upsert_photometry_summary_csv(
    csv_path: str | Path,
    row: Mapping[str, Any],
) -> Path:
    """Create or upsert a row in the consolidated 19-column Stage 5 `photometry_summary.csv`.

    Upsert key: `(GRBname, Filter, UTC(DATE-OBS))`.
    """
    import csv

    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_row = {col: str(row.get(col, "")) for col in STAGE5_SUMMARY_CSV_COLUMNS}
    key = (new_row["GRBname"], new_row["Filter"], new_row["UTC(DATE-OBS)"])

    existing: list[dict[str, str]] = []
    if out.is_file():
        with out.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                existing.append({col: str(r.get(col, "")) for col in STAGE5_SUMMARY_CSV_COLUMNS})

    replaced = False
    for idx, r in enumerate(existing):
        if (r["GRBname"], r["Filter"], r["UTC(DATE-OBS)"]) == key:
            existing[idx] = new_row
            replaced = True
            break
    if not replaced:
        existing.append(new_row)

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(STAGE5_SUMMARY_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(existing)
    return out


def _parse_autophot_calib_csv(
    calib_csv: Path,
    band: str,
    zp_psf: float,
) -> list[dict[str, float]]:
    """Parse AutoPhOT `Calib_<stem>.csv` (skipping leading `#` metadata lines)."""
    if not calib_csv.is_file():
        return []
    lines = [
        ln for ln in calib_csv.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(lines) < 2:
        return []

    import csv

    stars: list[dict[str, float]] = []
    reader = csv.DictReader(lines)
    inst_psf_col = f"inst_{band}_PSF"
    inst_ap_col = f"inst_{band}_AP"
    for r in reader:
        try:
            m_ref = float(r.get(band, "nan"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(m_ref):
            continue
        m_inst = float("nan")
        for col in (inst_psf_col, inst_ap_col):
            try:
                v = float(r.get(col, "nan"))
                if math.isfinite(v):
                    m_inst = v
                    break
            except (TypeError, ValueError):
                pass
        if not math.isfinite(m_inst):
            continue
        zp_star = m_ref - m_inst
        dzp = (zp_star - zp_psf) if math.isfinite(zp_psf) else float("nan")

        def _f(k: str) -> float:
            try:
                v = float(r.get(k, "nan"))
                return v if math.isfinite(v) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        stars.append({
            "ra": _f("RA"),
            "dec": _f("DEC"),
            "m_inst": m_inst,
            "m_ref": m_ref,
            "zp_star": zp_star,
            "dzp": dzp,
            "snr_psf": _f("snr_psf"),
            "rchi2": _f("reduced_chi2"),
        })
    return stars


def write_autophot_pipeline_log(
    row: Mapping[str, Any],
    summary: Mapping[str, Any],
    reliability: Mapping[str, Any],
    artifacts: Mapping[str, Any],
    log_path: str | Path,
    calib_csv: Path | None = None,
    target_ra: float | None = None,
    target_dec: float | None = None,
    subtract_requested: bool = False,
) -> Path:
    """Write a DAOPHOT-style structured `<stem>_autophot_pipeline.log` for an AutoPhOT run."""
    import datetime

    def _f(k: str) -> float:
        try:
            v = float(row.get(k, "nan"))
            return v if math.isfinite(v) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    def _fmt(v: float, fmt: str = ".3f", fallback: str = "N/A") -> str:
        return format(v, fmt) if math.isfinite(v) else fallback

    out = Path(log_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tname = str(summary.get("target_name") or "Transient")
    band = str(summary.get("filter_band") or row.get("filter") or "?")
    sci_mode = str(summary.get("science_mode") or "grb")
    sub_tag = "SUBTRACT" if subtract_requested else "DIRECT"
    zp_psf = _f("zp_psf")
    zp_psf_err = _f("zp_psf_err")
    zp_ap = _f("zp_ap")
    zp_ap_err = _f("zp_ap_err")
    fwhm_px = _f("fwhm_psf") if math.isfinite(_f("fwhm_psf")) else _f("image_fwhm")
    fwhm_as = summary.get("fwhm_arcsec")
    fwhm_as_f = float(fwhm_as) if fwhm_as is not None and math.isfinite(float(fwhm_as)) else float("nan")

    lines: list[str] = [
        "==================================================",
        f" PIPELINE RUN: {tname} @ {ts}",
        "==================================================",
        f"Run Mode    : AutoPhOT ({sub_tag})",
        f"Science Mode: {sci_mode}",
        f"Filter      : {band}",
        f"Input file  : {row.get('filename_path') or row.get('filename') or 'N/A'}",
        f"Calibration : {row.get('zp_ref') or 'N/A'} ({row.get('magsys') or 'N/A'})",
        f"DATE-OBS    : {row.get('date') or 'N/A'} (MJD={_fmt(_f('mjd'), '.5f')})",
        f"Telescope   : {row.get('telescope') or 'N/A'} / {row.get('instrument') or 'N/A'} "
        f"(EXPTIME={_fmt(_f('exposure_time'), '.1f')}s, AIRMASS={_fmt(_f('airmass'), '.3f')})",
    ]
    if target_ra is not None and target_dec is not None:
        lines.append(f"Target (Cfg): RA={float(target_ra):.6f}°, Dec={float(target_dec):+.6f}°")
    ra_fit, dec_fit = _f("ra"), _f("dec")
    xpix, ypix = _f("xpix"), _f("ypix")
    delta_as = summary.get("delta_pos_arcsec")
    delta_f = float(delta_as) if delta_as is not None and math.isfinite(float(delta_as)) else float("nan")
    if math.isfinite(ra_fit) and math.isfinite(dec_fit):
        lines.append(
            f"Fitted Pos  : RA={ra_fit:.6f}°, Dec={dec_fit:+.6f}° "
            f"[X={_fmt(xpix, '.2f')}, Y={_fmt(ypix, '.2f')}, Δ={_fmt(delta_f, '.2f')}\"]"
        )

    lines.extend([
        "",
        "--- IMAGE QUALITY SUMMARY ---",
        f"FWHM (PSF)  : {_fmt(fwhm_px, '.2f')} px ({_fmt(fwhm_as_f, '.2f')}\")",
        f"FWHM (Img)  : {_fmt(_f('image_fwhm'), '.2f')} px",
        f"PSF Model   : {row.get('psf_model') or 'N/A'}",
        f"Background  : {row.get('background_method') or 'N/A'} (resid_sigma={_fmt(_f('background_residual_sigma'), '.2f')})",
        f"Subtraction : applied={bool(summary.get('subtraction_applied', False))} (backend={row.get('sub_backend') or 'none'})",
        "",
        "--- ZERO POINT CALIBRATION ---",
        f"Zero Point (PSF): {_fmt(zp_psf, '.4f')} ± {_fmt(zp_psf_err, '.4f')} "
        f"(N={row.get('zp_psf_nsrc') or 'N/A'}, N_eff={_fmt(_f('zp_psf_neff'), '.1f')})",
        f"Zero Point (AP) : {_fmt(zp_ap, '.4f')} ± {_fmt(zp_ap_err, '.4f')} "
        f"(N={row.get('zp_ap_nsrc') or 'N/A'}, N_eff={_fmt(_f('zp_ap_neff'), '.1f')})",
        f"AP-PSF Offset   : {_fmt(_f('zp_ap_psf_offset'), '+.4f')} ± {_fmt(_f('zp_ap_psf_offset_err'), '.4f')}",
        f"Color Term      : applied={row.get('has_color_term') or 'False'} | "
        f"C_psf={_fmt(_f('color_term_psf'), '+.4f')} ± {_fmt(_f('color_term_psf_err'), '.4f')} | "
        f"C_ap={_fmt(_f('color_term_ap'), '+.4f')} ± {_fmt(_f('color_term_ap_err'), '.4f')} "
        f"(index={row.get('color_index') or 'N/A'})",
    ])

    stars = _parse_autophot_calib_csv(calib_csv, band, zp_psf) if calib_csv is not None else []
    if stars:
        lines.append(f"\nCalibration Stars ({len(stars)} matched from {calib_csv.name}):")
        lines.append(
            f"{'#':<4} | {'RA':<11} | {'Dec':<11} | {'m_inst':<9} | {'m_ref(cat)':<10} | "
            f"{'ZP_star':<9} | {'ΔZP':<8} | {'SNR_psf':<8} | {'rCHI2':<7}"
        )
        lines.append("-" * 97)
        for i, st in enumerate(stars, 1):
            lines.append(
                f"{i:<4} | {_fmt(st['ra'], '.6f'):<11} | {_fmt(st['dec'], '+.6f'):<11} | "
                f"{_fmt(st['m_inst'], '.3f'):<9} | {_fmt(st['m_ref'], '.3f'):<10} | "
                f"{_fmt(st['zp_star'], '.4f'):<9} | {_fmt(st['dzp'], '+.4f'):<8} | "
                f"{_fmt(st['snr_psf'], '.1f'):<8} | {_fmt(st['rchi2'], '.2f'):<7}"
            )
    lines.append(f"\n  Master ZP (PSF) = {_fmt(zp_psf, '.4f')} ± {_fmt(zp_psf_err, '.4f')}")

    det = bool(summary.get("detected", False))
    lines.extend([
        "",
        "--- PHOTOMETRY RESULTS ---",
        f"Result          : {'DETECTED' if det else 'NON-DETECTION'} "
        f"(reason={row.get('detection_reason') or 'N/A'}, epoch_verdict={row.get('epoch_verdict') or 'N/A'})",
        f"FINAL PSF MAG   : {_fmt(_f('mag_psf'), '.3f')} ± {_fmt(_f('mag_psf_err'), '.3f')} mag ({band}-band) "
        f"[SNR={_fmt(_f('snr_psf'), '.2f')}]",
        f"FINAL AP MAG    : {_fmt(_f('mag_ap'), '.3f')} ± {_fmt(_f('mag_ap_err'), '.3f')} mag ({band}-band) "
        f"[SNR={_fmt(_f('snr_ap'), '.2f')}]",
        f"Instrumental PSF: {_fmt(_f('inst_mag_psf'), '.3f')} ± {_fmt(_f('inst_mag_psf_err'), '.3f')} | "
        f"AP: {_fmt(_f('inst_mag_ap'), '.3f')} ± {_fmt(_f('inst_mag_ap_err'), '.3f')}",
        f"Upper Limits    : 3σ={_fmt(_f('limiting_mag_3s2n'), '.3f')}, "
        f"5σ={_fmt(_f('limiting_mag_5s2n'), '.3f')}, limiting_mag={_fmt(_f('limiting_mag'), '.3f')}",
        f"Reduced CHI2    : {_fmt(_f('reduced_chi2'), '.2f')}",
        f"Flags           : photometry={row.get('photometry_flags') or 'none'} | quality={row.get('quality_flags') or 'none'}",
        "",
        "--- RELIABILITY AUDIT ---",
        f"Verdict         : {reliability.get('verdict', 'N/A')}",
        f"Recommendation  : {reliability.get('recommended_result', 'N/A')}",
    ])
    for chk in reliability.get("checks") or []:
        sev = str(chk.get("severity") or "info").upper()
        if sev in ("CRITICAL", "WARNING"):
            lines.append(f"  [{sev}] {chk.get('code')}: {chk.get('message')}")
    if artifacts:
        lines.append(f"Plots found     : {len(artifacts)} artifact(s)")
    lines.append("")

    with out.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out


def audit_autophot_reduced_dir(
    red_dir: str | Path,
    target_name: str = "Transient",
    target_ra: float | None = None,
    target_dec: float | None = None,
    subtract_requested: bool = False,
    mode: str = "grb",
    out_dir: str | Path | None = None,
    pixel_scale: float = 0.4,
    run_cfg: Mapping[str, Any] | None = None,
    instrument_cfg: Mapping[str, Any] | None = None,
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
            calib_csv = rdir / stem / f"Calib_{stem}.csv"
            pipe_log = dest_dir / f"{stem}_autophot_pipeline.log"
            write_autophot_pipeline_log(
                row=row,
                summary=summary,
                reliability=rel,
                artifacts=arts,
                log_path=pipe_log,
                calib_csv=calib_csv if calib_csv.is_file() else None,
                target_ra=target_ra,
                target_dec=target_dec,
                subtract_requested=subtract_requested,
            )

            summary_csv_path: str | None = None
            if should_export_photometry_summary(
                run_cfg, science_mode=mode, target_ra=target_ra, target_dec=target_dec
            ):
                fits_cand = None
                raw_fp = str(row.get("filename_path") or "").strip()
                if raw_fp and Path(raw_fp).is_file():
                    fits_cand = Path(raw_fp)
                elif (rdir / stem / f"{stem}.fits").is_file():
                    fits_cand = rdir / stem / f"{stem}.fits"

                hdr_ap = None
                sky_mean_ap: float | None = None
                sky_std_ap: float | None = None
                n_pix_ap: int | None = None
                n_frames_ap = 1
                if fits_cand is not None:
                    try:
                        import warnings as _w
                        import numpy as _np
                        from astropy.io import fits as _fits
                        from astropy.stats import sigma_clipped_stats as _scs

                        with _w.catch_warnings():
                            _w.simplefilter("ignore")
                            with _fits.open(str(fits_cand), ignore_missing_end=True) as hdul:
                                hdr_ap = hdul[0].header.copy()
                                for _c in hdr_ap.cards:
                                    try:
                                        _c.verify("silentfix")
                                    except Exception:
                                        pass
                                if hdul[0].data is not None:
                                    arr_ap = _np.squeeze(hdul[0].data).astype(float)
                                    n_pix_ap = int(arr_ap.size)
                                    m_s, _, s_s = _scs(arr_ap, sigma=3.0, maxiters=10)
                                    sky_mean_ap = float(m_s)
                                    sky_std_ap = float(s_s)
                        for _nk in ("NCOMBINE", "NFRAMES", "NSUM"):
                            if _nk in hdr_ap and hdr_ap[_nk] is not None:
                                try:
                                    _nv = int(float(hdr_ap[_nk]))
                                    if _nv >= 1:
                                        n_frames_ap = _nv
                                        break
                                except (TypeError, ValueError):
                                    pass
                        if n_frames_ap == 1 and hdr_ap is not None:
                            _imcmb = sum(1 for _k in hdr_ap.keys() if str(_k).upper().startswith("IMCMB"))
                            if _imcmb >= 1:
                                n_frames_ap = _imcmb
                    except Exception:
                        pass

                if hdr_ap is None:
                    from astropy.io import fits as _fits
                    hdr_ap = _fits.Header()
                if not hdr_ap.get("DATE-OBS") and row.get("date"):
                    hdr_ap["DATE-OBS"] = str(row.get("date")).strip()
                if not hdr_ap.get("EXPTIME") and row.get("exposure_time"):
                    try:
                        _exv = float(row.get("exposure_time"))
                        if math.isfinite(_exv) and _exv > 0:
                            hdr_ap["EXPTIME"] = _exv
                    except (TypeError, ValueError):
                        pass

                # Convert between 3-sigma and 5-sigma if AutoPhOT emitted only one level
                dm_35 = 2.5 * math.log10(5.0 / 3.0)
                ul3_v = ul3 if math.isfinite(ul3) else None
                ul5_v = ul5 if math.isfinite(ul5) else None
                if ul3_v is not None and ul5_v is None:
                    ul5_v = ul3_v - dm_35
                elif ul5_v is not None and ul3_v is None:
                    ul3_v = ul5_v + dm_35

                lmag_err_v = _num("limiting_mag_err")
                emp_sites_f = _num("empirical_n_sites")
                emp_sites_i = int(emp_sites_f) if math.isfinite(emp_sites_f) and emp_sites_f >= 2 else None
                ul_err_v: float | None = (
                    float(lmag_err_v) if (math.isfinite(lmag_err_v) and lmag_err_v > 0) else None
                )

                csv_row = build_stage5_csv_row(
                    grb_name=target_name,
                    header=hdr_ap,
                    filter_band=band,
                    n_frames=n_frames_ap,
                    detected=is_det,
                    mag=cal_mag if math.isfinite(cal_mag) else None,
                    mag_err=cal_mag_err if math.isfinite(cal_mag_err) else None,
                    ul_3sig=ul3_v,
                    ul_3sig_err=ul_err_v,
                    ul_5sig=ul5_v,
                    ul_5sig_err=ul_err_v,
                    fwhm_px=fwhm_px if math.isfinite(fwhm_px) else None,
                    sky_mean=sky_mean_ap,
                    sky_std=sky_std_ap,
                    zp=zp_v if math.isfinite(zp_v) else None,
                    zp_err=zp_e if math.isfinite(zp_e) else None,
                    instrument_cfg=instrument_cfg,
                    n_sky_sites=emp_sites_i,
                    n_sky_pix=n_pix_ap,
                )
                csv_dest = dest_dir / "photometry_summary.csv"
                upsert_photometry_summary_csv(csv_dest, csv_row)
                summary_csv_path = str(csv_dest)
            else:
                print(
                    f"[Stage 5b] Skipping photometry_summary.csv export "
                    f"(mode='{mode}', no target coordinates)."
                )

            rows.append({
                "stem": stem,
                "filter": band,
                "reliability": rel,
                "summary_json": str(sum_json),
                "report_md": str(rep_md),
                "pipeline_log": str(pipe_log),
                "summary_csv": summary_csv_path,
            })

    return rows
