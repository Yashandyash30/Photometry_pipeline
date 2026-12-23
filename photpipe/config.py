"""Configuration loading, validation, and path resolution for photpipe.

Deliberately uses only stdlib + PyYAML so both `pyraf` and `astro_photometry`
environments can import this module without CLI dependencies.

Downstream Stage 5+ Input Contract:
  All photometry and downstream modules (Stage 5a DAOPHOT, Stage 5b AutoPhOT,
  and future Stage 5+/6 modules) MUST resolve their science FITS input via
  `resolve_science_image(cfg, band)` (alias of `resolve_stage5_input_image`)
  or `resolve_downstream_inputs(cfg, band)` rather than hardcoding
  `03_stack/` or `04_astrometry/` paths.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"
INSTRUMENTS_DIR = CONFIG_DIR / "instruments"

CANONICAL_FILTERS = ("u", "g", "r", "i", "z", "B", "V", "R", "I")
SCIENCE_MODES = ("grb", "resolved_galaxy", "unresolved_galaxy")
PHOTOMETRY_ENGINES = ("daophot", "autophot", "both", "none")
STAGE_NAMES = ("preproc", "cosmic_ray", "stack", "plate_solve", "photometry", "autophot")
DEFAULT_STAGE_NAMES = ("preproc", "cosmic_ray", "stack", "plate_solve", "photometry")
SOLVER_NAMES = ("auto", "astap", "astrometry_local", "astrometry_online", "ref_image")
DETECTOR_MODES = ("auto", "fits_header", "manual")

DEFAULT_SITE_CONFIG: dict[str, Any] = {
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

DEFAULT_HEADER_MAP: dict[str, list[str]] = {
    "gain": ["GAIN", "EGAIN", "CCDGAIN", "GAIN1", "DETGAIN"],
    "rdnoise": ["RDNOISE", "READNOI", "READNOISE", "RON", "RDNOIS1"],
    "exptime": ["EXPTIME", "EXPOSURE"],
    "filter": ["FILTER", "FILTER1", "FILTNAME"],
    "date_obs": ["DATE-OBS", "DATE"],
    "ra": ["RA", "OBJRA", "TELRA"],
    "dec": ["DEC", "OBJDEC", "TELDEC"],
    "saturate": ["SATURATE"],
    "imagetyp": ["IMAGETYP", "OBSTYPE", "FRAME"],
    "object": ["OBJECT", "OBJNAME"],
}


def deep_merge(base: dict[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recursively merge override mapping into a deep copy of base."""
    out = copy.deepcopy(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_site_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load machine/site config via photpipe.runtime precedence merged over defaults."""
    from photpipe.runtime import load_machine_config

    return load_machine_config(site_path=path, defaults=DEFAULT_SITE_CONFIG)


def list_instrument_presets() -> list[str]:
    """Return sorted names of available instrument YAML presets."""
    if not INSTRUMENTS_DIR.exists():
        return []
    return sorted(p.stem for p in INSTRUMENTS_DIR.glob("*.yaml"))


def load_instrument_preset(
    name_or_path: str | Path,
    readout_mode: str | None = None,
) -> dict[str, Any]:
    """Load an instrument preset by name or YAML path and resolve active readout mode."""
    p = Path(name_or_path)
    if not p.exists():
        candidate = INSTRUMENTS_DIR / f"{name_or_path}.yaml"
        if not candidate.exists():
            avail = ", ".join(list_instrument_presets())
            raise FileNotFoundError(
                f"Instrument preset '{name_or_path}' not found. Available: {avail}"
            )
        p = candidate

    raw = _read_yaml(p)
    header_map = deep_merge(DEFAULT_HEADER_MAP, raw.get("header_map"))
    modes = raw.get("modes") or {}
    if not modes:
        raise ValueError(f"Instrument preset '{p.name}' defines no readout modes.")

    active_mode = readout_mode or raw.get("default_mode") or next(iter(modes))
    if active_mode not in modes:
        raise ValueError(
            f"Readout mode '{active_mode}' not in preset '{raw.get('name', p.stem)}'. "
            f"Available: {list(modes)}"
        )

    mode_cfg = copy.deepcopy(modes[active_mode])
    binning = int(mode_cfg.get("binning", 1))
    det = copy.deepcopy(raw.get("detector") or {})
    base_scale = float(det.get("pixel_scale_arcsec", 0.5))

    return {
        "name": raw.get("name", p.stem),
        "telescope": raw.get("telescope", ""),
        "instrument": raw.get("instrument", ""),
        "detector": det,
        "header_map": header_map,
        "filter_aliases": dict(raw.get("filter_aliases") or {}),
        "default_mode": raw.get("default_mode", active_mode),
        "active_mode": active_mode,
        "mode_config": mode_cfg,
        "binning": binning,
        "effective_pixel_scale_arcsec": base_scale * binning,
        "source_path": str(p.resolve()),
    }


def normalize_filter_name(
    raw_name: str | None,
    instrument_cfg: Mapping[str, Any] | None = None,
) -> str | None:
    """Normalize a raw filter string (e.g. 'SDSS-r', 'Bessell_V', 'r') to canonical band."""
    if raw_name is None:
        return None
    s = str(raw_name).strip()
    if not s:
        return None

    aliases = (instrument_cfg or {}).get("filter_aliases") or {}
    if s in aliases:
        return str(aliases[s])
    lower_aliases = {k.lower(): v for k, v in aliases.items()}
    if s.lower() in lower_aliases:
        return str(lower_aliases[s.lower()])

    if s in CANONICAL_FILTERS:
        return s

    # Common SDSS/Bessell/Johnson token extraction
    cleaned = s.replace("_", "-").replace(" ", "-").strip("'")
    tokens = [t for t in cleaned.split("-") if t]
    for tok in reversed(tokens):
        if tok in CANONICAL_FILTERS:
            return tok
        if len(tok) == 1:
            if tok.lower() in ("u", "g", "r", "i", "z"):
                return tok.lower()
            if tok.upper() in ("B", "V", "R", "I"):
                return tok.upper()
    return None


def default_run_config(science_mode: str = "grb") -> dict[str, Any]:
    """Return a complete default run_config dict tailored to science_mode."""
    if science_mode not in SCIENCE_MODES:
        raise ValueError(f"Unknown science_mode '{science_mode}'. Must be one of {SCIENCE_MODES}.")

    is_resolved = science_mode == "resolved_galaxy"
    return {
        "work_dir": "./runs/default",
        "raw_dir": ".",
        "layout": "per_filter",          # "per_filter" | "mixed_night"
        "mode": "semi-auto",             # "semi-auto" | "auto"
        "science_mode": science_mode,
        "photometry_engine": "daophot",  # "daophot" | "autophot" | "both" | "none"
        "instrument": {
            "preset": "dot_imager_4k",
            "readout_mode": None,
            "detector_params_mode": "auto",  # "auto" | "fits_header" | "manual"
            "manual_gain": None,
            "manual_rdnoise": None,
            "manual_saturation": None,
        },
        "target": {
            "name": "Target",
            "ra": None,
            "dec": None,
            "grb_t0": None,
        },
        "filter": "r",
        "filters": None,
        "stages_enabled": list(DEFAULT_STAGE_NAMES),
        "inputs": {
            "cr_cleaned_dir": None,
            "stacked_image": None,
            "wcs_image": None,
        },
        "classifier": {
            "auto_confirm": True,
            "exclude_patterns": ["test", "focus", "pointing", "acq", "trial", "junk", "bad"],
            "flat_min_adu": 2000.0,
            "flat_max_adu_frac": 0.80,
            "target_match_object": None,
            "target_match_radius_arcmin": 15.0,
            "frames_manifest": None,
        },
        "preproc": {
            "science_input_mode": "unstacked",
            "bias_pattern": "Bias_*.fit*",
            "flat_pattern": "flat_{filter}_*.fit*",
            "science_pattern": "*_{filter}_*.fit*",
            "enable_trim": True,
            "trim_mode": "auto",
            "trim": None,
            "trim_max_px": 220,
            "apply_illum_flatten": not is_resolved,
            "illum_box_size": 64,
            "auto_detect_donuts": True,
            "donut_sigma_thresh": 4.5,
            "enable_donut_mask": False,
            "interactive_donuts": False,
            "donut_mask_circles": [],
            "enable_superflat": False,
            "use_superflat_for_science": False,
            "bpm_flat_thresh": 0.35,
            "bias_combine": "average",
            "bias_reject": "minmax",
            "bias_nlow": 0,
            "bias_nhigh": 1,
            "flat_combine": "median",
            "flat_reject": "avsigclip",
            "flat_lsigma": 3.0,
            "flat_hsigma": 3.0,
            "flat_scale": "mode",
            "superflat_min_frames": 5,
            "slice_dimension": 3,
            "backend": "auto",
        },
        "cosmic_ray": {
            "sigclip": 4.5,
            "objlim": 5.0,
        },
        "stack": {
            "align_crop_frac": 0.10,
            "combine": "average",
            "reject": "ccdclip",
        },
        "plate_solve": {
            "solver": "auto",
            "fallback_order": ["astap", "astrometry_local", "ref_image", "astrometry_online"],
            "strict": False,
            "astrometry_ref_image": None,
            "search_radius_deg": 2.0,
            "scale_tolerance": 0.15,
            "timeout_sec": 180,
            "downsample": None,
            "tweak_order": None,
            "max_objs": 200,
            "depth": "10,20,30,40,60,80",
            "save_finding_chart": True,
            "finding_chart_fov_arcsec": 50.0,
        },
        "photometry": {
            "input_image": None,
            "calibration_system": "auto",
            "direct_vega_catalog": "APASS",
            "gain_override": None,
            "rdnoise_override": None,
            "n_combine_override": None,
            "saturate_override": None,
            "frames_count_mode": "auto_avg",
            "frames_avg": 1,
            "frames_sum": 1,
            "fwhm_catalog": "Gaia",
            "fwhm_search_radius_arcmin": None,
            "fwhm_init": None,
            "detect_sigma": 3.0,
            "variable_psf": "auto",
            "psf_selection_mode": "robust",
            "psf_iterations": 3,
            "max_psf_stars": 80 if is_resolved else 30,
            "psf_faint_mag": 99.0,
            "psf_min_stars": 6,
            "psf_max_stars": 25,
            "psf_edge_margin": 40,
            "psf_max_ellip": 0.18,
            "psf_conc_tol": 0.025,
            "psf_peak_frac_max": 0.65,
            "psf_min_snr": 25.0,
            "gaia_max_ruwe": 1.35,
            "gaia_max_aen": 1.0,
            "daophot_fi_mult": 1.0,
            "daophot_ps_mult": 3.0,
            "allstar_fi_mult": 1.0,
            "allstar_is_mult": 6.0,
            "allstar_os_const": 10.0,
            "photo_a1_mult": 1.0,
            "photo_aperture_mult": 1.177,
            "photo_ac_mult": 6.0,
            "photo_os_const": 10.0,
            "force_coords": None,
            "force_centroid": False,
            "adopt_refined_coords": False,
            "match_radius_pix": 8.0,
            "match_radius_arcsec": 2.0,
            "filter_extended": True,
            "max_chi": 3.0,
            "max_sharp_abs": 1.0,
            "galaxy_seg": {
                "enable": is_resolved,
                "nsigma": 6.0,
                "fwhm": 9.0,
                "min_area": 300,
                "dilate_pix": 20,
                "core_circle": None,
            },
            "unresolved_galaxy": {
                "use_neighbor_subtracted": True,
                "exclude_radius_fwhm": 2.5,
                "kron_scale": 2.5,
                "cog_max_fwhm": 6.0,
                "ap_zp_radius_fwhm": 4.0,
            },
            "ul_n_sky_sites": 80,
            "zp": {
                "min_stars": 3,
                "max_chi": 2.0,
                "max_sharp_abs": 0.5,
                "max_merr": 0.10,
                "max_scatter_mag": 0.20,
                "max_ps1_std": 0.30 if is_resolved else 0.05,
                "query_radius_arcmin": None,
                "ref_mag_bright": None,
                "ref_mag_faint": None,
                "ref_mag_err_max": None,
                "match_radius_as": None,
                "vizier_row_limit": 5000,
                "galaxy_excl_radius_arcsec": 0.0,
                "edge_excl_margin_pixels": 50,
                "use_gaia_filter": True,
                "min_ps1_npt": 3,
                "color_gr_min": 0.0,
                "color_gr_max": 1.6,
                "gaia_bprp_min": 0.3,
                "gaia_bprp_max": 1.8,
                "faint_fallback_mag": 20.5,
                "adaptive_chi": True,
                "enable_color_term": "auto",
                "zp_sys_floor": 0.001,
                "manual_reject_stars": None,
            },
        },
        "autophot": {
            "subtract": False,
            "catalog": "auto",
            "detection_limit": 3.0,
            "template": None,
            "fixed_coords": True,
            "cutout_arcmin": 6.0,
        },
    }


def validate_run_config(cfg: Mapping[str, Any]) -> None:
    """Validate key enum/range constraints in run_config."""
    if cfg.get("science_mode") not in SCIENCE_MODES:
        raise ValueError(f"Invalid science_mode: {cfg.get('science_mode')}")
    if cfg.get("mode") not in ("semi-auto", "auto"):
        raise ValueError(f"Invalid mode: {cfg.get('mode')}")
    if cfg.get("layout") not in ("per_filter", "mixed_night"):
        raise ValueError(f"Invalid layout: {cfg.get('layout')}")
    det_mode = cfg.get("instrument", {}).get("detector_params_mode")
    if det_mode not in DETECTOR_MODES:
        raise ValueError(f"Invalid detector_params_mode: {det_mode}")
    solver = cfg.get("plate_solve", {}).get("solver")
    if solver not in SOLVER_NAMES:
        raise ValueError(f"Invalid plate_solve.solver: {solver}")
    for st in cfg.get("stages_enabled", []):
        if st not in STAGE_NAMES:
            raise ValueError(f"Unknown stage '{st}' in stages_enabled.")
    flt = cfg.get("filter")
    if flt is not None and flt not in CANONICAL_FILTERS:
        raise ValueError(f"Unknown filter '{flt}'. Expected one of {CANONICAL_FILTERS}.")


def _resolve_optional_path(val: Any, base_dir: Path) -> str | None:
    if val is None or str(val).strip() == "":
        return None
    p = Path(str(val)).expanduser()
    if not p.is_absolute():
        p = base_dir / p
    return str(p.resolve())


def resolve_run_config_paths(cfg: dict[str, Any], base_dir: str | Path) -> dict[str, Any]:
    """Resolve relative raw_dir, work_dir, inputs.*, astrometry_ref_image, and frames_manifest against base_dir."""
    base = Path(base_dir).expanduser().resolve()
    out = copy.deepcopy(cfg)
    if out.get("raw_dir"):
        out["raw_dir"] = _resolve_optional_path(out["raw_dir"], base)
    if out.get("work_dir"):
        out["work_dir"] = _resolve_optional_path(out["work_dir"], base)

    inputs = out.get("inputs") or {}
    for k in ("cr_cleaned_dir", "stacked_image", "wcs_image"):
        if inputs.get(k):
            inputs[k] = _resolve_optional_path(inputs[k], base)
    out["inputs"] = inputs

    ps = out.get("plate_solve") or {}
    if ps.get("astrometry_ref_image"):
        ps["astrometry_ref_image"] = _resolve_optional_path(ps["astrometry_ref_image"], base)
    out["plate_solve"] = ps

    cls = out.get("classifier") or {}
    if cls.get("frames_manifest"):
        cls["frames_manifest"] = _resolve_optional_path(cls["frames_manifest"], base)
    out["classifier"] = cls

    phot = out.get("photometry") or {}
    inp_img = phot.get("input_image")
    if isinstance(inp_img, Mapping):
        phot["input_image"] = {
            str(k): _resolve_optional_path(v, base) if v else None
            for k, v in inp_img.items()
        }
    elif inp_img:
        phot["input_image"] = _resolve_optional_path(inp_img, base)
    out["photometry"] = phot
    return out


def load_run_config(path: str | Path) -> dict[str, Any]:
    """Load run_config.yaml, merge onto science-mode defaults, resolve relative paths against config dir, and validate."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Run config not found: {cfg_path}")
    raw = _read_yaml(cfg_path)
    sci_mode = raw.get("science_mode", "grb")
    merged = deep_merge(default_run_config(sci_mode), raw)
    merged = resolve_run_config_paths(merged, cfg_path.parent)
    validate_run_config(merged)
    return merged


def save_run_config(cfg: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and atomically write run_config.yaml."""
    validate_run_config(cfg)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(cfg), fh, sort_keys=False, default_flow_style=False)
    os.replace(tmp_path, out_path)
    return out_path


def update_run_config_fields(config_path: str | Path, updates: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-merge `updates` into an existing run_config.yaml and save atomically."""
    p = Path(config_path)
    current = load_run_config(p)
    merged = deep_merge(current, updates)
    save_run_config(merged, p)
    return merged


def _extract_positive_float(header: Mapping[str, Any] | None, keys: list[str]) -> tuple[float | None, str | None]:
    if header is None:
        return None, None
    for k in keys:
        if k in header:
            try:
                val = float(header[k])
                if math.isfinite(val) and val > 0.0:
                    return val, k
            except (TypeError, ValueError):
                continue
    return None, None


def resolve_detector_params(
    run_cfg: Mapping[str, Any],
    instrument_cfg: Mapping[str, Any],
    header: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve gain, readnoise, and saturation according to detector_params_mode.

    Modes:
      - 'auto': use positive FITS header values if present, else fall back to preset readout mode.
      - 'fits_header': prefer FITS header; fall back to manual/preset if missing.
      - 'manual': strictly use manual_gain/manual_rdnoise if set, else preset readout mode.
    """
    inst_block = run_cfg.get("instrument") or {}
    mode = str(inst_block.get("detector_params_mode", "auto")).lower()
    mode_cfg = instrument_cfg.get("mode_config") or {}
    det_cfg = instrument_cfg.get("detector") or {}
    hmap = instrument_cfg.get("header_map") or DEFAULT_HEADER_MAP

    preset_gain = float(mode_cfg.get("gain", 2.0))
    preset_rn = float(mode_cfg.get("rdnoise", 5.0))
    preset_sat = float(det_cfg.get("saturation_adu", 65000.0))

    man_gain = inst_block.get("manual_gain")
    man_rn = inst_block.get("manual_rdnoise")
    man_sat = inst_block.get("manual_saturation")

    gain = float(man_gain) if man_gain is not None else preset_gain
    gain_src = "manual" if man_gain is not None else f"preset:{instrument_cfg.get('name')}"
    rn = float(man_rn) if man_rn is not None else preset_rn
    rn_src = "manual" if man_rn is not None else f"preset:{instrument_cfg.get('name')}"
    sat = float(man_sat) if man_sat is not None else preset_sat
    sat_src = "manual" if man_sat is not None else f"preset:{instrument_cfg.get('name')}"

    if mode in ("auto", "fits_header") and header is not None:
        h_gain, gk = _extract_positive_float(header, hmap.get("gain", ["GAIN"]))
        if h_gain is not None:
            gain, gain_src = h_gain, f"fits_header:{gk}"
        h_rn, rk = _extract_positive_float(header, hmap.get("rdnoise", ["RDNOISE"]))
        if h_rn is not None:
            rn, rn_src = h_rn, f"fits_header:{rk}"
        h_sat, sk = _extract_positive_float(header, hmap.get("saturate", ["SATURATE"]))
        if h_sat is not None:
            sat, sat_src = h_sat, f"fits_header:{sk}"

    return {
        "gain": gain,
        "rdnoise": rn,
        "saturation": sat,
        "gain_source": gain_src,
        "rdnoise_source": rn_src,
        "saturation_source": sat_src,
        "mode": mode,
    }


def resolve_stage_dirs(
    run_cfg: Mapping[str, Any],
    filter_band: str | None = None,
    science_mode: str | None = None,
) -> dict[str, Path]:
    """Return structured per-filter run directories under <work_dir>/<filter>/.

    Stages 1-4 are shared per filter; Stage 5a (DAOPHOT) is namespaced by science_mode
    under <work_dir>/<filter>/05_photometry/<science_mode>/{work,output,run_config.yaml}.
    """
    flt = filter_band or run_cfg.get("filter") or "unknown"
    sci = str(science_mode or run_cfg.get("science_mode") or "grb").strip()
    root = Path(run_cfg.get("work_dir", "./runs/default")).expanduser().resolve() / str(flt)
    phot_base = root / "05_photometry"
    phot_mode = phot_base / sci
    return {
        "root": root,
        "preproc": root / "01_preproc",
        "cosmic_ray": root / "02_cosmic_ray",
        "stack": root / "03_stack",
        "astrometry": root / "04_astrometry",
        "photometry_base": phot_base,
        "photometry": phot_mode,
        "photometry_work": phot_mode / "work",
        "photometry_output": phot_mode / "output",
        "photometry_run_config": phot_mode / "run_config.yaml",
        "logs": root / "logs",
        "run_config": root / "run_config.yaml",
        "frames_manifest": root.parent / "frames_manifest.yaml",
    }


def _fits_has_wcs_keywords(fits_path: Path) -> bool:
    """Return True if the FITS primary/image header contains CTYPE1 and CRVAL1."""
    try:
        from astropy.io import fits
        hdr = fits.getheader(fits_path, 0)
        if "CTYPE1" in hdr and "CRVAL1" in hdr:
            return True
    except Exception:
        return False
    return False


def _find_single_wcs_science_fits(
    cfg: Mapping[str, Any],
    band: str,
    dirs: Mapping[str, Path],
) -> list[Path]:
    """Find matching science FITS with WCS keywords from frames_manifest or raw_dir."""
    cls_cfg = cfg.get("classifier") or {}
    manifest_path_raw = cls_cfg.get("frames_manifest") or dirs.get("frames_manifest")
    candidates: list[Path] = []

    if manifest_path_raw and Path(str(manifest_path_raw)).is_file():
        try:
            manifest = _read_yaml(Path(str(manifest_path_raw)))
            sci_map = manifest.get("science") or {}
            for raw_item in sci_map.get(band) or []:
                p = Path(str(raw_item)).expanduser()
                if p.is_file() and _fits_has_wcs_keywords(p):
                    candidates.append(p)
            return candidates
        except Exception:
            pass

    raw_dir_raw = cfg.get("raw_dir")
    if not raw_dir_raw:
        return []
    raw_dir = Path(str(raw_dir_raw)).expanduser()
    if not raw_dir.is_dir():
        return []

    fits_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".fit", ".fits", ".fts"}
    )
    band_norm = normalize_filter_name(band)
    untagged_wcs_sci: list[Path] = []
    for p in fits_files:
        try:
            from astropy.io import fits
            hdr = fits.getheader(p, 0)
            for _card in hdr.cards:
                try:
                    _card.verify("silentfix")
                except Exception:
                    pass
        except Exception:
            continue
        if "CTYPE1" not in hdr or "CRVAL1" not in hdr:
            continue
        imgtyp = str(hdr.get("IMAGETYP") or hdr.get("OBSTYPE") or "").strip().lower()
        if any(k in imgtyp for k in ("bias", "zero", "flat", "dark")):
            continue
        hdr_flt = str(hdr.get("FILTER") or hdr.get("FILT") or hdr.get("FILTER1") or "").strip()
        if hdr_flt:
            if normalize_filter_name(hdr_flt) == band_norm:
                candidates.append(p)
        else:
            untagged_wcs_sci.append(p)
            if f"_{band}." in p.name or f"_{band}_" in p.name:
                candidates.append(p)

    if not candidates and len(untagged_wcs_sci) == 1:
        return untagged_wcs_sci
    return candidates


def find_stage_fits_fallback(stage_dir: Path, flt: str, suffix: str) -> Path | None:
    """Fallback glob for stage FITS outputs (e.g. '*_<band>_wcs.fit*' or '*_wcs.fit*')
    when the on-disk filename stem differs from the current `target.name`.
    """
    if not stage_dir.is_dir():
        return None
    band_cands = sorted(
        p for p in stage_dir.glob(f"*_{flt}_{suffix}.fit*")
        if p.is_file()
    )
    if band_cands:
        return band_cands[0].resolve()
    any_cands = sorted(
        p for p in stage_dir.glob(f"*_{suffix}.fit*")
        if p.is_file()
    )
    if len(any_cands) == 1:
        return any_cands[0].resolve()
    return None


def resolve_stage5_input_image(
    cfg: Mapping[str, Any],
    band: str | None = None,
    log_fn: Any = None,
) -> Path:
    """Resolve the input FITS image for Stage 5 (DAOPHOT 5a and AutoPhOT 5b).

    Priority:
      1. Explicit `photometry.input_image` (str with optional `{filter}` or dict by band).
         Fails immediately if configured for this band but missing on disk.
      2. `inputs.wcs_image` (if set and exists) or `04_astrometry/<target>_<band>_wcs.fits`.
      3. `inputs.stacked_image` (if set and exists) or `03_stack/<target>_<band>_stack.fits`.
      4. When Stages 1-4 are disabled, a single WCS-equipped science FITS for `<band>`
         in `frames_manifest.yaml` or `raw_dir`.
      5. Raise an actionable `FileNotFoundError` listing all checked locations.
    """
    flt = str(band or cfg.get("filter") or "r")
    dirs = resolve_stage_dirs(cfg, filter_band=flt)
    tname = str((cfg.get("target") or {}).get("name") or "target").replace(" ", "_")
    phot_cfg = cfg.get("photometry") or {}
    inputs_cfg = cfg.get("inputs") or {}
    checked: list[str] = []

    raw_inp = phot_cfg.get("input_image")
    if isinstance(raw_inp, Mapping):
        band_val = raw_inp.get(flt) or raw_inp.get(normalize_filter_name(flt))
        if band_val:
            p = Path(str(band_val).format(filter=flt)).expanduser()
            if p.is_file():
                return p.resolve()
            raise FileNotFoundError(
                f"Configured photometry.input_image for filter '{flt}' was not found: {p}"
            )
    elif raw_inp is not None and str(raw_inp).strip():
        p = Path(str(raw_inp).format(filter=flt)).expanduser()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(
            f"Configured photometry.input_image was not found: {p}"
        )

    if inputs_cfg.get("wcs_image"):
        p = Path(str(inputs_cfg["wcs_image"])).expanduser()
        checked.append(f"inputs.wcs_image: {p}")
        if p.is_file():
            return p.resolve()

    wcs_def = dirs["astrometry"] / f"{tname}_{flt}_wcs.fits"
    checked.append(f"04_astrometry: {wcs_def}")
    if wcs_def.is_file():
        return wcs_def.resolve()
    wcs_fb = find_stage_fits_fallback(dirs["astrometry"], flt, "wcs")
    if wcs_fb is not None:
        return wcs_fb

    if inputs_cfg.get("stacked_image"):
        p = Path(str(inputs_cfg["stacked_image"])).expanduser()
        checked.append(f"inputs.stacked_image: {p}")
        if p.is_file():
            return p.resolve()

    stk_def = dirs["stack"] / f"{tname}_{flt}_stack.fits"
    checked.append(f"03_stack: {stk_def}")
    if stk_def.is_file():
        return stk_def.resolve()
    stk_fb = find_stage_fits_fallback(dirs["stack"], flt, "stack")
    if stk_fb is not None:
        return stk_fb

    stages_enabled = cfg.get("stages_enabled") or []
    pre_disabled = not any(
        s in ("preproc", "cosmic_ray", "stack", "plate_solve") for s in stages_enabled
    )
    if pre_disabled:
        wcs_cands = _find_single_wcs_science_fits(cfg, flt, dirs)
        if len(wcs_cands) == 1:
            chosen = wcs_cands[0].resolve()
            msg = f"[Stage 5] Auto-selected pre-reduced WCS FITS for '{flt}': {chosen}"
            if callable(log_fn):
                log_fn(msg)
            else:
                print(msg)
            return chosen
        checked.append(
            f"raw_dir/manifest WCS science fallback ({len(wcs_cands)} matching WCS FITS found)"
        )

    checked_str = "\n  - ".join(checked)
    raise FileNotFoundError(
        f"No Stage 5 input image found for filter '{flt}'. Checked:\n  - {checked_str}\n"
        "Pass --input-image <path> (or set photometry.input_image in run_config.yaml), "
        "or enable Stages 1-4."
    )


resolve_science_image = resolve_stage5_input_image


def resolve_downstream_inputs(
    cfg: Mapping[str, Any],
    band: str | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Canonical input contract for Stage 5+ / future downstream modules.

    Returns resolved `image_path`, `stem`, `band`, `work_dir`, `dirs`, `target`,
    and loaded `instrument` metadata without assuming Stages 1-4 were run.
    """
    flt = str(band or cfg.get("filter") or "r")
    image_path = resolve_stage5_input_image(cfg, band=flt, log_fn=log_fn)
    inst_block = cfg.get("instrument") or {}
    inst_cfg: dict[str, Any] = {}
    if inst_block.get("preset"):
        try:
            inst_cfg = load_instrument_preset(
                str(inst_block["preset"]),
                readout_mode=inst_block.get("readout_mode"),
            )
        except Exception:
            inst_cfg = {}
    return {
        "image_path": image_path,
        "stem": image_path.stem,
        "band": flt,
        "work_dir": Path(cfg.get("work_dir", "./runs/default")).expanduser().resolve(),
        "dirs": resolve_stage_dirs(cfg, filter_band=flt),
        "target": dict(cfg.get("target") or {}),
        "instrument": inst_cfg,
    }


def load_stage_context(
    config_path: str | Path | None = None,
    site_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Helper for stage scripts: load (run_cfg, site_cfg, instrument_cfg, dirs) if configured.

    Checks explicit `config_path` first, then `PHOTPIPE_RUN_CONFIG` env var.
    Returns None when running standalone in Jupyter without a run_config.yaml.
    """
    cfg_src = config_path or os.environ.get("PHOTPIPE_RUN_CONFIG")
    if not cfg_src:
        return None
    run_cfg = load_run_config(cfg_src)
    site_cfg = load_site_config(site_path or os.environ.get("PHOTPIPE_SITE_CONFIG"))
    inst_block = run_cfg["instrument"]
    instrument_cfg = load_instrument_preset(
        inst_block["preset"], readout_mode=inst_block.get("readout_mode")
    )
    dirs = resolve_stage_dirs(run_cfg)
    return {
        "run_cfg": run_cfg,
        "site_cfg": site_cfg,
        "instrument_cfg": instrument_cfg,
        "dirs": dirs,
        "config_path": Path(cfg_src).resolve(),
    }


def stamp_instrument_headers(
    header: Any,
    instrument_cfg: Mapping[str, Any] | None,
    filter_band: str | None = None,
    overwrite: bool = False,
) -> dict[str, str]:
    """Stamp TELESCOP, INSTRUME (binning-tagged), and FILTER onto a FITS header if missing.

    Preserves existing non-empty observatory cards unless overwrite=True.
    Produces clean, AutoPhOT-ready telescope/instrument identifiers (e.g.
    TELESCOP='3.6m DOT', INSTRUME='dot_adfosc_2x2').
    """
    stamped: dict[str, str] = {}
    if instrument_cfg:
        tel = str(instrument_cfg.get("telescope") or "").strip()
        preset_name = str(instrument_cfg.get("name") or "").strip()
        binning = int(instrument_cfg.get("binning", 1) or 1)
        inst_tag = f"{preset_name}_{binning}x{binning}" if preset_name else str(instrument_cfg.get("instrument") or "").strip()

        if tel and (overwrite or not str(header.get("TELESCOP") or "").strip()):
            header["TELESCOP"] = (tel, "Telescope name (stamped by photpipe)")
            stamped["TELESCOP"] = tel
        if inst_tag and (overwrite or not str(header.get("INSTRUME") or "").strip()):
            header["INSTRUME"] = (inst_tag, "Instrument/binning tag (stamped by photpipe)")
            stamped["INSTRUME"] = inst_tag

    if filter_band:
        flt = str(filter_band).strip()
        if flt and (overwrite or not str(header.get("FILTER") or "").strip()):
            header["FILTER"] = (flt, "Canonical photometric filter")
            stamped["FILTER"] = flt

    return stamped


# ---------------------------------------------------------------------------
# Centralized Parameter Documentation Registry & Dotted-Key Utilities
# ---------------------------------------------------------------------------
def _pdoc(label: str, default: Any, description: str, units: str = "") -> dict[str, Any]:
    return {"label": label, "units": units, "default": default, "description": description}


CONFIG_PARAM_DOCS: dict[str, dict[str, Any]] = {
    # Top-level
    "work_dir": _pdoc("Work Directory", "./runs/default", "Root directory for per-filter reduced outputs, logs, and photometry."),
    "raw_dir": _pdoc("Raw FITS Directory", ".", "Folder containing raw FITS frames or pre-reduced input images."),
    "layout": _pdoc("Discovery Layout", "per_filter", "Frame discovery mode: 'mixed_night' (header auto-classify) or 'per_filter' (glob patterns)."),
    "mode": _pdoc("Execution Mode", "semi-auto", "'semi-auto' enables pre-flight review & interactive ZP/PSF widgets; 'auto' runs unattended."),
    "science_mode": _pdoc("Science Mode", "grb", "'grb' (point-source forced/PSF), 'unresolved_galaxy' (SUBSTAR + Kron/CoG), or 'resolved_galaxy' (galaxy mask + all-star)."),
    "photometry_engine": _pdoc("Photometry Engine", "daophot", "Stage 5 engine: 'daophot' (5a), 'autophot' (5b), 'both', or 'none'."),
    "filter": _pdoc("Primary Filter", "r", "Active canonical filter band (u, g, r, i, z, B, V, R, I)."),
    "filters": _pdoc("Filter List", None, "Optional list of filters to process in multi-filter runs."),
    "stages_enabled": _pdoc("Enabled Stages", list(DEFAULT_STAGE_NAMES), "Ordered list of pipeline stages to execute."),
    # Target
    "target.name": _pdoc("Target Name", "Target", "Object/GRB identifier used in output filenames, finding charts, and logs."),
    "target.ra": _pdoc("Target RA", None, "Right Ascension in decimal degrees or HH:MM:SS (blank = blind / header center).", "deg or HMS"),
    "target.dec": _pdoc("Target Dec", None, "Declination in decimal degrees or ±DD:MM:SS (blank = blind / header center).", "deg or DMS"),
    "target.grb_t0": _pdoc("GRB Trigger T0", None, "Burst trigger time (UTC ISO string or JD float) for computing T - T0.", "UTC / JD"),
    # Instrument
    "instrument.preset": _pdoc("Instrument Preset", "dot_imager_4k", "Telescope/instrument YAML preset name under config/instruments/."),
    "instrument.readout_mode": _pdoc("Readout Mode", None, "Detector binning/readout mode key from the instrument preset."),
    "instrument.detector_params_mode": _pdoc("Detector Params Mode", "auto", "'auto' / 'fits_header' reads GAIN/RDNOISE from FITS headers; 'manual' uses preset or manual values."),
    "instrument.manual_gain": _pdoc("Manual Gain", None, "Fallback detector gain when detector_params_mode='manual' or header is missing.", "e-/ADU"),
    "instrument.manual_rdnoise": _pdoc("Manual Read Noise", None, "Fallback detector read noise when detector_params_mode='manual' or header is missing.", "e-"),
    "instrument.manual_saturation": _pdoc("Manual Saturation", None, "Fallback detector saturation/linearity limit.", "ADU"),
    # Inputs
    "inputs.cr_cleaned_dir": _pdoc("CR-Cleaned Dir", None, "Optional directory of pre-cleaned cfb_*.fits for starting directly at Stage 3."),
    "inputs.stacked_image": _pdoc("Stacked Image", None, "Optional existing stacked FITS for starting directly at Stage 4 or 5."),
    "inputs.wcs_image": _pdoc("WCS Image", None, "Optional existing WCS-solved FITS for starting directly at Stage 5."),
    # Classifier
    "classifier.auto_confirm": _pdoc("Auto-Confirm Manifest", True, "Proceed automatically with classified frames_manifest.yaml without pausing."),
    "classifier.exclude_patterns": _pdoc("Exclude Patterns", ["test", "focus", "pointing", "acq", "trial", "junk", "bad"], "Filename substrings automatically excluded during raw frame classification."),
    "classifier.flat_min_adu": _pdoc("Flat Min ADU", 2000.0, "Minimum median counts for a valid twilight/dome flat frame.", "ADU"),
    "classifier.flat_max_adu_frac": _pdoc("Flat Max Sat Fraction", 0.80, "Maximum fraction of saturation allowed for a valid flat frame.", "frac"),
    "classifier.target_match_object": _pdoc("Target Match Object", None, "Optional OBJECT header substring filter for multi-target nights."),
    "classifier.target_match_radius_arcmin": _pdoc("Target Match Radius", 15.0, "Angular radius around target RA/Dec for associating science frames.", "arcmin"),
    "classifier.frames_manifest": _pdoc("Frames Manifest", None, "Path to frames_manifest.yaml written by the raw classifier."),
    # Stage 1 Preproc
    "preproc.science_input_mode": _pdoc("Science Input Mode", "unstacked", "'unstacked' (2-D FITS frames) or 'cube' (3-D FITS cubes unpacked via imslice)."),
    "preproc.bias_pattern": _pdoc("Bias Pattern", "Bias_*.fit*", "Filename glob for raw bias frames in per_filter layout."),
    "preproc.flat_pattern": _pdoc("Flat Pattern", "flat_{filter}_*.fit*", "Filename glob for raw flat frames ({filter} is substituted)."),
    "preproc.science_pattern": _pdoc("Science Pattern", "*_{filter}_*.fit*", "Filename glob for raw science frames ({filter} is substituted)."),
    "preproc.cube_pattern": _pdoc("Cube Pattern", "*_{filter}_*.fit*", "Filename glob for 3-D science FITS cubes when science_input_mode='cube'."),
    "preproc.enable_trim": _pdoc("Enable Edge Trim", True, "Permanently trim CCD overscan/black borders before reduction (default: True with trim_mode='auto')."),
    "preproc.trim_mode": _pdoc("Trim Mode", "auto", "Edge-trim strategy: 'auto' (TRIMSEC/DATASEC then 1-D overscan/border detector), 'header' (TRIMSEC/DATASEC only), or 'manual' (explicit pixel margins)."),
    "preproc.trim": _pdoc("Trim Margins", None, "Manual pixel margins {top, right, bottom, left}. Leave all 0 to let trim_mode='auto' detect overscan/black borders automatically; any non-zero value overrides auto-trim.", "px"),
    "preproc.trim_max_px": _pdoc("Auto-Trim Max Edge", 220, "Worst-case max pixels per edge for auto-trim. Any auto-detected edge wider than min(trim_max_px, 15% of axis) is treated as a false trigger and rejected back to 0 px rather than trimmed (does not affect manual preproc.trim).", "px"),
    "preproc.apply_illum_flatten": _pdoc("2D Illum Flatten", True, "Fit and remove large-scale 2D sky gradients/vignetting; disable for huge nearby galaxies."),
    "preproc.illum_box_size": _pdoc("Illum Mesh Size", 64, "Background mesh box size for 2D illumination flattening (32-128 px).", "px"),
    "preproc.auto_detect_donuts": _pdoc("Auto-Detect Donuts", True, "Automatically mask localized dust/ring defects in NormMasterFlat exceeding donut_sigma_thresh."),
    "preproc.donut_sigma_thresh": _pdoc("Donut Sigma Thresh", 4.5, "Sigma threshold for auto-detecting dust donuts in the master flat.", "sigma"),
    "preproc.enable_donut_mask": _pdoc("Enable Manual Donuts", False, "Add manually specified (x, y, r) circles from donut_mask_circles into BPM.fits."),
    "preproc.interactive_donuts": _pdoc("Interactive Donuts", False, "Open interactive Matplotlib donut picker on NormMasterFlat in semi-auto mode."),
    "preproc.donut_mask_circles": _pdoc("Donut Mask Circles", [], "List of [x, y, radius] circles (1-based FITS coords) masked into BPM.fits.", "px"),
    "preproc.enable_superflat": _pdoc("Build Night Superflat", False, "Stack >=15 widely dithered sparse science frames into MasterSuperFlat.fits."),
    "preproc.use_superflat_for_science": _pdoc("Use Superflat", False, "Flat-field science frames using MasterSuperFlat.fits instead of NormMasterFlat.fits."),
    "preproc.bpm_flat_thresh": _pdoc("BPM Flat Floor", 0.35, "Normalized flat threshold below which pixels are flagged in BPM.fits.", "norm"),
    "preproc.bias_combine": _pdoc("Bias Combine", "average", "IRAF zerocombine combine method: 'average', 'median', or 'sum'."),
    "preproc.bias_reject": _pdoc("Bias Reject", "minmax", "IRAF zerocombine pixel rejection: 'minmax', 'sigclip', or 'avsigclip'."),
    "preproc.bias_nlow": _pdoc("Bias NLow", 0, "Number of low pixels rejected in bias minmax clipping.", "px"),
    "preproc.bias_nhigh": _pdoc("Bias NHigh", 1, "Number of high pixels rejected in bias minmax clipping.", "px"),
    "preproc.flat_combine": _pdoc("Flat Combine", "median", "IRAF flatcombine combine method: 'median', 'average', or 'sum'."),
    "preproc.flat_reject": _pdoc("Flat Reject", "avsigclip", "IRAF flatcombine rejection: 'avsigclip', 'sigclip', or 'minmax'."),
    "preproc.flat_lsigma": _pdoc("Flat Low Sigma", 3.0, "Lower sigma clipping threshold for flatcombine.", "sigma"),
    "preproc.flat_hsigma": _pdoc("Flat High Sigma", 3.0, "Upper sigma clipping threshold for flatcombine.", "sigma"),
    "preproc.flat_scale": _pdoc("Flat Scale", "mode", "Flat normalization statistic before combining: 'mode', 'mean', 'median', or 'none'."),
    "preproc.superflat_min_frames": _pdoc("Superflat Min Frames", 5, "Minimum science frames required before building a night-sky superflat.", "frames"),
    "preproc.slice_dimension": _pdoc("Cube Slice Axis", 3, "FITS axis sliced when unpacking 3-D science cubes.", "axis"),
    "preproc.backend": _pdoc("Preproc/Stack Backend", "auto", "Stages 1 & 3 engine: 'auto' (PyRAF if installed, else pure-Python), 'python' (PyRAF-free numpy/astropy/ccdproc), or 'pyraf' (legacy IRAF)."),
    # Stage 2 Cosmic Ray
    "cosmic_ray.sigclip": _pdoc("CR Sigma Clip", 4.5, "L.A.Cosmic Laplacian-to-noise threshold for flagging cosmic rays.", "sigma"),
    "cosmic_ray.objlim": _pdoc("CR Object Limit", 5.0, "Contrast limit between cosmic ray and underlying astronomical object.", "ratio"),
    # Stage 3 Stack
    "stack.align_crop_frac": _pdoc("Align Crop Fraction", 0.10, "Fractional border crop before astroalign matching (safe >= 512 px).", "frac"),
    "stack.combine": _pdoc("Stack Combine", "average", "IRAF imcombine mode: 'average', 'median', or 'sum' (scales effective GAIN/RDNOISE)."),
    "stack.reject": _pdoc("Stack Reject", "ccdclip", "IRAF imcombine cosmic/outlier rejection: 'ccdclip', 'avsigclip', or 'none'."),
    # Stage 4 Plate Solve
    "plate_solve.solver": _pdoc("Plate Solver", "auto", "Primary WCS solver: 'auto', 'astap', 'astrometry_local', 'ref_image', or 'astrometry_online'."),
    "plate_solve.fallback_order": _pdoc("Solver Fallback Order", ["astrometry_local", "astap", "ref_image", "astrometry_online"], "Ordered fallback chain when primary plate solver fails."),
    "plate_solve.strict": _pdoc("Strict Solver", False, "If True, fail immediately when the primary solver fails instead of trying fallbacks."),
    "plate_solve.astrometry_ref_image": _pdoc("Reference WCS Image", None, "Reference WCS FITS used by 'ref_image' solver or WCS borrowing."),
    "plate_solve.search_radius_deg": _pdoc("Search Radius", 2.0, "Angular search radius around target RA/Dec for ASTAP and solve-field.", "deg"),
    "plate_solve.scale_tolerance": _pdoc("Scale Tolerance", 0.15, "Fractional pixel-scale tolerance around instrument effective pixel scale.", "frac"),
    "plate_solve.timeout_sec": _pdoc("Solver Timeout", 180, "Maximum wall-clock timeout per plate-solver attempt.", "sec"),
    "plate_solve.downsample": _pdoc("Downsample Factor", None, "Optional solve-field --downsample integer factor (None = auto)."),
    "plate_solve.tweak_order": _pdoc("SIP Tweak Order", None, "Optional solve-field --tweak-order polynomial degree (None = solver default)."),
    "plate_solve.max_objs": _pdoc("Max Solve Objects", 200, "Maximum brightest extracted sources passed to solve-field via --objs to avoid dense-field timeouts."),
    "plate_solve.depth": _pdoc("Solve Field Depth", "10,20,30,40,60,80", "Star-quad depth tiers passed to solve-field via --depth (e.g. '10,20,30,40,60,80')."),
    "plate_solve.save_finding_chart": _pdoc("Save Finding Chart", True, "Automatically generate PNG/PDF finding charts after Stage 4 WCS."),
    "plate_solve.finding_chart_fov_arcsec": _pdoc("Finding Chart FOV", 50.0, "Square cutout field of view for Stage 4/5 finding charts.", "arcsec"),
    # Stage 5a Photometry
    "photometry.input_image": _pdoc("Stage 5 Input Image", None, "Explicit pre-reduced WCS FITS path (supports {filter} or per-band dict), bypassing Stages 1-4."),
    "photometry.calibration_system": _pdoc("Calibration Catalog", "auto", "Zero-point reference system: 'auto', 'Pan-STARRS', 'SDSS', 'Gaia', or 'DIRECT_VEGA'."),
    "photometry.direct_vega_catalog": _pdoc("Direct Vega Catalog", "APASS", "Fallback Vega catalog when calibration_system='DIRECT_VEGA' ('APASS', 'Landolt', or 'Gaia')."),
    "photometry.gain_override": _pdoc("Gain Override", None, "Override detector gain (e-/ADU) for Stage 5 noise & DAOPHOT.OPT; logs '(manual_override)'.", "e-/ADU"),
    "photometry.rdnoise_override": _pdoc("Read Noise Override", None, "Override single-frame read noise (e-); converted to ADU (RE=eff_rn/gain) in DAOPHOT.OPT.", "e-"),
    "photometry.n_combine_override": _pdoc("N_combine Override", None, "Override effective stacked frame count N (scales eff_gain=N*gain, eff_rn=rn/sqrt(N)).", "frames"),
    "photometry.saturate_override": _pdoc("Saturation Override", None, "Override saturation ceiling (ADU) for DAOPHOT HI and linearity cuts.", "ADU"),
    "photometry.frames_count_mode": _pdoc("Frames Count Mode", "auto_avg", "Standalone FIND frame count mode: 'auto_avg', 'auto_sum', or 'manual'."),
    "photometry.frames_avg": _pdoc("Manual Frames Avg", 1, "Number of averaged frames used when frames_count_mode='manual' and header lacks NCOMBINE.", "frames"),
    "photometry.frames_sum": _pdoc("Manual Frames Sum", 1, "Number of summed frames used when frames_count_mode='manual'.", "frames"),
    "photometry.fwhm_catalog": _pdoc("D0 FWHM Catalog", "Gaia", "Star catalog used in D0 to select true point sources for seeing FWHM ('Gaia', 'Pan-STARRS', 'locus_only')."),
    "photometry.fwhm_search_radius_arcmin": _pdoc("FWHM Search Radius", None, "Search radius around frame center for D0 FWHM stars (None = auto diagonal + 20%).", "arcmin"),
    "photometry.fwhm_init": _pdoc("Initial FWHM Guess", None, "Optional fallback seeing FWHM (px) if D0 cannot auto-measure FWHM.", "px"),
    "photometry.detect_sigma": _pdoc("FIND Detect Sigma", 3.0, "DAOPHOT FIND detection threshold TH in sky noise sigmas.", "sigma"),
    "photometry.variable_psf": _pdoc("Variable PSF Order", "auto", "'auto' chooses 0/1/2 from star count & quadrant coverage; or -1=analytic, 0=const, 1=linear, 2=quad."),
    "photometry.psf_selection_mode": _pdoc("PSF Selection Mode", "robust", "'robust' (Gaia RUWE/AEN + concentration locus + shape cuts) or 'pick' (raw DAOPHOT PICK)."),
    "photometry.psf_iterations": _pdoc("PSF Iterations", 3, "Number of neighbor-subtraction PSF rebuild passes (PSF -> ALLSTAR -> SUBSTAR -> PSF)."),
    "photometry.max_psf_stars": _pdoc("PICK Max Candidates", 30, "Target number of PSF candidates requested from DAOPHOT PICK.", "stars"),
    "photometry.psf_faint_mag": _pdoc("PICK Faint Limit", 99.0, "Faintest instrumental magnitude considered by PICK (99 = no limit).", "mag"),
    "photometry.psf_min_stars": _pdoc("Min PSF Stars", 6, "Minimum clean PSF stars desired in D3.", "stars"),
    "photometry.psf_max_stars": _pdoc("Max PSF Stars", 25, "Maximum clean PSF stars written to the .lst file.", "stars"),
    "photometry.psf_edge_margin": _pdoc("PSF Edge Margin", 40, "Minimum distance from frame edges for PSF candidate stars.", "px"),
    "photometry.psf_max_ellip": _pdoc("PSF Max Ellipticity", 0.18, "Maximum 2nd-moment ellipticity allowed for PSF candidate stars."),
    "photometry.psf_conc_tol": _pdoc("PSF Conc Tolerance", 0.025, "Maximum |m(A1)-m(A2) - median| around the stellar concentration locus.", "mag"),
    "photometry.psf_peak_frac_max": _pdoc("PSF Max Peak Frac", 0.65, "Legacy peak-fraction guard relative to saturation ceiling.", "frac"),
    "photometry.psf_min_snr": _pdoc("PSF Min Peak SNR", 25.0, "Minimum peak signal-to-noise ratio required for PSF candidate stars.", "sigma"),
    "photometry.gaia_max_ruwe": _pdoc("Gaia Max RUWE", 1.35, "Maximum Gaia DR3 RUWE for PSF/ZP star purity (rejects binaries and blends)."),
    "photometry.gaia_max_aen": _pdoc("Gaia Max AEN", 1.0, "Maximum Gaia DR3 astrometric_excess_noise (rejects extended knots).", "mas"),
    "photometry.daophot_fi_mult": _pdoc("DAOPHOT FI Mult", 1.0, "DAOPHOT.OPT fitting radius FI = FWHM * daophot_fi_mult.", "x FWHM"),
    "photometry.daophot_ps_mult": _pdoc("DAOPHOT PS Mult", 3.0, "DAOPHOT.OPT PSF radius PS = FI * daophot_ps_mult.", "x FI"),
    "photometry.allstar_fi_mult": _pdoc("ALLSTAR FI Mult", 1.0, "ALLSTAR.OPT fitting radius FI = FWHM * allstar_fi_mult.", "x FWHM"),
    "photometry.allstar_is_mult": _pdoc("ALLSTAR IS Mult", 6.0, "ALLSTAR.OPT inner sky radius IS = min(FI * allstar_is_mult, 35).", "x FI"),
    "photometry.allstar_os_const": _pdoc("ALLSTAR OS Offset", 10.0, "ALLSTAR.OPT outer sky radius OS = IS + allstar_os_const.", "px"),
    "photometry.photo_a1_mult": _pdoc("PHOTO A1 Mult", 1.0, "PHOTO.OPT primary aperture A1 = FWHM * photo_a1_mult.", "x FWHM"),
    "photometry.photo_aperture_mult": _pdoc("PHOTO Ap Step Mult", 1.177, "PHOTO.OPT geometric growth multiplier between concentric apertures."),
    "photometry.photo_ac_mult": _pdoc("PHOTO Inner Sky Mult", 6.0, "PHOTO.OPT inner sky annulus IS = A1 * photo_ac_mult.", "x A1"),
    "photometry.photo_os_const": _pdoc("PHOTO Outer Sky Offset", 10.0, "PHOTO.OPT outer sky annulus OS = IS + photo_os_const.", "px"),
    "photometry.force_coords": _pdoc("Force Coords", None, "Optional explicit (RA, Dec) override for forced photometry; None uses target.ra/dec."),
    "photometry.force_centroid": _pdoc("Allow Forced Centroid", False, "If False (recommended for GRB), measure strictly at target coordinate without centroid drift."),
    "photometry.adopt_refined_coords": _pdoc("Adopt Refined Coords", False, "Adopt interactively refined target coordinates in semi-auto mode."),
    "photometry.match_radius_pix": _pdoc("Match Radius (px)", 8.0, "Pixel search radius when matching ALLSTAR detections to target coordinates.", "px"),
    "photometry.match_radius_arcsec": _pdoc("Match Radius (arcsec)", 2.0, "Sky angular match tolerance when matching target coordinates.", "arcsec"),
    "photometry.filter_extended": _pdoc("Filter Extended", True, "Remove non-stellar detections exceeding max_chi or max_sharp_abs from final star catalog."),
    "photometry.max_chi": _pdoc("Max ALLSTAR CHI", 3.0, "Maximum ALLSTAR goodness-of-fit CHI for clean point-source catalog."),
    "photometry.max_sharp_abs": _pdoc("Max |SHARP|", 1.0, "Maximum |SHARP| for clean point-source catalog."),
    "photometry.ul_n_sky_sites": _pdoc("UL Sky Sites", 80, "Number of blank-sky forced virtual-PSF positions sampled for empirical 3/5-sigma limits.", "sites"),
    # Galaxy seg & unresolved galaxy
    "photometry.galaxy_seg.enable": _pdoc("Enable Galaxy Seg Mask", False, "Mask bright extended galaxy surface brightness before ZP calibration."),
    "photometry.galaxy_seg.nsigma": _pdoc("Seg Threshold", 6.0, "Background sigma threshold for galaxy segmentation mask.", "sigma"),
    "photometry.galaxy_seg.fwhm": _pdoc("Seg Smooth FWHM", 9.0, "Gaussian smoothing FWHM before galaxy segmentation.", "px"),
    "photometry.galaxy_seg.min_area": _pdoc("Seg Min Area", 300, "Minimum contiguous pixel area for a segmented galaxy component.", "px"),
    "photometry.galaxy_seg.dilate_pix": _pdoc("Seg Dilation", 20, "Outward dilation radius applied to the galaxy mask.", "px"),
    "photometry.galaxy_seg.core_circle": _pdoc("Seg Core Circle", None, "Optional [x, y, r] manual galaxy core protection circle (px)."),
    "photometry.unresolved_galaxy.use_neighbor_subtracted": _pdoc("Use SUBSTAR Frame", True, "Measure compact galaxy Kron/CoG on neighbor-subtracted SUBSTAR frame."),
    "photometry.unresolved_galaxy.exclude_radius_fwhm": _pdoc("SUBSTAR Exclude Radius", 2.5, "Radius around target excluded from SUBSTAR neighbor subtraction.", "x FWHM"),
    "photometry.unresolved_galaxy.kron_scale": _pdoc("Kron Scale", 2.5, "Kron elliptical aperture scaling factor.", "x R_kron"),
    "photometry.unresolved_galaxy.cog_max_fwhm": _pdoc("CoG Max Radius", 6.0, "Maximum Curve-of-Growth aperture radius.", "x FWHM"),
    "photometry.unresolved_galaxy.ap_zp_radius_fwhm": _pdoc("Ap ZP Radius", 4.0, "Large-aperture radius used to compute aperture zero point in unresolved_galaxy mode.", "x FWHM"),
    # ZP calibration
    "photometry.zp.min_stars": _pdoc("ZP Min Stars", 3, "Minimum matched stars before graduated CHI/SHARP relaxation or backup catalog triggers.", "stars"),
    "photometry.zp.max_chi": _pdoc("ZP Max CHI", 2.0, "Maximum ALLSTAR CHI for ZP calibration stars."),
    "photometry.zp.max_sharp_abs": _pdoc("ZP Max |SHARP|", 0.5, "Maximum |SHARP| for ZP calibration stars."),
    "photometry.zp.max_merr": _pdoc("ZP Max Merr", 0.10, "Maximum instrumental magnitude uncertainty for ZP calibration stars.", "mag"),
    "photometry.zp.max_scatter_mag": _pdoc("ZP Max Scatter", 0.20, "Sigma/median outlier rejection threshold around baseline ZP.", "mag"),
    "photometry.zp.max_ps1_std": _pdoc("ZP Max PS1 Std", 0.05, "Max Pan-STARRS multi-epoch photometric scatter allowed for ZP stars.", "mag"),
    "photometry.zp.query_radius_arcmin": _pdoc("ZP Query Radius", None, "Catalog search radius around frame center (None = auto: 12' dense / 15' APASS).", "arcmin"),
    "photometry.zp.ref_mag_bright": _pdoc("ZP Bright Cut", None, "Brightest reference star magnitude accepted (None = auto: 15.0 / 12.0).", "mag"),
    "photometry.zp.ref_mag_faint": _pdoc("ZP Faint Cut", None, "Faintest reference star magnitude accepted (None = auto: 19.0 / 17.5).", "mag"),
    "photometry.zp.ref_mag_err_max": _pdoc("ZP Max Ref Err", None, "Max catalog magnitude uncertainty accepted (None = auto: 0.08 / 0.10).", "mag"),
    "photometry.zp.match_radius_as": _pdoc("ZP Match Radius", None, "Sky cross-match tolerance for ZP stars (None = auto: 2.0\" / 5.0\").", "arcsec"),
    "photometry.zp.vizier_row_limit": _pdoc("VizieR Row Limit", 5000, "Maximum catalog rows fetched per VizieR/MAST query.", "rows"),
    "photometry.zp.galaxy_excl_radius_arcsec": _pdoc("ZP Center Excl Radius", 0.0, "Exclude ZP stars within this radius of frame center (0 = disabled).", "arcsec"),
    "photometry.zp.edge_excl_margin_pixels": _pdoc("ZP Edge Margin", 50, "Hard margin from detector edges excluding ZP calibration stars.", "px"),
    "photometry.zp.use_gaia_filter": _pdoc("ZP Gaia Purity Filter", True, "Cross-match ZP stars to Gaia DR3 to reject binaries, blends, and variables."),
    "photometry.zp.min_ps1_npt": _pdoc("ZP Min PS1 Epochs", 3, "Minimum Pan-STARRS rMeanPSFMagNpt epochs for non-variability.", "epochs"),
    "photometry.zp.color_gr_min": _pdoc("Lupton Min (g-r)", 0.0, "Minimum (g-r) color for valid Lupton g,r,i -> R transformations.", "mag"),
    "photometry.zp.color_gr_max": _pdoc("Lupton Max (g-r)", 1.6, "Maximum (g-r) color for valid Lupton g,r,i -> R transformations.", "mag"),
    "photometry.zp.gaia_bprp_min": _pdoc("Gaia Min (BP-RP)", 0.3, "Minimum Gaia (BP-RP) color for Riello+2021 transformations.", "mag"),
    "photometry.zp.gaia_bprp_max": _pdoc("Gaia Max (BP-RP)", 1.8, "Maximum Gaia (BP-RP) color for Riello+2021 transformations.", "mag"),
    "photometry.zp.faint_fallback_mag": _pdoc("ZP Faint Fallback", 20.5, "Auto-extended faint limit when fewer than min_stars match.", "mag"),
    "photometry.zp.adaptive_chi": _pdoc("ZP Adaptive CHI", True, "Scale ZP max_chi to max(zp.max_chi, 1.5 * psf_median_chi) when PSF CHI is elevated."),
    "photometry.zp.enable_color_term": _pdoc("Enable Color Term", "auto", "Fit centered linear color term ZP = ZP_ref + C*(color - med): 'auto', True, or False."),
    "photometry.zp.zp_sys_floor": _pdoc("ZP Sys Floor", 0.001, "Minimum systematic ZP uncertainty floor added in quadrature.", "mag"),
    "photometry.zp.manual_reject_stars": _pdoc("Manual Reject ZP Stars", None, "List of star IDs to reject from ZP, 'skip' to accept without GUI, or None for interactive review."),
    # AutoPhOT 5b
    "autophot.subtract": _pdoc("Template Subtraction", False, "Enable SFFT host-galaxy template subtraction in AutoPhOT (Stage 5b)."),
    "autophot.catalog": _pdoc("AutoPhOT Catalog", "auto", "Reference catalog for AutoPhOT: 'auto', 'panstarrs', 'sdss', 'gaia', 'apass', or 'legacy'."),
    "autophot.detection_limit": _pdoc("Detection Limit", 3.0, "AutoPhOT S/N threshold for declaring a detection vs upper limit.", "sigma"),
    "autophot.template": _pdoc("Local Template", None, "Optional local reference FITS file or directory for AutoPhOT subtraction."),
    "autophot.fixed_coords": _pdoc("Fixed Target Coords", True, "Lock/tighten AutoPhOT PSF recentering (<= 0.4\") to prevent centroid walk onto host."),
    "autophot.cutout_arcmin": _pdoc("Cutout Size", 6.0, "Crop staged FITS around target before AutoPhOT subtraction (0 disables).", "arcmin"),
}


def get_param_doc(key: str) -> dict[str, Any]:
    """Return documentation dict {'label', 'units', 'default', 'description'} for a dotted config key."""
    if key in CONFIG_PARAM_DOCS:
        return CONFIG_PARAM_DOCS[key]
    return {
        "label": key.split(".")[-1].replace("_", " ").title(),
        "units": "",
        "default": None,
        "description": f"Configuration parameter '{key}'.",
    }


def format_param_tooltip(key: str) -> str:
    """Format a multi-line tooltip string for HoverToolTip / status bar display."""
    doc = get_param_doc(key)
    units_s = f" [{doc['units']}]" if doc.get("units") else ""
    return (
        f"{doc['label']} ({key}){units_s}\n"
        f"Default: {doc.get('default')!r}\n"
        f"{doc['description']}"
    )


def flatten_config_keys(
    cfg: Mapping[str, Any],
    prefix: str = "",
) -> list[tuple[str, Any]]:
    """Flatten nested run_config dicts into sorted-order (dotted_key, value) leaf pairs."""
    items: list[tuple[str, Any]] = []
    for k, v in cfg.items():
        dk = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping) and dk not in ("preproc.trim", "photometry.input_image"):
            items.extend(flatten_config_keys(v, prefix=dk))
        else:
            items.append((dk, v))
    return items


def set_dotted_config_key(cfg: dict[str, Any], key: str, value: Any) -> None:
    """Set a dotted key (e.g. 'photometry.zp.max_chi') inside a nested run_config dict."""
    parts = key.split(".")
    cur: dict[str, Any] = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value
