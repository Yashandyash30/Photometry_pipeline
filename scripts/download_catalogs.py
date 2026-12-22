#!/usr/bin/env python3
"""FOV-scoped Astrometry.net index and ASTAP star database downloader.

Downloads star catalogs into `${XDG_DATA_HOME:-~/.local/share}/photpipe/`
(outside git repositories and container images). Supports `--dry-run` for
planning and unit testing without network transfers.
"""

from __future__ import annotations

import argparse
import os
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

# Astrometry.net 4200-series (2MASS) quad scale ranges in arcminutes (approx).
# Source: http://data.astrometry.net/4200/
ASTROMETRY_4200_BASE_URL = "http://data.astrometry.net/4200"
ASTROMETRY_4200_SCALES: list[tuple[int, float, float, int]] = [
    # (series_num, min_arcmin, max_arcmin, n_healpix_files)
    (4202, 2.8, 4.0, 48),
    (4203, 4.0, 5.6, 48),
    (4204, 5.6, 8.0, 48),
    (4205, 8.0, 11.0, 12),
    (4206, 11.0, 16.0, 12),
    (4207, 16.0, 22.0, 12),
    (4208, 22.0, 30.0, 1),
    (4209, 30.0, 42.0, 1),
    (4210, 42.0, 60.0, 1),
]

ASTAP_DB_URLS: dict[str, dict[str, str]] = {
    "d80": {
        "filename": "d80_star_database.tar.gz",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d80_star_database.tar.gz/download",
        "desc": "ASTAP D80 (80M stars, deep small-FOV e.g. 3.6m DOT / DFOT, ~1.0 GB)",
    },
    "d50": {
        "filename": "d50_star_database.tar.gz",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d50_star_database.tar.gz/download",
        "desc": "ASTAP D50 (50M stars, balanced medium-FOV, ~500 MB)",
    },
    "d20": {
        "filename": "d20_star_database.tar.gz",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d20_star_database.tar.gz/download",
        "desc": "ASTAP D20 (20M stars, fast wide-FOV, ~250 MB)",
    },
}


def default_data_root() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "photpipe"


def select_astrometry_index_files(fov_arcmin: float) -> list[dict[str, Any]]:
    """Select Astrometry.net 4200-series index files matching a telescope FOV (arcmin).

    Astrometry.net recommends indices whose quad scales span roughly 10% to 100%
    of the narrowest image dimension (with a slight margin around `0.15 * fov` to `1.1 * fov`).
    """
    if fov_arcmin <= 0:
        raise ValueError("fov_arcmin must be positive")
    lo = max(2.8, 0.15 * fov_arcmin)
    hi = max(lo * 1.6, 1.05 * fov_arcmin)

    selected_series: list[tuple[int, float, float, int]] = []
    for entry in ASTROMETRY_4200_SCALES:
        _, s_lo, s_hi, _ = entry
        if s_hi >= lo and s_lo <= hi:
            selected_series.append(entry)

    if not selected_series:
        # Clamp to closest boundary series
        selected_series = [ASTROMETRY_4200_SCALES[0] if fov_arcmin < 4.0 else ASTROMETRY_4200_SCALES[-1]]

    files: list[dict[str, Any]] = []
    for series, s_lo, s_hi, n_hp in selected_series:
        if n_hp == 1:
            fname = f"index-{series}.fits"
            files.append({
                "series": series,
                "filename": fname,
                "url": f"{ASTROMETRY_4200_BASE_URL}/{fname}",
                "scale_arcmin": (s_lo, s_hi),
            })
        else:
            for idx in range(n_hp):
                fname = f"index-{series}-{idx:02d}.fits"
                files.append({
                    "series": series,
                    "filename": fname,
                    "url": f"{ASTROMETRY_4200_BASE_URL}/{fname}",
                    "scale_arcmin": (s_lo, s_hi),
                })
    return files


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def run_download(
    fov_arcmin: float | None = None,
    astap_db: str | None = None,
    data_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = (data_dir or default_data_root()).expanduser().resolve()
    plan: dict[str, Any] = {"data_root": str(root), "dry_run": dry_run, "astap": None, "astrometry": None}

    if astap_db:
        key = astap_db.lower().strip()
        if key not in ASTAP_DB_URLS:
            raise ValueError(f"Unsupported --astap-db '{astap_db}'. Choose from: {', '.join(ASTAP_DB_URLS)}")
        meta = ASTAP_DB_URLS[key]
        dest_dir = root / "astap"
        archive_path = dest_dir / meta["filename"]
        plan["astap"] = {"db": key, "dest_dir": str(dest_dir), "url": meta["url"], "desc": meta["desc"]}
        print(f"[ASTAP] {meta['desc']}")
        print(f"  URL  : {meta['url']}")
        print(f"  Dest : {dest_dir}")
        if not dry_run:
            _download_file(meta["url"], archive_path)
            with tarfile.open(archive_path, "r:gz") as tf:
                tf.extractall(dest_dir)
            archive_path.unlink(missing_ok=True)
            print(f"  Done : extracted into {dest_dir}")

    if fov_arcmin is not None:
        items = select_astrometry_index_files(fov_arcmin)
        dest_dir = root / "astrometry_indices"
        series_list = sorted({it["series"] for it in items})
        plan["astrometry"] = {
            "fov_arcmin": fov_arcmin,
            "dest_dir": str(dest_dir),
            "series": series_list,
            "file_count": len(items),
            "files": [it["filename"] for it in items],
        }
        print(f"[Astrometry.net] FOV={fov_arcmin:.2f}' -> series {series_list} ({len(items)} file(s))")
        print(f"  Dest : {dest_dir}")
        if dry_run:
            preview = ", ".join(it["filename"] for it in items[:6]) + (" ..." if len(items) > 6 else "")
            print(f"  Plan : {preview}")
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            for idx, it in enumerate(items, 1):
                out_f = dest_dir / it["filename"]
                if out_f.is_file():
                    continue
                print(f"  [{idx}/{len(items)}] Downloading {it['filename']} ...")
                _download_file(it["url"], out_f)
            print(f"  Done : {len(items)} index file(s) ready in {dest_dir}")

    if not astap_db and fov_arcmin is None:
        print("Nothing requested. Pass --astap-db d80|d50|d20 and/or --fov-arcmin <float>.")
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download ASTAP star DB and/or FOV-scoped Astrometry.net indices.")
    parser.add_argument("--astap-db", choices=sorted(ASTAP_DB_URLS.keys()), help="ASTAP star database to install")
    parser.add_argument("--fov-arcmin", type=float, help="Telescope narrowest FOV in arcminutes (e.g. 6.5 for DOT 4K, 15.2 for ADFOSC)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Target data directory (default: ~/.local/share/photpipe)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without fetching files")
    args = parser.parse_args(argv)
    run_download(fov_arcmin=args.fov_arcmin, astap_db=args.astap_db, data_dir=args.data_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
