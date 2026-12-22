#!/usr/bin/env python3
"""Resilient FOV-scoped Astrometry.net index and ASTAP star database downloader.

Downloads star catalogs into `${XDG_DATA_HOME:-~/.local/share}/photpipe/`
(outside git repositories and container images). Supports `--dry-run`, `--force`,
`--astap-db none|d80|d50|d20`, `--skip-astrometry`, rootless `.zip`/`.tar.*`/`.deb`
extraction, SourceForge RSS fallback on 404, retries with exponential backoff,
HTML-response rejection, and per-component fault isolation.
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

USER_AGENT = "curl/8.0"
ASTAP_RSS_URL = "https://sourceforge.net/projects/astap-program/rss?path=/star_databases"
ASTAP_DB_EXTS = (".1476", ".290")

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

# Live-verified SourceForge ASTAP star database archives (d80 has .deb only for Linux; d50/d20 have .zip).
ASTAP_DB_URLS: dict[str, dict[str, str]] = {
    "d80": {
        "filename": "d80_star_database.deb",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d80_star_database.deb/download",
        "desc": "ASTAP D80 (80M stars, deep small-FOV e.g. 3.6m DOT / DFOT, ~1.13 GiB)",
    },
    "d50": {
        "filename": "d50_star_database.zip",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d50_star_database.zip/download",
        "desc": "ASTAP D50 (50M stars, balanced medium-FOV, ~859 MiB)",
    },
    "d20": {
        "filename": "d20_star_database.zip",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d20_star_database.zip/download",
        "desc": "ASTAP D20 (20M stars, fast wide-FOV, ~381 MiB)",
    },
}


def default_data_root() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "photpipe"


def select_astrometry_index_files(fov_arcmin: float) -> list[dict[str, Any]]:
    """Select Astrometry.net 4200-series index files matching a telescope FOV (arcmin)."""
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


def _looks_like_html(head_bytes: bytes, content_type: str = "") -> bool:
    if "text/html" in (content_type or "").lower():
        return True
    sample = head_bytes.lstrip()[:128].lower()
    return sample.startswith(b"<!doctype html") or sample.startswith(b"<html")


def download_file(
    url: str,
    dest: Path,
    timeout: int = 60,
    retries: int = 3,
    expect_fits: bool = False,
) -> Path:
    """Stream-download `url` to `dest` with retries, progress, HTML check, and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ct = resp.headers.get("Content-Type", "")
                total_str = resp.headers.get("Content-Length")
                total_bytes = int(total_str) if (total_str and total_str.isdigit()) else 0

                first_chunk = resp.read(262144)
                if not first_chunk:
                    raise RuntimeError(f"Empty response from {url}")
                if _looks_like_html(first_chunk, ct):
                    raise RuntimeError(
                        f"Expected binary archive/FITS from {url}, got HTML response (Content-Type={ct!r})."
                    )
                if expect_fits and not first_chunk.startswith(b"SIMPLE  ="):
                    raise RuntimeError(f"Downloaded file from {url} does not start with valid FITS header ('SIMPLE  =').")

                written = 0
                next_report_pct = 10
                next_report_mb = 25
                with tmp.open("wb") as fh:
                    fh.write(first_chunk)
                    written += len(first_chunk)
                    while True:
                        chunk = resp.read(262144)
                        if not chunk:
                            break
                        fh.write(chunk)
                        written += len(chunk)
                        if total_bytes > 0:
                            pct = int((written * 100) / total_bytes)
                            if pct >= next_report_pct:
                                print(
                                    f"    ... {dest.name}: {pct:3d}% ({written / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MiB)",
                                    flush=True,
                                )
                                next_report_pct = (pct // 10 + 1) * 10
                        else:
                            mb = int(written / (1024 * 1024))
                            if mb >= next_report_mb:
                                print(f"    ... {dest.name}: {mb} MiB downloaded", flush=True)
                                next_report_mb = mb + 25

            tmp.replace(dest)
            return dest
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            # Do not retry permanent 4xx errors like 404/410
            if exc.code in (400, 401, 403, 404, 410):
                raise
            last_exc = exc
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_exc = exc

        if attempt < retries:
            wait_s = 2 ** attempt
            print(f"    [retry {attempt}/{retries}] {last_exc} — retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def parse_astap_rss_for_db(rss_xml: str | bytes, db_key: str) -> tuple[str, str] | None:
    """Parse SourceForge ASTAP star_databases RSS XML and pick best Linux archive for `db_key`."""
    root = ET.fromstring(rss_xml)
    prefix = f"{db_key.lower()}_star_database"

    def _priority(fname: str) -> int | None:
        low = fname.lower()
        if not low.startswith(prefix):
            return None
        if low.endswith(".zip"):
            return 1
        if low.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar.bz2")):
            return 2
        if low.endswith(".deb"):
            return 3
        if low.endswith(".pkg.tar.zst"):
            return 4
        # Reject Windows/macOS installers (.exe, .dmg, .pkg)
        return None

    best: tuple[int, str, str] | None = None
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if not title or not link:
            continue
        fname = title.rsplit("/", 1)[-1]
        prio = _priority(fname)
        if prio is None:
            continue
        if best is None or prio < best[0]:
            best = (prio, fname, link)
    return (best[1], best[2]) if best is not None else None


def discover_astap_url_from_rss(db_key: str, timeout: int = 20) -> tuple[str, str] | None:
    """Query SourceForge RSS feed to discover live ASTAP archive URL for `db_key`."""
    req = urllib.request.Request(ASTAP_RSS_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    return parse_astap_rss_for_db(xml_bytes, db_key)


def _iter_ar_members(deb_path: Path):
    """Minimal pure-Python GNU `ar` archive reader yielding `(name, payload_bytes)`."""
    with deb_path.open("rb") as fh:
        magic = fh.read(8)
        if magic != b"!<arch>\n":
            raise ValueError(f"Not a valid GNU ar / .deb archive: {deb_path}")
        while True:
            hdr = fh.read(60)
            if not hdr:
                break
            if len(hdr) < 60:
                raise ValueError(f"Truncated ar header in {deb_path}")
            name = hdr[0:16].decode("ascii", errors="replace").strip().rstrip("/")
            size = int(hdr[48:58].decode("ascii", errors="replace").strip())
            data = fh.read(size)
            if size % 2 == 1:
                fh.read(1)  # ar pads odd-sized members to 2-byte boundary
            yield name, data


def _extract_deb_data_members(deb_path: Path, dest_dir: Path) -> int:
    """Extract `*.1476` and `*.290` files from a `.deb` archive rootlessly into `dest_dir`."""
    count = 0
    for name, payload in _iter_ar_members(deb_path):
        if not name.startswith("data.tar"):
            continue
        if name.endswith(".zst"):
            # Fallback to system tools for Zstandard-compressed .deb payloads
            with tempfile.TemporaryDirectory(prefix="photpipe_deb_zst_") as tmp_d:
                tmp_p = Path(tmp_d)
                if shutil.which("dpkg-deb"):
                    subprocess.run(["dpkg-deb", "-x", str(deb_path), str(tmp_p)], check=True)
                elif shutil.which("bsdtar"):
                    subprocess.run(["bsdtar", "-xf", str(deb_path), "-C", str(tmp_p)], check=True)
                    inner = next(tmp_p.glob("data.tar.*"), None)
                    if inner:
                        subprocess.run(["bsdtar", "-xf", str(inner), "-C", str(tmp_p)], check=True)
                elif shutil.which("tar"):
                    zst_file = tmp_p / name
                    zst_file.write_bytes(payload)
                    subprocess.run(["tar", "--zstd", "-xf", str(zst_file), "-C", str(tmp_p)], check=True)
                else:
                    raise RuntimeError("Cannot extract data.tar.zst: install dpkg-deb, bsdtar, or zstd-enabled tar.")
                for fp in tmp_p.rglob("*"):
                    if fp.is_file() and fp.suffix.lower() in ASTAP_DB_EXTS:
                        shutil.copy2(fp, dest_dir / fp.name)
                        count += 1
            return count

        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if Path(base).suffix.lower() in ASTAP_DB_EXTS:
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        (dest_dir / base).write_bytes(src_f.read())
                        count += 1
        return count
    raise ValueError(f"No data.tar.* member found inside .deb archive: {deb_path}")


def extract_astap_archive(archive_path: Path, dest_dir: Path) -> int:
    """Extract ASTAP `*.1476` / `*.290` star DB files from `.zip`, `.tar.*`, or `.deb` into `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    low = archive_path.name.lower()
    extracted = 0

    if low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = Path(info.filename).name
                if Path(base).suffix.lower() in ASTAP_DB_EXTS:
                    with zf.open(info, "r") as src_f, (dest_dir / base).open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    extracted += 1
    elif low.endswith(".deb"):
        extracted = _extract_deb_data_members(archive_path, dest_dir)
    elif low.endswith((".tar.gz", ".tgz", ".tar.xz", ".tar.bz2", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if Path(base).suffix.lower() in ASTAP_DB_EXTS:
                    src_f = tf.extractfile(member)
                    if src_f is not None:
                        (dest_dir / base).write_bytes(src_f.read())
                        extracted += 1
    else:
        raise ValueError(f"Unsupported ASTAP archive format: {archive_path.name}")

    if extracted == 0:
        raise RuntimeError(
            f"Archive {archive_path.name} extracted cleanly but contained 0 ASTAP star DB files ({', '.join(ASTAP_DB_EXTS)})."
        )
    return extracted


def _count_existing_astap_files(dest_dir: Path, db_key: str) -> int:
    if not dest_dir.is_dir():
        return 0
    prefix = f"{db_key.lower()}_"
    return sum(
        1
        for ext in ASTAP_DB_EXTS
        for p in dest_dir.glob(f"*{ext}")
        if p.name.lower().startswith(prefix) and p.stat().st_size > 0
    )


def run_download(
    fov_arcmin: float | None = None,
    astap_db: str | None = None,
    data_dir: Path | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_astrometry: bool = False,
) -> dict[str, Any]:
    default_root = default_data_root().expanduser().resolve()
    root = (data_dir or default_root).expanduser().resolve()
    custom_data_dir = root != default_root

    astap_key = None if (astap_db is None or astap_db.lower().strip() == "none") else astap_db.lower().strip()
    do_astrometry = (fov_arcmin is not None) and (not skip_astrometry)

    plan: dict[str, Any] = {
        "data_root": str(root),
        "dry_run": dry_run,
        "astap": None,
        "astrometry": None,
        "errors": [],
    }

    # ── 1. ASTAP Star Database ─────────────────────────────────────────────
    if astap_key:
        if astap_key not in ASTAP_DB_URLS:
            raise ValueError(f"Unsupported --astap-db '{astap_db}'. Choose from: none, {', '.join(sorted(ASTAP_DB_URLS))}")
        meta = ASTAP_DB_URLS[astap_key]
        dest_dir = root / "astap"
        plan["astap"] = {
            "db": astap_key,
            "dest_dir": str(dest_dir),
            "filename": meta["filename"],
            "url": meta["url"],
            "desc": meta["desc"],
            "status": "planned",
        }
        print(f"[ASTAP] {meta['desc']}")
        print(f"  URL  : {meta['url']}")
        print(f"  Dest : {dest_dir}")

        if not dry_run:
            existing_cnt = _count_existing_astap_files(dest_dir, astap_key)
            if existing_cnt > 0 and not force:
                print(f"  Skip : {existing_cnt} {astap_key.upper()} file(s) already present in {dest_dir} (pass --force to re-download).")
                plan["astap"]["status"] = "skipped_existing"
            else:
                try:
                    fname = meta["filename"]
                    url = meta["url"]
                    archive_path = dest_dir / fname
                    try:
                        download_file(url, archive_path)
                    except urllib.error.HTTPError as exc:
                        if exc.code in (404, 410):
                            print(f"  [WARN] Pinned URL returned HTTP {exc.code}; querying SourceForge RSS for live {astap_key.upper()} archive...")
                            found = discover_astap_url_from_rss(astap_key)
                            if found is None:
                                raise RuntimeError(f"No Linux {astap_key.upper()} archive found in SourceForge RSS feed.") from exc
                            fname, url = found
                            print(f"  Discovered live archive: {fname} -> {url}")
                            archive_path = dest_dir / fname
                            download_file(url, archive_path)
                        else:
                            raise
                    n_files = extract_astap_archive(archive_path, dest_dir)
                    archive_path.unlink(missing_ok=True)
                    print(f"  Done : extracted {n_files} star DB file(s) into {dest_dir}")
                    plan["astap"]["status"] = "ok"
                    plan["astap"]["extracted_files"] = n_files
                except Exception as exc:
                    msg = f"ASTAP ({astap_key}) failed: {exc}"
                    print(f"  [ERROR] {msg}", file=sys.stderr)
                    print(
                        f"  Manual fallback: browse https://sourceforge.net/projects/astap-program/files/star_databases/ "
                        f"and unpack *.1476/*.290 into {dest_dir}",
                        file=sys.stderr,
                    )
                    plan["astap"]["status"] = "failed"
                    plan["astap"]["error"] = str(exc)
                    plan["errors"].append(msg)

    # ── 2. Astrometry.net FOV-scoped Index Files ───────────────────────────
    if do_astrometry:
        assert fov_arcmin is not None
        items = select_astrometry_index_files(fov_arcmin)
        dest_dir = root / "astrometry_indices"
        series_list = sorted({it["series"] for it in items})
        plan["astrometry"] = {
            "fov_arcmin": fov_arcmin,
            "dest_dir": str(dest_dir),
            "series": series_list,
            "file_count": len(items),
            "files": [it["filename"] for it in items],
            "status": "planned",
        }
        print(f"[Astrometry.net] FOV={fov_arcmin:.2f}' -> series {series_list} ({len(items)} file(s))")
        print(f"  Dest : {dest_dir}")
        if dry_run:
            preview = ", ".join(it["filename"] for it in items[:6]) + (" ..." if len(items) > 6 else "")
            print(f"  Plan : {preview}")
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            downloaded = 0
            skipped = 0
            failed_files: list[str] = []
            for idx, it in enumerate(items, 1):
                out_f = dest_dir / it["filename"]
                if out_f.is_file() and out_f.stat().st_size > 0 and not force:
                    skipped += 1
                    continue
                print(f"  [{idx}/{len(items)}] Downloading {it['filename']} ...")
                try:
                    download_file(it["url"], out_f, expect_fits=True)
                    downloaded += 1
                except Exception as exc:
                    print(f"    [ERROR] Failed {it['filename']}: {exc}", file=sys.stderr)
                    failed_files.append(it["filename"])
            if failed_files:
                msg = f"Astrometry.net failed {len(failed_files)}/{len(items)} file(s): {', '.join(failed_files[:5])}"
                print(f"  [ERROR] {msg}", file=sys.stderr)
                print(f"  Manual fallback: download from {ASTROMETRY_4200_BASE_URL}/ into {dest_dir}", file=sys.stderr)
                plan["astrometry"]["status"] = "failed"
                plan["astrometry"]["failed_files"] = failed_files
                plan["errors"].append(msg)
            else:
                print(f"  Done : {downloaded} downloaded, {skipped} already present in {dest_dir}")
                plan["astrometry"]["status"] = "ok"

    if not astap_key and not do_astrometry:
        print("Nothing requested. Pass --astap-db d80|d50|d20 and/or --fov-arcmin <float>.")

    if custom_data_dir and (astap_key or do_astrometry):
        print("\nCustom --data-dir used. Register it in ~/.config/photpipe/machine.yaml or export:")
        if astap_key:
            print(f"  export PHOTPIPE_ASTAP_DB_DIR=\"{root / 'astap'}\"")
        if do_astrometry:
            print(f"  export PHOTPIPE_ASTROMETRY_INDEX_DIR=\"{root / 'astrometry_indices'}\"")

    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download ASTAP star DB and/or FOV-scoped Astrometry.net indices."
    )
    parser.add_argument(
        "--astap-db",
        choices=["none", "d20", "d50", "d80"],
        default=None,
        help="ASTAP star database to install (use 'none' to skip ASTAP)",
    )
    parser.add_argument(
        "--fov-arcmin",
        type=float,
        default=None,
        help="Telescope narrowest FOV in arcminutes (e.g. 6.5 for DOT 4K, 15.2 for ADFOSC)",
    )
    parser.add_argument(
        "--skip-astrometry",
        action="store_true",
        help="Skip Astrometry.net index downloads even if --fov-arcmin is provided",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Target data directory (default: ~/.local/share/photpipe)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without fetching files",
    )
    args = parser.parse_args(argv)
    plan = run_download(
        fov_arcmin=args.fov_arcmin,
        astap_db=args.astap_db,
        data_dir=args.data_dir,
        dry_run=args.dry_run,
        force=args.force,
        skip_astrometry=args.skip_astrometry,
    )
    return 1 if plan["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
