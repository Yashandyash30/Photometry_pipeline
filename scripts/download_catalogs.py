#!/usr/bin/env python3
"""Resilient FOV-scoped Astrometry.net index and ASTAP star database downloader.

Supports:
- `--profile minimal|full|astrometry-only` (plus backward-compatible `--astap-db` & `--fov-arcmin`)
- True HTTP Range (`206 Partial Content`) resume on drops, timeouts, and `Ctrl+C` (exit 130)
- Short-read / truncation detection before archive extraction or rename
- Read-only `--status` progress inspection (per-series counts + leftover `.part` files)
- Rootless `.zip`, `.tar.*`, and `.deb` (pure-Python GNU `ar`) extraction
- SourceForge RSS fallback on 404, HTML-response rejection, FITS header validation,
  idempotent skipping, and per-component fault isolation.
"""

from __future__ import annotations

import argparse
import io
import os
import re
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

# Astrometry.net 4200-series (2MASS) official quad scale ranges in arcminutes & HEAD-verified layouts.
# 4201-4204: 48 HEALPix tiles; 4205-4207: 12 HEALPix tiles; 4208-4210: 1 all-sky file.
ASTROMETRY_4200_BASE_URL = "http://data.astrometry.net/4200"
ASTROMETRY_4200_SCALES: list[tuple[int, float, float, int, float]] = [
    # (series_num, min_arcmin, max_arcmin, n_healpix_files, approx_gib)
    (4201, 2.8, 4.0, 48, 8.4),
    (4202, 4.0, 5.6, 48, 4.8),
    (4203, 5.6, 8.0, 48, 2.5),
    (4204, 8.0, 11.0, 48, 1.3),
    (4205, 11.0, 16.0, 12, 0.65),
    (4206, 16.0, 22.0, 12, 0.31),
    (4207, 22.0, 30.0, 12, 0.15),
    (4208, 30.0, 42.0, 1, 0.08),
    (4209, 42.0, 60.0, 1, 0.04),
    (4210, 60.0, 85.0, 1, 0.02),
]

# Live-verified SourceForge ASTAP star database archives.
ASTAP_DB_URLS: dict[str, dict[str, Any]] = {
    "d80": {
        "filename": "d80_star_database.deb",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d80_star_database.deb/download",
        "size_gib": 1.13,
        "desc": "ASTAP D80 (80M stars, deep small-FOV e.g. 3.6m DOT / DFOT, ~1.13 GiB)",
    },
    "d50": {
        "filename": "d50_star_database.zip",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d50_star_database.zip/download",
        "size_gib": 0.84,
        "desc": "ASTAP D50 (50M stars, balanced medium-FOV, ~859 MiB)",
    },
    "d20": {
        "filename": "d20_star_database.zip",
        "url": "https://sourceforge.net/projects/astap-program/files/star_databases/d20_star_database.zip/download",
        "size_gib": 0.37,
        "desc": "ASTAP D20 (20M stars, fast wide-FOV, ~381 MiB)",
    },
}

_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")
_CONTENT_RANGE_UNSAT_RE = re.compile(r"bytes\s+\*/(\d+)")


def default_data_root() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "photpipe"


def select_astrometry_index_files(
    fov_arcmin: float,
    include_wide: bool = False,
) -> list[dict[str, Any]]:
    """Select Astrometry.net 4200-series index files matching a telescope FOV (arcmin).

    When `include_wide=True` (used by `--profile full`), also includes all wider-field
    series up through `4210` (`4206`–`4210`, ~0.60 GiB total) while keeping `4201`
    gated strictly to narrow fields (`fov_arcmin <= 8.0`).
    """
    if fov_arcmin <= 0:
        raise ValueError("fov_arcmin must be positive")
    # Include 4201 (2.8-4.0', ~8.4 GiB) only for narrow fields (<= 8' FOV, e.g. 3.6m DOT 4K 6.8'),
    # while excluding it for wider fields (> 8') so users do not download extra GiB unnecessarily.
    min_quad = 2.8 if fov_arcmin <= 8.0 else 4.01
    lo = max(min_quad, 0.15 * fov_arcmin)
    hi = max(lo * 1.6, 1.25 * fov_arcmin)

    selected_series: list[tuple[int, float, float, int, float]] = []
    for entry in ASTROMETRY_4200_SCALES:
        _, s_lo, s_hi, _, _ = entry
        if s_hi >= lo and s_lo <= hi:
            selected_series.append(entry)

    if not selected_series:
        selected_series = [ASTROMETRY_4200_SCALES[0] if fov_arcmin < 4.0 else ASTROMETRY_4200_SCALES[-1]]

    if include_wide:
        max_sel = max(e[0] for e in selected_series)
        for entry in ASTROMETRY_4200_SCALES:
            if entry[0] > max_sel:
                selected_series.append(entry)

    files: list[dict[str, Any]] = []
    for series, s_lo, s_hi, n_hp, approx_gib in selected_series:
        if n_hp == 1:
            fname = f"index-{series}.fits"
            files.append({
                "series": series,
                "filename": fname,
                "url": f"{ASTROMETRY_4200_BASE_URL}/{fname}",
                "scale_arcmin": (s_lo, s_hi),
                "series_gib": approx_gib,
            })
        else:
            for idx in range(n_hp):
                fname = f"index-{series}-{idx:02d}.fits"
                files.append({
                    "series": series,
                    "filename": fname,
                    "url": f"{ASTROMETRY_4200_BASE_URL}/{fname}",
                    "scale_arcmin": (s_lo, s_hi),
                    "series_gib": approx_gib,
                })
    return files


def _estimate_series_gib(series_list: list[int]) -> float:
    by_s = {s: gib for s, _, _, _, gib in ASTROMETRY_4200_SCALES}
    return round(sum(by_s.get(s, 0.0) for s in sorted(set(series_list))), 2)


def _is_valid_fits_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 9:
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(9) == b"SIMPLE  ="
    except Exception:
        return False


def _looks_like_html(head_bytes: bytes, content_type: str = "") -> bool:
    if "text/html" in (content_type or "").lower():
        return True
    sample = head_bytes.lstrip()[:128].lower()
    return sample.startswith(b"<!doctype html") or sample.startswith(b"<html")


def _parse_content_range(header_val: str) -> tuple[int, int, int | None] | None:
    m = _CONTENT_RANGE_RE.match((header_val or "").strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = int(m.group(3)) if m.group(3).isdigit() else None
    return start, end, total


def download_file(
    url: str,
    dest: Path,
    timeout: int = 60,
    retries: int = 5,
    expect_fits: bool = False,
    force: bool = False,
) -> Path:
    """Stream-download `url` to `dest` with HTTP Range resume, truncation guard, and retries.

    Preserves `<dest>.part` across network drops, timeouts, and `KeyboardInterrupt` so
    re-running resumes from the exact byte offset rather than starting over.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if force and tmp.exists():
        tmp.unlink(missing_ok=True)

    last_exc: Exception | None = None
    retried_416 = False

    for attempt in range(1, retries + 1):
        offset = tmp.stat().st_size if tmp.is_file() else 0
        headers = {"User-Agent": USER_AGENT}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", None) or resp.getcode() or 200
                ct = resp.headers.get("Content-Type", "")
                cl_str = resp.headers.get("Content-Length")
                content_len = int(cl_str) if (cl_str and cl_str.isdigit()) else 0
                cr_raw = resp.headers.get("Content-Range", "")

                if offset > 0 and status == 206:
                    parsed_cr = _parse_content_range(cr_raw)
                    if parsed_cr is None or parsed_cr[0] != offset:
                        raise RuntimeError(
                            f"Invalid Content-Range ({cr_raw!r}) for requested offset {offset}"
                        )
                    _, _, cr_total = parsed_cr
                    expected_total = cr_total if cr_total is not None else (offset + content_len if content_len > 0 else 0)
                    file_mode = "ab"
                    written = offset
                    print(
                        f"    Resuming {dest.name} from {offset / (1024 * 1024):.1f} MiB"
                        + (f" / {expected_total / (1024 * 1024):.1f} MiB" if expected_total else ""),
                        flush=True,
                    )
                else:
                    if offset > 0 and status == 200:
                        print(f"    Server ignored Range header for {dest.name} (HTTP 200); restarting from 0.", flush=True)
                    file_mode = "wb"
                    written = 0
                    expected_total = content_len

                first_chunk = resp.read(262144)
                if not first_chunk:
                    if expected_total > 0 and written == expected_total:
                        pass
                    else:
                        raise RuntimeError(f"Empty response from {url}")
                else:
                    if written == 0 and _looks_like_html(first_chunk, ct):
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"Expected binary archive/FITS from {url}, got HTML response (Content-Type={ct!r})."
                        )
                    if written == 0 and expect_fits and not first_chunk.startswith(b"SIMPLE  ="):
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(
                            f"Downloaded file from {url} does not start with valid FITS header ('SIMPLE  =')."
                        )

                    next_report_pct = ((int((written * 100) / expected_total) // 10) + 1) * 10 if expected_total > 0 else 10
                    next_report_mb = int(written / (1024 * 1024)) + 25
                    with tmp.open(file_mode) as fh:
                        try:
                            fh.write(first_chunk)
                            written += len(first_chunk)
                            while True:
                                chunk = resp.read(262144)
                                if not chunk:
                                    break
                                fh.write(chunk)
                                written += len(chunk)
                                if expected_total > 0:
                                    pct = int((written * 100) / expected_total)
                                    if pct >= next_report_pct:
                                        print(
                                            f"    ... {dest.name}: {pct:3d}% ({written / (1024 * 1024):.1f} / {expected_total / (1024 * 1024):.1f} MiB)",
                                            flush=True,
                                        )
                                        next_report_pct = (pct // 10 + 1) * 10
                                else:
                                    mb = int(written / (1024 * 1024))
                                    if mb >= next_report_mb:
                                        print(f"    ... {dest.name}: {mb} MiB downloaded", flush=True)
                                        next_report_mb = mb + 25
                        except KeyboardInterrupt:
                            fh.flush()
                            raise

            # Verify completeness before promoting .part -> final file
            if expected_total > 0 and written != expected_total:
                raise RuntimeError(
                    f"Short read on {dest.name}: received {written} of {expected_total} bytes (keeping .part for resume)"
                )
            if expect_fits and not _is_valid_fits_file(tmp):
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Completed file {dest.name} failed FITS 'SIMPLE  =' header check.")

            tmp.replace(dest)
            return dest

        except KeyboardInterrupt:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset > 0:
                cr_err = exc.headers.get("Content-Range", "") if exc.headers else ""
                m_unsat = _CONTENT_RANGE_UNSAT_RE.match(cr_err.strip())
                if m_unsat and int(m_unsat.group(1)) == offset:
                    if not expect_fits or _is_valid_fits_file(tmp):
                        tmp.replace(dest)
                        return dest
                if not retried_416:
                    retried_416 = True
                    tmp.unlink(missing_ok=True)
                    print(f"    HTTP 416 for {dest.name}; clearing stale .part and retrying from byte 0.", flush=True)
                    continue
            if exc.code in (400, 401, 403, 404, 410):
                raise
            last_exc = exc
        except Exception as exc:
            # Keep .part intact for Range resume unless it was explicitly deleted (HTML/bad FITS)
            last_exc = exc

        if attempt < retries:
            wait_s = min(16, 2 ** attempt)
            print(f"    [retry {attempt}/{retries}] {last_exc} — resuming in {wait_s}s...", flush=True)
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
            if len(data) != size:
                raise ValueError(f"Truncated ar member '{name}' in {deb_path} ({len(data)}/{size} bytes)")
            if size % 2 == 1:
                fh.read(1)
            yield name, data


def _extract_deb_data_members(deb_path: Path, dest_dir: Path) -> int:
    """Extract `*.1476` and `*.290` files from a `.deb` archive rootlessly into `dest_dir`."""
    count = 0
    for name, payload in _iter_ar_members(deb_path):
        if not name.startswith("data.tar"):
            continue
        if name.endswith(".zst"):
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


def _count_existing_astap_files(dest_dir: Path, db_key: str | None = None) -> int:
    if not dest_dir.is_dir():
        return 0
    prefix = f"{db_key.lower()}_" if db_key else None
    return sum(
        1
        for ext in ASTAP_DB_EXTS
        for p in dest_dir.glob(f"*{ext}")
        if (prefix is None or p.name.lower().startswith(prefix)) and p.stat().st_size > 0
    )


def inspect_catalog_status(
    data_dir: Path | None = None,
    fov_arcmin: float | None = None,
    include_wide: bool = False,
) -> dict[str, Any]:
    """Read-only status inspection of installed and partial catalog downloads."""
    root = (data_dir or default_data_root()).expanduser().resolve()
    astap_dir = root / "astap"
    idx_dir = root / "astrometry_indices"

    astap_files = [
        p for ext in ASTAP_DB_EXTS for p in (astap_dir.glob(f"*{ext}") if astap_dir.is_dir() else [])
        if p.stat().st_size > 0
    ]
    astap_tags = sorted({p.name.split("_", 1)[0].upper() for p in astap_files if "_" in p.name})
    astap_parts = [
        {"name": p.name, "bytes": p.stat().st_size}
        for p in sorted(astap_dir.glob("*.part"))
    ] if astap_dir.is_dir() else []

    all_fits = sorted(idx_dir.glob("index-*.fits")) if idx_dir.is_dir() else []
    valid_fits = [p for p in all_fits if _is_valid_fits_file(p)]
    idx_parts = [
        {"name": p.name, "bytes": p.stat().st_size}
        for p in sorted(idx_dir.glob("*.part"))
    ] if idx_dir.is_dir() else []

    by_series: dict[int, dict[str, int]] = {}
    scale_totals = {s: n_hp for s, _, _, n_hp, _ in ASTROMETRY_4200_SCALES}
    for p in valid_fits:
        m = re.match(r"index-(\d{4})(?:-\d{2})?\.fits$", p.name)
        if m:
            s_num = int(m.group(1))
            entry = by_series.setdefault(s_num, {"done": 0, "total": scale_totals.get(s_num, 0)})
            entry["done"] += 1

    fov_info: dict[str, Any] | None = None
    if fov_arcmin is not None:
        items = select_astrometry_index_files(fov_arcmin, include_wide=include_wide)
        done_names = {p.name for p in valid_fits}
        part_names = {p["name"][:-5] for p in idx_parts if p["name"].endswith(".part")}
        for it in items:
            s_num = it["series"]
            by_series.setdefault(s_num, {"done": 0, "total": scale_totals.get(s_num, 0)})
        done_cnt = sum(1 for it in items if it["filename"] in done_names)
        part_cnt = sum(1 for it in items if it["filename"] in part_names and it["filename"] not in done_names)
        rem_cnt = len(items) - done_cnt
        fov_info = {
            "fov_arcmin": fov_arcmin,
            "total": len(items),
            "done": done_cnt,
            "partial": part_cnt,
            "remaining": rem_cnt,
        }

    return {
        "data_root": str(root),
        "astap": {
            "dir": str(astap_dir),
            "count": len(astap_files),
            "tags": astap_tags,
            "parts": astap_parts,
        },
        "astrometry": {
            "dir": str(idx_dir),
            "valid_count": len(valid_fits),
            "parts": idx_parts,
            "by_series": dict(sorted(by_series.items())),
            "fov": fov_info,
        },
    }


def print_catalog_status(status: Mapping[str, Any], script_path: Path | None = None) -> None:
    """Print human-readable catalog download status and resume hints."""
    sp = str(script_path) if script_path else "scripts/download_catalogs.py"
    ap = status["astap"]
    an = status["astrometry"]
    print(f"Catalog data root: {status['data_root']}")
    tags_s = ", ".join(ap["tags"]) if ap["tags"] else "none"
    print(f"  ASTAP ({ap['dir']}): {ap['count']} star DB file(s) [{tags_s}]")
    for pt in ap["parts"]:
        print(f"    partial: {pt['name']} ({pt['bytes'] / (1024 * 1024):.1f} MiB saved)")

    print(f"  Astrometry.net ({an['dir']}): {an['valid_count']} valid index-*.fits file(s)")
    if an["by_series"]:
        parts_str = ", ".join(f"{s}: {v['done']}/{v['total']}" for s, v in an["by_series"].items())
        print(f"    series : {parts_str}")
    if an["parts"]:
        print(f"    partial: {len(an['parts'])} .part file(s) ready to resume")

    if an["fov"] is not None:
        fi = an["fov"]
        print(
            f"    FOV={fi['fov_arcmin']:.1f}' target: {fi['done']}/{fi['total']} complete, "
            f"{fi['partial']} partial, {fi['remaining']} remaining"
        )
        if fi["remaining"] > 0:
            print(f"  Resume command: python {sp} --profile astrometry-only --fov-arcmin {fi['fov_arcmin']:g}")
    elif ap["parts"] or ap["count"] == 0:
        print(f"  Resume ASTAP  : python {sp} --profile minimal --astap-db d80")


def _resolve_profile_inputs(
    profile: str | None,
    astap_db: str | None,
    fov_arcmin: float | None,
    skip_astrometry: bool,
) -> tuple[str | None, float | None]:
    """Resolve effective `(astap_key, effective_fov)` from `--profile` + legacy flags."""
    if profile == "minimal":
        eff_astap = "d80" if astap_db is None else (None if astap_db == "none" else astap_db)
        return eff_astap, None
    if profile == "full":
        eff_astap = "d80" if astap_db is None else (None if astap_db == "none" else astap_db)
        eff_fov = 10.0 if fov_arcmin is None else fov_arcmin
        return eff_astap, (None if skip_astrometry else eff_fov)
    if profile == "astrometry-only":
        eff_fov = 10.0 if fov_arcmin is None else fov_arcmin
        return None, (None if skip_astrometry else eff_fov)

    eff_astap = None if (astap_db is None or astap_db.lower().strip() == "none") else astap_db.lower().strip()
    eff_fov = None if skip_astrometry else fov_arcmin
    return eff_astap, eff_fov


def _format_resume_cmd(
    profile: str | None,
    astap_key: str | None,
    fov_arcmin: float | None,
    data_dir: Path | None,
) -> str:
    parts = ["python", str(Path(__file__).resolve())]
    if profile:
        parts += ["--profile", profile]
    if astap_key:
        parts += ["--astap-db", astap_key]
    elif not profile:
        parts += ["--astap-db", "none"]
    if fov_arcmin is not None:
        parts += ["--fov-arcmin", f"{fov_arcmin:g}"]
    if data_dir is not None:
        parts += ["--data-dir", str(data_dir)]
    return " ".join(parts)


def run_download(
    fov_arcmin: float | None = None,
    astap_db: str | None = None,
    data_dir: Path | None = None,
    dry_run: bool = False,
    force: bool = False,
    skip_astrometry: bool = False,
    profile: str | None = None,
) -> dict[str, Any]:
    default_root = default_data_root().expanduser().resolve()
    root = (data_dir or default_root).expanduser().resolve()
    custom_data_dir = root != default_root

    astap_key, eff_fov = _resolve_profile_inputs(profile, astap_db, fov_arcmin, skip_astrometry)
    do_astrometry = eff_fov is not None

    plan: dict[str, Any] = {
        "profile": profile or "custom",
        "data_root": str(root),
        "dry_run": dry_run,
        "astap": None,
        "astrometry": None,
        "errors": [],
    }

    if profile:
        print(f"Profile: {profile}")

    # ── 1. ASTAP Star Database ─────────────────────────────────────────────
    if astap_key:
        if astap_key not in ASTAP_DB_URLS:
            raise ValueError(f"Unsupported --astap-db '{astap_db}'. Choose from: none, {', '.join(sorted(ASTAP_DB_URLS))}")
        meta = ASTAP_DB_URLS[astap_key]
        dest_dir = root / "astap"
        existing_cnt = _count_existing_astap_files(dest_dir, astap_key)
        part_path = dest_dir / f"{meta['filename']}.part"
        part_bytes = part_path.stat().st_size if part_path.is_file() else 0

        plan["astap"] = {
            "db": astap_key,
            "dest_dir": str(dest_dir),
            "filename": meta["filename"],
            "url": meta["url"],
            "size_gib": meta["size_gib"],
            "desc": meta["desc"],
            "existing_files": existing_cnt,
            "partial_bytes": part_bytes,
            "status": "planned",
        }
        print(f"[ASTAP] {meta['desc']}")
        print(f"  URL  : {meta['url']}")
        print(f"  Dest : {dest_dir}")
        if dry_run:
            if existing_cnt > 0 and not force:
                print(f"  State: ALREADY COMPLETE ({existing_cnt} {astap_key.upper()} files present; will skip)")
            elif part_bytes > 0 and not force:
                print(f"  State: PARTIAL ({part_bytes / (1024 * 1024):.1f} MiB saved in {part_path.name}; will resume via HTTP Range)")
            else:
                print(f"  State: PENDING (~{meta['size_gib']:.2f} GiB download)")
        else:
            if existing_cnt > 0 and not force:
                print(f"  Skip : {existing_cnt} {astap_key.upper()} file(s) already present in {dest_dir} (pass --force to re-download).")
                plan["astap"]["status"] = "skipped_existing"
            else:
                try:
                    fname = meta["filename"]
                    url = meta["url"]
                    archive_path = dest_dir / fname
                    try:
                        download_file(url, archive_path, force=force)
                    except urllib.error.HTTPError as exc:
                        if exc.code in (404, 410):
                            print(f"  [WARN] Pinned URL returned HTTP {exc.code}; querying SourceForge RSS for live {astap_key.upper()} archive...")
                            found = discover_astap_url_from_rss(astap_key)
                            if found is None:
                                raise RuntimeError(f"No Linux {astap_key.upper()} archive found in SourceForge RSS feed.") from exc
                            fname, url = found
                            print(f"  Discovered live archive: {fname} -> {url}")
                            archive_path = dest_dir / fname
                            download_file(url, archive_path, force=force)
                        else:
                            raise
                    n_files = extract_astap_archive(archive_path, dest_dir)
                    archive_path.unlink(missing_ok=True)
                    print(f"  Done : extracted {n_files} star DB file(s) into {dest_dir}")
                    plan["astap"]["status"] = "ok"
                    plan["astap"]["extracted_files"] = n_files
                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    msg = f"ASTAP ({astap_key}) failed: {exc}"
                    print(f"  [ERROR] {msg}", file=sys.stderr)
                    print(
                        f"  Manual resume fallback: curl -fSL -C - -A 'curl/8.0' '{meta['url']}' -o '{dest_dir / meta['filename']}'",
                        file=sys.stderr,
                    )
                    plan["astap"]["status"] = "failed"
                    plan["astap"]["error"] = str(exc)
                    plan["errors"].append(msg)

    # ── 2. Astrometry.net FOV-scoped Index Files ───────────────────────────
    if do_astrometry:
        assert eff_fov is not None
        items = select_astrometry_index_files(eff_fov, include_wide=(profile == "full"))
        dest_dir = root / "astrometry_indices"
        series_list = sorted({it["series"] for it in items})
        est_gib = _estimate_series_gib(series_list)

        done_cnt = sum(1 for it in items if _is_valid_fits_file(dest_dir / it["filename"]))
        part_cnt = sum(
            1 for it in items
            if (dest_dir / f"{it['filename']}.part").is_file() and not _is_valid_fits_file(dest_dir / it["filename"])
        )
        pending_cnt = len(items) - done_cnt - part_cnt

        plan["astrometry"] = {
            "fov_arcmin": eff_fov,
            "dest_dir": str(dest_dir),
            "series": series_list,
            "file_count": len(items),
            "complete_count": done_cnt,
            "partial_count": part_cnt,
            "pending_count": pending_cnt,
            "estimated_gib": est_gib,
            "files": [it["filename"] for it in items],
            "status": "planned",
        }
        print(
            f"[Astrometry.net] FOV={eff_fov:.2f}' -> series {series_list} "
            f"({len(items)} file(s), ~{est_gib:.1f} GiB total)"
        )
        print(f"  Dest : {dest_dir}")
        if dry_run:
            print(f"  State: {done_cnt} complete, {part_cnt} partial (.part), {pending_cnt} pending")
            preview = ", ".join(it["filename"] for it in items[:6]) + (" ..." if len(items) > 6 else "")
            print(f"  Plan : {preview}")
        else:
            dest_dir.mkdir(parents=True, exist_ok=True)
            downloaded = 0
            skipped = 0
            failed_files: list[str] = []
            for idx, it in enumerate(items, 1):
                out_f = dest_dir / it["filename"]
                if not force and _is_valid_fits_file(out_f):
                    skipped += 1
                    continue
                print(f"  [{idx}/{len(items)}] Downloading {it['filename']} ...")
                try:
                    download_file(it["url"], out_f, expect_fits=True, force=force)
                    downloaded += 1
                except KeyboardInterrupt:
                    raise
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

    if profile == "minimal" and not plan["errors"]:
        up_cmd = _format_resume_cmd("full", astap_key, 10.0, data_dir if custom_data_dir else None)
        print(f"\nTip: Upgrade to full offline solving later (ASTAP will be skipped automatically):\n  {up_cmd}")

    if not astap_key and not do_astrometry:
        print("Nothing requested. Pass --profile minimal|full|astrometry-only, or --astap-db / --fov-arcmin.")

    if plan["errors"]:
        res_cmd = _format_resume_cmd(profile, astap_key, eff_fov, data_dir if custom_data_dir else None)
        print(f"\nPartial progress preserved (.part files kept). Resume anytime with:\n  {res_cmd}", file=sys.stderr)

    if custom_data_dir and (astap_key or do_astrometry):
        print("\nCustom --data-dir used. Register it in ~/.config/photpipe/machine.yaml or export:")
        if astap_key:
            print(f"  export PHOTPIPE_ASTAP_DB_DIR=\"{root / 'astap'}\"")
        if do_astrometry:
            print(f"  export PHOTPIPE_ASTROMETRY_INDEX_DIR=\"{root / 'astrometry_indices'}\"")

    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download ASTAP star DB and/or FOV-scoped Astrometry.net indices (with HTTP Range resume)."
    )
    parser.add_argument(
        "--profile",
        choices=["minimal", "full", "astrometry-only"],
        default=None,
        help="Catalog profile: minimal (ASTAP only, ~1.13 GiB), full (ASTAP + Astrometry.net), or astrometry-only",
    )
    parser.add_argument(
        "--astap-db",
        choices=["none", "d20", "d50", "d80"],
        default=None,
        help="ASTAP star database to install (defaults to d80 under --profile minimal|full; 'none' skips ASTAP)",
    )
    parser.add_argument(
        "--fov-arcmin",
        type=float,
        default=None,
        help="Telescope narrowest FOV in arcminutes (e.g. 6.5 for DOT 4K, 10 for general 1m-4m, 15.2 for ADFOSC)",
    )
    parser.add_argument(
        "--skip-astrometry",
        action="store_true",
        help="Skip Astrometry.net index downloads even if --fov-arcmin is provided",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Inspect installed and partial (.part) catalogs without touching the network",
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
        help="Re-download files even if they already exist (clears stale .part files)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads, sizes, and complete/partial/pending state without fetching files",
    )
    args = parser.parse_args(argv)

    if args.status:
        st = inspect_catalog_status(
            data_dir=args.data_dir,
            fov_arcmin=args.fov_arcmin,
            include_wide=(args.profile == "full"),
        )
        print_catalog_status(st, script_path=Path(__file__).resolve())
        return 0

    try:
        plan = run_download(
            fov_arcmin=args.fov_arcmin,
            astap_db=args.astap_db,
            data_dir=args.data_dir,
            dry_run=args.dry_run,
            force=args.force,
            skip_astrometry=args.skip_astrometry,
            profile=args.profile,
        )
    except KeyboardInterrupt:
        st = inspect_catalog_status(data_dir=args.data_dir, fov_arcmin=args.fov_arcmin)
        astap_key, eff_fov = _resolve_profile_inputs(args.profile, args.astap_db, args.fov_arcmin, args.skip_astrometry)
        res_cmd = _format_resume_cmd(args.profile, astap_key, eff_fov, args.data_dir)
        print("\nInterrupted by user (Ctrl+C). Partial .part files and completed downloads were preserved.", file=sys.stderr)
        print(
            f"  Saved: {st['astap']['count']} ASTAP file(s) ({len(st['astap']['parts'])} .part), "
            f"{st['astrometry']['valid_count']} Astrometry.net index file(s) ({len(st['astrometry']['parts'])} .part)",
            file=sys.stderr,
        )
        print(f"  Resume anytime with:\n    {res_cmd}", file=sys.stderr)
        return 130

    return 1 if plan["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
