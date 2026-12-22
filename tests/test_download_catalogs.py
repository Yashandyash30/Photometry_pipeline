"""Hermetic unit tests for scripts/download_catalogs.py and cross-CWD install.sh."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

from photpipe import runtime as rt


def _load_download_catalogs_module():
    script = rt.REPO_ROOT / "scripts" / "download_catalogs.py"
    spec = importlib.util.spec_from_file_location("download_catalogs", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dc = _load_download_catalogs_module()


def _build_synthetic_ar_deb(dest: Path, inner_tar_gz: bytes) -> Path:
    """Build a minimal valid GNU `ar` `.deb` containing debian-binary + data.tar.gz."""
    def _ar_entry(name: str, data: bytes) -> bytes:
        hdr = f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(data):<10}`\n".encode("ascii")
        assert len(hdr) == 60
        pad = b"\n" if len(data) % 2 == 1 else b""
        return hdr + data + pad

    payload = b"!<arch>\n" + _ar_entry("debian-binary", b"2.0\n") + _ar_entry("data.tar.gz", inner_tar_gz)
    dest.write_bytes(payload)
    return dest


class _FakeHTTPResp:
    def __init__(
        self,
        body: bytes,
        content_type: str = "application/octet-stream",
        status: int = 200,
        content_length: int | None = None,
        content_range: str = "",
    ):
        self._buf = io.BytesIO(body)
        self.status = status
        cl = len(body) if content_length is None else content_length
        self.headers = {"Content-Type": content_type, "Content-Length": str(cl)}
        if content_range:
            self.headers["Content-Range"] = content_range

    def getcode(self) -> int:
        return self.status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestDownloadCatalogsAndInstall(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_extract_astap_zip_targz_and_deb_flattens_nested_paths(self):
        # 1. Nested .zip
        zpath = self.root / "d50_star_database.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("opt/astap/d50_0001.1476", b"star-zip-1")
            zf.writestr("opt/astap/d50_0002.290", b"star-zip-2")
            zf.writestr("opt/astap/README.txt", b"ignore me")
        out_zip = self.root / "out_zip"
        n_zip = dc.extract_astap_archive(zpath, out_zip)
        self.assertEqual(n_zip, 2)
        self.assertTrue((out_zip / "d50_0001.1476").is_file())
        self.assertTrue((out_zip / "d50_0002.290").is_file())
        self.assertFalse((out_zip / "README.txt").exists())

        # 2. Nested .tar.gz
        tpath = self.root / "d20_star_database.tar.gz"
        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
            for name, content in (("opt/astap/d20_0001.1476", b"star-tar"), ("opt/astap/d20_0002.290", b"star-tar2")):
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))
        tpath.write_bytes(tar_buf.getvalue())
        out_tar = self.root / "out_tar"
        n_tar = dc.extract_astap_archive(tpath, out_tar)
        self.assertEqual(n_tar, 2)
        self.assertTrue((out_tar / "d20_0001.1476").is_file())

        # 3. Synthetic GNU ar .deb containing data.tar.gz
        dpath = _build_synthetic_ar_deb(self.root / "d80_star_database.deb", tar_buf.getvalue())
        out_deb = self.root / "out_deb"
        n_deb = dc.extract_astap_archive(dpath, out_deb)
        self.assertEqual(n_deb, 2)
        self.assertTrue((out_deb / "d20_0001.1476").is_file())

    def test_download_file_rejects_html_and_cleans_part(self):
        dest = self.root / "bad.zip"
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(b"<!DOCTYPE html><html>404</html>", "text/html")):
            with self.assertRaises(RuntimeError) as ctx:
                dc.download_file("https://example.invalid/bad.zip", dest, retries=1)
        self.assertIn("HTML response", str(ctx.exception))
        self.assertFalse(dest.exists())
        self.assertFalse(dest.with_suffix(".zip.part").exists())

    def test_rss_fallback_on_404_and_idempotent_skip(self):
        rss_xml = b"""<?xml version="1.0"?>
        <rss><channel>
          <item><title>/star_databases/d80_star_database.exe</title><link>https://example.invalid/d80.exe</link></item>
          <item><title>/star_databases/d80_star_database.zip</title><link>https://example.invalid/d80_live.zip</link></item>
        </channel></rss>"""
        parsed = dc.parse_astap_rss_for_db(rss_xml, "d80")
        self.assertEqual(parsed, ("d80_star_database.zip", "https://example.invalid/d80_live.zip"))

        # Build valid zip payload returned by the discovered live URL
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("opt/astap/d80_0101.1476", b"star-data")
        zip_bytes = zbuf.getvalue()

        def fake_urlopen(req, timeout=60):
            u = req.full_url
            if u == dc.ASTAP_DB_URLS["d80"]["url"]:
                raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            if u == dc.ASTAP_RSS_URL:
                return _FakeHTTPResp(rss_xml, "application/rss+xml")
            if u == "https://example.invalid/d80_live.zip":
                return _FakeHTTPResp(zip_bytes, "application/octet-stream")
            raise AssertionError(f"Unexpected URL: {u}")

        data_dir = self.root / "catalogs"
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            plan = dc.run_download(astap_db="d80", data_dir=data_dir)
        self.assertEqual(plan["astap"]["status"], "ok")
        self.assertTrue((data_dir / "astap" / "d80_0101.1476").is_file())

        # Second run without --force skips cleanly with zero network calls
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Should not hit network")):
            plan2 = dc.run_download(astap_db="d80", data_dir=data_dir)
        self.assertEqual(plan2["astap"]["status"], "skipped_existing")

    def test_fault_isolation_astap_failure_does_not_abort_astrometry(self):
        fake_fits = b"SIMPLE  =                    T" + b" " * 2850

        def fake_urlopen(req, timeout=60):
            u = req.full_url
            if "astap-program" in u:
                raise urllib.error.HTTPError(u, 404, "Not Found", {}, None)
            if "data.astrometry.net" in u:
                return _FakeHTTPResp(fake_fits, "application/octet-stream")
            raise AssertionError(f"Unexpected URL: {u}")

        data_dir = self.root / "iso_data"
        # Use fov=25' -> selects 4208 (1 file) + 4206/4207; mock select_astrometry_index_files to 1 file for speed
        one_item = [{"series": 4208, "filename": "index-4208.fits", "url": "http://data.astrometry.net/4200/index-4208.fits", "scale_arcmin": (22.0, 30.0)}]
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
             mock.patch.object(dc, "select_astrometry_index_files", return_value=one_item):
            plan = dc.run_download(astap_db="d80", fov_arcmin=25.0, data_dir=data_dir)

        self.assertEqual(plan["astap"]["status"], "failed")
        self.assertEqual(plan["astrometry"]["status"], "ok")
        self.assertTrue((data_dir / "astrometry_indices" / "index-4208.fits").is_file())
        self.assertEqual(len(plan["errors"]), 1)

    def test_install_and_download_dry_run_from_tmp_cwd(self):
        install_sh = rt.REPO_ROOT / "scripts" / "install.sh"
        dl_py = rt.REPO_ROOT / "scripts" / "download_catalogs.py"

        p1 = subprocess.run(
            ["bash", str(install_sh), "--with-autophot", "--dry-run"],
            cwd="/tmp",
            capture_output=True,
            text=True,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertIn("pip install --no-deps -e", p1.stdout)
        self.assertIn("scripts/download_catalogs.py", p1.stdout)

        p2 = subprocess.run(
            [sys.executable, str(dl_py), "--astap-db", "d80", "--fov-arcmin", "10", "--dry-run"],
            cwd="/tmp",
            capture_output=True,
            text=True,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertIn("d80_star_database.deb/download", p2.stdout)
        self.assertIn("Astrometry.net", p2.stdout)

    def test_profile_minimal_vs_full_and_upgrade_skips_existing_astap(self):
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("opt/astap/d80_0001.1476", b"star-d80")
        zip_bytes = zbuf.getvalue()
        fake_fits = b"SIMPLE  =                    T" + b" " * 2850

        # 1. --profile minimal downloads ASTAP only and skips Astrometry.net
        data_dir = self.root / "prof_data"
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(zip_bytes)), \
             mock.patch.dict(dc.ASTAP_DB_URLS, {"d80": {**dc.ASTAP_DB_URLS["d80"], "filename": "d80_star_database.zip"}}):
            plan_min = dc.run_download(profile="minimal", data_dir=data_dir)
        self.assertEqual(plan_min["astap"]["status"], "ok")
        self.assertIsNone(plan_min["astrometry"])
        self.assertTrue((data_dir / "astap" / "d80_0001.1476").is_file())

        # 2. Upgrading minimal -> full skips existing ASTAP and downloads only Astrometry.net
        one_item = [{"series": 4208, "filename": "index-4208.fits", "url": "http://data.astrometry.net/4200/index-4208.fits", "scale_arcmin": (22.0, 30.0)}]
        seen_urls = []

        def fake_urlopen_full(req, timeout=60):
            seen_urls.append(req.full_url)
            return _FakeHTTPResp(fake_fits)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen_full), \
             mock.patch.object(dc, "select_astrometry_index_files", return_value=one_item):
            plan_full = dc.run_download(profile="full", fov_arcmin=25.0, data_dir=data_dir)
        self.assertEqual(plan_full["astap"]["status"], "skipped_existing")
        self.assertEqual(plan_full["astrometry"]["status"], "ok")
        self.assertEqual(seen_urls, ["http://data.astrometry.net/4200/index-4208.fits"])

    def test_http_206_range_resume_200_restart_and_short_read_retry(self):
        # Build a valid .zip payload split into two halves
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("opt/astap/d50_0001.1476", b"A" * 512)
        full_bytes = zbuf.getvalue()
        mid = len(full_bytes) // 2

        # A. HTTP 206 resume appends second half onto existing .part and extracts cleanly
        dest = self.root / "resume_206" / "d50_star_database.zip"
        dest.parent.mkdir(parents=True)
        part = dest.with_suffix(".zip.part")
        part.write_bytes(full_bytes[:mid])

        seen_ranges = []

        def fake_206(req, timeout=60):
            seen_ranges.append(req.get_header("Range"))
            return _FakeHTTPResp(
                full_bytes[mid:],
                status=206,
                content_length=len(full_bytes) - mid,
                content_range=f"bytes {mid}-{len(full_bytes) - 1}/{len(full_bytes)}",
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_206):
            dc.download_file("https://example.invalid/d50.zip", dest, retries=2)
        self.assertEqual(seen_ranges, [f"bytes={mid}-"])
        self.assertEqual(dest.read_bytes(), full_bytes)
        self.assertEqual(dc.extract_astap_archive(dest, self.root / "ext_206"), 1)

        # B. HTTP 200 when Range sent cleanly restarts from byte 0 (no duplicate bytes)
        dest2 = self.root / "restart_200" / "d50_star_database.zip"
        dest2.parent.mkdir(parents=True)
        dest2.with_suffix(".zip.part").write_bytes(full_bytes[:mid])
        with mock.patch("urllib.request.urlopen", return_value=_FakeHTTPResp(full_bytes, status=200)):
            dc.download_file("https://example.invalid/d50.zip", dest2, retries=2)
        self.assertEqual(dest2.read_bytes(), full_bytes)

        # C. Short/truncated read retains .part and resumes on next retry instead of returning corrupt archive
        dest3 = self.root / "short_read" / "d50_star_database.zip"
        dest3.parent.mkdir(parents=True)
        calls = {"n": 0}

        def fake_short_then_resume(req, timeout=60):
            calls["n"] += 1
            if calls["n"] == 1:
                # Claims full length but only delivers first half
                return _FakeHTTPResp(full_bytes[:mid], status=200, content_length=len(full_bytes))
            self.assertEqual(req.get_header("Range"), f"bytes={mid}-")
            return _FakeHTTPResp(
                full_bytes[mid:],
                status=206,
                content_length=len(full_bytes) - mid,
                content_range=f"bytes {mid}-{len(full_bytes) - 1}/{len(full_bytes)}",
            )

        with mock.patch("urllib.request.urlopen", side_effect=fake_short_then_resume), \
             mock.patch("time.sleep"):
            dc.download_file("https://example.invalid/d50.zip", dest3, retries=3)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(dest3.read_bytes(), full_bytes)

    def test_keyboard_interrupt_preserves_part_and_exits_130(self):
        data_dir = self.root / "ctrlc_data"
        part = data_dir / "astap" / f"{dc.ASTAP_DB_URLS['d80']['filename']}.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"partial-bytes-saved")

        with mock.patch.object(dc, "download_file", side_effect=KeyboardInterrupt):
            rc = dc.main(["--profile", "minimal", "--astap-db", "d80", "--data-dir", str(data_dir)])
        self.assertEqual(rc, 130)
        self.assertTrue(part.is_file())
        self.assertEqual(part.read_bytes(), b"partial-bytes-saved")

    def test_status_reports_partial_series_counts_offline(self):
        data_dir = self.root / "status_data"
        idx_dir = data_dir / "astrometry_indices"
        idx_dir.mkdir(parents=True)
        valid_fits = b"SIMPLE  =                    T" + b" " * 100
        for i in range(18):
            (idx_dir / f"index-4202-{i:02d}.fits").write_bytes(valid_fits)
        (idx_dir / "index-4202-18.fits.part").write_bytes(b"partial")

        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Status must not touch network")):
            st = dc.inspect_catalog_status(data_dir=data_dir, fov_arcmin=10.0)
        self.assertEqual(st["astrometry"]["valid_count"], 18)
        self.assertEqual(st["astrometry"]["by_series"][4202]["done"], 18)
        self.assertEqual(st["astrometry"]["by_series"][4202]["total"], 48)
        self.assertEqual(st["astrometry"]["fov"]["done"], 18)
        self.assertEqual(st["astrometry"]["fov"]["partial"], 1)
        self.assertEqual(st["astrometry"]["fov"]["remaining"], 156 - 18)

    def test_narrow_fov_selects_4201_and_wide_fov_excludes_4201(self):
        narrow = dc.select_astrometry_index_files(6.8)
        narrow_series = {item["series"] for item in narrow}
        self.assertIn(4201, narrow_series)
        self.assertIn(4202, narrow_series)
        self.assertIn(4204, narrow_series)

        edge_8 = {item["series"] for item in dc.select_astrometry_index_files(8.0)}
        self.assertIn(4201, edge_8)

        wide = dc.select_astrometry_index_files(10.0)
        wide_series = {item["series"] for item in wide}
        self.assertNotIn(4201, wide_series)
        self.assertNotIn(4200, wide_series)
        self.assertEqual(wide_series, {4202, 4203, 4204, 4205})

        # Official 4201 scale range label must be 2.8'-4.0'
        s4201 = next(item for item in narrow if item["series"] == 4201)
        self.assertEqual(s4201["scale_arcmin"], (2.8, 4.0))

        # --profile full at fov=10.0 includes 4202-4210 (excludes 4200/4201)
        full_10 = dc.select_astrometry_index_files(10.0, include_wide=True)
        full_10_series = {item["series"] for item in full_10}
        self.assertEqual(full_10_series, {4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209, 4210})
        self.assertNotIn(4200, full_10_series)
        self.assertNotIn(4201, full_10_series)
        self.assertEqual(len(full_10), 183)
        # Verify single-file layout for 4208-4210 and 12-tile layout for 4206-4207
        fnames_10 = {item["filename"] for item in full_10}
        self.assertIn("index-4206-00.fits", fnames_10)
        self.assertIn("index-4207-11.fits", fnames_10)
        self.assertIn("index-4208.fits", fnames_10)
        self.assertIn("index-4209.fits", fnames_10)
        self.assertIn("index-4210.fits", fnames_10)

        # --profile full at fov=6.8 includes 4201-4210 (excludes 4200)
        full_68 = dc.select_astrometry_index_files(6.8, include_wide=True)
        full_68_series = {item["series"] for item in full_68}
        self.assertEqual(full_68_series, {4201, 4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209, 4210})
        self.assertNotIn(4200, full_68_series)


if __name__ == "__main__":
    unittest.main()
