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
    def __init__(self, body: bytes, content_type: str = "application/octet-stream"):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}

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


if __name__ == "__main__":
    unittest.main()
