"""Tests for the reference-data download integrity check (issue #36).

Everything here is synthetic and offline: gzip files built in a tmp_path, no
network and no `data/`. Two real panel VCFs arrived corrupt while matching the
server's Content-Length exactly, so what these assert is that damage inside a
correctly sized file is caught — the case a length check cannot see.
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from fetch_reference_data import gzip_is_intact  # noqa: E402


@pytest.fixture
def good_gz(tmp_path: Path) -> Path:
    """A gzip file big enough to span several deflate blocks."""
    path = tmp_path / "panel.vcf.gz"
    with gzip.open(path, "wb") as fh:
        for i in range(20_000):
            fh.write(f"chr1\t{i}\trs{i}\tA\tG\t.\tPASS\t.\n".encode())
    return path


class TestGzipIsIntact:
    def test_accepts_an_undamaged_file(self, good_gz):
        assert gzip_is_intact(good_gz) is True

    def test_rejects_damage_that_leaves_the_size_unchanged(self, good_gz):
        """The real failure: same byte count, different bytes.

        chr7 and chr13 both matched the server's Content-Length exactly, so
        anything checking length would have passed them. Flipping bits in place
        reproduces that shape.
        """
        raw = bytearray(good_gz.read_bytes())
        original_size = len(raw)
        midpoint = original_size // 2
        for offset in range(midpoint, midpoint + 64):
            raw[offset] ^= 0xFF
        good_gz.write_bytes(bytes(raw))

        assert good_gz.stat().st_size == original_size
        assert gzip_is_intact(good_gz) is False

    def test_rejects_a_truncated_file(self, good_gz):
        raw = good_gz.read_bytes()
        good_gz.write_bytes(raw[: len(raw) // 2])
        assert gzip_is_intact(good_gz) is False

    def test_rejects_a_file_that_is_not_gzip_at_all(self, tmp_path):
        """An FTP error page saved under a .gz name is still a complete transfer."""
        path = tmp_path / "panel.vcf.gz"
        path.write_bytes(b"<html><body>404 Not Found</body></html>")
        assert gzip_is_intact(path) is False

    def test_rejects_an_empty_file(self, tmp_path):
        path = tmp_path / "panel.vcf.gz"
        path.write_bytes(b"")
        assert gzip_is_intact(path) is False

    def test_reads_a_file_larger_than_one_chunk(self, tmp_path):
        """Guards the chunked read loop: the panel decompresses to tens of GB,

        so the check must not depend on holding the file in memory, and must
        not stop early and call a partially read file intact.
        """
        path = tmp_path / "big.gz"
        block = b"x" * (1024 * 1024)
        with gzip.open(path, "wb") as fh:
            for _ in range(16):
                fh.write(block)
        assert gzip_is_intact(path) is True


class TestFetchHaplogrep:
    def test_fetch_haplogrep_offline(self, tmp_path: Path, monkeypatch):
        import tarfile

        import fetch_reference_data

        monkeypatch.setattr(
            fetch_reference_data.settings, "data_dir", tmp_path / "data"
        )

        # Mock download to create a synthetic tar.gz containing haplogrep3.jar
        def mock_download(url, dest, force=False):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dummy_jar = tmp_path / "haplogrep3.jar"
            dummy_jar.write_text("fake jar", encoding="utf-8")
            with tarfile.open(dest, "w:gz") as tf:
                tf.add(dummy_jar, arcname="haplogrep3.jar")
            return dest

        from unittest.mock import MagicMock

        monkeypatch.setattr(fetch_reference_data, "download", mock_download)
        # Mock java execution for install-tree
        monkeypatch.setattr("shutil.which", lambda x: "/usr/bin/java")
        mock_proc = MagicMock(returncode=0, stderr="")
        calls = []

        def fake_run(*a, **kw):
            calls.append((a, kw))
            return mock_proc

        monkeypatch.setattr("subprocess.run", fake_run)

        fetch_reference_data.fetch_haplogrep(force=True)

        # the URL pins the version, and the tree is installed once, offline afterwards
        assert fetch_reference_data.HAPLOGREP_URL.endswith(
            f"v{fetch_reference_data.HAPLOGREP_VERSION}/haplogrep3-{fetch_reference_data.HAPLOGREP_VERSION}-linux.tar.gz"
        )
        ((argv, kw),) = calls
        assert argv[0][1:] == [
            "-jar",
            str(tmp_path / "data" / "jars" / "haplogrep3" / "haplogrep3.jar"),
            "install-tree",
            fetch_reference_data.HAPLOGREP_TREE,
        ]

        target_dir = tmp_path / "data" / "jars" / "haplogrep3"
        assert (target_dir / "haplogrep3.jar").exists()
        assert (target_dir / "VERSION").exists()
        assert (target_dir / "VERSION").read_text(
            encoding="utf-8"
        ) == fetch_reference_data.HAPLOGREP_VERSION


class TestFetchClingen:
    def test_clingen_is_in_what_choices(self):
        import fetch_reference_data

        parser = fetch_reference_data._build_parser()
        what_action = next(a for a in parser._actions if a.dest == "what")
        assert "clingen" in what_action.choices

    def test_clingen_url_and_destination(self, tmp_path: Path, monkeypatch):
        import fetch_reference_data

        monkeypatch.setattr(
            fetch_reference_data.settings, "data_dir", tmp_path / "data"
        )
        target_path = fetch_reference_data.settings.clingen_table

        def mock_download(url, dest, force=False):
            assert url == fetch_reference_data.CLINGEN_URL
            assert dest == target_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(
                '"GENE SYMBOL","MOI","CLASSIFICATION"\n"CFTR","AR","Definitive"\n',
                encoding="utf-8",
            )
            return dest

        monkeypatch.setattr(fetch_reference_data, "download", mock_download)
        fetch_reference_data.fetch_clingen(force=True)
        assert target_path.exists()
        assert "CFTR" in target_path.read_text(encoding="utf-8")

    def test_clingen_rejects_a_file_with_no_header(self, tmp_path: Path, monkeypatch):
        import fetch_reference_data

        monkeypatch.setattr(
            fetch_reference_data.settings, "data_dir", tmp_path / "data"
        )
        target_path = fetch_reference_data.settings.clingen_table

        def mock_download(url, dest, force=False):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("<html>500 Server Error</html>", encoding="utf-8")
            return dest

        monkeypatch.setattr(fetch_reference_data, "download", mock_download)
        with pytest.raises(fetch_reference_data.DownloadCorrupt):
            fetch_reference_data.fetch_clingen(force=True)
        assert not target_path.exists()


class TestFetchGnomadMt:
    def test_gnomad_mt_url_is_the_v31_chrm_sites_file(self):
        import fetch_reference_data

        assert "gcp-public-data--gnomad" in fetch_reference_data.GNOMAD_MT_URL
        assert "release/3.1" in fetch_reference_data.GNOMAD_MT_URL
        assert fetch_reference_data.GNOMAD_MT_URL.endswith(".vcf.bgz")
        assert (
            fetch_reference_data.GNOMAD_MT_INDEX_URL
            == fetch_reference_data.GNOMAD_MT_URL + ".tbi"
        )

    def test_gnomad_mt_is_in_what_choices(self):
        import fetch_reference_data

        parser = fetch_reference_data._build_parser()
        what_action = next(a for a in parser._actions if a.dest == "what")
        assert "gnomad-mt" in what_action.choices

    def test_fetch_gnomad_mt_urls_and_destinations(self, tmp_path: Path, monkeypatch):
        import fetch_reference_data

        monkeypatch.setattr(
            fetch_reference_data.settings, "data_dir", tmp_path / "data"
        )
        recorded: list[tuple[str, Path]] = []

        def fake_download(url, dest, force=False):
            recorded.append((url, dest))
            return dest

        monkeypatch.setattr(fetch_reference_data, "download", fake_download)
        fetch_reference_data.fetch_gnomad_mt(force=True)

        assert len(recorded) == 2
        urls = [url for url, _ in recorded]
        dests = [dest for _, dest in recorded]
        assert urls[0] == fetch_reference_data.GNOMAD_MT_URL
        assert urls[1] == fetch_reference_data.GNOMAD_MT_INDEX_URL
        assert dests[0].name == "gnomad.mt.grch38.vcf.gz"
        assert dests[1].name == "gnomad.mt.grch38.vcf.gz.tbi"
        assert dests[0].parent.name == "gnomad"
        assert dests[1].parent.name == "gnomad"
