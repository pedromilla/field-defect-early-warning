"""Tests for checksum-verified downloads (local file:// URLs, no network)."""

from __future__ import annotations

import hashlib

import pytest

from fieldsignal.io import download, sha256sum


def _source(tmp_path):
    """Create a small source file and return it with its SHA256."""
    src = tmp_path / "src.bin"
    src.write_bytes(b"spare parts\n" * 100)
    return src, hashlib.sha256(src.read_bytes()).hexdigest()


def test_download_verifies_checksum(tmp_path) -> None:
    """A matching checksum produces the destination file."""
    src, digest = _source(tmp_path)
    dest = download(src.as_uri(), tmp_path / "raw" / "out.bin", sha256=digest)
    assert dest.read_bytes() == src.read_bytes()
    assert sha256sum(dest) == digest


def test_download_rejects_bad_checksum(tmp_path) -> None:
    """A wrong checksum raises and leaves no file behind."""
    src, _ = _source(tmp_path)
    dest = tmp_path / "out.bin"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download(src.as_uri(), dest, sha256="0" * 64)
    assert not dest.exists()
    assert not list(tmp_path.glob("*.part"))
