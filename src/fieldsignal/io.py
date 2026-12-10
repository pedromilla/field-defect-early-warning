"""Reproducible downloads with SHA256 verification."""

from __future__ import annotations

import hashlib
import logging
import shutil
import ssl
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def sha256sum(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the hex SHA256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _ssl_context() -> ssl.SSLContext:
    """Return an SSL context backed by the OS trust store when truststore is installed."""
    try:
        import truststore
    except ImportError:
        return ssl.create_default_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def download(url: str, dest: Path, sha256: str | None = None, timeout: int = 120) -> Path:
    """Download url to dest, skip if already verified, and fail on a SHA256 mismatch."""
    if dest.exists() and sha256 and sha256sum(dest) == sha256:
        log.info("cached %s", dest.name)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with (
        urllib.request.urlopen(url, context=_ssl_context(), timeout=timeout) as resp,
        tmp.open("wb") as fh,
    ):
        shutil.copyfileobj(resp, fh)
    digest = sha256sum(tmp)
    if sha256 is None:
        log.warning("no checksum pinned for %s; SHA256=%s", dest.name, digest)
    elif digest != sha256:
        tmp.unlink()
        raise ValueError(f"SHA256 mismatch for {url}: expected {sha256}, got {digest}")
    tmp.replace(dest)
    return dest
