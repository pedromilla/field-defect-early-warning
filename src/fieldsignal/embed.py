"""Narrative text for topic modeling and sentence embeddings with a resumable cache.

NHTSA narratives repeat form sentences ("THE CONTACT OWNS A …", "THE FAILURE MILEAGE WAS …",
FOIA redaction notices). They are dropped so embeddings and topics describe the failure, not the
form. Embeddings use all-MiniLM-L6-v2 on CPU at a pinned revision; each block of texts is saved
as it is encoded, keyed by complaint id and a hash of the text, so a stopped run resumes and a
changed text is encoded again. The model is loaded lazily: importing this module needs no torch.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal.config import INTERIM

log = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 128  # word pieces; covers the median cleaned narrative
DIM = 384
BLOCK = 2_000  # texts encoded and saved per cache file
CACHE_DIR = INTERIM / "embeddings"
MIN_WORDS = 5  # shorter cleaned texts are too thin to describe a failure

Encoder = Callable[[list[str]], np.ndarray]

_BOILERPLATE = re.compile(
    r"^(?:TL\*\s*)?(?:THE CONTACT OWNS|THE (?:APPROXIMATE )?FAILURE MILEAGE|THE MANUFACTURER WAS|"
    r"THE VEHICLE WAS (?:NOT )?(?:REPAIRED|DIAGNOSED)|THE VEHICLE WAS NOT TAKEN|THE VIN WAS|"
    r"INFORMATION REDACTED PURSUANT|VIN TOOL CONFIRMS|PARTS DISTRIBUTION DISCONNECT|"
    r"THE CONTACT RECEIVED NOTIFICATION|THE CONTACT HAD NOT EXPERIENCED|A POLICE REPORT WAS|"
    r"THE LOCAL DEALER WAS CONTACTED)",
    re.I,
)
_NOISE = re.compile(
    r"TL\*|\[(?:email|url|vin|case|number|phone|address|name)\]|\bX{3,}\b|\d*\(B\)\(\d\)\.?",
    re.I,
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def clean_for_topics(text: str | None) -> str:
    """Lower-case narrative without form sentences, placeholders or NHTSA redaction marks."""
    kept = [s for s in _SENTENCE.split(text or "") if not _BOILERPLATE.match(s.strip())]
    return " ".join(_NOISE.sub(" ", " ".join(kept)).lower().split())


def clean_expr(text: pl.Expr) -> pl.Expr:
    """clean_for_topics as a Polars expression (Rust regex, about 20 times faster).

    Rust regex has no look-behind, so sentence breaks are marked with a NUL first; the result
    equals clean_for_topics (tested), which matters because the text is the cache key.
    """
    boilerplate = "(?i)^" + _BOILERPLATE.pattern.removeprefix("^")
    sentences = text.fill_null("").str.replace_all(r"([.!?])\s+", "${1}\x00").str.split("\x00")
    kept = sentences.list.eval(
        pl.element().filter(~pl.element().str.strip_chars().str.contains(boilerplate))
    ).list.join(" ")
    noise = "(?i)" + _NOISE.pattern
    return (
        kept.str.replace_all(noise, " ")
        .str.to_lowercase()
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def text_key(text: str) -> str:
    """Short, stable hash of a text (cache key together with the complaint id)."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_encoder(max_tokens: int = MAX_TOKENS) -> Encoder:
    """all-MiniLM-L6-v2 on CPU at the pinned revision; downloads use the OS trust store."""
    import truststore

    truststore.inject_into_ssl()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device="cpu")
    model.max_seq_length = max_tokens

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(
            texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )

    return encode


def _load_cache(cache_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    cache = {}
    for part in sorted(cache_dir.glob("part-*.npz")):
        with np.load(part) as z:
            for i, k, v in zip(z["ids"], z["keys"], z["vectors"], strict=True):
                cache[(str(i), str(k))] = v
    return cache


def embed(
    ids: Sequence[str],
    texts: Sequence[str],
    cache_dir: Path = CACHE_DIR,
    encoder: Encoder | None = None,
) -> np.ndarray:
    """Unit-norm embeddings (float32, one row per text), encoding only what the cache lacks."""
    keys = [text_key(t) for t in texts]
    cache = _load_cache(cache_dir)
    todo = [n for n, (i, k) in enumerate(zip(ids, keys, strict=True)) if (i, k) not in cache]
    log.info("embeddings: %d cached, %d to encode", len(ids) - len(todo), len(todo))
    if todo:
        encoder = encoder or load_encoder()
        cache_dir.mkdir(parents=True, exist_ok=True)
        start = len(list(cache_dir.glob("part-*.npz")))
        for b, first in enumerate(range(0, len(todo), BLOCK)):
            rows = todo[first : first + BLOCK]
            vectors = np.asarray(encoder([texts[n] for n in rows]), dtype=np.float16)
            np.savez(
                cache_dir / f"part-{start + b:05d}.npz",
                ids=np.array([ids[n] for n in rows]),
                keys=np.array([keys[n] for n in rows]),
                vectors=vectors,
            )
            for n, v in zip(rows, vectors, strict=True):
                cache[(ids[n], keys[n])] = v
            log.info("encoded %d/%d", min(first + BLOCK, len(todo)), len(todo))
    matrix = np.stack([cache[(i, k)] for i, k in zip(ids, keys, strict=True)]).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-12)
