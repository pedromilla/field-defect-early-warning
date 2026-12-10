"""Topic inputs: cleaned text, stratified sample, embedding cache; topic steps when installed."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from fieldsignal import embed, topics

NARRATIVES = [
    "TL* THE CONTACT OWNS A 2017 HONDA ACCORD. THE CONTACT STATED THAT WHILE DRIVING 45 MPH, "
    "THE BRAKE PEDAL WENT TO THE FLOOR. THE FAILURE MILEAGE WAS 40,000. CALL [phone].",
    "INFORMATION REDACTED PURSUANT TO THE FREEDOM OF INFORMATION ACT (FOIA), 5 U.S.C. "
    "552(B)(6). THE ENGINE STALLED AT 4.5 MPH!  THE VIN WAS NOT AVAILABLE.",
    "The airbag light stays on.   Dealer XXX could not fix it. *",
    "",
    None,
    "THE MANUFACTURER WAS NOTIFIED OF THE FAILURE.",
]


def test_clean_drops_form_sentences_and_marks() -> None:
    assert embed.clean_for_topics(NARRATIVES[0]) == (
        "the contact stated that while driving 45 mph, the brake pedal went to the floor. call ."
    )
    assert "552" not in embed.clean_for_topics(NARRATIVES[1])
    assert "4.5 mph" in embed.clean_for_topics(NARRATIVES[1])
    assert embed.clean_for_topics(NARRATIVES[5]) == ""
    assert embed.clean_for_topics(None) == ""


def test_polars_cleaning_equals_python_cleaning() -> None:
    """The cleaned text is the cache key: both implementations must agree exactly."""
    out = pl.select(embed.clean_expr(pl.Series(NARRATIVES, dtype=pl.String))).to_series()
    assert out.to_list() == [embed.clean_for_topics(t) for t in NARRATIVES]


def test_sample_is_stratified_deterministic_and_overflow_safe() -> None:
    """Quotas follow each year's share; 80,000 x 60,000 would overflow a UInt32 count."""
    big = pl.DataFrame(
        {
            "complaint_id": [str(i) for i in range(80_010)],
            "year": [2026] * 80_000 + [2015] * 10,
            "words": [9] * 80_010,
        }
    )
    sample = topics.topic_sample(big, n=60_000)
    counts = dict(sample.group_by("year").len().iter_rows())
    assert counts == {2026: 59_993, 2015: 7}
    assert sample.equals(topics.topic_sample(big, n=60_000))
    short = big.with_columns(words=pl.when(pl.col("year") == 2015).then(2).otherwise(9))
    assert 2015 not in topics.topic_sample(short, n=100)["year"].to_list()


def _fake_encoder(calls: list[int]):
    def encode(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts[0]))
        return rng.normal(size=(len(texts), embed.DIM))

    return encode


def test_embedding_cache_resumes_and_tracks_text_changes(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(embed, "BLOCK", 2)
    ids, texts = ["a", "b", "c"], ["brake fade", "engine stall", "airbag light"]
    calls: list[int] = []
    first = embed.embed(ids, texts, tmp_path, _fake_encoder(calls))
    assert first.shape == (3, embed.DIM) and calls == [2, 1]
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-3)
    again = embed.embed(ids, texts, tmp_path, _fake_encoder(calls))
    assert calls == [2, 1] and np.allclose(first, again)  # all cached
    embed.embed(
        ids, ["brake fade", "engine stall at idle", "airbag light"], tmp_path, _fake_encoder(calls)
    )
    assert calls == [2, 1, 1]  # only the changed text


def test_embedding_cache_keeps_finished_blocks_when_stopped(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(embed, "BLOCK", 2)

    def stop_after_first_block(texts: list[str]) -> np.ndarray:
        if len(list(tmp_path.glob("part-*.npz"))) == 1:
            raise KeyboardInterrupt
        return np.ones((len(texts), embed.DIM))

    ids, texts = ["a", "b", "c", "d"], ["w x", "y z", "p q", "r s"]
    with pytest.raises(KeyboardInterrupt):
        embed.embed(ids, texts, tmp_path, stop_after_first_block)
    calls: list[int] = []
    embed.embed(ids, texts, tmp_path, _fake_encoder(calls))
    assert calls == [2]  # the first block was kept


def test_assignment_marks_unsure_and_short_texts() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    vocab = {0: "brake pedal floor stop", 1: "airbag light warning sensor", 2: "engine stall idle"}
    texts, labels = [], []
    for topic, words in vocab.items():
        for _ in range(60):
            texts.append(" ".join(rng.choice(words.split(), size=6)))
            labels.append(topic)
    assigner, metrics = topics.train_assigner(texts, np.array(labels))
    assert metrics["holdout_accuracy"] == 1.0
    new = pl.DataFrame(
        {
            "complaint_id": ["1", "2", "3"],
            "text": ["brake pedal floor stop brake", "the of and to it is", "airbag light"],
            "words": [5, 6, 2],
        }
    )
    out = topics.assign(assigner, new)
    assert out["topic"].to_list()[0] == 0
    assert out["topic"].to_list()[2] == -1  # too short
    assert out.schema["topic"] == pl.Int32


def test_label_stop_words_drop_brands_but_keep_technical_words() -> None:
    pytest.importorskip("sklearn")
    cmpl = pl.DataFrame(
        {
            "make": ["JEEP", "CHEVROLET"],
            "model": ["WRANGLER", "BOLT EV"],
            "manufacturer": ["Stellantis Motor Co.", None],
        }
    )
    words = set(topics.label_stop_words(cmpl))
    assert {"jeep", "jeeps", "wrangler", "chevrolet", "ev", "contact", "the", "takata"} <= words
    assert "stellantis" in words
    assert not {"bolt", "motor"} & words  # a model name and a company word that are also parts


def test_bertopic_finds_planted_topics() -> None:
    """Three planted clusters give three topics; the remedy-delay one is administrative."""
    pytest.importorskip("bertopic")
    rng = np.random.default_rng(1)
    vocab = ["brake pedal floor", "airbag light sensor", "wait parts recall"]
    texts, vectors = [], []
    for k, words in enumerate(vocab):
        center = np.zeros(embed.DIM)
        center[k * 10] = 1.0
        for _ in range(150):
            text = " ".join(rng.choice(words.split(), size=8))
            if k == 2:
                text += " the manufacturer exceeded a reasonable amount of time"
            texts.append(text)
            vectors.append(center + rng.normal(scale=0.05, size=embed.DIM))
    cfg = topics.TopicConfig(min_cluster_size=40, min_samples=5, max_topics=10)
    model, labels = topics.fit_topics(texts, np.array(vectors), ["the"], cfg)
    assert len(set(labels) - {-1}) == 3
    sample = pl.DataFrame({"system": ["X"] * len(texts), "text": texts})
    table = topics.topic_table(model, sample, labels)
    assert {"brake", "airbag"} <= {w for label in table["label"] for w in label.split(" · ")}
    assert table["failure_mode"].sum() == 2
    admin = table.filter(~pl.col("failure_mode") & (pl.col("topic") != -1))
    assert admin["label"].to_list() == ["recall remedy delay (administrative)"]
