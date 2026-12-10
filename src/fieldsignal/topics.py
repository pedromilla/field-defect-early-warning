"""Failure modes: BERTopic on an embedded sample, TF-IDF assignment for every complaint, 2D map.

Encoding all 872,743 narratives with MiniLM takes 7 to 12 hours on the reference laptop (about
25 texts per second), so topics are fitted on a random sample stratified by year of receipt. A
TF-IDF + logistic regression classifier trained on the sample's topic labels then assigns every
complaint, and its agreement with BERTopic is measured on a held-out part of the sample.

Topic labels never contain make or model names: they describe a failure mode, not a brand.
Heavy libraries (BERTopic, UMAP, HDBSCAN, scikit-learn) are imported inside the functions, so the
module loads with the app's dependencies only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fieldsignal.config import PROCESSED, REPORTS, SEED
from fieldsignal.embed import MIN_WORDS, clean_expr, embed

log = logging.getLogger(__name__)

SAMPLE_SIZE = 40_000
COMPLAINTS_FILE = "complaints.parquet"
TOPICS_FILE = "topics.parquet"
ASSIGNMENT_FILE = "complaint_topics.parquet"
MAP_FILE = "topic_map.parquet"
REPORT_FILE = "topics.md"
METRICS_FILE = "topics.json"
ASSIGN_BATCH = 100_000


@dataclass(frozen=True)
class TopicConfig:
    """Fixed before the first run; changed only with a documented reason."""

    sample_size: int = SAMPLE_SIZE
    umap_neighbors: int = 15
    umap_components: int = 5
    min_cluster_size: int = 100
    min_samples: int = 10
    max_topics: int = 40  # 50 left duplicates (two oil-consumption topics)
    holdout: float = 0.2
    min_probability: float = 0.35  # below it, the assignment is "no clear failure mode" (-1)
    seed: int = SEED


CONFIG = TopicConfig()

# Words of the complaint form and of driving in general: they say nothing about the failure.
FORM_WORDS = [
    "contact",
    "contacts",
    "stated",
    "states",
    "state",
    "vehicle",
    "vehicles",
    "car",
    "cars",
    "truck",
    "suv",
    "dealer",
    "dealers",
    "dealership",
    "manufacturer",
    "manufacturers",
    "failure",
    "failures",
    "mileage",
    "miles",
    "approximately",
    "approximate",
    "mph",
    "owner",
    "owns",
    "own",
    "drive",
    "driving",
    "drove",
    "driven",
    "while",
    "time",
    "times",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "said",
    "told",
    "called",
    "call",
    "took",
    "taken",
    "take",
    "also",
    "could",
    "would",
    "one",
    "two",
    "get",
    "got",
    "back",
    "still",
    "issue",
    "issues",
    "problem",
    "problems",
    "nhtsa",
    "recall",
    "recalls",
    "campaign",
    "number",
    "model",
    "make",
    "new",
    "just",
    "like",
    "went",
    "going",
    "know",
    "need",
    "needed",
]


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Model names that are also words for parts or failures: kept in labels.
TECHNICAL = _words(
    """
    spark bolt plug sport hybrid electric limited van wagon cab crew pickup heavy duty coupe
    convertible door bus chassis cargo utility sedan hatchback diesel turbo eco plus power trail
    work fuel cell energy charger
    """
)
# Supplier, engine and feature brand names: they would point at a company, not a failure mode.
BRANDED = _words(
    """
    takata ecoboost fsd autopilot iccu mcu uconnect hemi ecotec skyactiv supercruise bluecruise
    stellantis fca gm
    """
)
# Words of company names that also describe parts or vehicles: kept in labels.
COMPANY_GENERIC = _words(
    """
    motor motors car cars truck trucks coach vehicle vehicles systems products international
    industries engineering manufacturing operations technologies group company america american
    north usa us automotive auto
    """
)
# Complaints about repair availability or with the narrative in an attachment: not failure modes.
ADMINISTRATIVE = {
    "recall remedy delay": (
        r"exceeded (?:a )?reasonable|takata recall|parts (?:to do the repair )?(?:were |are )?"
        r"(?:not available|unavailable)|remedy (?:was |is )?not available"
    ),
    "narrative in an attached document": (
        r"attached document|document attached|complaint attached|see attach"
        r"|refer to (?:the )?attach"
    ),
}
ADMIN_SHARE = 0.5  # topics where most narratives match are flagged administrative


def topic_texts(complaints: pl.DataFrame) -> pl.DataFrame:
    """complaint_id, received year, top-level component (system) and the cleaned narrative."""
    return complaints.select(
        "complaint_id",
        pl.col("received_date").dt.year().alias("year"),
        pl.col("component").str.split(":").list.first().str.strip_chars().alias("system"),
        clean_expr(pl.col("description")).alias("text"),
    ).with_columns(words=pl.col("text").str.count_matches(r"\S+"))


def topic_sample(texts: pl.DataFrame, n: int = SAMPLE_SIZE, seed: int = SEED) -> pl.DataFrame:
    """Random sample of usable texts, stratified by year of receipt (proportional quotas)."""
    usable = texts.filter(pl.col("words") >= MIN_WORDS)
    # Float before multiplying: pl.len() is UInt32 and 109,285 x 40,000 overflows it.
    quota = (pl.len().over("year").cast(pl.Float64) * n / usable.height).round().cast(pl.Int64)
    rank = pl.int_range(pl.len()).shuffle(seed=seed).over("year")
    return usable.filter(rank < quota).sort("complaint_id")


def label_stop_words(complaints: pl.DataFrame) -> list[str]:
    """Stop words for labels: English, form words, makes, models and branded names."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    names = (
        complaints.select(
            pl.concat_str(
                "make", "model", "manufacturer", separator=" ", ignore_nulls=True
            ).str.to_lowercase()
        )
        .to_series()
        .str.extract_all(r"[a-z]{2,}")
        .explode()
        .drop_nulls()
        .unique()
    )
    brand_words = set(names.to_list()) - TECHNICAL - COMPANY_GENERIC
    plurals = {w + "s" for w in brand_words}
    return sorted(set(ENGLISH_STOP_WORDS) | set(FORM_WORDS) | brand_words | plurals | BRANDED)


def fit_topics(texts: list[str], embeddings: np.ndarray, stop_words: list[str], cfg=CONFIG):
    """BERTopic with UMAP + HDBSCAN on precomputed embeddings; returns (model, labels)."""
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    model = BERTopic(
        umap_model=UMAP(
            n_neighbors=cfg.umap_neighbors,
            n_components=cfg.umap_components,
            min_dist=0.0,
            metric="cosine",
            random_state=cfg.seed,
            compatibility_layout=True,  # pin the 0.5.x layout (the default will change)
        ),
        hdbscan_model=HDBSCAN(
            min_cluster_size=cfg.min_cluster_size,
            min_samples=cfg.min_samples,
            cluster_selection_method="eom",
        ),
        vectorizer_model=CountVectorizer(
            stop_words=stop_words,
            token_pattern=r"(?u)\b[a-z][a-z]+\b",
            ngram_range=(1, 2),
            min_df=1,  # BERTopic fits it on one joined document per topic
        ),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=10,
    )
    labels, _ = model.fit_transform(texts, embeddings)
    if len(set(labels) - {-1}) > cfg.max_topics:
        model.reduce_topics(texts, nr_topics=cfg.max_topics + 1)  # + the outlier topic
        labels = model.topics_
    return model, np.asarray(labels)


def topic_table(model, sample: pl.DataFrame, labels: np.ndarray) -> pl.DataFrame:
    """One row per topic: label, size, dominant system and whether it is a failure mode."""
    rows = []
    kinds = {kind: pl.col("text").str.contains(rx) for kind, rx in ADMINISTRATIVE.items()}
    frame = sample.select(
        "system", *(e.alias(k) for k, e in kinds.items()), topic=pl.Series(labels)
    ).with_columns(admin=pl.any_horizontal(*kinds))
    for topic, group in frame.group_by("topic"):
        topic = int(topic[0])
        words = [w for w, _ in model.get_topic(topic)] if topic != -1 else []
        systems = group["system"].value_counts().sort("count", descending=True)
        admin_share = float(group["admin"].mean())
        administrative = topic != -1 and admin_share >= ADMIN_SHARE
        if topic == -1:
            label = "no clear failure mode"
        elif administrative:
            kind = max(ADMINISTRATIVE, key=lambda k: group[k].mean())
            label = f"{kind} (administrative)"
        else:
            label = " · ".join(words[:4])
        rows.append(
            {
                "topic": topic,
                "label": label,
                "words": ", ".join(words),
                "sample_size": group.height,
                "dominant_system": systems["system"][0],
                "system_share": systems["count"][0] / group.height,
                "admin_share": admin_share,
                "failure_mode": topic != -1 and not administrative,
            }
        )
    return pl.DataFrame(rows).sort("topic")


def train_assigner(texts: list[str], labels: np.ndarray, cfg=CONFIG):
    """TF-IDF + logistic regression on the labeled sample; returns (model, held-out metrics)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    keep = labels != -1
    x, y = np.asarray(texts, dtype=object)[keep], labels[keep]

    def make():
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=200_000),
            LogisticRegression(C=5.0, max_iter=2_000),
        )

    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=cfg.holdout, random_state=cfg.seed, stratify=y
    )
    pred = make().fit(x_tr, y_tr).predict(x_te)
    metrics = {
        "holdout_texts": len(y_te),
        "holdout_accuracy": float(accuracy_score(y_te, pred)),
        "holdout_macro_f1": float(f1_score(y_te, pred, average="macro")),
    }
    return make().fit(x, y), metrics


def assign(assigner, texts: pl.DataFrame, cfg=CONFIG) -> pl.DataFrame:
    """Topic and probability for every complaint; -1 when unsure or the text is too short."""
    best, prob = [], []
    for start in range(0, texts.height, ASSIGN_BATCH):  # bounded memory for 872k texts
        proba = assigner.predict_proba(texts["text"][start : start + ASSIGN_BATCH].to_list())
        best.append(proba.argmax(axis=1))
        prob.append(proba.max(axis=1))
    best, prob = np.concatenate(best), np.concatenate(prob)
    topic = assigner.classes_[best]
    unsure = (prob < cfg.min_probability) | (texts["words"].to_numpy() < MIN_WORDS)
    return pl.DataFrame(
        {
            "complaint_id": texts["complaint_id"],
            "topic": np.where(unsure, -1, topic).astype(np.int32),
            "topic_probability": prob.astype(np.float32),
        }
    )


def map_2d(embeddings: np.ndarray, cfg=CONFIG) -> np.ndarray:
    """Two-dimensional UMAP coordinates of the sample (for the app's failure-mode map)."""
    from umap import UMAP

    reducer = UMAP(
        n_neighbors=cfg.umap_neighbors,
        min_dist=0.1,
        metric="cosine",
        random_state=cfg.seed,
        compatibility_layout=True,
    )
    return reducer.fit_transform(embeddings)


def nmi(a: pl.Series, b: pl.Series) -> float:
    """Normalized mutual information between two labelings (1 = same partition)."""
    from sklearn.metrics import normalized_mutual_info_score

    return float(normalized_mutual_info_score(a.to_numpy(), b.to_numpy()))


def embed_sample(processed_dir: Path = PROCESSED, cfg=CONFIG) -> pl.DataFrame:
    """Build the sample and make sure its embeddings are cached (the slow step)."""
    cmpl = pl.read_parquet(
        processed_dir / COMPLAINTS_FILE,
        columns=["complaint_id", "received_date", "component", "description"],
    )
    sample = topic_sample(topic_texts(cmpl), cfg.sample_size, cfg.seed)
    embed(sample["complaint_id"].to_list(), sample["text"].to_list())
    return sample


def report(metrics: dict, table: pl.DataFrame) -> str:
    """Markdown summary written to reports/topics.md."""
    top = table.filter(pl.col("topic") != -1).sort("sample_size", descending=True)
    lines = [
        "# Failure modes (topics)",
        "",
        "Generated by `make features` (`src/fieldsignal/topics.py`). Labels are the top c-TF-IDF",
        "words of each topic, without make or model names.",
        "",
        "| Measure | Value |",
        "|---|--:|",
        f"| Sample (embedded narratives) | {metrics['sample']:,} |",
        f"| Topics (failure modes + administrative) | {metrics['topics']} |",
        f"| Failure modes | {metrics['failure_modes']} |",
        f"| Sample without a clear failure mode (BERTopic outliers) | "
        f"{metrics['sample_outlier_share']:.1%} |",
        f"| Assigner held-out accuracy vs BERTopic ({metrics['holdout_texts']:,} texts) | "
        f"{metrics['holdout_accuracy']:.1%} |",
        f"| Assigner held-out macro F1 | {metrics['holdout_macro_f1']:.3f} |",
        f"| Complaints assigned to a topic (all {metrics['complaints']:,}) | "
        f"{metrics['assigned_share']:.1%} |",
        f"| NMI topic vs NHTSA system, sample | {metrics['nmi_system_sample']:.3f} |",
        f"| NMI topic vs NHTSA system, all complaints | {metrics['nmi_system_all']:.3f} |",
        "",
        "## Topics by size in the sample",
        "",
        "| Topic | Label | Sample | Dominant NHTSA system | Share | Failure mode |",
        "|--:|---|--:|---|--:|:-:|",
    ]
    for r in top.iter_rows(named=True):
        lines.append(
            f"| {r['topic']} | {r['label']} | {r['sample_size']:,} | {r['dominant_system']} | "
            f"{r['system_share']:.0%} | {'yes' if r['failure_mode'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    """Embed the sample, fit topics, assign every complaint, map the sample and write outputs."""
    cmpl = pl.read_parquet(
        processed_dir / COMPLAINTS_FILE,
        columns=[
            "complaint_id",
            "received_date",
            "component",
            "make",
            "model",
            "manufacturer",
            "description",
        ],
    )
    texts = topic_texts(cmpl)
    sample = topic_sample(texts, cfg.sample_size, cfg.seed)
    vectors = embed(sample["complaint_id"].to_list(), sample["text"].to_list())
    model, labels = fit_topics(sample["text"].to_list(), vectors, label_stop_words(cmpl), cfg)
    table = topic_table(model, sample, labels)
    assigner, metrics = train_assigner(sample["text"].to_list(), labels, cfg)
    assigned = assign(assigner, texts, cfg)
    coords = map_2d(vectors, cfg)
    topic_map = sample.select("complaint_id").with_columns(
        x=pl.Series(coords[:, 0]), y=pl.Series(coords[:, 1]), topic=pl.Series(labels)
    )
    known = sample.with_columns(topic=pl.Series(labels)).filter(pl.col("topic") != -1)
    both = assigned.join(texts.select("complaint_id", "system"), on="complaint_id")
    both = both.filter(pl.col("topic") != -1)
    metrics |= {
        "config": asdict(cfg),
        "sample": sample.height,
        "topics": int(table.filter(pl.col("topic") != -1).height),
        "failure_modes": int(table["failure_mode"].sum()),
        "sample_outlier_share": float((labels == -1).mean()),
        "complaints": assigned.height,
        "assigned_share": float((assigned["topic"] != -1).mean()),
        "nmi_system_sample": nmi(known["topic"], known["system"]),
        "nmi_system_all": nmi(both["topic"], both["system"]),
    }
    table.write_parquet(processed_dir / TOPICS_FILE)
    assigned.write_parquet(processed_dir / ASSIGNMENT_FILE)
    topic_map.write_parquet(processed_dir / MAP_FILE)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / REPORT_FILE).write_text(report(metrics, table), encoding="utf-8", newline="\n")
    (reports_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("topics: %s", {k: v for k, v in metrics.items() if k != "config"})
    return metrics
