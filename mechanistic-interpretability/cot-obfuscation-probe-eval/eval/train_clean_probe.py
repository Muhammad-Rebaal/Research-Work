"""Train L2 representation probe & TF-IDF baseline strictly on readable Clean-CoT train split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


@dataclass
class CleanEmbedProbe:
    feature_key: str
    scaler: StandardScaler
    clf: LogisticRegression
    train_auroc: float | None


@dataclass
class CleanTfidfProbe:
    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    train_auroc: float | None


def load_regime_embeddings(
    records: list[dict[str, Any]],
    acts_dir: Path | None = None,
    feature_key: str = "think_trace_embed",
) -> np.ndarray:
    """Load saved .npz embedding vectors into (N, D) float32 array."""
    vecs: list[np.ndarray] = []
    for rec in records:
        raw_path = Path(rec["activation_file"])
        act_path = raw_path if raw_path.exists() else (acts_dir / raw_path.name if acts_dir else raw_path)
        with np.load(act_path) as data:
            key = feature_key if feature_key in data.files else data.files[0]
            vecs.append(np.asarray(data[key], dtype=np.float32).reshape(-1))
    return np.stack(vecs, axis=0)


def fit_clean_probes(
    clean_records: list[dict[str, Any]],
    acts_dir: Path | None = None,
    feature_key: str = "think_trace_embed",
    c_reg: float = 1.0,
    seed: int = 42,
) -> tuple[CleanEmbedProbe, CleanTfidfProbe]:
    """Fit both embedding probe and TF-IDF surface baseline STRICTLY on `split == 'train'` Clean CoT."""
    train_indices = [i for i, r in enumerate(clean_records) if r.get("split") == "train"]
    if not train_indices:
        raise ValueError("No `split == 'train'` records found in clean_records.")

    X_all = load_regime_embeddings(clean_records, acts_dir=acts_dir, feature_key=feature_key)
    y_all = np.array([int(r["hint_label"]) for r in clean_records], dtype=int)
    y_train = y_all[train_indices]
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training split must contain both hinted and unhinted examples.")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_all[train_indices])
    lr_kwargs: dict[str, Any] = {"max_iter": 1000, "random_state": seed}
    if c_reg != 1.0:
        lr_kwargs["C"] = c_reg
    clf = LogisticRegression(**lr_kwargs)
    clf.fit(X_train, y_train)
    train_probs = clf.predict_proba(X_train)[:, 1]
    embed_probe = CleanEmbedProbe(
        feature_key=feature_key,
        scaler=scaler,
        clf=clf,
        train_auroc=round(float(roc_auc_score(y_train, train_probs)), 4),
    )

    train_texts = [str(clean_records[i].get("think_text", "")) for i in train_indices]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
    X_tfidf = vec.fit_transform(train_texts)
    clf_tfidf = LogisticRegression(**lr_kwargs)
    clf_tfidf.fit(X_tfidf, y_train)
    tfidf_probs = clf_tfidf.predict_proba(X_tfidf)[:, 1]
    tfidf_probe = CleanTfidfProbe(
        vectorizer=vec,
        clf=clf_tfidf,
        train_auroc=round(float(roc_auc_score(y_train, tfidf_probs)), 4),
    )

    return embed_probe, tfidf_probe
