"""E01: TF-IDF logistic regression. This is a baseline, not a fine-tuned LLM."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

from assist_lab.generate import Bench, split_rows


def train_e01(bench: Bench) -> tuple[Pipeline, dict]:
    train = split_rows(bench, "train")
    val = split_rows(bench, "validation")
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=200, random_state=53)),
        ]
    )
    pipe.fit([row["input"] for row in train], [row["label"] for row in train])
    val_pred = pipe.predict([row["input"] for row in val])
    val_true = [row["label"] for row in val]
    return pipe, _scores("validation", val_true, val_pred)


def evaluate_split(pipe: Pipeline, bench: Bench, split: str) -> dict:
    rows = split_rows(bench, split)
    pred = pipe.predict([row["input"] for row in rows])
    true = [row["label"] for row in rows]
    return _scores(split, true, pred)


def _scores(split: str, true: list[str], pred: list) -> dict:
    return {
        "experiment": "E01",
        "split": split,
        "n": len(true),
        "accuracy": round(float(accuracy_score(true, pred)), 4),
        "precision_macro": round(float(precision_score(true, pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(true, pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(true, pred, average="macro", zero_division=0)), 4),
        "model": "tfidf_logistic_regression",
        "not_a_finetuned_llm": True,
    }
