"""Lexical retrieval stand-in. Mistral Embed and pgvector are not-run."""

from __future__ import annotations

from assist_lab.generate import Bench, split_rows


def search(bench: Bench, query: str, k: int = 5) -> list[dict]:
    tokens = {token for token in query.lower().replace("-", " ").split() if len(token) > 3}
    scored = []
    for policy in bench.policies:
        hay = f"{policy['title']} {policy['text']} {policy['topic']}".lower()
        score = sum(1 for token in tokens if token in hay)
        if policy["topic"] in query.lower():
            score += 3
        if score:
            scored.append({**policy, "score": score, "untrusted_document": True, "mode": "lexical_not_mistral_embed"})
    scored.sort(key=lambda row: (-row["score"], row["policy_id"]))
    return scored[:k]


def retrieval_metrics(bench: Bench, split: str = "test", k: int = 5) -> dict:
    rows = [row for row in split_rows(bench, split) if row["task"] == "classification" and row["label"] != "abstain"]
    hits = 0
    mrr = 0.0
    for row in rows:
        ranked = search(bench, row["input"], k)
        ids = [item["policy_id"] for item in ranked]
        if row["gold_policy"] in ids:
            hits += 1
            mrr += 1.0 / (ids.index(row["gold_policy"]) + 1)
    n = len(rows) or 1
    return {
        "experiment": "E04_lexical_standin",
        "split": split,
        "n": len(rows),
        "recall_at_5": round(hits / n, 4),
        "mrr": round(mrr / n, 4),
        "embedder": "lexical_not_mistral_embed",
    }
