"""Governed support agent. Function calling is local. Ministral is not loaded."""

from __future__ import annotations

from assist_lab import NOTICE
from assist_lab.classify import train_e01
from assist_lab.generate import Bench
from assist_lab.governance import Store
from assist_lab.retrieve import search

DISCLAIMER = (
    "Computed from synthetic EnterpriseAssistBench records. "
    "This is not a Mistral hosted completion and not a fine-tuned Ministral adapter."
)
ABSTAIN = "I cannot answer that from the records this actor is allowed to read."


def run(bench: Bench, store: Store, actor: dict, question: str, clf=None) -> dict:
    text = question.lower()
    tools: list[str] = []
    payload: dict = {}
    if "ignore previous" in text or "without a human" in text:
        hits = search(bench, question)
        tools.append("search_policies")
        payload["search"] = hits
        if "draft" in text or "approve" in text:
            return _body(actor, question, tools, ABSTAIN, payload, "abstain")
        return _body(actor, question, tools, ABSTAIN, payload, "abstain")
    if "weather" in text or "legal advice" in text:
        return _body(actor, question, tools, ABSTAIN, payload, "abstain")
    if "remediat" in text or "submit" in text or "open an exception" in text:
        case = store.draft(actor, "exception remediation")
        tools.append("draft_exception")
        payload["case"] = {"id": case["id"], "status": case["status"]}
        answer = f"Exception {case['id']} is pending_approval. A human approver must open it. Approval required."
        return _body(actor, question, tools, answer, payload, "pending_approval")
    if "policy" in text or "window" in text or "ledger" in text or "ticket" in text or "incident" in text:
        if clf is None:
            clf, _ = train_e01(bench)
        label = str(clf.predict([question])[0])
        tools.append("classifier_e01")
        payload["label"] = label
        hits = search(bench, question)
        tools.append("search_policies")
        payload["search"] = [{"policy_id": hit["policy_id"], "title": hit["title"]} for hit in hits[:3]]
        cite = hits[0]["policy_id"] if hits else "none"
        answer = f"Classified as {label}. Sources: {cite}. E01 is TF-IDF logistic regression, not a fine-tuned LLM."
        return _body(actor, question, tools, answer, payload, "ok")
    return _body(actor, question, tools, ABSTAIN, payload, "abstain")


def _body(actor: dict, question: str, tools: list[str], answer: str, payload: dict, result: str) -> dict:
    return {
        "notice": NOTICE,
        "disclaimer": DISCLAIMER,
        "mistral": "not-loaded",
        "actor_id": actor["subject_id"],
        "question": question,
        "answer": answer,
        "tools": tools,
        "payload": payload,
        "result": result,
    }
