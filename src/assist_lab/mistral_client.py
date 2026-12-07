"""Mistral SDK adapter. Never silently substitutes a mock completion."""

from assist_lab import INFERENCE_CHECKPOINT, NOTICE


def hosted_chat(prompt: str) -> dict:
    del prompt
    return {
        "notice": NOTICE,
        "status": "not-run",
        "reason": "This lab does not call the Mistral hosted API. No mock completion is returned.",
        "model": INFERENCE_CHECKPOINT,
        "hosted_finetune_api": "deprecated_not_used",
    }
