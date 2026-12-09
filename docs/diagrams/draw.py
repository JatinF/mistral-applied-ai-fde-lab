"""Architecture diagram definitions.

Writes docs/diagrams/sketch-*.svg. Edit the specs here, never the SVGs.
Output is deterministic (seeded jitter).
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "Enterprise assist lab: measured locally, GPU path ready",
        "subtitle": "SYNTHETIC_ASSIST_NOT_A_MISTRAL_CUSTOMER. Records are fixtures. "
        "Dashed boxes need a CUDA GPU; this host has Intel Iris Xe.",
        "rows": [
            {
                "label": "People",
                "color": "gray",
                "boxes": [
                    ("an", "Analyst", "cannot open an exception", "white"),
                    ("ap", "Human approver", "opens the exception", "white"),
                ],
            },
            {
                "label": "Service",
                "color": "blue",
                "boxes": [("api", "FastAPI :8772", "bearer → role", "blue")],
            },
            {
                "label": "Measured on this host (LOCAL_TEST, 344.558 ms)",
                "color": "green",
                "boxes": [
                    ("bench", "EnterpriseAssistBench", "seed 53 · 5,500 examples", "green"),
                    ("clf", "E01 TF-IDF + logreg", "F1 1.0 held-out\nF1 0.5 on FR/ES shift",
                     "green"),
                    ("rag", "E04 lexical retrieval", "Recall@5 1.0 · MRR 1.0", "green"),
                    ("gov", "SQLite governance", "injection → abstain\npending_approval",
                     "yellow"),
                ],
            },
            {
                "label": "GPU train and serve path (needs CUDA)",
                "color": "gray",
                "fill": "white",
                "dash": "6 5",
                "chain": True,
                "boxes": [
                    ("base", "Ministral 3B Base", "BF16 · Apache-2.0"),
                    ("lora", "LoRA / QLoRA (TRL)", "training/sft_lora.py\nexits 2 without torch"),
                    ("vllm", "vLLM serve", "Ministral 3B Instruct FP8"),
                ],
            },
        ],
        "edges": [
            ("an", "api", None),
            ("ap", "api", None),
            ("api", "clf", None),
            ("api", "rag", None),
            ("api", "gov", None),
            ("bench", "clf", None),
        ],
        "notes": ["GPU hours null · tokens 0 · price null. Release NO-GO."],
    },
    "sketch-experiments": {
        "title": "Experiments E01–E10",
        "subtitle": "Solid boxes ran on this workstation. Dashed boxes need Ministral "
        "weights on a CUDA GPU or the Mistral API.",
        "rows": [
            {
                "label": "Ran here",
                "color": "green",
                "boxes": [
                    ("e01", "E01 TF-IDF logreg", "F1 1.0 · shift F1 0.5", "green"),
                    ("e04", "E04 lexical RAG", "stand-in for Mistral Embed", "green"),
                ],
            },
            {
                "label": "Scripts present, gated on CUDA",
                "color": "orange",
                "fill": "white",
                "dash": "6 5",
                "boxes": [
                    ("e06", "E06 LoRA SFT", None),
                    ("e07", "E07 QLoRA", None),
                ],
            },
            {
                "label": "Need Ministral weights or the Mistral API",
                "color": "gray",
                "fill": "white",
                "dash": "6 5",
                "cols": 3,
                "boxes": [
                    ("e02", "E02 unmodified Ministral 3B", None),
                    ("e03", "E03 prompt-optimized", None),
                    ("e05", "E05 hybrid RAG + rerank", None),
                    ("e08", "E08 fine-tune + RAG", None),
                    ("e09", "E09 tool calling", None),
                    ("e10", "E10 quantized vs BF16", None),
                ],
            },
        ],
        "edges": [],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
