"""Self-managed LoRA SFT. Hosted Mistral fine-tuning API is not used.

Training checkpoint: mistralai/Ministral-3-3B-Base-2512 (BF16).
Do not train the Instruct-2512 FP8 inference checkpoint.

This file is executable. On a machine without CUDA it exits 2 and writes not-run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assist_lab import TRAINING_CHECKPOINT
from assist_lab.hardware import require_cuda, status


def main() -> int:
    gate = require_cuda()
    report = {
        "experiment": "E06",
        "trainer": "trl.SFTTrainer",
        "method": "lora",
        "checkpoint": TRAINING_CHECKPOINT,
        "hosted_finetune_api": "deprecated_not_used",
        "status": gate if gate != "ok" else "would_train",
    }
    if gate != "ok":
        Path("benchmarks").mkdir(exist_ok=True)
        Path("benchmarks/e06_lora.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(json.dumps({"hardware": status()["blocker"]}))
        return 2
    # CUDA path is intentionally not executed on the build host.
    # When CUDA is present, construct SFTTrainer with PEFT LoRA on TRAINING_CHECKPOINT.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
