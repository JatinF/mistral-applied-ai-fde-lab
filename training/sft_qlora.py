"""QLoRA path. bitsandbytes needs a CUDA GPU. This host does not have one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assist_lab import TRAINING_CHECKPOINT
from assist_lab.hardware import require_cuda


def main() -> int:
    gate = require_cuda()
    report = {
        "experiment": "E07",
        "method": "qlora",
        "checkpoint": TRAINING_CHECKPOINT,
        "status": "not-run" if gate != "ok" else "would_train",
        "blocker": gate,
    }
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/e07_qlora.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 2 if gate != "ok" else 0


if __name__ == "__main__":
    raise SystemExit(main())
