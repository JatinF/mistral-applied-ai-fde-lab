import subprocess
import sys
from pathlib import Path


def test_lora_script_exits_not_run() -> None:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "training" / "sft_lora.py")],
        check=False,
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "not-run" in proc.stdout
    assert "Ministral-3-3B-Base-2512" in proc.stdout
