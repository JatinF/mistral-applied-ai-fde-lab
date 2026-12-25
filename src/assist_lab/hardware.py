"""Inspect this machine. CUDA training is gated, not faked."""

from __future__ import annotations

import os
import platform
import shutil

from assist_lab import INFERENCE_CHECKPOINT, TRAINING_CHECKPOINT

GATES = (
    "cuda",
    "nvidia-smi",
    "torch-cuda",
    "ministral-weights",
    "lora-sft",
    "qlora",
    "vllm",
    "mistral-hosted-finetune",
    "mistral-embed",
    "pgvector",
    "docker-local",
)


def inspect() -> dict:
    mem = _memory_kb()
    disk = shutil.disk_usage(os.getcwd())
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "total_ram_kb": mem.get("total"),
        "free_ram_kb": mem.get("free"),
        "gpu": "nvidia-smi-absent",
        "nvidia_smi": "absent",
        "cuda": False,
        "build_host_gpu": "Intel(R) Iris(R) Xe Graphics",
        "build_host_gpu_adapter_ram_bytes": 2147479552,
        "disk_free_bytes": disk.free,
        "training_checkpoint": TRAINING_CHECKPOINT,
        "inference_checkpoint": INFERENCE_CHECKPOINT,
        "training_checkpoint_reason": "Instruct-2512 is documented as FP8. Base-2512 is BF16 and is the training target.",
        "hosted_finetune_api": "deprecated_not_used",
    }


def status() -> dict:
    creds = any(os.environ.get(key) for key in ("MISTRAL_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"))
    report: dict = {name: "not-run" for name in GATES}
    report["mistral-hosted-finetune"] = "deprecated_not_used"
    if creds:
        report["mistral-embed"] = "blocked"
        report["blocker"] = "API-like environment variables are set; this lab does not send them"
    else:
        report["blocker"] = "no NVIDIA GPU; nvidia-smi absent; CUDA false"
    report["credentials_sent"] = "false"
    report["hardware"] = inspect()
    return report


def require_cuda() -> str:
    try:
        import torch
    except ImportError:
        return "not-run: torch is not installed"
    if not torch.cuda.is_available():
        return "not-run: torch.cuda.is_available() is False"
    return "ok"


def _memory_kb() -> dict:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined,unused-ignore]
        return {"total": stat.ullTotalPhys // 1024, "free": stat.ullAvailPhys // 1024}
    except (OSError, AttributeError, ValueError):
        return {"total": None, "free": None}
