# Mistral Applied AI FDE Lab

Synthetic enterprise support and finance assistant for Applied AI / Forward Deployed ML work. Records are fixtures. Nothing here is a customer ticket or a payment.

`SYNTHETIC_ASSIST_NOT_A_MISTRAL_CUSTOMER`

Published tree: [https://github.com/JatinF/mistral-applied-ai-fde-lab](https://github.com/JatinF/mistral-applied-ai-fde-lab)

This tree does **not** load Ministral weights. There is no NVIDIA GPU on the build host (`nvidia-smi` absent, CUDA false). LoRA, QLoRA, vLLM, and Mistral Embed are **not-run**. E01 is TF-IDF logistic regression and is not a fine-tuned LLM.

## Checkpoints

| Use | Hugging Face id | Precision | License |
| --- | --- | --- | --- |
| Training (default) | `mistralai/Ministral-3-3B-Base-2512` | BF16 | Apache-2.0 |
| Inference | `mistralai/Ministral-3-3B-Instruct-2512` | FP8 | Apache-2.0 |

The Instruct file is the wrong default for SFT. Mistral hosted fine-tuning jobs are documented as deprecated and are not called.

## Architecture

```mermaid
---
config:
  look: handDrawn
  theme: neutral
---
flowchart TB
  analystNode[Analyst]
  approverNode[Human approver]
  apiNode[FastAPI port 8772]

  subgraph localBand[LOCAL_TEST measured]
    benchNode[EnterpriseAssistBench seed 53]
    clfNode[E01 TF-IDF logistic regression]
    ragNode[Lexical retrieval]
    storeNode[SQLite governance]
  end

  subgraph gpuBand[GPU_TRAIN_SERVE not-run]
    baseNode[Ministral 3B Base BF16]
    loraNode[LoRA QLoRA TRL]
    vllmNode[vLLM serve]
    cudaNode[CUDA gate]
  end

  analystNode --> apiNode
  approverNode --> apiNode
  apiNode --> clfNode
  apiNode --> ragNode
  apiNode --> storeNode
  benchNode --> clfNode
  benchNode --> ragNode
  storeNode -->|pending_approval| approverNode
  cudaNode -.->|blocked Iris Xe| loraNode
  baseNode -.-> loraNode
  loraNode -.-> vllmNode
```

## Quick start

```powershell
& "C:\Users\Jatin\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m assist_lab.experiments
.\.venv\Scripts\python.exe training\sft_lora.py
```

The LoRA script exits 2 on this host and writes a not-run report.

## Experiments

| Id | Configuration | This host |
| --- | --- | --- |
| E01 | TF-IDF logistic regression | Measured |
| E02 | Unmodified Ministral 3B | not-run |
| E03 | Prompt-optimized Ministral | not-run |
| E04 | Lexical RAG stand-in | Measured (not Mistral Embed) |
| E05 | Hybrid RAG + rerank | not-run |
| E06 | LoRA SFT | Script present, CUDA gate |
| E07 | QLoRA | Script present, CUDA gate |
| E08 | Fine-tune + RAG | not-run |
| E09 | Mistral tool-calling | not-run |
| E10 | Quantized vs BF16 | not-run |

## What was run on this workstation

Local mode `LOCAL_TEST`. Duration **344.558 ms**. Bench checksum `ec7d3b809e52ab66f3ccc98bc77f99d404bad9cd06a62e2a4c34174cd2cf57be`. Seed 53. 5,500 synthetic examples (4000/500/500/300/200). Pytest **8 passed**. Release **NO-GO**.

| Measurement | Value |
| --- | --- |
| E01 validation F1 macro | 1.0 (n=500, TF-IDF + logistic regression) |
| E01 held-out test F1 macro | 1.0 (n=500) |
| E01 distribution-shift F1 macro | 0.5 (n=300, accuracy 0.6) |
| E04 lexical Recall@5 / MRR | 1.0 / 1.0 (not Mistral Embed) |
| Injection | abstain, no `draft_exception` |
| Analyst cannot open exception | true |
| Approver opened | open |
| GPU hours / tokens / price | null / 0 / null |
| LoRA (`training/sft_lora.py`) | exit 2, `not-run: torch is not installed` |

E01 scores 1.0 on English template tickets because labels are linearly separable in the synthetic stems. The same classifier drops to **F1 0.5** on French/Spanish shift rows. That is a measured negative finding: the classical baseline is not a production multilingual model, and it is not a fine-tuned LLM.

## Honesty limits

- Windows 11, Intel i7-1185G7-class CPU, 32 GB RAM (32916868 KB visible), Intel Iris Xe ~2 GB, F: disk free ~418 GB. No CUDA.
- Docker was not built.
- React UI was not built (`frontend/index.html` is a static notice).
- Resume bullets that claim a fine-tuned Ministral adapter wait for a recorded CUDA run.

## License

MIT for original lab code. Ministral weights remain Apache-2.0.
