# Architecture

This workstation has Intel Iris Xe graphics, no `nvidia-smi`, and no CUDA. Ministral 3B is not loaded.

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

Training-compatible checkpoint: `mistralai/Ministral-3-3B-Base-2512` (BF16, Apache-2.0). Inference checkpoint `mistralai/Ministral-3-3B-Instruct-2512` is documented as FP8 and is not the training default. Mistral hosted fine-tuning jobs are documented as deprecated and are not called.

vLLM serve notes from the model card (`tokenizer_mode mistral`, `--enable-auto-tool-choice`) stay in `docs/serving.md`. They were not executed.
