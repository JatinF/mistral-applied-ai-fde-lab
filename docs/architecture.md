# Architecture

This workstation has Intel Iris Xe graphics, no `nvidia-smi`, and no CUDA. Ministral 3B is not loaded.

```mermaid
flowchart LR
  userNode[Analyst]
  apiNode[Local API]
  clfNode[E01 TF-IDF]
  ragNode[Lexical retrieval]
  humanNode[Human approver]
  gpuNode[CUDA training gate]
  userNode --> apiNode
  apiNode --> clfNode
  apiNode --> ragNode
  apiNode --> humanNode
  gpuNode -.->|not-run| clfNode
```

Training-compatible checkpoint: `mistralai/Ministral-3-3B-Base-2512` (BF16, Apache-2.0). Inference checkpoint `mistralai/Ministral-3-3B-Instruct-2512` is documented as FP8 and is not the training default. Mistral hosted fine-tuning jobs are documented as deprecated and are not called.

vLLM serve notes from the model card (`tokenizer_mode mistral`, `--enable-auto-tool-choice`) stay in `docs/serving.md`. They were not executed.
