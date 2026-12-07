# Deep learning notes (executable concepts, not a trained Ministral)

- Transformer decoder: stacked self-attention + MLP.
- Ministral 3 documents grouped-query attention and a 256k context window; those claims are from the model card, unverified on this host.
- LoRA: freeze W, train BA with rank r. QLoRA: NF4 weights + LoRA adapters.
- Gradient accumulation: effective batch = micro-batch × steps.
- Mixed precision: BF16 on Ampere+; this host has no CUDA.
- KV cache: store K/V per layer for autoregressive decode; vLLM pages the cache.
- Tokenization: use `mistral-common` with the Ministral tokenizer, not a generic Llama template, when weights are loaded.

No notebook cells here execute GPU kernels.
