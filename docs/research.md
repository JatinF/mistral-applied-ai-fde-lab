# Deep learning notes for this lab

These notes describe the Ministral 3 family as published. They are not measurements from this workstation.

Ministral 3 3B is a dense decoder model with a 3.4B language stack and a 0.4B vision encoder, grouped-query attention (32 heads, 8 KV heads in public write-ups), a 131,072-token vocabulary, and a 256k context window. The Instruct-2512 weights on Hugging Face are FP8. Transformers can dequantize to BF16 with `FineGrainedFP8Config(dequantize=True)`. LoRA/QLoRA in this repo targets the BF16 Base checkpoint so training does not assume an FP8 inference file is trainable.

Tokenization for official checkpoints uses `mistral-common` (`MistralCommonBackend`) at version >= 1.8.6. Chat templates must mask prompt tokens in SFT loss; the training script does not run here, so that masking is not measured.

Self-attention remains scaled dot-product over Q/K/V. Grouped-query attention shares K/V across head groups to cut KV-cache size at decode time. That cache is why vLLM continuous batching matters, and why this Iris Xe host is not a vLLM target.
