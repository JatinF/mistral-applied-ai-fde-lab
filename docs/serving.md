# Serving notes (unexecuted)

From https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512

```text
vllm serve mistralai/Ministral-3-3B-Instruct-2512 \
  --tokenizer_mode mistral --config_format mistral --load_format mistral \
  --enable-auto-tool-choice --tool-call-parser mistral
```

Requires vLLM >= 0.12.0, mistral-common >= 1.8.6, and a CUDA GPU. Not run on this workstation.
