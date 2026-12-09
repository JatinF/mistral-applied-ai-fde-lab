# Architecture

This workstation has Intel Iris Xe graphics, no `nvidia-smi`, and no CUDA. Ministral 3B is not loaded.

![Enterprise assist lab: analyst and approver, the FastAPI service, the locally measured benchmark, classifier, retrieval and governance, and the CUDA train-and-serve path.](diagrams/sketch-architecture.svg)

![Experiments E01 to E10: which ran on this workstation and which need Ministral weights on a CUDA GPU or the Mistral API.](diagrams/sketch-experiments.svg)

Training-compatible checkpoint: `mistralai/Ministral-3-3B-Base-2512` (BF16, Apache-2.0). Inference checkpoint `mistralai/Ministral-3-3B-Instruct-2512` is documented as FP8 and is not the training default. Mistral hosted fine-tuning jobs are documented as deprecated and are not called.

vLLM serve notes from the model card (`tokenizer_mode mistral`, `--enable-auto-tool-choice`) stay in `docs/serving.md`. They were not executed.
