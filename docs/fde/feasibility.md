# Technical feasibility (this workstation)

LOCAL_TEST is feasible: dataset factory, E01, lexical RAG, governed tools, FastAPI.

REAL_MODEL is blocked: no Ministral weights on disk, hosted API not called.

GPU_TRAIN_SERVE is blocked: Intel Iris Xe, nvidia-smi absent, CUDA false.

Hosted Mistral fine-tuning is documented as deprecated; self-managed PEFT/TRL is the training path when CUDA exists.
