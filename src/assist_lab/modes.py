"""Three execution modes. Never promote LOCAL_TEST as GPU training."""

LOCAL_TEST = "LOCAL_TEST"
REAL_MODEL = "REAL_MODEL"
GPU_TRAIN_SERVE = "GPU_TRAIN_SERVE"

DEFAULT_MODE = LOCAL_TEST


def describe() -> dict:
    return {
        "active": DEFAULT_MODE,
        LOCAL_TEST: "Synthetic bench, E01, lexical retrieval, FastAPI, pytest. Mock inference is labeled.",
        REAL_MODEL: "not-run: Ministral weights are not loaded; MISTRAL_API_KEY is not sent.",
        GPU_TRAIN_SERVE: "not-run: nvidia-smi absent, CUDA false, torch extras optional.",
    }
