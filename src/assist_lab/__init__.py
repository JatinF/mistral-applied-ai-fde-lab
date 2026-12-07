"""Local Mistral FDE lab. Ministral weights are not loaded on this workstation."""

NOTICE = "SYNTHETIC_ASSIST_NOT_A_MISTRAL_CUSTOMER"
__version__ = "0.1.0"
TRAINING_CHECKPOINT = "mistralai/Ministral-3-3B-Base-2512"
INFERENCE_CHECKPOINT = "mistralai/Ministral-3-3B-Instruct-2512"
TRAINING_PRECISION = "BF16"
INFERENCE_PRECISION = "FP8"
MODEL_LICENSE = "Apache-2.0"
