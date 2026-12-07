.PHONY: test experiments train-lora

test:
	python -m pytest

experiments:
	python -m assist_lab.experiments

train-lora:
	python training/sft_lora.py
