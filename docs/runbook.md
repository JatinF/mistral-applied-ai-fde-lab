# Runbook

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m assist_lab.experiments
.\.venv\Scripts\python.exe training\sft_lora.py
.\.venv\Scripts\python.exe -m assist_lab --host 127.0.0.1 --port 8772
```

Do not start vLLM or download Ministral weights without disk, a GPU, and a cost decision. GitHub Actions does not train.
