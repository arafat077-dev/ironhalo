# Contributing

Thanks for your interest in IronHalo.

## Set up

```bash
conda create -n ironhalo python=3.11 -y
conda activate ironhalo
pip install -r requirements.txt
pytest -q
```

## Ground rules

1. **The stop never waits for the AI.** Anything that touches `ironhalo/rules.py`, `ironhalo/pipeline.py` or the
   STOP command must keep the fast path deterministic and fast. Agent features belong in `ironhalo/agent.py` and
   `ironhalo/tools.py`.
2. **Guardrails live in code.** A new agent tool enforces its own limits in `tools.py`; the prompt is not a
   safety mechanism.
3. **Thresholds live in `configs/settings.yaml`**, not in code.
4. **Tests come with changes.** `pytest -q` and `python evaluate.py` (6/6, no missed or false stops) must pass;
   CI runs both on Linux and Windows.
5. **Never commit secrets.** API keys go in `.env` (git-ignored) or Colab Secrets.

Style: `ruff check .` (configured in `pyproject.toml`).
