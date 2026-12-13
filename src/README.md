# `src/` — original Phase 1–4 code (legacy)

This package is the project's original code for the Phase 3 zero-shot baselines (`evaluation/`), the original Phase 4 gradient and CKA analysis (`analysis/`), its plots (`visualization/`) and the shared model loader (`models/load_model.py`). It produced `results/phase3/` and `results/phase4/`, and is kept unchanged as the record of how those results were made.

It is **not** the maintained implementation:
- The Phase 4 gradient measurement here is invalid (taken at LoRA initialisation, where every `lora_A` gradient is zero). It is superseded by `scripts/phase4_repaired/`.
- The Phase 3 XorQA and part of the XQuAD evaluation have known bugs; no conclusion uses Phase 3.
- Details: `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md` §6–10.

The modules import `models.load_model`, so run them with `src/` on the path, e.g. `PYTHONPATH=src venv/bin/python -m evaluation.perplexity`. The tests of this code are marked `legacy` and excluded from the default test run (`pytest -m legacy`; 5 known failures, all in the original CKA code's missing input validation).
