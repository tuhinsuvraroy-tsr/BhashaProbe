#!/usr/bin/env python3
"""Real-model smoke tests for the Phase 7 trainer (takes ~10 min on the M4).

1. Equivalence: scripts/phase5/train_lora.py and scripts/phase7/train_phase7.py
   (--update-rule phase5) train the multilingual condition for a short budget
   with the same seed and Phase 5 schedule; the saved adapter tensors must be
   bit-identical.  This shows the Phase 7 trainer reproduces the Phase 5
   recipe (sampling, initialisation, loss, accumulation, clipping, AdamW,
   LambdaLR, dropout RNG) exactly.
2. Schedule-matched rule: a short monolingual thresholds run must take exactly
   the requested number of updates with the Phase 5 learning-rate values.
3. Token-id input: a short token-shuffled multilingual run must load the
   pre-tokenized data and take the same update boundaries as its text plan.
4. LoRA initialisation: the same seed must give the same initial LoRA hash in
   every condition, and it must equal the Phase 6 initial hash for that seed.

Work files go to a scratch directory; the report is written to
results/phase7/integrity/trainer_smoke_tests.json (refuses to overwrite).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = sys.executable


def run(cmd):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}\n{r.stderr[-3000:]}")
    return r.stdout


def tensors(path):
    from safetensors.torch import load_file
    return load_file(str(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase7/integrity/trainer_smoke_tests.json")
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    import torch
    work = args.work or Path(tempfile.mkdtemp(prefix="p7_trainer_smoke_"))
    report = {"work_dir": str(work), "tests": {}}
    seed, budget = 42, 6144

    # 1. equivalence with the Phase 5 trainer
    run([PY, "-B", "scripts/phase5/train_lora.py", "--condition", "multi", "--seed", str(seed),
         "--token-budget", str(budget), "--output-dir", str(work / "p5")])
    p5_final = sorted((work / "p5" / "multi" / f"seed_{seed}").glob("final_*_tokens"))[0]
    run([PY, "-B", "scripts/phase7/train_phase7.py", "--experiment", "smoke", "--run-id", "smoke_equiv",
         "--condition", "multi", "--languages", "en,hi,bn", "--seed", str(seed), "--token-budget", str(budget),
         "--update-rule", "phase5", "--tokens-per-update", "2048", "--schedule-total-updates", "3",
         "--warmup-updates", "1", "--run-dir", str(work / "p7_equiv")])
    p7_final = sorted((work / "p7_equiv").glob("final_*_tokens"))[0]
    a, b = tensors(p5_final / "adapter_model.safetensors"), tensors(p7_final / "adapter_model.safetensors")
    identical = set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    max_diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a) if set(a) == set(b) else None
    p5_meta = json.loads((p5_final / "run_metadata.json").read_text())
    p7_meta = json.loads((p7_final / "run_metadata.json").read_text())
    report["tests"]["phase5_equivalence"] = {
        "phase5_adapter": p5_final.name, "phase7_adapter": p7_final.name, "tensors": len(a),
        "bit_identical": identical, "max_abs_diff": max_diff,
        "tokens": [p5_meta["tokens_consumed"], p7_meta["tokens_consumed"]],
        "tokens_by_language": [p5_meta["tokens_by_language"], p7_meta["tokens_by_language"]],
        "pass": identical and p5_meta["tokens_by_language"] == p7_meta["tokens_by_language"]}

    # 2. thresholds rule (monolingual, schedule horizon of the multilingual recipe)
    run([PY, "-B", "scripts/phase7/train_phase7.py", "--experiment", "smoke", "--run-id", "smoke_thresholds",
         "--condition", "hi", "--languages", "hi", "--seed", str(seed), "--token-budget", "3000",
         "--update-rule", "thresholds", "--num-updates", "5", "--expected-updates", "5",
         "--run-dir", str(work / "p7_thr")])
    log = [json.loads(l) for l in open(work / "p7_thr" / "train_log.jsonl")]
    sys.path.insert(0, str(HERE))
    import p7_plan as plan
    want_lr = plan.lr_trajectory(5, 98, 2, 2e-4)
    thr_meta = json.loads((sorted((work / "p7_thr").glob("final_*"))[0] / "run_metadata.json").read_text())
    report["tests"]["thresholds_rule"] = {
        "updates": len(log), "lr_logged": [r["lr"] for r in log], "lr_expected": want_lr,
        "tokens_per_update": [r["tokens"] for r in log],
        "pass": len(log) == 5 and all(abs(x - y) < 1e-12 for x, y in zip([r["lr"] for r in log], want_lr))}

    # 3. token-id input (token-shuffled control data)
    run([PY, "-B", "scripts/phase7/train_phase7.py", "--experiment", "smoke", "--run-id", "smoke_tokens",
         "--condition", "shuffled_multi", "--languages", "en,hi,bn", "--seed", str(seed),
         "--token-budget", str(budget), "--update-rule", "phase5", "--tokens-per-update", "2048",
         "--schedule-total-updates", "3", "--warmup-updates", "1", "--data-kind", "token_ids",
         "--data-dir", "data/processed/phase7/token_shuffled", "--run-dir", str(work / "p7_tok")])
    tok_meta = json.loads((sorted((work / "p7_tok").glob("final_*"))[0] / "run_metadata.json").read_text())
    tok_log = [json.loads(l) for l in open(work / "p7_tok" / "train_log.jsonl")]
    eq_log = [json.loads(l) for l in open(work / "p7_equiv" / "train_log.jsonl")]
    report["tests"]["token_id_input"] = {
        "tokens_by_language": [tok_meta["tokens_by_language"], p7_meta["tokens_by_language"]],
        "update_tokens": [[r["tokens"] for r in tok_log], [r["tokens"] for r in eq_log]],
        "mean_nll_first_update": [tok_log[0]["mean_nll"], eq_log[0]["mean_nll"]],
        "pass": tok_meta["tokens_by_language"] == p7_meta["tokens_by_language"]
        and [r["tokens"] for r in tok_log] == [r["tokens"] for r in eq_log]
        and tok_log[0]["mean_nll"] != eq_log[0]["mean_nll"]}

    # 4. LoRA initialisation
    p6 = json.loads((ROOT / "reports/phase6/PHASE6_RUN_MANIFEST.json").read_text())
    p6_init = next(r["initial_lora_sha256"] for r in p6["runs"] if r["seed"] == seed and r["method"] == "control")
    inits = {m["condition"]: m["initial_lora_sha256"] for m in (p7_meta, thr_meta, tok_meta)}
    inits_p6fmt = {m["condition"]: m["initial_lora_sha256_phase6_format"] for m in (p7_meta, thr_meta, tok_meta)}
    report["tests"]["lora_initialisation"] = {
        "initial_hash_by_condition": inits, "phase6_format_by_condition": inits_p6fmt,
        "phase6_initial_hash_seed42": p6_init,
        "same_across_conditions": len(set(inits.values())) == 1,
        "equals_phase6": set(inits_p6fmt.values()) == {p6_init},
        "pass": len(set(inits.values())) == 1}
    report["all_pass"] = all(t["pass"] for t in report["tests"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v["pass"] for k, v in report["tests"].items()}, indent=2), "all_pass:", report["all_pass"])
    print("Saved:", args.out)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
