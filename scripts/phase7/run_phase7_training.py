#!/usr/bin/env python3
"""Plan, check and (only with --execute) launch Phase 7 training runs.

Status: Phase 7 pilot (2026-12-07). Superseded by train_phase7.py and
run_final_programme.py; kept because it produced the comparison-B pilot in
results/phase7/training/.

Every run uses the unmodified Phase 5 trainer (scripts/phase5/train_lora.py) so
the optimisation recipe is identical to Phase 5.  Control datasets are passed
through the trainer's --data-dir in the slot of the language they were built
from; the true condition, data provenance and commit are recorded in
phase7_manifest.json next to the trainer's own run_metadata.json.

Without --execute nothing is trained: the script resolves the plan, refuses
existing output directories, runs the trainer's tokenisation dry run and
prints the runtime/storage estimate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

from p7_common import ROOT, load_yaml, relative, sha256_file

PY = sys.executable
TRAINER = ROOT / "scripts/phase5/train_lora.py"
EVALUATOR = ROOT / "scripts/phase5/evaluate_transfer.py"


def run_spec(design, comparison, condition, seed):
    if comparison == "B":
        b = design["comparisons"]["B_equal_per_language_exposure_matched_schedule"]
        if condition not in b["conditions"]:
            raise SystemExit(f"Comparison B conditions: {b['conditions']}")
        return {"slot": condition, "data_dir": ROOT / "data/processed/phase5", "budget": b["token_budget"],
                "out": ROOT / b["output_root"] / condition, "status": b["status"]}
    if comparison == "A":
        a = design["comparisons"]["A_equal_total_budget"]
        if condition not in a["conditions"]:
            raise SystemExit(f"Comparison A conditions: {a['conditions']}")
        return {"slot": condition, "data_dir": ROOT / "data/processed/phase5", "budget": a["token_budget"],
                "out": ROOT / "results/phase7/training/equal_total_budget" / condition, "status": "ready"}
    if comparison == "control":
        c = design["controls"]["word_shuffled"]
        if condition not in c["conditions"]:
            blocked = design["controls"]["domain_matched_unrelated_language"]
            raise SystemExit(f"Available controls: {c['conditions']}. Domain-matched control is "
                             f"{blocked['status']}: {blocked['blocker']}")
        return {"slot": condition.split("_", 1)[1], "data_dir": ROOT / c["data_dir"], "budget": c["token_budget"],
                "out": ROOT / "results/phase7/training/controls" / condition, "status": c["status"]}
    raise SystemExit(comparison)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default=str(ROOT / "configs/phase7/experiment_design.yaml"))
    ap.add_argument("--comparison", choices=["A", "B", "control"], required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--execute", action="store_true", help="Actually train (long-running).")
    ap.add_argument("--evaluate", action="store_true", help="With --execute: evaluate the final adapter.")
    args = ap.parse_args(argv)
    design = load_yaml(args.design)
    spec = run_spec(design, args.comparison, args.condition, args.seed)
    run_dir = spec["out"] / spec["slot"] / f"seed_{args.seed}"
    if run_dir.exists():
        raise SystemExit(f"Refusing: {relative(run_dir)} exists (the Phase 5 trainer appends logs).")
    if not (spec["data_dir"] / "train" / f"{spec['slot']}.jsonl").is_file():
        raise SystemExit(f"Missing training data {relative(spec['data_dir'])}/train/{spec['slot']}.jsonl "
                         "(build controls with scripts/phase7/build_control_data.py).")
    cost = design["cost_estimates_m4_16gb"]
    hours = cost["train_200k_hours"] * spec["budget"] / 200000
    cmd = [PY, "-B", str(TRAINER), "--condition", spec["slot"], "--seed", str(args.seed),
           "--token-budget", str(spec["budget"]), "--data-dir", str(spec["data_dir"]),
           "--output-dir", str(spec["out"])]
    print(json.dumps({"comparison": args.comparison, "condition": args.condition, "seed": args.seed,
                      "trainer_slot": spec["slot"], "token_budget": spec["budget"],
                      "data_dir": relative(spec["data_dir"]), "run_dir": relative(run_dir),
                      "estimated_training_hours": round(hours, 2),
                      "estimated_adapter_mb": 11.3 * (2 if args.comparison != "A" or args.condition != "multi" else 1),
                      "command": " ".join(cmd)}, indent=2))
    pre = subprocess.run(cmd + ["--dry-run"], cwd=ROOT, capture_output=True, text=True)
    print(pre.stdout[-1500:] if pre.returncode == 0 else pre.stderr[-3000:])
    if pre.returncode != 0:
        raise SystemExit("Trainer dry run failed.")
    if not args.execute:
        print("Plan only (pass --execute to train).")
        return 0
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    finals = sorted(run_dir.glob("final_*_tokens"))
    manifest = {"phase": 7, "comparison": args.comparison, "condition": args.condition, "seed": args.seed,
                "trainer_slot": spec["slot"], "token_budget": spec["budget"], "data_dir": relative(spec["data_dir"]),
                "train_file_sha256": sha256_file(spec["data_dir"] / "train" / f"{spec['slot']}.jsonl"),
                "git_commit": commit, "elapsed_seconds": time.time() - t0,
                "final_adapters": [relative(f) for f in finals],
                "peak_memory": "not measured"}
    (run_dir / "phase7_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.evaluate and finals:
        out = ROOT / "results/phase7/evaluation" / args.comparison / args.condition
        subprocess.run([PY, "-B", str(EVALUATOR), "--condition", spec["slot"], "--seed", str(args.seed),
                        "--adapter-dir", str(finals[-1]), "--run-label", f"{args.condition}_seed{args.seed}_final",
                        "--base-results-dir", str(ROOT / "results/phase5/evaluation/base"),
                        "--output-dir", str(out)], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
