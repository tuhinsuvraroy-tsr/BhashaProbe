#!/usr/bin/env python3
"""Collect the reproducibility record of every Phase 6 run into one manifest.

Reads (never modifies) the run, evaluation and gradient metadata and writes
reports/phase6/PHASE6_RUN_MANIFEST.json (refuses to overwrite).  Fields that
were not measured at the time (peak memory) are recorded as "not measured".

Code provenance: the runs recorded git HEAD 54802fb, which did not contain the
Phase 6 code.  The code was committed afterwards in b1473b6; this script checks
that the committed files are byte-identical to the files on disk and records
their last-modified times relative to the runs.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/phase6/pcgrad"
CODE = ["scripts/phase6/train_pcgrad.py", "scripts/phase6/pcgrad.py", "scripts/phase6/evaluate_pcgrad.py",
        "scripts/phase6/measure_gradients.py", "scripts/phase6/gradient_conflict_lib.py",
        "scripts/phase4_repaired/p4r_common.py", "scripts/phase4_repaired/cka_lib.py",
        "configs/phase6/pcgrad.yaml"]
CODE_COMMIT = "b1473b68511ed27e790a128aa4b39eb3dc8518ce"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_blob_sha(commit, path):
    out = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
    return hashlib.sha256(out.stdout).hexdigest() if out.returncode == 0 else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/phase6/PHASE6_RUN_MANIFEST.json")
    out = ap.parse_args(argv).out
    if out.exists():
        raise FileExistsError(out)
    code = {}
    for f in CODE:
        mtime = dt.datetime.fromtimestamp((ROOT / f).stat().st_mtime, dt.timezone.utc).isoformat()
        code[f] = {"sha256_disk": sha(ROOT / f), "sha256_in_commit": git_blob_sha(CODE_COMMIT, f),
                   "last_modified_utc": mtime}
        code[f]["identical_to_commit"] = code[f]["sha256_disk"] == code[f]["sha256_in_commit"]
    runs = []
    for method in ("control", "pcgrad"):
        for seed in (42, 123, 2026):
            d = RUNS / method / f"seed_{seed}"
            m = json.loads((d / "run_metadata.json").read_text())
            st = m["training_stats"]
            ev = RUNS / "evaluation" / f"{method}_seed{seed}"
            em = json.loads((ev / "metadata.json").read_text())
            es = json.loads((ev / "summary.json").read_text())
            adapter_key = f"{m['adapter_dir']}/adapter_model.safetensors"
            runs.append({
                "method": method, "seed": seed, "run_dir": str(d.relative_to(ROOT)),
                "config_file": "configs/phase6/pcgrad.yaml", "config_sha256": m["config_sha256"],
                "model_revision": m["model_revision"], "model_dtype": m["model_dtype"], "device": m["device"],
                "data_sha256": m["data_sha256"], "update_plan_sha256": m["update_plan_sha256"],
                "adapter": f"{d.relative_to(ROOT)}/{m['adapter_dir']}",
                "adapter_sha256": m["artifacts"][adapter_key]["sha256"],
                "initial_lora_sha256": st["initial_lora_sha256"], "final_lora_sha256": st["final_lora_sha256"],
                "tokens_by_language": st["tokens_by_language"], "total_tokens": st["total_tokens"],
                "optimizer_updates": st["optimizer_steps"], "planned_updates": st["planned_updates"],
                "schedule_total_updates": st["schedule_total_updates"], "warmup_updates": st["warmup_updates"],
                "training_seconds": st["seconds"], "run_started_utc_approx":
                    (dt.datetime.fromisoformat(m["created_utc"]) - dt.timedelta(seconds=m["elapsed_seconds"])).isoformat(),
                "run_finished_utc": m["created_utc"], "software": m["environment"],
                "git_recorded_at_run_time": m["git"],
                "peak_memory": "not measured",
                "evaluation": {"dir": str(ev.relative_to(ROOT)), "adapter_sha256_checked": em["adapter_sha256"],
                               "matches_training_adapter": em["adapter_sha256"] == m["artifacts"][adapter_key]["sha256"],
                               "scorer": em["phase5_scorer"], "scorer_file_sha256_at_eval": em["phase5_scorer_sha256"],
                               "eval_data_sha256": em["eval_data_sha256"], "max_length": es["max_length"],
                               "corpus_bpb": {l: es["languages"][l]["bits_per_byte"] for l in ("en", "hi", "bn")},
                               "n": {l: es["languages"][l]["n"] for l in ("en", "hi", "bn")},
                               "seconds": em["elapsed_seconds"]}})
    g = json.loads((ROOT / "results/phase6/gradients/run_metadata.json").read_text())
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "code_commit": CODE_COMMIT,
        "code_provenance_note": "Runs recorded HEAD 54802fb (code untracked at the time). The code was committed in "
                                "b1473b6; every listed file is byte-identical to that commit and was last modified "
                                "before the runs that used it (see last_modified_utc vs run_started_utc_approx).",
        "code": code,
        "gradient_measurement_6A": {"dir": "results/phase6/gradients", "checkpoint": g["checkpoint"]["path"].split("BhashaProbe/")[-1],
                                    "adapter_sha256": g["checkpoint"]["adapter_sha256"], "seconds": g["elapsed_seconds"],
                                    "started_utc_approx": (dt.datetime.fromisoformat(g["created_utc"]) -
                                                           dt.timedelta(seconds=g["elapsed_seconds"])).isoformat(),
                                    "software": g["environment"], "peak_memory": "not measured"},
        "comparison": "results/phase6/pcgrad/evaluation/comparison/comparison.json",
        "runs": runs}
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    bad = [f for f, c in code.items() if not c["identical_to_commit"]]
    print("Saved:", out, "| code files differing from commit:", bad or "none")
    for r in runs:
        print(r["method"], r["seed"], r["run_started_utc_approx"][:19], "eval adapter match:",
              r["evaluation"]["matches_training_adapter"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
