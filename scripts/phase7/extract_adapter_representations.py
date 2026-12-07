#!/usr/bin/env python3
"""Extract FLORES-dev representations for Phase 5 adapters (Phase 7, step 1).

For each (condition, seed) in the selected list, resolves the 200k-token final
adapter from run metadata and runs the repaired Phase 4 extractor with
``--adapter-dir`` into results/phase7/representations/<condition>/seed_<seed>/.
Existing outputs are skipped (never overwritten).  ``--dry-run`` only resolves
adapters and prints the plan.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

from p7_common import PHASE7_RESULTS, ROOT, load_yaml, relative, resolve_adapter


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/phase7/representations.yaml"))
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    conditions = args.conditions or cfg["conditions"]
    seeds = args.seeds or cfg["seeds_first"]
    out_root = ROOT / cfg["output_root"]
    plan = []
    for seed in seeds:
        for cond in conditions:
            a = resolve_adapter(cond, seed, cfg["adapter"]["kind"], cfg["adapter"]["token_budget"])
            target = out_root / cond / f"seed_{seed}"
            plan.append({"condition": cond, "seed": seed, "adapter": relative(a["path"]),
                         "tokens_consumed": a["tokens"], "output": relative(target),
                         "status": "exists (skip)" if target.exists() else "to run"})
    need = sum(p["status"] == "to run" for p in plan)
    est = cfg["estimated_cost"]
    free = shutil.disk_usage(ROOT).free
    print(json.dumps({"plan": plan, "runs_needed": need,
                      "estimated_hours": round(need * est["seconds_per_run"] / 3600, 2),
                      "estimated_gb": round(need * est["bytes_per_run"] / 1e9, 2),
                      "free_disk_gb": round(free / 1e9, 1)}, indent=2))
    if need * est["bytes_per_run"] > free - 20e9:
        raise SystemExit("Refusing: would leave less than 20 GB free disk.")
    if args.dry_run:
        return 0
    import extract_representations as er
    for p in plan:
        if p["status"] != "to run":
            continue
        t0 = time.time()
        print(f"=== {p['condition']} seed {p['seed']} <- {p['adapter']}", flush=True)
        er.main(["--adapter-dir", str(ROOT / p["adapter"]), "--condition", p["condition"],
                 "--seed", str(p["seed"]), "--output-root", str(out_root),
                 "--name", f"{p['condition']}/seed_{p['seed']}",
                 "--max-length", str(cfg["extraction"]["max_length"])])
        print(f"=== done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
