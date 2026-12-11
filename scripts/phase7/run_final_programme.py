#!/usr/bin/env python3
"""Sequential, resumable driver for the final Phase 7 programme (Experiments A-D).

Jobs (in order):
  0. base model, extended evaluation (reference for every comparison)
  1. re-evaluation (extended) of the Phase 5 multilingual adapters, seeds 42/123/2026
  2. Experiment A: schedule-matched monolingual runs, EN/HI/BN x seeds 42,123,2026,7,3407 (train + evaluate)
  3. Experiment B: multilingual references for seeds 7 and 3407 (train + evaluate)
  4. Experiment C: token-shuffled multilingual controls, 5 seeds (train + evaluate)
  5. Experiment D: representations of every new adapter (A, B, C)

A job is skipped only when its outputs exist AND verify (run manifest,
checkpoint integrity, update count, token count, adapter hash, evaluation
counts).  An interrupted training run (<dir>.partial) is preserved as
<dir>.failed-<UTC time> and re-run from the start; completed runs are never
re-trained.  A failing job is retried once; if it fails again it is recorded
and every job that depends on it is skipped.  Every event is appended to
results/phase7/manifests/queue_log.jsonl.

Usage:
  venv/bin/python -B scripts/phase7/run_final_programme.py --list
  venv/bin/python -B scripts/phase7/run_final_programme.py            # run / resume everything
  venv/bin/python -B scripts/phase7/run_final_programme.py --only A   # one block
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PY = str(ROOT / "venv/bin/python")
R7 = ROOT / "results/phase7"
TARGETS = R7 / "manifests/schedule_targets.json"
QUEUE_LOG = R7 / "manifests/queue_log.jsonl"
SEEDS = (42, 123, 2026, 7, 3407)
LANGS = ("en", "hi", "bn")
EVAL_BASE = R7 / "evaluation/base_extended"


def now():
    return datetime.now(timezone.utc).isoformat()


def log(event):
    QUEUE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(QUEUE_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"utc": now(), **event}) + "\n")
    print(json.dumps(event), flush=True)


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- verification
def verify_training(run_dir, expected_updates, budget, langs):
    run_dir = Path(run_dir)
    mf = run_dir / "run_manifest.json"
    if not mf.is_file():
        return False, "no run_manifest.json"
    m = json.loads(mf.read_text())
    ad = run_dir / m["adapter_dir"]
    problems = []
    if m.get("status") != "complete":
        problems.append("status not complete")
    if not m["checkpoint_integrity"]["ok"]:
        problems.append("checkpoint integrity failed")
    if expected_updates is not None and m["optimizer_updates"] != expected_updates:
        problems.append(f"updates {m['optimizer_updates']} != {expected_updates}")
    if m["tokens_consumed"] < budget:
        problems.append(f"tokens {m['tokens_consumed']} < budget {budget}")
    if set(m["tokens_by_language"]) != set(langs):
        problems.append(f"languages {sorted(m['tokens_by_language'])}")
    if not (ad / "adapter_model.safetensors").is_file():
        problems.append("adapter missing")
    elif sha256_file(ad / "adapter_model.safetensors") != m["checkpoint_integrity"]["adapter_model_sha256"]:
        problems.append("adapter hash differs from manifest")
    n_log = sum(1 for l in open(run_dir / "train_log.jsonl") if l.strip())
    if n_log != m["optimizer_updates"]:
        problems.append(f"train log has {n_log} updates")
    return (not problems), ("ok" if not problems else "; ".join(problems))


def adapter_of(run_dir):
    m = json.loads((Path(run_dir) / "run_manifest.json").read_text())
    return Path(run_dir) / m["adapter_dir"]


def verify_eval(out_dir, label, adapter_dir=None):
    s = Path(out_dir) / f"{label}_summary.json"
    if not s.is_file():
        return False, "no summary"
    j = json.loads(s.read_text())
    problems = []
    for lang in LANGS:
        L = j["languages"].get(lang, {})
        if L.get("n") != 1012:
            problems.append(f"{lang} n={L.get('n')}")
        if "bits_per_byte_excluding_first_token" not in L:
            problems.append(f"{lang} not extended")
        if not (Path(out_dir) / f"{label}_{lang}_per_example.jsonl").is_file():
            problems.append(f"{lang} per-example missing")
    if adapter_dir is not None:
        want = sha256_file(Path(adapter_dir) / "adapter_model.safetensors")
        if (j.get("adapter") or {}).get("adapter_model_sha256") != want:
            problems.append("evaluated adapter hash differs")
        if not j.get("adapter_load_check"):
            problems.append("no adapter load check")
    return (not problems), ("ok" if not problems else "; ".join(problems))


def verify_reps(rep_dir, adapter_dir):
    md = Path(rep_dir) / "metadata.json"
    if not md.is_file():
        return False, "no metadata"
    m = json.loads(md.read_text())
    if m.get("array_shape") != [997, 37, 2560]:
        return False, f"shape {m.get('array_shape')}"
    want = sha256_file(Path(adapter_dir) / "adapter_model.safetensors")
    if (m.get("adapter") or {}).get("adapter_model_sha256") != want:
        return False, "adapter hash differs"
    for l in LANGS:
        if not (Path(rep_dir) / f"{l}.npy").is_file():
            return False, f"{l}.npy missing"
    return True, "ok"


# ---------------------------------------------------------------- jobs
def train_cmd(run_id, experiment, condition, langs, seed, budget, rule, run_dir, n_updates=None, data=None):
    cmd = [PY, "-B", "scripts/phase7/train_phase7.py", "--experiment", experiment, "--run-id", run_id,
           "--condition", condition, "--languages", ",".join(langs), "--seed", str(seed),
           "--token-budget", str(budget), "--update-rule", rule, "--run-dir", str(run_dir)]
    if rule == "thresholds":
        cmd += ["--num-updates", str(n_updates), "--expected-updates", str(n_updates)]
    elif n_updates is not None:
        cmd += ["--expected-updates", str(n_updates)]
    if data:
        cmd += ["--data-kind", "token_ids", "--data-dir", str(data)]
    return cmd


def eval_cmd(label, condition, seed, out_dir, adapter_dir=None):
    cmd = [PY, "-B", "scripts/phase5/evaluate_transfer.py", "--extended", "--condition", condition,
           "--seed", str(seed), "--run-label", label, "--output-dir", str(out_dir)]
    if adapter_dir is not None:
        cmd += ["--adapter-dir", str(adapter_dir), "--base-results-dir", str(EVAL_BASE)]
    return cmd


def reps_cmd(name, adapter_dir, condition, seed):
    return [PY, "-B", "scripts/phase4_repaired/extract_representations.py", "--adapter-dir", str(adapter_dir),
            "--condition", condition, "--seed", str(seed), "--name", name,
            "--output-root", str(R7 / "representations")]


def build_jobs():
    targets = json.loads(TARGETS.read_text())["seeds"]
    jobs = []

    def add(block, jid, kind, cmd_fn, verify_fn, deps=(), prepare=None):
        jobs.append({"block": block, "id": jid, "kind": kind, "cmd": cmd_fn, "verify": verify_fn,
                     "deps": list(deps), "prepare": prepare})

    add("E0", "eval_base", "eval", lambda: eval_cmd("base", "base", 0, EVAL_BASE),
        lambda: verify_eval_base())
    for s in (42, 123, 2026):
        ad = sorted((ROOT / f"results/phase5/multi/seed_{s}").glob("final_*_tokens"))[0]
        out = R7 / "evaluation/multilingual_reference"
        add("E1", f"eval_p5_multi_s{s}", "eval",
            (lambda ad=ad, s=s, out=out: eval_cmd(f"p5_multi_s{s}", "multi", s, out, ad)),
            (lambda ad=ad, s=s, out=out: verify_eval(out, f"p5_multi_s{s}", ad)), deps=["eval_base"])
    # Experiment A
    for s in SEEDS:
        n_s = targets[str(s)]["multilingual_reference"]["num_updates"]
        for lang in LANGS:
            rid = f"p7A_{lang}_s{s}"
            rd = R7 / "schedule_matched" / rid
            add("A", f"train_{rid}", "train",
                (lambda rid=rid, lang=lang, s=s, rd=rd, n_s=n_s: train_cmd(
                    rid, "A_schedule_matched_monolingual", lang, [lang], s, 66667, "thresholds", rd, n_s)),
                (lambda rd=rd, n_s=n_s, lang=lang: verify_training(rd, n_s, 66667, [lang])), prepare=rd)
            out = R7 / "evaluation/schedule_matched"
            add("A", f"eval_{rid}", "eval",
                (lambda rid=rid, lang=lang, s=s, rd=rd, out=out: eval_cmd(rid, lang, s, out, adapter_of(rd))),
                (lambda rid=rid, rd=rd, out=out: verify_eval(out, rid, adapter_of(rd))),
                deps=["eval_base", f"train_{rid}"])
    # Experiment B (new multilingual references)
    for s in (7, 3407):
        n_s = targets[str(s)]["multilingual_reference"]["num_updates"]
        rid = f"p7B_multi_s{s}"
        rd = R7 / "multilingual_reference" / rid
        add("B", f"train_{rid}", "train",
            (lambda rid=rid, s=s, rd=rd, n_s=n_s: train_cmd(rid, "B_multilingual_reference", "multi", LANGS, s,
                                                            200000, "phase5", rd, n_s)),
            (lambda rd=rd, n_s=n_s: verify_training(rd, n_s, 200000, LANGS)), prepare=rd)
        out = R7 / "evaluation/multilingual_reference"
        add("B", f"eval_{rid}", "eval",
            (lambda rid=rid, s=s, rd=rd, out=out: eval_cmd(rid, "multi", s, out, adapter_of(rd))),
            (lambda rid=rid, rd=rd, out=out: verify_eval(out, rid, adapter_of(rd))),
            deps=["eval_base", f"train_{rid}"])
    # Experiment C (token-shuffled control)
    data = ROOT / "data/processed/phase7/token_shuffled"
    for s in SEEDS:
        n_s = targets[str(s)]["multilingual_reference"]["num_updates"]
        rid = f"p7C_shufmulti_s{s}"
        rd = R7 / "shuffled_control" / rid
        add("C", f"train_{rid}", "train",
            (lambda rid=rid, s=s, rd=rd, n_s=n_s: train_cmd(rid, "C_token_shuffled_control", "shuffled_multi",
                                                            LANGS, s, 200000, "phase5", rd, n_s, data)),
            (lambda rd=rd, n_s=n_s: verify_training(rd, n_s, 200000, LANGS)), prepare=rd)
        out = R7 / "evaluation/shuffled_control"
        add("C", f"eval_{rid}", "eval",
            (lambda rid=rid, s=s, rd=rd, out=out: eval_cmd(rid, "shuffled_multi", s, out, adapter_of(rd))),
            (lambda rid=rid, rd=rd, out=out: verify_eval(out, rid, adapter_of(rd))),
            deps=["eval_base", f"train_{rid}"])
    # Experiment D (representations of the new adapters)
    groups = [(f"p7A_{l}_s{s}", R7 / "schedule_matched" / f"p7A_{l}_s{s}", f"A_{l}/seed_{s}", l, s)
              for s in SEEDS for l in LANGS]
    groups += [(f"p7B_multi_s{s}", R7 / "multilingual_reference" / f"p7B_multi_s{s}", f"multi/seed_{s}", "multi", s)
               for s in (7, 3407)]
    groups += [(f"p7C_shufmulti_s{s}", R7 / "shuffled_control" / f"p7C_shufmulti_s{s}", f"C_shufmulti/seed_{s}",
                "shuffled_multi", s) for s in SEEDS]
    for rid, rd, name, cond, s in groups:
        rep_dir = R7 / "representations" / name
        add("D", f"reps_{rid}", "reps",
            (lambda rd=rd, name=name, cond=cond, s=s: reps_cmd(name, adapter_of(rd), cond, s)),
            (lambda rep_dir=rep_dir, rd=rd: verify_reps(rep_dir, adapter_of(rd)) if (rd / "run_manifest.json").is_file()
             else (False, "training missing")),
            deps=[f"train_{rid}"])
    return jobs


def verify_eval_base():
    s = EVAL_BASE / "base_summary.json"
    if not s.is_file():
        return False, "no summary"
    j = json.loads(s.read_text())
    ok = all(j["languages"][l]["n"] == 1012 and "bits_per_byte_excluding_first_token" in j["languages"][l]
             for l in LANGS)
    return ok, "ok" if ok else "incomplete"


def safe_verify(job):
    try:
        return job["verify"]()
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        return False, f"not verifiable yet: {type(exc).__name__}: {exc}"


def preserve_partial(run_dir):
    run_dir = Path(run_dir)
    partial = run_dir.with_name(run_dir.name + ".partial")
    if partial.exists():
        dest = run_dir.with_name(f"{run_dir.name}.failed-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
        partial.rename(dest)
        log({"event": "interrupted_run_preserved", "from": str(partial.relative_to(ROOT)),
             "to": str(dest.relative_to(ROOT))})


def preserve_stale_eval_partials(cmd):
    """An evaluation that crashed while writing leaves <file>.partial; keep it under a new name."""
    out = Path(cmd[cmd.index("--output-dir") + 1])
    label = cmd[cmd.index("--run-label") + 1]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    for p in out.glob(f"{label}_*.partial") if out.exists() else []:
        dest = p.with_name(p.name + f".failed-{stamp}")
        p.rename(dest)
        log({"event": "stale_eval_partial_preserved", "from": str(p.relative_to(ROOT)), "to": str(dest.relative_to(ROOT))})


def disk_ok(min_gb):
    return shutil.disk_usage(ROOT).free / 1e9 >= min_gb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="Blocks to run (E0 E1 A B C D)")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--min-free-gb-reps", type=float, default=8.0)
    args = ap.parse_args(argv)
    jobs = build_jobs()
    if args.list:
        for j in jobs:
            ok, why = safe_verify(j)
            print(f"{j['block']:3s} {j['id']:28s} {'DONE' if ok else 'todo'}  {why}")
        return 0
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    status = {}
    log({"event": "queue_start", "jobs": len(jobs), "pid": os.getpid()})
    for j in jobs:
        if args.only and j["block"] not in args.only:
            continue
        ok, why = safe_verify(j)
        if ok:
            status[j["id"]] = "done"
            log({"event": "skip_verified", "job": j["id"]})
            continue
        bad = [d for d in j["deps"] if status.get(d) == "failed" or (status.get(d) is None and not
               safe_verify(next(x for x in jobs if x["id"] == d))[0])]
        if bad:
            status[j["id"]] = "failed"
            log({"event": "skip_dependency", "job": j["id"], "missing": bad})
            continue
        if j["kind"] == "reps" and not disk_ok(args.min_free_gb_reps):
            status[j["id"]] = "failed"
            log({"event": "skip_disk", "job": j["id"], "free_gb": shutil.disk_usage(ROOT).free / 1e9})
            continue
        for attempt in range(args.retries + 1):
            if j["prepare"] is not None:
                preserve_partial(j["prepare"])
            if j["kind"] == "eval":
                preserve_stale_eval_partials(j["cmd"]())
            cmd = j["cmd"]()
            log({"event": "start", "job": j["id"], "attempt": attempt + 1, "cmd": " ".join(cmd[1:])})
            t0 = time.time()
            logfile = R7 / "manifests/job_logs" / f"{j['id']}.attempt{attempt + 1}.log"
            logfile.parent.mkdir(parents=True, exist_ok=True)
            with open(logfile, "w") as lf:
                rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            ok, why = safe_verify(j)
            log({"event": "finish", "job": j["id"], "attempt": attempt + 1, "returncode": rc,
                 "verified": ok, "verification": why, "seconds": round(time.time() - t0, 1),
                 "log": str(logfile.relative_to(ROOT))})
            if rc == 0 and ok:
                status[j["id"]] = "done"
                break
        else:
            status[j["id"]] = "failed"
            log({"event": "failed", "job": j["id"]})
    log({"event": "queue_end", "done": sum(v == "done" for v in status.values()),
         "failed": [k for k, v in status.items() if v == "failed"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
