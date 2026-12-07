#!/usr/bin/env python3
"""Generate paper_workspace/inputs/experimental_log.md from saved artifacts only.

Every table is computed from files in results/ and reports/ and is followed by
its source path(s).  Results that do not exist yet are marked MISSING.  The
output follows PaperOrchestra's experimental-log structure (Setup / Raw Numeric
Data / Qualitative Observations; no figure or table numbers, no citations).

This script prepares inputs for a FUTURE writing session.  It does not write a
paper.  Refuses to overwrite unless --replace is given (used when new results
arrive; the previous file is kept as *.prev).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "hi", "bn")
L = {"en": "EN", "hi": "HI", "bn": "BN"}


def jload(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def f(x, d=4):
    return "—" if x is None else f"{x:.{d}f}"


def pm(s, d=4):
    if not s or s.get("mean") is None:
        return "MISSING"
    return f"{s['mean']:.{d}f} ± {s['sd']:.{d}f}" if s.get("sd") is not None else f"{s['mean']:.{d}f}"


def section_setup():
    return """# Experimental Log

## 1. Experimental Setup
* **Model:** Qwen3-4B, Hugging Face revision 1cfa9a7208912126459214e8b04321603b3df60c, fp16 on Apple MPS (M4, 16 GB); LoRA adapters kept in fp32.
* **Fine-tuning:** LoRA rank 8, alpha 16, dropout 0.05, on q_proj and v_proj of all 36 layers (2,949,120 trainable values); AdamW, learning rate 2e-4, weight decay 0.01, gradient clipping 1.0; linear warm-up then linear decay; 2,048 predicted tokens per optimiser update; causal language modelling on "[EOS] + sentence" with every sentence token scored and no terminal EOS; maximum length 512.
* **Training data:** Samanantar sentences (English side of the en-hi and en-bn pairs; Hindi and Bengali sides), 15,929 EN, 7,986 HI and 8,009 BN training sentences; exact overlap with evaluation data removed; a near-duplicate audit found no match with FLORES-200.
* **Conditions:** EN-only, HI-only, BN-only and multilingual (EN+HI+BN, equal exposure), each with a total budget of 200,000 predicted tokens; seeds 42, 123 and 2026.
* **Evaluation:** FLORES-200 devtest, 1,012 sentences per language; corpus bits per byte (BPB) = total NLL / (ln 2 × total UTF-8 bytes); improvement = BPB(base) − BPB(adapter), positive = better. BPB is compared only within a language.
* **Gradient analysis:** per-language LoRA gradients at the trained multilingual seed-42 adapter, three disjoint 8,192-token subsets per language from the validation split, eval mode.
* **PCGrad experiment:** multilingual training in which, at every update, three per-language gradients were computed at the same weights; the PCGrad arm projected conflicting components before token-weighted aggregation, the control arm did not; control and PCGrad shared initial weights, data order and dropout randomness for each seed.
* **Representation analysis:** mean-pooled (text tokens, FP32) hidden states of 997 three-way aligned FLORES-200 dev sentences at all 37 hidden states; linear CKA with 1,000 FLORES-document bootstrap resamples and a 1,000-permutation null.
* **Uncertainty:** training seed is the unit of replication (mean ± SD over seeds); document bootstrap intervals describe evaluation-sample uncertainty only.
"""


def section_phase5():
    out = ["## 2. Raw Numeric Data", "",
           "### Corpus BPB improvement over the base model after 200,000-token fine-tuning (mean ± SD over 3 seeds)", ""]
    p = "reports/phase5/transfer_matrix.json"
    if not (ROOT / p).exists():
        return out + ["MISSING: reports/phase5/transfer_matrix.json has not been generated.", ""]
    m = jload(p)
    cells = m["cells"]
    out += ["| Training condition | EN | HI | BN |", "|---|---|---|---|",
            f"| Base model BPB | {f(m['base_corpus_bpb']['en'])} | {f(m['base_corpus_bpb']['hi'])} | {f(m['base_corpus_bpb']['bn'])} |"]
    names = {"en": "EN-only", "hi": "HI-only", "bn": "BN-only", "multi": "Multilingual"}
    for c in ("en", "hi", "bn", "multi"):
        out.append(f"| {names[c]} | " + " | ".join(pm(cells.get(f"final|{c}|{l}", {}).get("delta")) for l in LANGS) + " |")
    out += ["", f"Source: `{p}` (cells with status valid or corrected; the EN-only seed-42 evaluation of the 20,005-token pilot adapter is excluded and replaced by the corrected evaluation)", "",
            "### Corpus BPB improvement over the base model at about 66,700 tokens (Phase 5 mid-run checkpoints, one third through a 200,000-token learning-rate schedule)", "",
            "| Training condition | EN | HI | BN |", "|---|---|---|---|"]
    for c in ("en", "hi", "bn"):
        out.append(f"| {names[c]} (mid-run) | " + " | ".join(pm(cells.get(f"midrun|{c}|{l}", {}).get("delta")) for l in LANGS) + " |")
    out += ["", f"Source: `{p}`", ""]
    return out


def section_6a():
    p = "results/phase6/gradients/gradient_metrics.csv"
    rows = list(csv.DictReader(open(ROOT / p)))
    out = ["### Cosine similarity between per-language gradients at the trained multilingual adapter (mean over 3 subsets, range in brackets)", "",
           "| Parameter scope | EN–HI | EN–BN | HI–BN |", "|---|---|---|---|"]
    for scope, label in (("all", "All LoRA parameters"), ("q_proj", "q_proj"), ("v_proj", "v_proj"),
                         ("lora_A", "LoRA A matrices"), ("lora_B", "LoRA B matrices")):
        cells = []
        for pair in ("en_hi", "en_bn", "hi_bn"):
            v = [float(r["cosine"]) for r in rows if r["comparison"] == "between_languages"
                 and r["scope"] == scope and r["pair"] == pair]
            cells.append(f"{sum(v) / len(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    within = {}
    for r in rows:
        if r["comparison"] == "within_language" and r["scope"] == "all":
            within.setdefault(r["pair"], []).append(float(r["cosine"]))
    out += ["", "### Cosine similarity between two subsets of the same language (all parameters, mean of 3 subset pairs)", "",
            "| Language | Cosine |", "|---|---|"]
    out += [f"| {k.split('_')[0].upper()} | {sum(v) / len(v):+.3f} |" for k, v in within.items()]
    out += ["", f"Source: `{p}`, `results/phase6/gradients/layerwise_gradient_metrics.csv`", ""]
    return out


def section_6bc():
    out = ["### PCGrad versus control: corpus BPB on FLORES-200 devtest", "",
           "| Method | Seed | EN | HI | BN |", "|---|---|---|---|---|"]
    man = jload("reports/phase6/PHASE6_RUN_MANIFEST.json")
    for r in sorted(man["runs"], key=lambda r: (r["method"], r["seed"])):
        b = r["evaluation"]["corpus_bpb"]
        out.append(f"| {r['method'].capitalize()} | {r['seed']} | {b['en']:.6f} | {b['hi']:.6f} | {b['bn']:.6f} |")
    out += ["", "Source: `results/phase6/pcgrad/evaluation/<method>_seed<seed>/summary.json` (collected in `reports/phase6/PHASE6_RUN_MANIFEST.json`)", "",
            "### PCGrad minus control: corpus BPB difference (control − PCGrad; positive = PCGrad better)", "",
            "| Language | Seed 42 | Seed 123 | Seed 2026 | Mean ± SD |", "|---|---|---|---|---|"]
    comp = jload("results/phase6/pcgrad/evaluation/comparison/comparison.json")
    for l in LANGS:
        d = comp["across_seeds"][l]["corpus_bpb_delta_control_minus_pcgrad"]
        out.append(f"| {L[l]} | " + " | ".join(f"{x:+.5f}" for x in d["per_seed"]) + f" | {d['mean']:+.5f} ± {d['sd']:.5f} |")
    out += ["", "Source: `results/phase6/pcgrad/evaluation/comparison/comparison.json`", "",
            "### Training statistics of the six multilingual runs", "",
            "| Method | Seed | Optimiser updates | Total tokens | Training seconds |", "|---|---|---|---|---|"]
    for r in sorted(man["runs"], key=lambda r: (r["method"], r["seed"])):
        out.append(f"| {r['method'].capitalize()} | {r['seed']} | {r['optimizer_updates']} | {r['total_tokens']} | {r['training_seconds']:.0f} |")
    out += ["", "Source: `reports/phase6/PHASE6_RUN_MANIFEST.json`", ""]
    return out


def section_cka():
    p = "results/phase4_repaired/cka/flores_dev_n997/summary.json"
    s = jload(p)
    out = ["### Base-model cross-language linear CKA on FLORES-200 dev (997 sentences), mean over 37 hidden states", "",
           "| Language pair | Linear CKA | Debiased CKA |", "|---|---|---|"]
    for k, v in s["mean_over_layers"].items():
        out.append(f"| {k.replace('_', '–').upper()} | {v['linear_cka']:.3f} | {v['debiased_cka']:.3f} |")
    out += ["", f"Source: `{p}`", ""]
    # Use the analysis with the most runs (numeric sort: "analysis_12runs" > "analysis_4runs").
    a = sorted((ROOT / "results/phase7/cka").glob("analysis_*runs"),
               key=lambda p: int(p.name[len("analysis_"):-len("runs")])) if (ROOT / "results/phase7/cka").exists() else []
    out += ["### Change in cross-language linear CKA after fine-tuning (adapter − base), mean over hidden states in each band, mean ± SD over seeds", ""]
    if not a:
        return out + ["MISSING: adapter representation analysis (results/phase7/cka/analysis_*) not yet run.", ""]
    src = a[-1] / "cross_language_cka_change_by_band.csv"
    rows = list(csv.DictReader(open(src)))
    bands = ("embeddings", "early", "middle", "late")
    out += ["| Training condition | Pair | " + " | ".join(b.capitalize() for b in bands) + " | Seeds |",
            "|---|---|" + "---|" * len(bands) + "---|"]
    for c in ("en", "hi", "bn", "multi"):
        for pair in ("en_hi", "en_bn", "hi_bn"):
            rs = {r["band"]: r for r in rows if r["condition"] == c and r["pair"] == pair}
            if not rs:
                continue
            cells = [(f"{float(rs[b]['mean']):+.4f} ± {float(rs[b]['sd']):.4f}" if rs.get(b) and rs[b]["sd"] not in ("", "None")
                      else f"{float(rs[b]['mean']):+.4f}" if rs.get(b) else "—") for b in bands]
            out.append(f"| {c} | {pair.replace('_', '–').upper()} | " + " | ".join(cells) + f" | {next(iter(rs.values()))['n_seeds']} |")
    out += ["", f"Source: `{src.relative_to(ROOT)}`", ""]
    return out


def section_observations():
    return ["## 3. Qualitative Observations",
            "* The Phase 5 English-only seed-42 evaluation originally scored a 20,005-token pilot adapter; it was re-evaluated with the 200,039-token adapter, and the re-evaluation recorded the adapter path and SHA-256.",
            "* Every training condition improved every evaluation language relative to the base model.",
            "* Hindi-only and Bengali-only training improved English BPB by about three quarters as much as English-only training did.",
            "* Hindi-only training improved Bengali by about a third as much as Bengali-only training did, and less than English-only training improved Bengali; Bengali-only training improved Hindi by about 58% as much as Hindi-only training did.",
            "* At an equal total budget of 200,000 tokens, the multilingual adapter improved each language by 0.010–0.018 BPB less than the monolingual adapter for that language.",
            "* Within the same monolingual runs, the improvement on the training language and on English grew between the mid-run checkpoint and the final adapter, whereas Hindi-only training's improvement on Bengali fell in all three seeds (mean −0.031 BPB) and Bengali-only training's improvement on Hindi fell in all three seeds (mean −0.021 BPB); the learning rate differed between the two time points.",
            "* Gradient conflict between English and the two Indic languages at the trained multilingual adapter was concentrated in the layer-0 v_proj LoRA parameters, which carried 54–76% of the squared gradient norm; without layer 0 the cosines were close to zero.",
            "* During multilingual training the English–Hindi gradient cosine was positive over the first 10 updates (about +0.42) and negative over the last 10 (about −0.09 to −0.15).",
            "* PCGrad lowered corpus BPB in all nine seed-language combinations by 0.0003–0.0005, about 0.05% of BPB; it did not change how often the language gradients conflicted.",
            "* The control and PCGrad runs were bit-identical until the first projection (update 19 or 22).",
            "* Per-seed document-bootstrap intervals excluded zero even for two runs of the same algorithm that differed only in dropout masks, so they do not capture training-seed variation.",
            "* No exact or high-similarity near-duplicates were found between training or validation data and FLORES-200.",
            ""]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "paper_workspace/inputs/experimental_log.md")
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    if args.out.exists():
        if not args.replace:
            raise FileExistsError(f"{args.out} exists; pass --replace to regenerate (old copy kept as .prev)")
        args.out.rename(args.out.with_suffix(".md.prev"))
    text = "\n".join([section_setup()] + section_phase5() + section_6a() + section_6bc() + section_cka()
                     + section_observations())
    args.out.write_text(text, encoding="utf-8")
    print("Saved:", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
