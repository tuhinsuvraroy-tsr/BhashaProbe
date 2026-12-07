#!/usr/bin/env python3
"""Near-duplicate leakage audit for the Phase 5 data (read-only; local data only).

Compares, separately for EN, HI and BN:
  train vs validation, train vs FLORES devtest, validation vs FLORES devtest,
  and (because Phase 4/7 representations use it) train vs FLORES dev.

Three detectors, all exhaustive over the full files (no sampling is needed at
this size: at most 15,929 x 1,942 pairs per comparison):

1. Exact match after normalisation: Unicode NFKC, case-folding, removal of all
   punctuation and symbol characters, whitespace collapsed.
2. Character 5-gram TF-IDF cosine (sklearn, analyzer="char_wb"), computed for
   every pair with a sparse matrix product.
3. MinHash over character 5-gram shingles (128 permutations, 32 bands x 4 rows;
   the LSH curve passes 50% at Jaccard ~0.42) with the exact Jaccard similarity
   computed for every LSH candidate.

A pair is reported when it is an exact normalised match, or TF-IDF cosine
>= --report-cosine (default 0.6), or 5-gram Jaccard >= --report-jaccard
(default 0.4).  Pairs with cosine >= 0.8 or Jaccard >= 0.6 are "high".

Nothing in data/ is modified.  Outputs (never overwritten):
  <out>/near_duplicate_pairs.csv            ids and scores only (no text)
  <out>/near_duplicate_pairs_with_text.csv  same rows with text (git-ignored)
  <out>/near_duplicate_summary.json

Limitations: surface-form only.  Translations (e.g. a Hindi training sentence
that translates a FLORES English sentence) and paraphrases are not detected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LANGS = ("en", "hi", "bn")
FLORES_FIELDS = {"en": "sentence_eng_Latn", "hi": "sentence_hin_Deva", "bn": "sentence_ben_Beng"}
SHINGLE = 5
N_PERM, BANDS, ROWS = 128, 32, 4



def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
    return re.sub(r"\s+", " ", t).strip()


def shingles(text: str, k: int = SHINGLE):
    t = normalise(text)
    if len(t) < k:
        return {t} if t else set()
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def minhash_signatures(shingle_sets, seed=20261207):
    """Multiply-shift universal hashing: h(x) = ((a*x + b) mod 2^64) >> 32, a odd."""
    rng = np.random.default_rng(seed)
    a = (rng.integers(0, 1 << 62, N_PERM, dtype=np.uint64) << np.uint64(1)) | np.uint64(1)
    b = rng.integers(0, 1 << 62, N_PERM, dtype=np.uint64)
    sigs = np.full((len(shingle_sets), N_PERM), np.iinfo(np.uint64).max, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i, s in enumerate(shingle_sets):
            if not s:
                continue
            x = np.fromiter((zlib.crc32(g.encode("utf-8")) for g in s), dtype=np.uint64, count=len(s))
            h = (a[:, None] * x[None, :] + b[:, None]) >> np.uint64(32)
            sigs[i] = h.min(axis=1)
    return sigs


def lsh_candidates(sig_a, sig_b):
    cands = set()
    for band in range(BANDS):
        sl = slice(band * ROWS, (band + 1) * ROWS)
        buckets = {}
        for i, row in enumerate(sig_a[:, sl]):
            buckets.setdefault(row.tobytes(), []).append(i)
        for j, row in enumerate(sig_b[:, sl]):
            for i in buckets.get(row.tobytes(), ()):
                cands.add((i, j))
    return cands


def load_sets(lang):
    base = ROOT / "data/processed/phase5"
    sets = {"train": read_jsonl(base / f"train/{lang}.jsonl"),
            "validation": read_jsonl(base / f"validation/{lang}.jsonl"),
            "flores_devtest": read_jsonl(base / f"eval/flores_devtest/{lang}.jsonl")}
    pair_file = "en-bn" if lang == "bn" else "en-hi"
    dev = read_jsonl(ROOT / f"data/raw/flores200/{pair_file}/dev.jsonl")
    sets["flores_dev"] = [{"text": r[FLORES_FIELDS[lang]], "source_id": f"flores_dev_{r.get('id', i)}"}
                          for i, r in enumerate(dev)]
    return sets


def compare(lang, name_a, rows_a, name_b, rows_b, args):
    from sklearn.feature_extraction.text import TfidfVectorizer

    ta = [r["text"] for r in rows_a]
    tb = [r["text"] for r in rows_b]
    na, nb = [normalise(t) for t in ta], [normalise(t) for t in tb]
    index_b = {}
    for j, t in enumerate(nb):
        index_b.setdefault(t, []).append(j)
    exact = {(i, j) for i, t in enumerate(na) for j in index_b.get(t, ())}

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(SHINGLE, SHINGLE), lowercase=True,
                          preprocessor=normalise, sublinear_tf=True, dtype=np.float32)
    vec.fit(ta + tb)
    xa, xb = vec.transform(ta), vec.transform(tb)
    sim = (xa @ xb.T).tocoo()
    cos = {(int(i), int(j)): float(v) for i, j, v in zip(sim.row, sim.col, sim.data)
           if v >= min(args.report_cosine, 0.3)}
    max_cos_a = np.asarray((xa @ xb.T).max(axis=1).todense()).ravel()

    sa, sb = [shingles(t) for t in ta], [shingles(t) for t in tb]
    lsh = lsh_candidates(minhash_signatures(sa), minhash_signatures(sb))
    jac = {p: jaccard(sa[p[0]], sb[p[1]]) for p in lsh | set(cos) | exact}

    rows = []
    for (i, j) in sorted(set(jac)):
        c = cos.get((i, j), 0.0)
        jv = jac[(i, j)]
        is_exact = (i, j) in exact
        if not (is_exact or c >= args.report_cosine or jv >= args.report_jaccard):
            continue
        level = "exact" if is_exact else ("high" if c >= 0.8 or jv >= 0.6 else "review")
        rows.append({"language": lang, "comparison": f"{name_a}_vs_{name_b}",
                     "a_split": name_a, "a_index": i, "a_id": rows_a[i].get("source_id", i),
                     "b_split": name_b, "b_index": j, "b_id": rows_b[j].get("source_id", j),
                     "exact_normalised_match": is_exact, "tfidf_char5_cosine": round(c, 4),
                     "jaccard_char5": round(jv, 4), "minhash_lsh_candidate": (i, j) in lsh,
                     "level": level, "len_a_chars": len(ta[i]), "len_b_chars": len(tb[j]),
                     "text_a": ta[i], "text_b": tb[j]})
    stats = {"n_a": len(ta), "n_b": len(tb), "pairs_compared": len(ta) * len(tb),
             "exact_normalised_matches": len(exact), "minhash_lsh_candidates": len(lsh),
             "reported_pairs": len(rows),
             "by_level": {lv: sum(r["level"] == lv for r in rows) for lv in ("exact", "high", "review")},
             "max_tfidf_cosine_per_a": {"p50": float(np.quantile(max_cos_a, .5)),
                                        "p99": float(np.quantile(max_cos_a, .99)),
                                        "max": float(max_cos_a.max())},
             "a_rows_with_any_reported_match": len({r["a_index"] for r in rows})}
    return rows, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/data_integrity")
    ap.add_argument("--report-cosine", type=float, default=0.6)
    ap.add_argument("--report-jaccard", type=float, default=0.4)
    args = ap.parse_args(argv)
    outs = [args.out / n for n in ("near_duplicate_pairs.csv", "near_duplicate_pairs_with_text.csv",
                                   "near_duplicate_summary.json")]
    if any(p.exists() for p in outs):
        raise FileExistsError(f"Refusing to overwrite existing audit outputs in {args.out}")
    t0 = time.time()
    all_rows, summary = [], {"method": {
        "normalisation": "NFKC, casefold, punctuation/symbols removed, whitespace collapsed",
        "tfidf": f"char_wb {SHINGLE}-grams, sublinear tf, exhaustive sparse cosine",
        "minhash": f"{N_PERM} permutations, {BANDS} bands x {ROWS} rows over {SHINGLE}-gram shingles; "
                   "exact Jaccard computed for every candidate",
        "report_thresholds": {"tfidf_cosine": args.report_cosine, "jaccard": args.report_jaccard},
        "high_thresholds": {"tfidf_cosine": 0.8, "jaccard": 0.6}},
        "data_sha256": {}, "comparisons": {}}
    for lang in LANGS:
        sets = load_sets(lang)
        for split in ("train", "validation", "flores_devtest"):
            p = ROOT / "data/processed/phase5" / (f"eval/flores_devtest/{lang}.jsonl" if split == "flores_devtest"
                                                  else f"{split}/{lang}.jsonl")
            summary["data_sha256"][str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
        for a, b in (("train", "validation"), ("train", "flores_devtest"),
                     ("validation", "flores_devtest"), ("train", "flores_dev")):
            rows, stats = compare(lang, a, sets[a], b, sets[b], args)
            all_rows += rows
            summary["comparisons"][f"{lang}:{a}_vs_{b}"] = stats
            print(lang, a, b, json.dumps(stats["by_level"]), f"{time.time() - t0:.0f}s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    fields = [k for k in all_rows[0] if not k.startswith("text_")] if all_rows else ["language"]
    with open(outs[0], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    with open(outs[1], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0]) if all_rows else ["language"])
        w.writeheader()
        w.writerows(all_rows)
    summary["elapsed_seconds"] = time.time() - t0
    summary["argv"] = sys.argv
    outs[2].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved:", *outs, sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
