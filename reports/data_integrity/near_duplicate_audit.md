# Near-Duplicate Leakage Audit (local data only)

*Run 2026-12-07 with `scripts/data/near_duplicate_audit.py` (32 s, CPU). Original data files were read, never modified; their SHA-256 hashes are recorded in `near_duplicate_summary.json`.*

## Verdict

- **No contamination of the evaluation set was found.** Training and validation data have no exact, normalised-exact or high-similarity match with FLORES-200 devtest, the evaluation set, or FLORES dev, the representation set. The four "review" pairs share only stock phrasing.
- **Train and validation share some templated near-duplicates:** 105 high-similarity pairs, mostly EN. They are formulaic news and Wikipedia sentences, not copies. They can make the validation NLL used to monitor training slightly optimistic. They do not affect any FLORES result.

## Method

Each language is checked separately, comparing every pair exhaustively with no sampling (31M pairs for EN train vs validation):

| Detector | Details |
|---|---|
| Normalised exact match | NFKC, case-folding, all Unicode punctuation and symbols removed, whitespace collapsed |
| Character 5-gram TF-IDF cosine | `char_wb` 5-grams, sublinear TF, exhaustive sparse cosine |
| MinHash over character 5-gram shingles | 128 permutations, 32 bands × 4 rows (50% detection at Jaccard ≈ 0.42); exact Jaccard computed for every candidate |

**Thresholds:**
- A pair is reported if it is an exact match, *or* has cosine ≥ 0.6, *or* has Jaccard ≥ 0.4.
- It is **high** if cosine ≥ 0.8 or Jaccard ≥ 0.6.

**Files:**
- `near_duplicate_pairs.csv`: ids and scores only, safe to commit.
- `near_duplicate_pairs_with_text.csv`: the same rows with text, git-ignored because it contains dataset sentences.
- `near_duplicate_summary.json`: per-comparison counts and data hashes.

## Results

| Language | Comparison | Pairs compared | Exact | MinHash candidates | High | Review | Max cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| EN | train vs validation | 30,934,118 | 0 | 758 | 95 | 769 | 0.987 |
| EN | train vs FLORES devtest | 16,120,148 | 0 | 71 | 0 | 2 | 0.680 |
| EN | validation vs FLORES devtest | 1,965,304 | 0 | 11 | 0 | 1 | 0.628 |
| EN | train vs FLORES dev | 15,881,213 | 0 | 61 | 0 | 2 | 0.721 |
| HI | train vs validation | 7,898,154 | 0 | 121 | 9 | 53 | 0.878 |
| HI | train vs FLORES devtest | 8,081,832 | 0 | 6 | 0 | 0 | 0.584 |
| HI | validation vs FLORES devtest | 1,000,868 | 0 | 1 | 0 | 0 | 0.498 |
| HI | train vs FLORES dev | 7,962,042 | 0 | 9 | 0 | 0 | 0.571 |
| BN | train vs validation | 7,712,667 | 0 | 98 | 1 | 59 | 0.821 |
| BN | train vs FLORES devtest | 8,105,108 | 0 | 17 | 0 | 1 | 0.604 |
| BN | validation vs FLORES devtest | 974,556 | 0 | 1 | 0 | 0 | 0.467 |
| BN | train vs FLORES dev | 7,984,973 | 0 | 23 | 0 | 0 | 0.530 |

## Manual inspection

**FLORES "review" pairs (all 6 inspected): topically similar, not duplicates.** For example:
- *"However, the injuries were not serious."* vs *"However, the driver sustained serious injuries to the head."* (cosine 0.68)
- *"The police is investigating into the incident."* vs *"The US Navy also said they were investigating the incident."* (FLORES dev, 0.72)
- A BN two-word headline about diabetes vs a long FLORES sentence mentioning diabetes (0.60, Jaccard 0.08)

**Train vs validation "high" pairs** (the top 25 EN and all HI and BN high pairs inspected): templated sentences, not copied rows. Examples:
- *"The police registered a case and started investigation."* / *"Police had registered a case and started investigation."* (0.987)
- *"The injured has been shifted to a hospital."* / *"The injured have been shifted to the hospital."*
- Wikipedia village stubs: *"Krishnapuram is a village in Krishna district of the Indian state of Andhra Pradesh."* / *"Karlapalem is a village in Guntur district …"* (Jaccard 0.60). The HI equivalents are *"… जिले का एक गाँव है।"*

Of the 105 high pairs, 39 contain obvious template words (police, village, injured, accident, case). The high pairs involve 69 EN, 7 HI and 1 BN validation sentences, out of 1,942, 989 and 963.

## Risks and limitations

1. **Surface form only.** Translations and paraphrases are not detected. In particular, the EN side of the training data comes from Samanantar en-hi and en-bn pairs, so the HI or BN training text can be translations of EN training text. That is intended, and it never involves FLORES. Cross-lingual overlap with FLORES (e.g. a Hindi training sentence that translates a FLORES English sentence) cannot be found this way. An embedding-based cross-lingual search would be needed, which was not run.
2. **Validation monitoring.** Templated near-duplicates between train and validation can make validation NLL slightly optimistic for EN. Validation NLL is used only to monitor training, and the Phase 6A gradient subsets also come from validation. No reported FLORES result depends on it.
3. **Thresholds are heuristic.** Lowering the cosine threshold to 0.5 mostly adds topically related sentences (see `max_tfidf_cosine_per_a`: 99th percentile 0.33–0.39 against FLORES).

## Phase 3 issues (documented, not repaired)

These come from `reports/audits/BHASHAPROBE_CODEBASE_AUDIT.md` and affect only the Phase 3 zero-shot baselines, which the current research question does not use:

- **XorQA-IN:** predictions are scored against the **English** gold answers (`answers`) while the prompt asks for a Hindi or Bengali answer. The `translated_answers` field is ignored, so EM = 0.0 in both languages and the XorQA numbers are invalid.
- **XQuAD-IN:** 5 of 20 prompts per language exceed 2,048 tokens and are right-truncated. That deletes the question and the assistant header, so those examples produce garbage.
- **Sample size:** only n = 20 examples per task and language were run.

Repair them only if a later phase needs QA evaluation: score XorQA against `translated_answers`, truncate the context from the left (never the question), and use the full dev sets.
