# Phase 6 Limitations

These limitations qualify every conclusion in [`PHASE6_RESULTS.md`](PHASE6_RESULTS.md).

## Inference

1. **Only three training seeds.** Paired t-tests with 2 degrees of freedom are fragile, and the tests were chosen after seeing the data. Even by chance, three seeds point the same way with probability ¼: the noise-only comparison of Phase 5 multilingual against the new control did this for HI.
2. **The per-seed confidence intervals do not measure training noise.** The FLORES-article bootstrap only resamples test sentences for a fixed pair of trained models. On the noise-only comparison it gave "significant" intervals in 7 of 9 cases.
3. **The effect size is very small:** 0.0003–0.0005 BPB, about 0.05%. That is below what would matter in practice.

## Mechanism

4. **No matched-perturbation control.** PCGrad changes both the direction and the relative weighting of language gradients: during a conflict it effectively adds part of the partner language's gradient. Another systematic change of similar size, such as a random projection of equal size or a fixed reweighting of languages, might produce a similar gain.
5. **PCGrad did not change how often later gradients conflicted.** EN–HI conflicted in 58–65% of updates in both arms. It changed what was applied, not how the language objectives relate to each other.
6. **The projection is decided by one module.** It acts on the whole flattened LoRA vector, where layer-0 `v_proj` holds 54–76% of the squared norm. A per-layer or per-module variant was not tested.
7. **There is no evidence of negative transfer to remove.** At matched per-language token exposure, Phase 5 multilingual training beats monolingual training (positive transfer). That comparison is itself confounded by the learning-rate schedule; see `reports/phase5/transfer_analysis.md`.

## Measurement

8. **6A used one checkpoint at convergence.** It measured only the seed-42 multilingual adapter. At that point the averaged gradient is small, so negative cosines between languages are partly forced. The 6B logs show the conflict building up during training, but those are single-batch (~700 tokens) measurements taken with dropout on.
9. **6A ran in eval mode (dropout off) while 6B trained with dropout on.** Their cosine values are not directly comparable.
10. **Each 6A subset contains 22–35 EN–HI or EN–BN translation pairs.** This is recorded; if anything it biases cosines upward.
11. **The validation NLL used during training covers only 128 sentences per language** (EN ≈ 2.4k tokens). The FLORES devtest evaluation is the primary result.

## Reproducibility

12. **The git commit recorded during the runs (`54802fb`) does not contain the Phase 6 code.** The code was committed afterwards in `b1473b6`. `PHASE6_RUN_MANIFEST.json` shows that each file is byte-identical to that commit and was last modified before the run that used it, but this provenance was established after the fact.
13. **Peak memory was not measured.** Wall-clock times are confounded by machine load (e.g. control seed 42 took 8,555 s and PCGrad seed 42 took 5,268 s).
14. **Hardware and precision:** fp16 on Apple MPS, while the model's native format is BF16. Results may differ on other hardware.

## Scope

15. **Three languages, one model, one LoRA configuration, one data domain (Samanantar news/Wikipedia-style sentences) and one evaluation set (FLORES devtest).**
