# Repository Structure

```
BhashaProbe/
├── README.md
├── requirements.txt              directly imported packages, pinned
├── requirements-lock.txt         exact environment of Phases 5–7 (pip freeze)
├── pytest.ini                    test discovery; legacy tests excluded by default
├── configs/
│   ├── phase3.yaml               Phase 3 baselines (legacy code in src/)
│   ├── phase6/pcgrad.yaml        Phase 6B training settings
│   └── phase7/                   representations.yaml (extraction), experiment_design.yaml (pre-final design, pilot only)
├── data/                         git-ignored except manifests and checksums
│   ├── manifests/                datasets.yaml, checksums.sha256 (raw files)
│   ├── raw/                      FLORES-200, Samanantar samples, IndicGenBench
│   └── processed/
│       ├── translation/          Phase 2 Samanantar splits
│       ├── phase5/               Phase 5 training/validation splits and FLORES devtest (SHA256SUMS tracked)
│       └── phase7/               token_shuffled/ (Experiment C), word_shuffled/ (superseded); MANIFEST.json tracked
├── docs/
│   ├── EXPERIMENTAL_METHODOLOGY.md
│   ├── REPRODUCIBILITY.md
│   ├── RESULTS.md
│   ├── LIMITATIONS.md
│   ├── REPOSITORY_STRUCTURE.md   this file
│   └── PRESERVED_ARTIFACTS.md
├── reports/
│   ├── audits/                   independent read-only audits (codebase, Phase 5, Phase 6)
│   ├── data_quality/             Phase 2 data audits and exact-overlap checks
│   ├── data_integrity/           near-duplicate audit of the Phase 5 data
│   ├── phase3/ phase4/           Phase 3 baseline metrics; environment locks of Phases 3 and 4
│   ├── phase5/                   transfer matrix and analysis
│   ├── phase6/                   results, limitations, run manifest
│   ├── phase7/                   design (superseded), final analysis plan (predeclared), CKA analysis
│   ├── phase7_preparation/       completion report of 2026-12-07 with its test report and manifests
│   ├── final_research_dossier/   final-programme completion report, hypothesis assessment, SHA-256 manifests
│   ├── paperorchestra/           installation record of the paper-writing tool (not research output)
│   └── REPOSITORY_CLEANUP_REPORT.md
├── results/                      outputs by phase; see docs/PRESERVED_ARTIFACTS.md
│   ├── phase3/ phase4/           legacy outputs (src/)
│   ├── phase4_repaired/          base representations and CKA
│   ├── phase5/                   adapters, logs and evaluations of the 12 Phase 5 runs; pilot
│   ├── phase6/                   gradients (6A) and PCGrad/control runs (6B/6C)
│   └── phase7/                   schedule_matched/ (A), multilingual_reference/ (B), shuffled_control/ (C),
│                                 evaluation/, representations/, cka/, statistics/, integrity/, manifests/,
│                                 training/ and evaluation/B/ (comparison-B pilot)
├── scripts/                      maintained code by phase; index and status in scripts/README.md
├── src/                          original Phase 1–4 package (legacy; src/README.md)
├── tests/                        unit tests by phase; legacy tests of src/ marked `legacy`
├── paper_workspace/inputs/       PaperOrchestra inputs (out of date; see notes in idea.md)
└── backups/                      git-ignored pre-repair snapshot of Phase 5 results
```

## Conventions

- **Code layout.** Maintained code is organised by phase under `scripts/`, not as an installable package. Each run records the script path and git commit that produced it, so moving scripts would break those references; the layout was kept.
- **Run directories** hold `run_metadata.json` and `adapter_config.json` (tracked) next to the adapter weights (git-ignored). Phase 7 runs add `run_manifest.json`, `train_log.jsonl` and `validation_log.jsonl`.
- **Run identifiers** are kept as recorded: `results/phase5/<condition>/seed_<seed>/final_<tokens>_tokens/`; Phase 7 `p7A_<lang>_s<seed>`, `p7B_multi_s<seed>`, `p7C_shufmulti_s<seed>`; representations `results/phase7/representations/<condition>/seed_<seed>/`.
- **No overwriting.** Analysis and training scripts of Phases 4r, 6 and 7 write to a new directory and refuse to replace an existing one.
- **What git tracks.** Code, configurations, documentation, metadata, logs, summaries and small CKA arrays. Model weights, representation and gradient arrays, per-sentence outputs containing dataset text, datasets and backups are git-ignored; their SHA-256 hashes are in `reports/final_research_dossier/ARTIFACT_MANIFEST.tsv`.
