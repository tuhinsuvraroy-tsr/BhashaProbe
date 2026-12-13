#!/usr/bin/env python3
"""Figure: matched-exposure paired differences (E2) per seed, corpus BPB with and
without the first predicted token.  Reads results/phase7/statistics/final/
final_statistics.json only; writes figures/e2_paired_differences.png there
(refuses to overwrite)."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "results/phase7/statistics/final"


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out = D / "figures/e2_paired_differences.png"
    if out.exists():
        raise FileExistsError(out)
    fs = json.loads((D / "final_statistics.json").read_text())
    variants = [("corpus BPB", fs["tests"]["E2_matched_exposure"]),
                ("excluding first token", fs["robustness"]["T_excluding_first_token"]["E2"])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, lang_idx, lang in zip(axes, range(3), ("EN", "HI", "BN")):
        for x, (name, fam) in enumerate(variants):
            r = fam[lang_idx]
            ax.scatter([x] * len(r["per_seed"]), [v * 1000 for v in r["per_seed"]], s=22, color=f"C{x}", zorder=3)
            ax.errorbar([x + 0.18], [r["mean"] * 1000], yerr=[[(r["mean"] - r["ci95_low"]) * 1000],
                                                              [(r["ci95_high"] - r["mean"]) * 1000]],
                        fmt="s", color="k", capsize=3)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks([0, 1], [v[0] for v in variants], fontsize=8)
        ax.set_title(f"multi − {lang}-only, evaluated on {lang}", fontsize=9)
    axes[0].set_ylabel("Δ BPB gain (×10⁻³); < 0: multi worse")
    fig.suptitle("E2 matched exposure: per-seed paired differences (dots) and mean with 95% t-CI (n = 5)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("Saved:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
