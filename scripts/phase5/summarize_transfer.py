
import json
import statistics
from pathlib import Path

BASE_FILE = Path("results/phase5/evaluation/base/base_summary.json")

FINAL_DIR = Path("results/phase5/evaluation/adapters_full")
MID_DIR = Path("results/phase5/evaluation/midrun_full")

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

base = load_json(BASE_FILE)

def get_bpb(summary, language):
    return summary["languages"][language]["bits_per_byte"]

def collect(directory):
    rows = []

    for path in sorted(directory.glob("*_summary.json")):
        data = load_json(path)

        label = data.get("run_label", path.stem)

        for language in ("en", "hi", "bn"):
            if language not in data.get("languages", {}):
                continue

            base_bpb = get_bpb(base, language)
            adapter_bpb = get_bpb(data, language)

            rows.append({
                "run": label,
                "language": language,
                "base_bpb": base_bpb,
                "adapter_bpb": adapter_bpb,
                "improvement": base_bpb - adapter_bpb,
            })

    return rows

for title, directory in (
    ("FINAL ADAPTERS", FINAL_DIR),
    ("MID-RUN CHECKPOINTS", MID_DIR),
):
    rows = collect(directory)

    print(f"\n{'=' * 65}")
    print(title)
    print(f"{'=' * 65}")

    for language in ("en", "hi", "bn"):
        values = [
            r["improvement"]
            for r in rows if r["language"] == language
        ]

        if not values:
            print(language, "NO RESULTS")
            continue

        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values) > 1 else 0.0

        print(
            f"{language.upper()}: "
            f"n={len(values)}, "
            f"mean improvement={mean:.6f}, "
            f"SD={sd:.6f}"
        )

    print("\nIndividual runs:")
    for row in rows:
        print(
            f"{row['run']:35s} "
            f"{row['language'].upper()} "
            f"base={row['base_bpb']:.5f} "
            f"adapter={row['adapter_bpb']:.5f} "
            f"delta={row['improvement']:+.5f}"
        )
