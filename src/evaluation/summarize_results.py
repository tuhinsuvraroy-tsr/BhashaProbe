import json
from pathlib import Path

import pandas as pd


METRICS_DIR = Path("results/phase3/metrics")
OUTPUT_DIR = Path("reports/phase3")


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    rows = []

    for path in sorted(METRICS_DIR.glob("*.json")):
        data = read_json(path)

        if isinstance(data, list):
            for item in data:
                rows.append({
                    "file": path.name,
                    **item,
                })
        else:
            rows.append({
                "file": path.name,
                **data,
            })

    if not rows:
        raise FileNotFoundError(
            "No metric JSON files found in results/phase3/metrics"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "baseline_metrics.csv"
    json_path = OUTPUT_DIR / "baseline_metrics.json"

    dataframe.to_csv(
        csv_path,
        index=False,
    )

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            rows,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nBaseline metrics:")
    print(dataframe.to_string(index=False))

    print(f"\nCSV saved to: {csv_path}")
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()