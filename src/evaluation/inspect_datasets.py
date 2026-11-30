import json
from pathlib import Path

from common import load_records


ROOT = Path("data/raw/indicgenbench")


FILES = [
    ROOT / "crosssum_in" / "crosssum_english-hi_dev.json",
    ROOT / "crosssum_in" / "crosssum_english-bn_dev.json",
    ROOT / "xquad_in" / "xquad_hi_dev.json",
    ROOT / "xquad_in" / "xquad_bn_dev.json",
    ROOT / "xorqa_in" / "xorqa_hi_dev.json",
    ROOT / "xorqa_in" / "xorqa_bn_dev.json",
]


for path in FILES:
    print("\n" + "=" * 80)
    print(path)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    records = load_records(path)

    print("Number of examples:", len(records))

    if not records:
        print("EMPTY DATASET")
        continue

    print("First example keys:", list(records[0].keys()))

    print(
        json.dumps(
            records[0],
            ensure_ascii=False,
            indent=2,
        )[:5000]
    )