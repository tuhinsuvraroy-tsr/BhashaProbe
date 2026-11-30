import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "results/phase4/gradients/language_gradients.npz"
)

OUTPUT_DIR = Path(
    "results/phase4/gradients"
)

LANGUAGES = ["en", "hi", "bn"]

PAIRS = [
    ("en", "hi"),
    ("en", "bn"),
    ("hi", "bn"),
]


def cosine_similarity(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    numerator = np.dot(x, y)

    denominator = (
        np.linalg.norm(x)
        * np.linalg.norm(y)
    )

    if denominator == 0:
        raise ValueError(
            "Zero-norm gradient encountered. "
            "Check gradient extraction."
        )

    return float(numerator / denominator)


def bootstrap_mean_ci(
    values,
    iterations=5000,
    seed=42,
):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    if len(values) < 2:
        return None, None

    rng = np.random.default_rng(seed)

    sampled_indices = rng.integers(
        0,
        len(values),
        size=(iterations, len(values)),
    )

    bootstrap_means = values[
        sampled_indices
    ].mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5],
    )

    return float(lower), float(upper)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = np.load(INPUT_PATH)

    global_gradients = {
        language: data[language]
        for language in LANGUAGES
    }

    batch_gradients = {
        language: data[f"{language}_batches"]
        for language in LANGUAGES
    }

    # Global gradient cosine matrix.
    matrix = np.eye(len(LANGUAGES))

    for i, language_a in enumerate(LANGUAGES):
        for j, language_b in enumerate(LANGUAGES):
            matrix[i, j] = cosine_similarity(
                global_gradients[language_a],
                global_gradients[language_b],
            )

    matrix_df = pd.DataFrame(
        matrix,
        index=LANGUAGES,
        columns=LANGUAGES,
    )

    matrix_df.to_csv(
        OUTPUT_DIR / "gradient_cosine_matrix.csv"
    )

    results = {
        "global_gradient_cosine": {},
        "batch_gradient_cosine": {},
        "gradient_norms": {},
    }

    for language in LANGUAGES:
        results["gradient_norms"][language] = float(
            np.linalg.norm(global_gradients[language])
        )

    for language_a, language_b in PAIRS:
        global_score = cosine_similarity(
            global_gradients[language_a],
            global_gradients[language_b],
        )

        batches_a = batch_gradients[language_a]
        batches_b = batch_gradients[language_b]

        if batches_a.shape != batches_b.shape:
            raise ValueError(
                "Batch gradient shapes do not match: "
                f"{language_a}={batches_a.shape}, "
                f"{language_b}={batches_b.shape}"
            )

        batch_scores = []

        for batch_index in range(len(batches_a)):
            score = cosine_similarity(
                batches_a[batch_index],
                batches_b[batch_index],
            )

            batch_scores.append(score)

        lower, upper = bootstrap_mean_ci(
            batch_scores,
        )

        results["global_gradient_cosine"][
            f"{language_a}_{language_b}"
        ] = global_score

        results["batch_gradient_cosine"][
            f"{language_a}_{language_b}"
        ] = {
            "mean": float(np.mean(batch_scores)),
            "std": float(np.std(batch_scores, ddof=1))
                if len(batch_scores) > 1 else 0.0,
            "min": float(np.min(batch_scores)),
            "max": float(np.max(batch_scores)),
            "negative_fraction": float(
                np.mean(np.array(batch_scores) < 0)
            ),
            "bootstrap_95_ci": [lower, upper],
            "num_batches": len(batch_scores),
            "individual_scores": [
                float(x) for x in batch_scores
            ],
        }

    with (
        OUTPUT_DIR / "gradient_similarity_summary.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nGlobal gradient cosine matrix:")
    print(matrix_df)

    print("\nDetailed results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()