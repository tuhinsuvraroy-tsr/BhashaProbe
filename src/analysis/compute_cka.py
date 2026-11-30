import json
from pathlib import Path

import numpy as np
import pandas as pd


REPRESENTATION_DIR = Path(
    "results/phase4/representations"
)

OUTPUT_DIR = Path(
    "results/phase4/cka"
)

LANGUAGES = ["en", "hi", "bn"]


def center_features(x):
    """
    Center each feature dimension across examples.
    """
    centered = x - x.mean(axis=0, keepdims=True)
    if not np.isfinite(centered).all():
        raise FloatingPointError("Centering produced non-finite values.")
    return centered


def _validate_matrix(x, name):
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional [examples, features], got {x.shape}.")
    if x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError(f"{name} must contain at least two examples and one feature, got {x.shape}.")
    invalid = np.argwhere(~np.isfinite(x))
    if invalid.size:
        row, feature = (int(v) for v in invalid[0])
        raise ValueError(f"{name} contains a non-finite value at example={row}, feature={feature}: {x[row, feature]!r}.")
    return x.astype(np.float64, copy=False)


def linear_cka(x, y):
    """
    Linear CKA using the sample Gram-matrix formulation.

    x, y:
        [number_of_examples, hidden_dimension]

    This is mathematically equivalent to the feature-space
    formulation, but is more efficient when N << hidden_dimension.
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Expected two-dimensional feature matrices.")

    if x.shape[0] != y.shape[0]:
        raise ValueError(
            "CKA requires the same aligned observations."
        )

    x = x.astype(np.float64)
    y = y.astype(np.float64)

    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)

    gram_x = x @ x.T
    gram_y = y @ y.T

    numerator = np.sum(gram_x * gram_y)

    denominator = (
        np.linalg.norm(gram_x, ord="fro")
        * np.linalg.norm(gram_y, ord="fro")
    )

    if denominator == 0:
        raise ValueError(
            "Zero denominator in CKA."
        )

    return float(numerator / denominator)


def load_representations():
    representations = {}

    for language in LANGUAGES:
        path = (
            REPRESENTATION_DIR
            / f"{language}_representations.npy"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        representations[language] = np.load(
            path,
            mmap_mode="r",
        )

        print(
            language,
            representations[language].shape,
        )
        invalid = np.argwhere(~np.isfinite(representations[language]))
        if invalid.size:
            example, layer, feature = (int(v) for v in invalid[0])
            value = representations[language][example, layer, feature]
            raise ValueError(
                f"{language} representations contain a non-finite value at "
                f"example={example}, layer={layer}, feature={feature}: {value!r}."
            )

    shapes = [
        representations[language].shape
        for language in LANGUAGES
    ]

    if len(set(shapes)) != 1:
        raise ValueError(
            f"Representation shapes do not match: {shapes}"
        )
    if len(shapes[0]) != 3:
        raise ValueError(
            "Representations must have shape [examples, layers, features], "
            f"got {shapes[0]}."
        )
    if any(d <= 0 for d in shapes[0]):
        raise ValueError(f"Representation dimensions must be positive, got {shapes[0]}.")

    return representations


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    representations = load_representations()

    num_layers = representations["en"].shape[1]

    pairs = [
        ("en", "hi"),
        ("en", "bn"),
        ("hi", "bn"),
    ]

    same_layer_rows = []

    cross_layer_results = {}

    for language_a, language_b in pairs:
        print(
            f"\nComputing CKA: {language_a} vs {language_b}"
        )

        rep_a = representations[language_a]
        rep_b = representations[language_b]

        cross_layer_matrix = np.zeros(
            (num_layers, num_layers),
            dtype=np.float64,
        )

        for layer_a in range(num_layers):
            for layer_b in range(num_layers):
                score = linear_cka(
                    rep_a[:, layer_a, :],
                    rep_b[:, layer_b, :],
                    context=(f"for {language_a}[layer={layer_a}] vs "
                             f"{language_b}[layer={layer_b}]"),
                )

                cross_layer_matrix[layer_a, layer_b] = score

        cross_layer_results[
            f"{language_a}_{language_b}"
        ] = cross_layer_matrix

        for layer in range(num_layers):
            same_layer_rows.append({
                "language_a": language_a,
                "language_b": language_b,
                "layer": layer,
                "cka": cross_layer_matrix[layer, layer],
            })

        np.save(
            OUTPUT_DIR
            / f"cka_matrix_{language_a}_{language_b}.npy",
            cross_layer_matrix,
        )
        if not np.isfinite(cross_layer_matrix).all():
            raise FloatingPointError(
                f"Non-finite CKA matrix for {language_a} vs {language_b}."
            )

    dataframe = pd.DataFrame(same_layer_rows)

    dataframe.to_csv(
        OUTPUT_DIR / "same_layer_cka.csv",
        index=False,
    )

    summary = {
        "num_hidden_states": num_layers,
        "pairs": {},
    }

    for language_a, language_b in pairs:
        values = cross_layer_results[
            f"{language_a}_{language_b}"
        ]

        summary["pairs"][
            f"{language_a}_{language_b}"
        ] = {
            "mean_same_layer_cka": float(
                np.diag(values).mean()
            ),
            "std_same_layer_cka": float(
                np.diag(values).std()
            ),
            "layer_0_cka": float(values[0, 0]),
            "final_layer_cka": float(values[-1, -1]),
        }

    with (
        OUTPUT_DIR / "cka_summary.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nCKA summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
