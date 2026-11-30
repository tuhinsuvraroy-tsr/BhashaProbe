import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("results/phase4")


def check_representations():
    directory = ROOT / "representations"

    arrays = {}

    for language in ["en", "hi", "bn"]:
        path = directory / f"{language}_representations.npy"

        if not path.exists():
            raise FileNotFoundError(path)

        array = np.load(path)

        if array.ndim != 3:
            raise ValueError(
                f"{language}: expected a 3D representation array."
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{language}: NaN or Inf in representations."
            )

        arrays[language] = array

        print(
            f"{language}: shape={array.shape}, "
            f"min={array.min():.4f}, "
            f"max={array.max():.4f}"
        )

    if not (
        arrays["en"].shape
        == arrays["hi"].shape
        == arrays["bn"].shape
    ):
        raise ValueError(
            "Language representation shapes do not match."
        )

    return arrays


def check_cka():
    path = ROOT / "cka" / "same_layer_cka.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError("CKA results are empty.")

    values = dataframe["cka"].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError("Invalid CKA values.")

    if np.any(values < -1e-6) or np.any(values > 1 + 1e-6):
        raise ValueError(
            "CKA values are outside the expected [0, 1] range."
        )

    print("CKA range:", values.min(), values.max())


def check_gradients():
    path = ROOT / "gradients" / "language_gradients.npz"

    if not path.exists():
        raise FileNotFoundError(path)

    data = np.load(path)

    for language in ["en", "hi", "bn"]:
        gradient = data[language]

        if gradient.ndim != 1:
            raise ValueError(
                f"{language}: expected a flat gradient vector."
            )

        if not np.isfinite(gradient).all():
            raise ValueError(
                f"{language}: NaN or Inf in gradients."
            )

        norm = np.linalg.norm(gradient)

        if norm == 0:
            raise ValueError(
                f"{language}: zero gradient vector."
            )

        print(
            f"{language}: "
            f"dimension={len(gradient)}, "
            f"norm={norm:.6f}"
        )


def check_gradient_cosines():
    path = (
        ROOT
        / "gradients"
        / "gradient_cosine_matrix.csv"
    )

    dataframe = pd.read_csv(path, index_col=0)

    matrix = dataframe.to_numpy(dtype=float)

    if matrix.shape != (3, 3):
        raise ValueError(
            f"Expected a 3x3 cosine matrix, got {matrix.shape}"
        )

    if not np.allclose(matrix, matrix.T, atol=1e-5):
        raise ValueError(
            "Gradient cosine matrix is not symmetric."
        )

    if not np.allclose(
        np.diag(matrix),
        np.ones(3),
        atol=1e-4,
    ):
        raise ValueError(
            "Gradient cosine matrix diagonal should be 1."
        )

    if np.any(matrix < -1.0001) or np.any(matrix > 1.0001):
        raise ValueError(
            "Cosine values outside [-1, 1]."
        )

    print("Gradient cosine matrix is numerically valid.")


def main():
    print("\nChecking representations...")
    check_representations()

    print("\nChecking CKA...")
    check_cka()

    print("\nChecking gradients...")
    check_gradients()

    print("\nChecking gradient cosine matrix...")
    check_gradient_cosines()

    print("\nAll Phase 4 numerical checks passed.")


if __name__ == "__main__":
    main()