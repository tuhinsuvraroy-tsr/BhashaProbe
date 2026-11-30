from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("results/phase4")

CKA_DIR = ROOT / "cka"
GRADIENT_DIR = ROOT / "gradients"
PLOT_DIR = ROOT / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def plot_same_layer_cka():
    dataframe = pd.read_csv(
        CKA_DIR / "same_layer_cka.csv"
    )

    plt.figure(figsize=(10, 6))

    for (language_a, language_b), group in dataframe.groupby(
        ["language_a", "language_b"]
    ):
        plt.plot(
            group["layer"],
            group["cka"],
            marker="o",
            markersize=3,
            label=f"{language_a} vs {language_b}",
        )

    plt.xlabel("Hidden-state index")
    plt.ylabel("Linear CKA")
    plt.title("Layer-wise Cross-Language Representation Similarity")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "same_layer_cka.png",
        dpi=300,
    )

    plt.close()


def plot_cross_layer_heatmaps():
    pairs = [
        ("en", "hi"),
        ("en", "bn"),
        ("hi", "bn"),
    ]

    for language_a, language_b in pairs:
        matrix = np.load(
            CKA_DIR
            / f"cka_matrix_{language_a}_{language_b}.npy"
        )

        plt.figure(figsize=(9, 7))

        image = plt.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            vmin=0,
            vmax=1,
        )

        plt.colorbar(
            image,
            label="Linear CKA",
        )

        plt.xlabel(f"{language_b} hidden-state index")
        plt.ylabel(f"{language_a} hidden-state index")

        plt.title(
            f"Cross-Layer CKA: {language_a} vs {language_b}"
        )

        plt.tight_layout()

        plt.savefig(
            PLOT_DIR
            / f"cross_layer_cka_{language_a}_{language_b}.png",
            dpi=300,
        )

        plt.close()


def plot_gradient_cosine():
    dataframe = pd.read_csv(
        GRADIENT_DIR / "gradient_cosine_matrix.csv",
        index_col=0,
    )

    matrix = dataframe.to_numpy(dtype=float)

    plt.figure(figsize=(7, 6))

    image = plt.imshow(
        matrix,
        vmin=-1,
        vmax=1,
        aspect="equal",
    )

    plt.colorbar(
        image,
        label="Gradient cosine similarity",
    )

    labels = ["English", "Hindi", "Bengali"]

    plt.xticks(range(3), labels)
    plt.yticks(range(3), labels)

    for i in range(3):
        for j in range(3):
            plt.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center",
            )

    plt.title("Language-Specific Gradient Similarity")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "gradient_cosine.png",
        dpi=300,
    )

    plt.close()


def main():
    plot_same_layer_cka()
    plot_cross_layer_heatmaps()
    plot_gradient_cosine()

    print("All Phase 4 plots saved to:", PLOT_DIR)


if __name__ == "__main__":
    main()