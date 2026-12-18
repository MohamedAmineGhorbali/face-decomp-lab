"""Evaluate matched PCA and ICA reconstruction on the full Olivetti set.

Run after dataset exploration with:
    .\\.venv\\Scripts\\python.exe evaluate_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from ica_utils import fit_fastica


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "olivetti_faces.npz"
OUTPUT_DIR = ROOT / "outputs" / "evaluation"
IMAGE_DIR = OUTPUT_DIR / "images"
COMPONENT_COUNTS = (10, 25, 50, 100, 200)
DISPLAY_COUNTS = (10, 50, 200)
SAMPLE_INDICES = (0, 20, 40)
RANDOM_STATE = 0


def mse_and_rmse(original: np.ndarray, reconstructed: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((original - reconstructed) ** 2))
    return mse, float(np.sqrt(mse))


def save_reconstruction_gallery(images: np.ndarray, reconstructions: dict[str, dict[int, np.ndarray]]) -> None:
    columns = 1 + 2 * len(DISPLAY_COUNTS)
    fig, axes = plt.subplots(len(SAMPLE_INDICES), columns, figsize=(columns * 1.55, 5.6), squeeze=False)
    for row, image_index in enumerate(SAMPLE_INDICES):
        axes[row, 0].imshow(images[image_index], cmap="gray", vmin=0, vmax=1)
        col = 1
        for count in DISPLAY_COUNTS:
            for method in ("PCA", "ICA"):
                axes[row, col].imshow(
                    reconstructions[method][count][image_index].reshape(64, 64), cmap="gray", vmin=0, vmax=1,
                )
                col += 1
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].text(-0.08, 0.5, f"Image {image_index}", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9, clip_on=False)
    headers = ["Original"] + [f"{method} {count}" for count in DISPLAY_COUNTS for method in ("PCA", "ICA")]
    for ax, title in zip(axes[0], headers):
        ax.set_title(title, fontsize=9)
    fig.suptitle("Original Faces and Reconstructions at Equal Component Counts", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "original_vs_reconstructed.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metrics_plot(results: dict[str, dict[str, float]]) -> None:
    counts = np.array(COMPONENT_COUNTS)
    pca_mse = np.array([results[str(k)]["pca_mse"] for k in counts])
    max_difference = np.array([results[str(k)]["max_absolute_reconstruction_difference"] for k in counts])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(counts, pca_mse, marker="o", color="#426b9a", label="PCA and ICA (same retained subspace)")
    axes[0].set(title="Subspace Reconstruction MSE", xlabel="Equal component count", ylabel="MSE")
    axes[0].set_xticks(counts)
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(counts, max_difference, marker="s", color="#d1784b")
    axes[1].set(title="Maximum |PCA − ICA Reconstruction|", xlabel="Equal component count", ylabel="Maximum absolute pixel difference")
    axes[1].set_xticks(counts)
    axes[1].grid(alpha=0.25)
    fig.suptitle("Subspace Reconstruction Sanity Check", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "evaluation_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset archive is missing. Run explore_dataset.py first.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(DATA_PATH) as archive:
        images = archive["images"]
    x = images.reshape(images.shape[0], -1).astype(np.float64)

    # Fit one PCA basis, then truncate its ordered components for each k.
    pca = PCA(n_components=max(COMPONENT_COUNTS), svd_solver="full")
    pca_scores = pca.fit_transform(x)
    pca_recons: dict[int, np.ndarray] = {}
    ica_recons: dict[int, np.ndarray] = {}
    results: dict[str, dict[str, float | int | bool]] = {}
    for count in COMPONENT_COUNTS:
        pca_reconstruction = pca_scores[:, :count] @ pca.components_[:count] + pca.mean_
        pca_recons[count] = pca_reconstruction
        pca_mse, pca_rmse = mse_and_rmse(x, pca_reconstruction)

        ica, ica_converged = fit_fastica(
            x, count, random_state=RANDOM_STATE, algorithm="parallel",
            whiten="unit-variance", fun="logcosh",
        )
        sources = ica.transform(x)
        ica_reconstruction = ica.inverse_transform(sources)
        ica_recons[count] = ica_reconstruction
        ica_mse, ica_rmse = mse_and_rmse(x, ica_reconstruction)

        results[str(count)] = {
            "pca_mse": pca_mse,
            "pca_rmse": pca_rmse,
            "pca_cumulative_explained_variance": float(pca.explained_variance_ratio_[:count].sum()),
            "ica_mse": ica_mse,
            "ica_rmse": ica_rmse,
            "ica_converged": ica_converged,
            "ica_iterations": int(ica.n_iter_),
            "absolute_mse_difference": abs(pca_mse - ica_mse),
            "max_absolute_reconstruction_difference": float(np.max(np.abs(pca_reconstruction - ica_reconstruction))),
        }

    display_recons = {
        "PCA": {count: pca_recons[count] for count in DISPLAY_COUNTS},
        "ICA": {count: ica_recons[count] for count in DISPLAY_COUNTS},
    }
    save_reconstruction_gallery(images, display_recons)
    save_metrics_plot(results)
    report = {
        "metric_definition": "MSE is the mean squared pixel difference over all 400 images and 4096 pixels per image; RMSE is its square root.",
        "evaluation_scope": "In-sample reconstruction of the complete Olivetti dataset.",
        "component_results": results,
        "limitations": [
            "The dataset is small and low-resolution, with repeated images of the same 40 subjects.",
            "Reconstructions are evaluated on the same images used to fit the transforms; this measures representation error, not generalization to unseen faces.",
            "Pixelwise MSE does not fully capture perceived identity, detail, or visual quality.",
            "PCA orders components by variance; ICA components have arbitrary order and sign and do not have an ordered explained-variance curve.",
        ],
    }
    (OUTPUT_DIR / "evaluation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("components | PCA variance | PCA MSE | ICA MSE | absolute MSE difference | ICA converged")
    for count in COMPONENT_COUNTS:
        row = results[str(count)]
        print(f"{count:10d} | {row['pca_cumulative_explained_variance']:12.2%} | {row['pca_mse']:.6f} | {row['ica_mse']:.6f} | {row['absolute_mse_difference']:.3e} | {row['ica_converged']}")
    print(f"Evaluation figures and results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
