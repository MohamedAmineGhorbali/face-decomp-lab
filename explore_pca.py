"""Explore PCA on Olivetti Faces with NumPy and scikit-learn.

Run from the project root with:
    .\\.venv\\Scripts\\python.exe explore_pca.py

The NumPy implementation diagonalizes the smaller sample Gram matrix, then
maps its eigenvectors back into pixel space. This is mathematically equivalent
to diagonalizing the 4,096 × 4,096 feature covariance matrix, but substantially
more efficient for this dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "olivetti_faces.npz"
OUTPUT_DIR = ROOT / "outputs" / "pca"
IMAGE_DIR = OUTPUT_DIR / "images"
COMPONENT_COUNTS = (10, 25, 50, 100, 200)


def numpy_pca(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return descending covariance eigenvalues, pixel eigenvectors, and mean."""
    mean = x.mean(axis=0)
    centered = x - mean
    # The sample Gram matrix has shape n_samples × n_samples (400 × 400),
    # instead of n_features × n_features (4096 × 4096).
    gram = centered @ centered.T
    gram_eigenvalues, sample_eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(gram_eigenvalues)[::-1]
    gram_eigenvalues = np.maximum(gram_eigenvalues[order], 0.0)
    sample_eigenvectors = sample_eigenvectors[:, order]

    positive = gram_eigenvalues > np.finfo(np.float64).eps * gram_eigenvalues[0]
    eigenvalues = gram_eigenvalues[positive] / (x.shape[0] - 1)
    eigenvectors = (centered.T @ sample_eigenvectors[:, positive])
    eigenvectors /= np.sqrt(gram_eigenvalues[positive])[None, :]
    return eigenvalues, eigenvectors, mean


def save_eigenfaces(components: np.ndarray) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(10, 9))
    limit = np.max(np.abs(components[:25]))
    for i, ax in enumerate(axes.flat):
        ax.imshow(components[i].reshape(64, 64), cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"PC {i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("First 25 Eigenfaces (Principal Components)", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "eigenfaces.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_variance_plot(variance_ratio: np.ndarray) -> None:
    indices = np.arange(1, len(variance_ratio) + 1)
    cumulative = np.cumsum(variance_ratio)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(indices, variance_ratio, color="#426b9a", linewidth=1.5)
    axes[0].set(title="Explained Variance by Component", xlabel="Principal component", ylabel="Variance ratio")
    axes[0].set_xlim(1, len(indices))
    axes[1].plot(indices, cumulative, color="#d1784b", linewidth=2)
    axes[1].scatter(COMPONENT_COUNTS, cumulative[np.array(COMPONENT_COUNTS) - 1], color="#263b53", zorder=3)
    for count in COMPONENT_COUNTS:
        offset = (-5, 6) if count == COMPONENT_COUNTS[-1] else (5, 6)
        alignment = "right" if count == COMPONENT_COUNTS[-1] else "left"
        axes[1].annotate(f"{count}: {cumulative[count - 1]:.1%}",
                         (count, cumulative[count - 1]), xytext=offset, textcoords="offset points",
                         ha=alignment, fontsize=8)
    axes[1].set(title="Cumulative Explained Variance", xlabel="Number of components", ylabel="Cumulative variance ratio", ylim=(0, 1.02))
    axes[1].set_xlim(1, len(indices))
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "explained_variance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reconstructions(images: np.ndarray, reconstructions: dict[int, np.ndarray]) -> None:
    sample_indices = (0, 10, 20, 30, 40)
    columns = len(COMPONENT_COUNTS) + 1
    fig, axes = plt.subplots(len(sample_indices), columns, figsize=(columns * 1.65, 8.7), squeeze=False)
    for row, image_index in enumerate(sample_indices):
        axes[row, 0].imshow(images[image_index], cmap="gray", vmin=0, vmax=1)
        for col, count in enumerate(COMPONENT_COUNTS, start=1):
            axes[row, col].imshow(reconstructions[count][image_index].reshape(64, 64), cmap="gray", vmin=0, vmax=1)
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].text(-0.08, 0.5, f"Image {image_index}", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9, clip_on=False)
    for col, title in enumerate(("Original", *(f"{k} PCs" for k in COMPONENT_COUNTS))):
        axes[0, col].set_title(title, fontsize=10)
    fig.suptitle("Face Reconstruction with Increasing PCA Components", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "face_reconstructions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_error_plot(errors: dict[int, dict[str, float]]) -> None:
    counts = np.array(list(errors.keys()))
    mse = np.array([errors[k]["mse"] for k in counts])
    rmse = np.array([errors[k]["rmse"] for k in counts])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(counts, mse, marker="o", label="Mean squared error (MSE)")
    ax.set(xlabel="Number of components", ylabel="Mean squared error", title="Reconstruction Error vs. Components")
    ax.set_xticks(counts)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(counts, rmse, marker="s", linestyle="--", color="#d1784b", label="Root mean squared error (RMSE)")
    ax2.set_ylabel("Root mean squared error")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper right")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "reconstruction_error.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset archive is missing. Run explore_dataset.py first.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with np.load(DATA_PATH) as archive:
        images = archive["images"]
    x = images.reshape(images.shape[0], -1).astype(np.float64)

    eigenvalues, eigenvectors, mean = numpy_pca(x)
    numpy_variance_ratio = eigenvalues / eigenvalues.sum()
    sklearn_model = PCA(n_components=200, svd_solver="full")
    sklearn_scores = sklearn_model.fit_transform(x)
    sklearn_components = sklearn_model.components_

    errors: dict[int, dict[str, float]] = {}
    reconstructions: dict[int, np.ndarray] = {}
    for count in COMPONENT_COUNTS:
        scores = sklearn_scores[:, :count]
        reconstruction = scores @ sklearn_components[:count] + sklearn_model.mean_
        reconstructions[count] = reconstruction
        residual = x - reconstruction
        mse = float(np.mean(residual ** 2))
        errors[count] = {"mse": mse, "rmse": float(np.sqrt(mse))}

    # PCA signs may differ, so compare eigenvalues and explained variance, which
    # are invariant to a component's arbitrary sign.
    comparison_count = min(200, eigenvalues.size)
    eigenvalue_relative_difference = np.abs(
        eigenvalues[:comparison_count] - sklearn_model.explained_variance_[:comparison_count]
    ) / np.maximum(sklearn_model.explained_variance_[:comparison_count], np.finfo(float).eps)
    eigenvector_cosines = np.abs(np.sum(
        eigenvectors[:, :comparison_count] * sklearn_components[:comparison_count].T,
        axis=0,
    ))
    variance = np.cumsum(sklearn_model.explained_variance_ratio_)
    results = {
        "dataset_shape": list(images.shape),
        "flattened_data_shape": list(x.shape),
        "numpy_method": "eigendecomposition of centered sample Gram matrix, mapped back to pixel space",
        "scikit_learn_method": "sklearn.decomposition.PCA(svd_solver='full')",
        "requested_component_counts": list(COMPONENT_COUNTS),
        "available_nonzero_numpy_components": int(eigenvalues.size),
        "total_variance_explained_by_sklearn_components": float(sklearn_model.explained_variance_ratio_.sum()),
        "numpy_sklearn_eigenvalue_relative_difference_max_first_200": float(eigenvalue_relative_difference.max()),
        "numpy_sklearn_eigenvector_absolute_cosine_mean_first_200": float(eigenvector_cosines.mean()),
        "numpy_sklearn_eigenvector_absolute_cosine_min_first_200": float(eigenvector_cosines.min()),
        "component_results": {
            str(k): {
                **errors[k],
                "cumulative_explained_variance": float(variance[k - 1]),
            }
            for k in COMPONENT_COUNTS
        },
        "numpy_top_200_eigenvalues": eigenvalues[:200].tolist(),
    }
    (OUTPUT_DIR / "pca_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    save_eigenfaces(sklearn_components)
    save_variance_plot(sklearn_model.explained_variance_ratio_)
    save_reconstructions(images, reconstructions)
    save_error_plot(errors)

    print(f"NumPy eigenvalue/vector dimensions: {eigenvalues.size} eigenvalues, {eigenvectors.shape[0]} × {eigenvectors.shape[1]} eigenvectors")
    print(f"Maximum relative eigenvalue difference vs scikit-learn (first 200): {eigenvalue_relative_difference.max():.3e}")
    print(f"Mean/min absolute eigenvector cosine vs scikit-learn (first 200): {eigenvector_cosines.mean():.6f}/{eigenvector_cosines.min():.6f}")
    print("components | cumulative variance | reconstruction MSE | RMSE")
    for count in COMPONENT_COUNTS:
        print(f"{count:10d} | {variance[count - 1]:18.2%} | {errors[count]['mse']:19.6f} | {errors[count]['rmse']:.6f}")
    print(f"PCA figures and metrics: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
