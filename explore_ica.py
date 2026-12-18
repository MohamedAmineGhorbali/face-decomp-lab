"""Explore FastICA on Olivetti Faces.

Run from the project root with:
    .\\.venv\\Scripts\\python.exe explore_ica.py

Fits a separate FastICA model at each requested component count, then saves
component, reconstruction, error, and independence-analysis figures.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import FastICA

from ica_utils import fit_fastica


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "olivetti_faces.npz"
OUTPUT_DIR = ROOT / "outputs" / "ica"
IMAGE_DIR = OUTPUT_DIR / "images"
COMPONENT_COUNTS = (10, 25, 50, 100, 200)
RANDOM_STATE = 0


def fit_model(x: np.ndarray, n_components: int) -> tuple[FastICA, np.ndarray, np.ndarray, bool]:
    model, converged = fit_fastica(
        x, n_components, random_state=RANDOM_STATE, algorithm="parallel",
        whiten="unit-variance", fun="logcosh",
    )
    sources = model.transform(x)
    reconstructed = model.inverse_transform(sources)
    return model, sources, reconstructed, converged


def save_mixing_patterns(components: np.ndarray) -> None:
    fig, axes = plt.subplots(5, 5, figsize=(10, 9))
    limit = np.max(np.abs(components[:25]))
    for i, ax in enumerate(axes.flat):
        ax.imshow(components[i].reshape(64, 64), cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"IC {i + 1}", fontsize=9)
        ax.axis("off")
    fig.suptitle("First 25 FastICA Pixel-Space Mixing Patterns", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "mixing_patterns.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reconstructions(images: np.ndarray, reconstructions: dict[int, np.ndarray]) -> None:
    sample_indices = (0, 10, 20, 30, 40)
    columns = len(COMPONENT_COUNTS) + 1
    fig, axes = plt.subplots(len(sample_indices), columns, figsize=(columns * 1.65, 8.7), squeeze=False)
    for row, image_index in enumerate(sample_indices):
        axes[row, 0].imshow(images[image_index], cmap="gray", vmin=0, vmax=1)
        for col, count in enumerate(COMPONENT_COUNTS, start=1):
            axes[row, col].imshow(
                reconstructions[count][image_index].reshape(64, 64),
                cmap="gray", vmin=0, vmax=1,
            )
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].text(-0.08, 0.5, f"Image {image_index}", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9, clip_on=False)
    for col, title in enumerate(("Original", *(f"{k} ICs" for k in COMPONENT_COUNTS))):
        axes[0, col].set_title(title, fontsize=10)
    fig.suptitle("Face Reconstruction with Increasing ICA Components", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "face_reconstructions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_error_plot(errors: dict[int, dict[str, float]]) -> None:
    counts = np.array(list(errors.keys()))
    mse = np.array([errors[k]["mse"] for k in counts])
    rmse = np.array([errors[k]["rmse"] for k in counts])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(counts, mse, marker="o", label="Mean squared error (MSE)")
    ax.set(xlabel="Number of components", ylabel="Mean squared error", title="ICA Reconstruction Error vs. Components")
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

    errors: dict[int, dict[str, float]] = {}
    reconstructions: dict[int, np.ndarray] = {}
    model_summaries: dict[str, dict[str, object]] = {}
    for count in COMPONENT_COUNTS:
        print(f"Fitting FastICA with {count} components...", flush=True)
        model, sources, reconstructed, converged = fit_model(x, count)
        residual = x - reconstructed
        mse = float(np.mean(residual ** 2))
        errors[count] = {"mse": mse, "rmse": float(np.sqrt(mse))}
        reconstructions[count] = reconstructed
        model_summaries[str(count)] = {
            **errors[count],
            "converged": converged,
            "iterations": int(model.n_iter_),
        }
        if count == 25:
            # Mixing rows are the pixel-space patterns that synthesize faces.
            save_mixing_patterns(model.mixing_.T)

    save_reconstructions(images, reconstructions)
    save_error_plot(errors)

    results = {
        "dataset_shape": list(images.shape),
        "flattened_data_shape": list(x.shape),
        "method": "sklearn.decomposition.FastICA",
        "parameters": {
            "algorithm": "parallel",
            "whiten": "unit-variance",
            "nonlinearity": "logcosh",
            "max_iter": 1000,
            "tol": 1e-3,
            "random_state": RANDOM_STATE,
        },
        "component_results": model_summaries,
        "component_visualization": "The displayed pixel-space basis patterns are rows of FastICA mixing_. Per-image source activations are the quantities FastICA treats as independent in this samples-by-pixels layout.",
    }
    (OUTPUT_DIR / "ica_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("components | converged | iterations | reconstruction MSE | RMSE")
    for count in COMPONENT_COUNTS:
        row = model_summaries[str(count)]
        print(f"{count:10d} | {str(row['converged']):9s} | {row['iterations']:10d} | {row['mse']:19.6f} | {row['rmse']:.6f}")
    print(f"ICA figures and metrics: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
