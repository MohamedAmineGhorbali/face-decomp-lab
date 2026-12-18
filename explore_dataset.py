"""Download and explore the Olivetti Faces dataset.

Run with the project environment:
    .\\.venv\\Scripts\\python.exe explore_dataset.py

The script caches a portable copy of the dataset and writes figures and
metadata under ``outputs/dataset_exploration``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import fetch_olivetti_faces


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "dataset_exploration"
IMAGE_DIR = OUTPUT_DIR / "images"


def save_sample_faces(images: np.ndarray) -> None:
    """Save a compact gallery of 40 representative faces."""
    fig, axes = plt.subplots(5, 8, figsize=(12, 8))
    for index, ax in enumerate(axes.flat):
        ax.imshow(images[index], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Image {index}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Olivetti Faces: 40 Sample Images", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "sample_faces.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_intensity_analysis(images: np.ndarray) -> None:
    """Save distributions of pixel values and image-level mean intensity."""
    pixels = images.ravel()
    image_means = images.mean(axis=(1, 2))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(pixels, bins=50, stat="density", color="#426b9a", ax=axes[0])
    axes[0].set(title="All Pixel Intensities", xlabel="Normalized intensity", ylabel="Density")
    sns.histplot(image_means, bins=30, kde=True, color="#d1784b", ax=axes[1])
    axes[1].set(title="Mean Intensity per Image", xlabel="Mean normalized intensity", ylabel="Image count")
    fig.suptitle("Pixel Intensity Distributions", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "pixel_intensity_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_subject_gallery(images: np.ndarray, targets: np.ndarray) -> None:
    """Save all 10 images for each of the 40 subjects in a single grid."""
    n_subjects = int(np.unique(targets).size)
    images_per_subject = int(np.bincount(targets).max())
    fig, axes = plt.subplots(
        n_subjects, images_per_subject,
        figsize=(images_per_subject * 1.15, n_subjects * 1.08),
        squeeze=False,
    )
    for subject in range(n_subjects):
        indices = np.flatnonzero(targets == subject)
        for image_number, ax in enumerate(axes[subject]):
            ax.imshow(images[indices[image_number]], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if subject == 0:
                ax.set_title(f"Image {image_number + 1}", fontsize=7)
        axes[subject, 0].text(
            -0.12, 0.5, f"Subject {subject + 1:02d}", transform=axes[subject, 0].transAxes,
            ha="right", va="center", fontsize=7, clip_on=False,
        )
    fig.suptitle("All Olivetti Faces: 40 Subjects × 10 Images", fontsize=16, y=1.002)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.985, bottom=0.01, wspace=0.02, hspace=0.02)
    fig.savefig(IMAGE_DIR / "all_subjects_gallery.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching Olivetti Faces dataset (downloads it on first run)...")
    dataset = fetch_olivetti_faces(data_home=DATA_DIR / "sklearn_cache", download_if_missing=True)
    images = dataset.images
    targets = dataset.target

    # Keep a portable project-local copy, separate from scikit-learn's cache.
    np.savez_compressed(DATA_DIR / "olivetti_faces.npz", images=images, targets=targets)

    unique, counts = np.unique(targets, return_counts=True)
    metadata = {
        "description": "Olivetti Faces dataset, loaded with scikit-learn fetch_olivetti_faces",
        "number_of_images": int(images.shape[0]),
        "image_shape_pixels": [int(images.shape[1]), int(images.shape[2])],
        "flattened_features_per_image": int(np.prod(images.shape[1:])),
        "number_of_subjects": int(unique.size),
        "images_per_subject": {str(int(subject) + 1): int(count) for subject, count in zip(unique, counts)},
        "pixel_value_range": [float(images.min()), float(images.max())],
        "data_dtype": str(images.dtype),
        "target_dtype": str(targets.dtype),
        "source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html",
        "dataset_description": dataset.DESCR,
    }
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    save_sample_faces(images)
    save_intensity_analysis(images)
    save_subject_gallery(images, targets)

    print(f"Images: {images.shape[0]} × {images.shape[1]} × {images.shape[2]}")
    print(f"Flattened feature matrix: {images.shape[0]} × {images.shape[1] * images.shape[2]}")
    print(f"Subjects: {unique.size}; images per subject: {counts.min()}–{counts.max()}")
    print(f"Pixel range: {images.min():.3f}–{images.max():.3f}; dtype: {images.dtype}")
    print(f"Dataset archive: {DATA_DIR / 'olivetti_faces.npz'}")
    print(f"Figures and metadata: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
