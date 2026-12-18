"""Compare PCA and ICA representations, reconstruction, speed, and whitening.

Run after dataset exploration with:
    .\\.venv\\Scripts\\python.exe compare_pca_ica.py

Fit times are fit-only medians from repeated runs on the current machine, not a
general benchmark. PCA is timed with several SVD solvers because the "full"
solver is not necessarily what a user would pick; FastICA's own whitening
SVD is part of its fit time. ICA component signs and ordering are arbitrary.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from sklearn.decomposition import FastICA, PCA
from threadpoolctl import threadpool_limits

from ica_utils import fit_fastica_model, make_fastica_model


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "olivetti_faces.npz"
OUTPUT_DIR = ROOT / "outputs" / "pca_ica_comparison"
IMAGE_DIR = OUTPUT_DIR / "images"
COMPONENT_COUNTS = (10, 25, 50, 100, 200)
RANDOM_STATE = 0
TIMING_REPEATS = 5


def reconstruction_metrics(x: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((x - reconstructed) ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse))}


def available_pca_solvers() -> list[str]:
    """Solvers to time; 'covariance_eigh' only exists in scikit-learn >= 1.5."""
    solvers = ["full", "randomized"]
    try:
        PCA(n_components=2, svd_solver="covariance_eigh").fit(np.random.default_rng(0).normal(size=(20, 5)))
        solvers.append("covariance_eigh")
    except (ValueError, TypeError):
        pass
    return solvers


def benchmark_pca(x: np.ndarray, count: int, solver: str = "full") -> tuple[PCA, float, list[float]]:
    elapsed = []
    model = None
    with threadpool_limits(limits=1):
        PCA(n_components=count, svd_solver=solver, random_state=RANDOM_STATE).fit(x)
        for _ in range(TIMING_REPEATS):
            candidate = PCA(n_components=count, svd_solver=solver, random_state=RANDOM_STATE)
            start = time.perf_counter()
            candidate.fit(x)
            elapsed.append(time.perf_counter() - start)
            model = candidate
    assert model is not None
    return model, float(statistics.median(elapsed)), elapsed


def benchmark_ica(x: np.ndarray, count: int) -> tuple[FastICA, float, list[float], bool]:
    elapsed = []
    model = None
    converged = False
    with threadpool_limits(limits=1):
        warmup = make_fastica_model(count, random_state=RANDOM_STATE, algorithm="parallel", fun="logcosh")
        fit_fastica_model(warmup, x)
        for _ in range(TIMING_REPEATS):
            candidate = make_fastica_model(count, random_state=RANDOM_STATE, algorithm="parallel", fun="logcosh")
            start = time.perf_counter()
            converged = fit_fastica_model(candidate, x)
            elapsed.append(time.perf_counter() - start)
            model = candidate
    assert model is not None
    return model, float(statistics.median(elapsed)), elapsed, converged


def save_component_comparison(pca_components: np.ndarray, ica_components: np.ndarray) -> None:
    fig, axes = plt.subplots(4, 8, figsize=(15, 8.2))
    for block in range(2):
        start = block * 8
        for column in range(8):
            index = start + column
            for row, component, prefix in (
                (block * 2, pca_components[index], "PC"),
                (block * 2 + 1, ica_components[index], "ICA mix"),
            ):
                vmax = np.max(np.abs(component))
                axes[row, column].imshow(component.reshape(64, 64), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                axes[row, column].set_title(f"{prefix} {index + 1}", fontsize=8)
                axes[row, column].axis("off")
    for row, label in enumerate(("PCA", "ICA mix", "PCA", "ICA mix")):
        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=11, clip_on=False)
    fig.suptitle("PCA Eigenfaces and ICA Mixing Patterns (50-component models)", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "component_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reconstruction_comparison(images: np.ndarray, pca_recons: np.ndarray, ica_recons: np.ndarray) -> None:
    sample_indices = (0, 10, 20, 30, 40)
    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(7.5, 10), squeeze=False)
    for row, image_index in enumerate(sample_indices):
        axes[row, 0].imshow(images[image_index], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].imshow(pca_recons[image_index].reshape(64, 64), cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(ica_recons[image_index].reshape(64, 64), cmap="gray", vmin=0, vmax=1)
        for ax in axes[row]:
            ax.axis("off")
        axes[row, 0].text(-0.08, 0.5, f"Image {image_index}", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9, clip_on=False)
    for ax, title in zip(axes[0], ("Original", "PCA: 50 PCs", "ICA: 50 ICs")):
        ax.set_title(title, fontsize=10)
    fig.suptitle("Reconstruction Comparison at 50 Dimensions", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "reconstruction_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_quality_plot(metrics: dict[str, dict[str, float]]) -> None:
    counts = np.array(COMPONENT_COUNTS)
    pca_mse = np.array([metrics[str(k)]["pca_mse"] for k in counts])
    max_difference = np.array([metrics[str(k)]["max_absolute_reconstruction_difference"] for k in counts])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].plot(counts, pca_mse, marker="o", color="#426b9a", label="PCA and ICA subspace MSE")
    axes[0].set(title="Expected Subspace Reconstruction Error", xlabel="Retained dimensions", ylabel="MSE")
    axes[1].plot(counts, max_difference, marker="s", color="#d1784b")
    axes[1].set(title="Maximum |PCA Reconstruction − ICA Reconstruction|", xlabel="Retained dimensions", ylabel="Maximum absolute pixel difference")
    for ax in axes:
        ax.set_xticks(counts)
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle("Subspace Reconstruction Sanity Check", fontsize=15)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "reconstruction_quality.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_performance_plot(performance: dict[str, dict[str, object]]) -> None:
    counts = np.array(COMPONENT_COUNTS)
    series = {f"PCA ({solver})": [performance[str(k)]["pca_by_solver"][solver] for k in counts]
              for solver in performance[str(counts[0])]["pca_by_solver"]}
    series["FastICA"] = [{"median": performance[str(k)]["ica_fit_seconds"],
                          "runs": performance[str(k)]["ica_fit_seconds_by_run"]} for k in counts]
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, entries in series.items():
        medians = np.array([e["median"] for e in entries])
        lows = medians - np.array([np.percentile(e["runs"], 25) for e in entries])
        highs = np.array([np.percentile(e["runs"], 75) for e in entries]) - medians
        ax.errorbar(counts, medians, yerr=[lows, highs], marker="o", capsize=3, label=label)
    ax.set(title=f"Fit Time ({TIMING_REPEATS} Runs, One BLAS Thread; bars = IQR)",
           xlabel="Requested components", ylabel="Median fit time (seconds)")
    ax.set_xticks(counts)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "fit_performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_whitening_plot(eigenvalues: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(np.arange(1, eigenvalues.size + 1), eigenvalues, marker=".", label="Before whitening")
    ax.axhline(1.0, color="#d1784b", linestyle="--", label="After whitening (unit variance)")
    ax.set(title="PCA Whitening Equalizes Variance", xlabel="Retained PCA direction", ylabel="Sample variance")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "whitening_effect.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset archive is missing. Run explore_dataset.py first.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(DATA_PATH) as archive:
        images = archive["images"]
    x = images.reshape(images.shape[0], -1).astype(np.float64)

    solvers = available_pca_solvers()
    covariance_eigh_timing = None
    if "covariance_eigh" in solvers:
        # This solver eigendecomposes the full feature covariance regardless of
        # n_components, so benchmark it once and reuse the same fit timing.
        print("Benchmarking covariance_eigh once (full feature covariance)...", flush=True)
        _, median, runs = benchmark_pca(x, 50, "covariance_eigh")
        covariance_eigh_timing = {"median": median, "runs": runs, "measured_at_components": 50}
    dimension_results: dict[str, dict[str, float]] = {}
    performance: dict[str, dict[str, object]] = {}
    best_components: dict[str, np.ndarray] = {}
    reconstructions_50: dict[str, np.ndarray] = {}
    for count in COMPONENT_COUNTS:
        print(f"Benchmarking {count} components...", flush=True)
        pca, pca_seconds, pca_runs = benchmark_pca(x, count, "full")
        by_solver = {"full": {"median": pca_seconds, "runs": pca_runs}}
        for solver in solvers[1:]:
            if solver == "covariance_eigh":
                assert covariance_eigh_timing is not None
                by_solver[solver] = covariance_eigh_timing
                continue
            _, median, runs = benchmark_pca(x, count, solver)
            by_solver[solver] = {"median": median, "runs": runs}
        pca_scores = pca.transform(x)
        pca_reconstruction = pca.inverse_transform(pca_scores)

        ica, ica_seconds, ica_runs, ica_converged = benchmark_ica(x, count)
        ica_sources = ica.transform(x)
        ica_reconstruction = ica.inverse_transform(ica_sources)

        pca_error = reconstruction_metrics(x, pca_reconstruction)
        ica_error = reconstruction_metrics(x, ica_reconstruction)
        reduction_ratio = float(x.shape[1] / count)
        dimension_results[str(count)] = {
            "pca_cumulative_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "pca_mse": pca_error["mse"],
            "pca_rmse": pca_error["rmse"],
            "ica_mse": ica_error["mse"],
            "ica_rmse": ica_error["rmse"],
            "max_absolute_reconstruction_difference": float(np.max(np.abs(pca_reconstruction - ica_reconstruction))),
            "dimensions_retained": count,
            "original_pixel_dimensions": int(x.shape[1]),
            "compression_factor": reduction_ratio,
            "dimension_reduction_percent": float((1 - count / x.shape[1]) * 100),
            "ica_converged": ica_converged,
            "ica_iterations": int(ica.n_iter_),
        }
        performance[str(count)] = {
            "pca_fit_seconds": float(pca_seconds),
            "ica_fit_seconds": float(ica_seconds),
            "pca_fit_seconds_by_run": pca_runs,
            "pca_by_solver": by_solver,
            "ica_fit_seconds_by_run": ica_runs,
        }
        if count == 50:
            best_components = {"pca": pca.components_, "ica": ica.mixing_.T}
            reconstructions_50 = {"pca": pca_reconstruction, "ica": ica_reconstruction}

    # Demonstrate the scale conditioning created by PCA whitening. This is a
    # preprocessing diagnostic, not a comparison of ICA algorithms.
    pca_whitener = PCA(n_components=50, whiten=True, svd_solver="full")
    whitened_x = pca_whitener.fit_transform(x)
    retained_variances = pca_whitener.explained_variance_
    whitening = {
        "retained_dimensions": 50,
        "retained_pca_variance_min": float(retained_variances.min()),
        "retained_pca_variance_max": float(retained_variances.max()),
        "retained_pca_variance_condition_number": float(retained_variances.max() / retained_variances.min()),
        "whitened_score_covariance_diagonal_min": float(np.diag(np.cov(whitened_x, rowvar=False)).min()),
        "whitened_score_covariance_diagonal_max": float(np.diag(np.cov(whitened_x, rowvar=False)).max()),
        "note": "PCA whitening is shown as a scale-conditioning diagnostic. Correlation near zero after whitening is expected by construction and is not evidence that FastICA found independent sources.",
    }

    save_component_comparison(best_components["pca"], best_components["ica"])
    save_reconstruction_comparison(images, reconstructions_50["pca"], reconstructions_50["ica"])
    save_quality_plot(dimension_results)
    save_performance_plot(performance)
    save_whitening_plot(retained_variances)

    results = {
        "dataset_shape": list(images.shape),
        "comparison_note": f"Median fit-only wall time over {TIMING_REPEATS} runs after a warm-up with one BLAS thread; PCA and ICA use identical flattened data and component counts.",
        "software_versions": {"python_numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "timing_settings": {"pca_solvers_timed": solvers, "covariance_eigh_measured_at_components": 50 if covariance_eigh_timing else None, "covariance_eigh_reused_across_component_counts": bool(covariance_eigh_timing), "fastica_note": "FastICA fit time includes its internal whitening decomposition, so it is not a pure iteration cost.", "warmup_runs_per_method_and_dimension": 1, "measured_runs": TIMING_REPEATS, "blas_threads": 1, "timed_operation": "fit only; excludes model construction, transform, inverse transform, and plotting"},
        "component_results": dimension_results,
        "fit_performance": performance,
        "whitening_experiment": whitening,
    }
    (OUTPUT_DIR / "comparison_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("components | PCA MSE | ICA MSE | PCA seconds | ICA seconds | PCA variance")
    for count in COMPONENT_COUNTS:
        row = dimension_results[str(count)]
        timing = performance[str(count)]
        print(f"{count:10d} | {row['pca_mse']:.6f} | {row['ica_mse']:.6f} | {timing['pca_fit_seconds']:.4f} | {timing['ica_fit_seconds']:.4f} | {row['pca_cumulative_explained_variance']:.2%}")
    print("Whitening:", json.dumps(whitening, indent=2))
    print(f"Comparison figures and metrics: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
