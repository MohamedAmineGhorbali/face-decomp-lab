"""Compare PCA/ICA non-Gaussianity, dependence, recognition, and stability.

Run after dataset exploration with:
    .\\.venv\\Scripts\\python.exe analyze_representations.py

Design notes
------------
* FastICA scores are an orthogonal rotation of unit-variance whitened PCA
  scores. Euclidean/cosine kNN is rotation-invariant, so kNN on ICA scores must
  equal kNN on whitened PCA scores. The recognition experiment therefore has
  three arms (native PCA, whitened PCA, ICA) and two classifiers: kNN (where
  whitened PCA == ICA is a built-in control) and Gaussian naive Bayes (which is
  sensitive to the choice of axes, so a rotation can matter).
* Dependence diagnostics are computed on the images used to fit each transform
  ("train") and on images the transform never saw ("test"), with the same
  sample size, so ICA's in-sample optimisation cannot masquerade as independence.
* MI pairs are random pairs drawn from all 50 coordinates (identical for both
  representations), not the first ten coordinates, whose meaning differs
  between PCA (top-variance) and ICA (arbitrary order).
* ICA stability is compared with a null: random orthogonal rotations of the
  same 50-D PCA subspace.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kurtosis
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from ica_utils import fit_fastica


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "olivetti_faces.npz"
OUTPUT_DIR = ROOT / "outputs" / "representation_analysis"
IMAGE_DIR = OUTPUT_DIR / "images"
ANALYSIS_DIMENSIONS = 50
CLASSIFICATION_DIMENSIONS = (10, 50, 200)
N_SPLITS = 5
N_REPEATS = 3
STABILITY_SEEDS = (0, 1, 2, 3, 4)
NULL_REPETITIONS = 10
CONVERGENCE_SEEDS = tuple(range(10))
CONVERGENCE_DIMENSIONS = (10, 25, 50)
N_MI_PAIRS = 45
N_MI_SHUFFLES = 3
RANDOM_STATE = 2026
METHODS = ("PCA (native)", "PCA (whitened)", "ICA")
CLASSIFIERS = {
    "kNN": lambda: KNeighborsClassifier(n_neighbors=3, weights="distance"),
    "GaussianNB": lambda: GaussianNB(),
}


# --------------------------------------------------------------------------
# Distribution and dependence diagnostics
# --------------------------------------------------------------------------
def kurtosis_summary(scores: np.ndarray) -> dict[str, float]:
    values = np.abs(kurtosis(scores, axis=0, fisher=True, bias=False))
    return {
        "mean_abs_excess_kurtosis": float(values.mean()),
        "median_abs_excess_kurtosis": float(np.median(values)),
        "max_abs_excess_kurtosis": float(values.max()),
    }


def pairwise_mi_summary(values: np.ndarray, pairs: list[tuple[int, int]],
                        shuffle_orders: dict[tuple[int, int], list[np.ndarray]]) -> dict[str, float | int]:
    """kNN MI on the given coordinate pairs plus a shuffled finite-sample null."""
    observed: list[float] = []
    shuffled: list[float] = []
    for i, j in pairs:
        x = values[:, [i]]
        y = values[:, j]
        observed.append(float(mutual_info_regression(x, y, n_neighbors=5, random_state=RANDOM_STATE)[0]))
        for order in shuffle_orders[(i, j)]:
            shuffled.append(float(mutual_info_regression(
                x, y[order], n_neighbors=5, random_state=RANDOM_STATE)[0]))
    return {
        "pairs": len(observed),
        "mean_pairwise_mi_nats": float(np.mean(observed)),
        "std_pairwise_mi_nats": float(np.std(observed, ddof=1)),
        "shuffled_pair_estimates": len(shuffled),
        "mean_shuffled_mi_nats": float(np.mean(shuffled)),
        "std_shuffled_mi_nats": float(np.std(shuffled, ddof=1)),
    }


def distribution_diagnostics(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    """Fit on one half of every subject's images; evaluate on both halves."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(x, y))
    x_train, x_test = x[train_index], x[test_index]

    pca = PCA(n_components=ANALYSIS_DIMENSIONS, whiten=True, svd_solver="full").fit(x_train)
    ica, ica_converged = fit_fastica(
        x_train, ANALYSIS_DIMENSIONS, random_state=0, algorithm="parallel", fun="logcosh",
    )
    representations = {
        "Whitened PCA": (pca.transform(x_train), pca.transform(x_test)),
        "ICA": (ica.transform(x_train), ica.transform(x_test)),
    }

    rng = np.random.default_rng(RANDOM_STATE)
    all_pairs = list(combinations(range(ANALYSIS_DIMENSIONS), 2))
    chosen = rng.choice(len(all_pairs), size=N_MI_PAIRS, replace=False)
    pairs = [all_pairs[int(k)] for k in sorted(chosen)]
    n_eval = len(train_index)
    assert len(test_index) == n_eval
    shuffle_orders = {pair: [rng.permutation(n_eval) for _ in range(N_MI_SHUFFLES)] for pair in pairs}

    results: dict[str, dict[str, dict[str, object]]] = {}
    for name, (train_scores, test_scores) in representations.items():
        results[name] = {}
        for split_name, scores in (("train", train_scores), ("test", test_scores)):
            results[name][split_name] = {
                "kurtosis": kurtosis_summary(scores),
                "mutual_information": pairwise_mi_summary(scores, pairs, shuffle_orders),
            }
    return {
        "dimensions": ANALYSIS_DIMENSIONS,
        "images_per_split": n_eval,
        "fit_split": "transforms fitted on the 'train' half (5 images per subject); 'test' half never seen during fitting",
        "ica_converged": ica_converged,
        "ica_iterations": int(ica.n_iter_),
        "mi_pairs_zero_based": [list(p) for p in pairs],
        "results": results,
    }


# --------------------------------------------------------------------------
# Subject identification
# --------------------------------------------------------------------------
def classify(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    splits = list(splitter.split(x, y))
    scores: dict[str, dict[str, dict[str, list[float]]]] = {
        clf: {m: {str(k): [] for k in CLASSIFICATION_DIMENSIONS} for m in METHODS} for clf in CLASSIFIERS
    }
    convergence = {str(k): [] for k in CLASSIFICATION_DIMENSIONS}
    iterations = {str(k): [] for k in CLASSIFICATION_DIMENSIONS}

    for number, (train_index, test_index) in enumerate(splits):
        print(f"Subject recognition split {number + 1}/{len(splits)}...", flush=True)
        x_train, x_test = x[train_index], x[test_index]
        y_train, y_test = y[train_index], y[test_index]
        pca = PCA(n_components=max(CLASSIFICATION_DIMENSIONS), svd_solver="full")
        pca_train = pca.fit_transform(x_train)
        pca_test = pca.transform(x_test)
        scale = np.sqrt(pca.explained_variance_)
        for count in CLASSIFICATION_DIMENSIONS:
            model, converged = fit_fastica(
                x_train, count, random_state=number, algorithm="parallel", fun="logcosh",
            )
            convergence[str(count)].append(converged)
            iterations[str(count)].append(int(model.n_iter_))
            arms = {
                "PCA (native)": (pca_train[:, :count], pca_test[:, :count]),
                "PCA (whitened)": (pca_train[:, :count] / scale[:count], pca_test[:, :count] / scale[:count]),
                "ICA": (model.transform(x_train), model.transform(x_test)),
            }
            for clf_name, factory in CLASSIFIERS.items():
                for method, (train_scores, test_scores) in arms.items():
                    classifier = factory().fit(train_scores, y_train)
                    scores[clf_name][method][str(count)].append(float(classifier.score(test_scores, y_test)))

    summary: dict[str, object] = {}
    for clf_name in CLASSIFIERS:
        summary[clf_name] = {}
        for count in CLASSIFICATION_DIMENSIONS:
            key = str(count)
            per_method = {m: np.array(scores[clf_name][m][key]) for m in METHODS}
            entry = {
                m: {"accuracy_mean": float(v.mean()), "accuracy_std": float(v.std(ddof=1)),
                    "split_accuracies": v.tolist()}
                for m, v in per_method.items()
            }
            ica_minus_whitened = per_method["ICA"] - per_method["PCA (whitened)"]
            ica_minus_native = per_method["ICA"] - per_method["PCA (native)"]
            entry["paired_ica_minus_whitened_pca"] = {
                "mean": float(ica_minus_whitened.mean()), "max_abs": float(np.abs(ica_minus_whitened).max())}
            entry["paired_ica_minus_native_pca"] = {
                "mean": float(ica_minus_native.mean()), "std": float(ica_minus_native.std(ddof=1))}
            summary[clf_name][key] = entry
    return {
        "split_definition": f"{N_REPEATS}x repeated {N_SPLITS}-fold stratified CV ({N_SPLITS * N_REPEATS} splits); each split has 8 train and 2 test images per subject. Splits share training images, so the standard deviations understate true uncertainty.",
        "arms": "PCA (native): leading PCA coefficients; PCA (whitened): the same coefficients divided by sqrt(eigenvalue); ICA: FastICA unit-variance sources (an orthogonal rotation of the whitened PCA scores).",
        "classifiers": "kNN: 3 neighbours, distance-weighted (rotation invariant, so ICA must equal whitened PCA). GaussianNB: axis-aligned, so rotation can change the result.",
        "chance_accuracy": 1 / len(np.unique(y)),
        "scores": summary,
        "ica_converged_each_split": convergence,
        "ica_iterations_each_split": iterations,
    }


# --------------------------------------------------------------------------
# Stability
# --------------------------------------------------------------------------
def aligned_stability(bases: list[np.ndarray]) -> dict[str, object]:
    """Hungarian absolute-cosine matching of basis images across seeds."""
    pair_means: list[float] = []
    matched: list[float] = []
    for i, j in combinations(range(len(bases)), 2):
        a = bases[i] / np.maximum(np.linalg.norm(bases[i], axis=0, keepdims=True), np.finfo(float).eps)
        b = bases[j] / np.maximum(np.linalg.norm(bases[j], axis=0, keepdims=True), np.finfo(float).eps)
        similarities = np.abs(a.T @ b)
        rows, cols = linear_sum_assignment(-similarities)
        aligned = similarities[rows, cols]
        pair_means.append(float(aligned.mean()))
        matched.extend(aligned.tolist())
    return {
        "pairwise_seed_comparisons": len(pair_means),
        "mean_aligned_absolute_cosine": float(np.mean(pair_means)),
        "std_aligned_absolute_cosine_across_seed_pairs": float(np.std(pair_means, ddof=1)),
        "median_component_similarity": float(np.median(matched)),
        "tenth_percentile_component_similarity": float(np.percentile(matched, 10)),
        "fraction_above_0_9": float(np.mean(np.array(matched) > 0.9)),
        "matched_component_similarities": matched,
    }


def random_rotation_null(x: np.ndarray) -> dict[str, object]:
    """Same matching procedure on random orthogonal rotations of the 50-D PCA subspace."""
    pca = PCA(n_components=ANALYSIS_DIMENSIONS, svd_solver="full").fit(x)
    scaled = pca.components_.T * np.sqrt(pca.explained_variance_)
    rng = np.random.default_rng(RANDOM_STATE)
    summaries = []
    for _ in range(NULL_REPETITIONS):
        bases = []
        for _seed in STABILITY_SEEDS:
            q, r = np.linalg.qr(rng.standard_normal((ANALYSIS_DIMENSIONS, ANALYSIS_DIMENSIONS)))
            bases.append(scaled @ (q * np.sign(np.diag(r))))
        summaries.append(aligned_stability(bases))
    pooled = np.concatenate([s["matched_component_similarities"] for s in summaries])
    return {
        "repetitions": NULL_REPETITIONS,
        "mean_aligned_absolute_cosine": float(np.mean([s["mean_aligned_absolute_cosine"] for s in summaries])),
        "median_component_similarity": float(np.median(pooled)),
        "tenth_percentile_component_similarity": float(np.percentile(pooled, 10)),
        "fraction_above_0_9": float(np.mean(pooled > 0.9)),
        "matched_component_similarities": pooled.tolist(),
        "description": "Random orthogonal rotations of the same 50-D PCA subspace (columns scaled by sqrt eigenvalue), matched with the same Hungarian procedure. This is the floor for 'ICA found nothing stable'.",
    }


def convergence_check(x: np.ndarray) -> dict[str, object]:
    """Does the slow 10-component convergence depend on the seed?"""
    results: dict[str, object] = {}
    for count in CONVERGENCE_DIMENSIONS:
        iterations, converged = [], []
        for seed in CONVERGENCE_SEEDS:
            model, ok = fit_fastica(x, count, random_state=seed, algorithm="parallel", fun="logcosh")
            iterations.append(int(model.n_iter_))
            converged.append(bool(ok))
        results[str(count)] = {
            "seeds": list(CONVERGENCE_SEEDS), "iterations": iterations, "converged": converged,
            "median_iterations": float(np.median(iterations)), "max_iterations": int(max(iterations)),
        }
    return results


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def save_diagnostic_plot(diag: dict[str, object]) -> None:
    results = diag["results"]
    groups = [(rep, split) for rep in ("Whitened PCA", "ICA") for split in ("train", "test")]
    labels = [f"{rep}\n{split}" for rep, split in groups]
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(x - 0.18, [results[r][s]["kurtosis"]["median_abs_excess_kurtosis"] for r, s in groups],
                width=0.36, label="Median", color="#426b9a")
    axes[0].bar(x + 0.18, [results[r][s]["kurtosis"]["mean_abs_excess_kurtosis"] for r, s in groups],
                width=0.36, label="Mean", color="#d1784b")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set(title="Marginal Non-Gaussianity", ylabel="|Excess kurtosis| across 50 coordinates")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    mi = [results[r][s]["mutual_information"] for r, s in groups]
    axes[1].bar(x - 0.18, [m["mean_pairwise_mi_nats"] for m in mi], width=0.36,
                yerr=[m["std_pairwise_mi_nats"] for m in mi], capsize=3, label="Observed pairs")
    axes[1].bar(x + 0.18, [m["mean_shuffled_mi_nats"] for m in mi], width=0.36,
                yerr=[m["std_shuffled_mi_nats"] for m in mi], capsize=3, label="Shuffled null")
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set(title=f"Pairwise MI ({N_MI_PAIRS} random pairs of 50 coordinates)", ylabel="Estimated MI (nats)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Fit-half ('train') vs unseen-half ('test') diagnostics, 50 dimensions", fontsize=14)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "non_gaussianity_and_mi.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_classification_plot(classification: dict[str, object]) -> None:
    counts = np.array(CLASSIFICATION_DIMENSIONS)
    fig, axes = plt.subplots(1, len(CLASSIFIERS), figsize=(6.2 * len(CLASSIFIERS), 4.8), squeeze=False)
    styles = {"PCA (native)": ("o", "-"), "PCA (whitened)": ("^", ":"), "ICA": ("s", "--")}
    for ax, clf_name in zip(axes[0], CLASSIFIERS):
        for method in METHODS:
            entries = [classification["scores"][clf_name][str(k)][method] for k in counts]
            marker, line = styles[method]
            ax.errorbar(counts, [e["accuracy_mean"] for e in entries], yerr=[e["accuracy_std"] for e in entries],
                        marker=marker, linestyle=line, capsize=4, label=method)
        ax.axhline(classification["chance_accuracy"], color="gray", linestyle=":", label="Chance")
        ax.set(title=f"{clf_name}", xlabel="Representation dimensions", ylabel="Held-out accuracy", ylim=(0, 1))
        ax.set_xticks(counts)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Subject Identification (repeated stratified CV)", fontsize=14)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "subject_identification.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_stability_plot(stability: dict[str, object], null: dict[str, object]) -> None:
    real = np.array(stability["matched_component_similarities"])
    baseline = np.array(null["matched_component_similarities"])
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    bins = np.linspace(0, 1, 26)
    ax.hist(baseline, bins=bins, density=True, alpha=0.55, color="#999999", label="Random rotations (null)")
    ax.hist(real, bins=bins, density=True, alpha=0.7, color="#426b9a", label="FastICA across seeds")
    ax.axvline(np.median(real), color="#d1784b", linestyle="--", label=f"ICA median = {np.median(real):.3f}")
    ax.set(title="FastICA 50-D Component Stability vs. Random-Rotation Null",
           xlabel="Matched absolute cosine similarity", ylabel="Density")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "ica_stability.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset archive is missing. Run explore_dataset.py first.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(DATA_PATH) as archive:
        images = archive["images"]
        targets = archive["targets"]
    x = images.reshape(images.shape[0], -1).astype(np.float64)

    print("Distribution and dependence diagnostics (train/test halves)...", flush=True)
    diagnostics = distribution_diagnostics(x, targets)
    print("Starting subject recognition.", flush=True)
    classification = classify(x, targets)

    stability_bases, stability_convergence = [], []
    for seed in STABILITY_SEEDS:
        print(f"Fitting ICA stability seed {seed}...", flush=True)
        model, converged = fit_fastica(
            x, ANALYSIS_DIMENSIONS, random_state=seed, algorithm="parallel", fun="logcosh",
        )
        stability_bases.append(model.mixing_.copy())
        stability_convergence.append(converged)
    stability = aligned_stability(stability_bases)
    stability["seeds"] = list(STABILITY_SEEDS)
    stability["fit_convergence_by_seed"] = {str(s): c for s, c in zip(STABILITY_SEEDS, stability_convergence)}
    stability["all_fits_converged"] = all(stability_convergence)
    null = random_rotation_null(x)
    print("Convergence-versus-seed check...", flush=True)
    convergence = convergence_check(x)

    save_diagnostic_plot(diagnostics)
    save_classification_plot(classification)
    save_stability_plot(stability, null)
    report = {
        "dataset_shape": list(images.shape),
        "architecture": "Architecture II: images are observations and pixels are features; per-image source activations are the independent variables.",
        "distribution_and_dependence": diagnostics,
        "subject_identification": classification,
        "ica_stability": stability,
        "ica_stability_random_rotation_null": null,
        "ica_convergence_by_seed": convergence,
        "limitations": [
            "MI estimates use 200 samples per half and a k-nearest-neighbour estimator; the shuffled null estimates bias but not all estimator uncertainty, and pairwise MI cannot show full mutual independence.",
            "The 50-component ICA fit uses only 200 images in the dependence diagnostics and 400 in the stability analysis; 200-component fits are high-dimensional relative to the number of images.",
            "Recognition splits hold out images but include every subject in training; this measures identification among known people, not unseen-identity generalization. Splits share training images, so reported standard deviations understate uncertainty.",
            "kNN with Euclidean or cosine distance is rotation invariant, so ICA equals whitened PCA by construction; any kNN difference between 'PCA (native)' and 'ICA' is a scaling effect, not an ICA effect.",
            "Stability matching is sign- and permutation-invariant but compares basis-image directions; near-degenerate components can rotate within a shared subspace.",
        ],
    }
    (OUTPUT_DIR / "representation_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Diagnostics:", json.dumps({k: v for k, v in diagnostics.items() if k != "mi_pairs_zero_based"}, indent=2))
    print("Subject identification:", json.dumps({c: {k: {m: round(v[m]["accuracy_mean"], 4) for m in METHODS} for k, v in d.items()} for c, d in classification["scores"].items()}, indent=2))
    print("ICA stability:", json.dumps({k: v for k, v in stability.items() if k != "matched_component_similarities"}, indent=2))
    print("Null stability:", json.dumps({k: v for k, v in null.items() if k != "matched_component_similarities"}, indent=2))
    print(f"Analysis figures and results: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
