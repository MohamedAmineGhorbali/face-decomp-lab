# Face Decomposition Lab

An experimental Python project exploring principal component analysis (PCA) and independent component analysis (ICA) with the Olivetti Faces dataset. The work is organized as a sequence of small, documented investigations. This README is the project notebook: it records the dataset, methods, observations, and generated figures as we build them.

## Environment setup

The project uses a local virtual environment and the following Python packages: NumPy, SciPy, scikit-learn (which also installs `threadpoolctl`), Matplotlib, and Seaborn.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy scipy scikit-learn matplotlib seaborn
```

On Windows PowerShell, activate the environment with the second command. From the project root, run the dataset exploration, PCA, and ICA steps with:

```powershell
python explore_dataset.py
python explore_pca.py
python explore_ica.py
python compare_pca_ica.py
python evaluate_models.py
python analyze_representations.py
python update_readme.py   # regenerates the generated tables in this README from the JSON outputs
```

The dataset script downloads the data the first time it runs, writes a portable compressed copy under `data/`, and saves figures and metadata under `outputs/dataset_exploration/`.

## Dataset exploration

### 1. Download and inspect the dataset

The project loads the Olivetti Faces dataset using scikit-learn's [`fetch_olivetti_faces`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html). On the first run, scikit-learn downloads and caches the source dataset. The script also stores `data/olivetti_faces.npz`, containing the image array and subject labels, so later project steps can load the same data directly.

The dataset contains **400 grayscale face images** from **40 subjects**, with **10 images per subject**. Each image is **64 × 64 pixels**. Scikit-learn returns the images as `float32`, normalized to the range **0 to 1**. For matrix-based methods such as PCA and ICA, an image can be flattened into a vector of 4,096 pixel features. The complete flattened dataset therefore has shape **400 × 4,096** (images × features).

Subject labels are integer values from 0 through 39 in the array. In the subject gallery below, they are displayed as human-friendly subject numbers 01 through 40. The full dataset description and per-subject image counts are recorded in [`metadata.json`](outputs/dataset_exploration/metadata.json).

### 2. Sample faces

This gallery shows the first 40 images in the dataset. Each image is rendered in grayscale using the dataset's normalized pixel values.

![A gallery of 40 sample Olivetti face images](outputs/dataset_exploration/images/sample_faces.png)

### 3. Pixel intensity distributions

The left panel summarizes every pixel across the full dataset. The right panel shows the distribution of each face's mean pixel intensity. These plots provide a quick view of the input scale and overall brightness variation before applying dimensionality reduction.

![Histograms of pixel intensities and per-image mean intensity](outputs/dataset_exploration/images/pixel_intensity_distributions.png)

### 4. All subjects and images

The grid contains every image in the dataset: one row per subject and ten columns per subject. This makes within-subject changes across the ten captured images visible alongside differences between subjects.

![All 40 subjects with their 10 Olivetti face images](outputs/dataset_exploration/images/all_subjects_gallery.png)

## Principal Component Analysis (PCA)

PCA represents each face as a mean face plus a weighted combination of orthogonal directions of variation. We compare a NumPy implementation with scikit-learn's `PCA`, display the directions as eigenfaces, and measure how reconstruction changes as we retain more components.

### NumPy implementation and eigenvalues

The NumPy implementation first centers the 400 × 4,096 image matrix. A direct eigendecomposition of its feature covariance matrix would require a 4,096 × 4,096 matrix. Instead, the script diagonalizes the equivalent 400 × 400 sample Gram matrix (`X_centered @ X_centered.T`), then maps those eigenvectors back into pixel space. It computes up to 399 nonzero directions because centering 400 samples limits the rank to at most 399.

For comparison, scikit-learn fits `PCA(n_components=200, svd_solver="full")`. On this dataset, the maximum relative difference between the two implementations' first 200 eigenvalues is approximately **4.25 × 10⁻¹⁵**. We also compare the corresponding eigenvectors using absolute cosine similarity to account for arbitrary signs: the mean and minimum over the first 200 are both **1.000000**. The NumPy eigenvalues and comparison metrics are saved in [`pca_results.json`](outputs/pca/pca_results.json).

### Eigenfaces

The first 25 principal components reshaped to 64 × 64 pixels are called eigenfaces. Red and blue show opposite signs of pixel variation around the mean; the sign itself is arbitrary for each component.

![First 25 Olivetti eigenfaces](outputs/pca/images/eigenfaces.png)

### Explained variance

Each principal component captures a fraction of the dataset's total variance. The left panel plots individual component contributions, while the right panel shows cumulative variance. The requested component counts are marked on the cumulative curve.

![Individual and cumulative explained variance for PCA](outputs/pca/images/explained_variance.png)

| Components retained | Cumulative variance explained | Reconstruction MSE | Reconstruction RMSE |
| ---: | ---: | ---: | ---: |
| 10 | 65.63% | 0.006622 | 0.081373 |
| 25 | 79.35% | 0.003979 | 0.063079 |
| 50 | 87.38% | 0.002431 | 0.049310 |
| 100 | 93.54% | 0.001246 | 0.035293 |
| 200 | 97.91% | 0.000404 | 0.020091 |

### Face reconstruction and error

Each reconstruction projects a face into the first *k* principal components and maps it back to pixel space. The montage compares five original faces with reconstructions using 10, 25, 50, 100, and 200 components. Increasing the component count preserves progressively finer details.

![Original faces and PCA reconstructions at five component counts](outputs/pca/images/face_reconstructions.png)

Reconstruction error is calculated across all 400 images and all 4,096 pixels per image: MSE is the mean squared difference between original and reconstructed normalized pixel values, and RMSE is its square root. Both decrease as more components are retained.

![PCA reconstruction MSE and RMSE by component count](outputs/pca/images/reconstruction_error.png)

To reproduce these results after dataset exploration, run `python explore_pca.py` from the project root. The script writes plots under `outputs/pca/images/` and machine-readable metrics and eigenvalues to `outputs/pca/pca_results.json`.

## Independent Component Analysis (ICA)

### Mathematical foundations

ICA models observed data as mixtures of latent signals. In our layout, **X** has images as rows (observations) and pixels as columns (features); FastICA estimates per-image source coefficients and a pixel-space mixing matrix. This is **Architecture II** in Bartlett, Movellan, and Sejnowski's face-ICA terminology: pixels are random variables, images are trials, and ICA seeks a factorial code of image coefficients. It is distinct from Architecture I, which transposes the arrangement and seeks statistically independent basis images. [Bartlett et al. (2002)](https://mplab.ucsd.edu/46/media/c-BartlettMovellanSejnowski2002-4.pdf) describe the distinction.

Whitening first transforms the data so its components have unit variance and are uncorrelated. FastICA then searches for directions with non-Gaussian source distributions; this project uses the `logcosh` contrast in scikit-learn's parallel FastICA algorithm. Non-Gaussianity helps separate independent sources under the ICA model. The recovered component order and signs are arbitrary, so IC 1 does not necessarily explain more variance than IC 2, and a component can appear with its colors reversed.

### FastICA component visualizations

The script fits FastICA models with **10, 25, 50, 100, and 200 components**. It uses `whiten="unit-variance"`, `algorithm="parallel"`, `fun="logcosh"`, `max_iter=1000`, `tol=1e-3`, and a fixed random seed for repeatability. The plotted patterns are rows of the model's pixel-space mixing matrix: they are basis patterns used to synthesize faces, not the independent variables. The independent variables are the per-image source activations. In this Architecture II setup, the mixing patterns appear global; localized basis images are associated with Architecture I.

![First 25 FastICA pixel-space mixing patterns reshaped as face images](outputs/ica/images/mixing_patterns.png)

### Non-Gaussianity, MI baselines, and stability

Non-Gaussianity and dependence are evaluated in [Representation analysis](#representation-analysis) using 50-dimensional representations. Whitened PCA scores and ICA source scores are compared with the same excess-kurtosis statistic and the same pairwise MI estimator. A shuffled-coordinate baseline estimates the MI estimator's positive finite-sample bias. Correlation after whitening is not used as evidence of independence because whitening makes it near zero by construction.

The 200-component model has 400 observations for 200 latent directions. This 2:1 sample-to-component ratio is small for estimating higher-order structure and may make such a large ICA representation vulnerable to overfitting. The dependence comparison below uses 50 dimensions instead.

In the original full-data run FastICA needed 364 iterations at 10 components versus 23–40 at 25–200. To see whether that is a seed effect, the 10-, 25-, and 50-component models were refit across ten seeds:

<!-- BEGIN:convergence -->
| Components | Median iterations | Max iterations | Converged (seeds) |
| ---: | ---: | ---: | ---: |
| 10 | 200 | 635 | 10/10 |
| 25 | 34 | 78 | 10/10 |
| 50 | 29 | 38 | 10/10 |

Seeds 0–9, full 400-image fit.
<!-- END:convergence -->

Convergence depends on the objective landscape and initialization; the table above only shows whether the slow case is specific to one seed.

### Reconstruction and error

Each model reconstructs the images by applying FastICA's inverse transform to its source activations. The following figure compares five faces reconstructed with each component count.

![Original faces and ICA reconstructions at five component counts](outputs/ica/images/face_reconstructions.png)

Reconstruction MSE and RMSE are calculated over every image and pixel. Matching PCA/ICA reconstruction is a subspace sanity check, not evidence that the representations are equivalent: FastICA rotates the retained PCA-whitened subspace, and any orthogonal rotation has the same projection error. The differences worth testing are higher-order statistics, downstream behavior, and sensitivity to initialization.

| Components | Converged | Iterations | Reconstruction MSE | Reconstruction RMSE |
| ---: | :---: | ---: | ---: | ---: |
| 10 | Yes | 364 | 0.006622 | 0.081373 |
| 25 | Yes | 29 | 0.003979 | 0.063079 |
| 50 | Yes | 23 | 0.002431 | 0.049310 |
| 100 | Yes | 30 | 0.001246 | 0.035293 |
| 200 | Yes | 40 | 0.000404 | 0.020091 |

![ICA reconstruction MSE and RMSE by component count](outputs/ica/images/reconstruction_error.png)

To reproduce the analysis, run `python explore_ica.py` from the project root after dataset exploration. The script saves the figures under `outputs/ica/images/` and fit/reconstruction metrics in `outputs/ica/ica_results.json`. Comparative dependence metrics are saved by `analyze_representations.py`.

## PCA vs. ICA comparison

This comparison fits scikit-learn PCA and FastICA to the same 400 × 4,096 image matrix at **10, 25, 50, 100, and 200 dimensions**. It records subspace reconstruction as a sanity check, variance retention, dimensionality reduction, repeated fit-time medians, and whitening's variance conditioning.

### Representations and interpretability

PCA components are orthogonal and ordered by the variance they explain. Early eigenfaces often represent broad changes across a face, such as illumination and pose; later components capture smaller variations. In this Architecture II ICA setup, the independent variables are per-image coefficients, and the displayed mixing patterns are global pixel-space basis patterns. ICA features are not ordered by variance. Components can be permuted or sign-flipped without changing the model, so individual PC/IC number pairs are not one-to-one semantic matches. Each map below is independently scaled to show its spatial pattern.

![PCA eigenfaces and ICA mixing patterns for 50-component fits](outputs/pca_ica_comparison/images/component_comparison.png)

### Reconstruction quality

At every tested dimension, PCA and ICA should achieve the same reconstruction error in this setup because FastICA rotates the retained PCA-whitened subspace. We report this as an implementation check. The maximum pixelwise difference between the two reconstructed arrays is computed directly and is available in the comparison JSON; equal MSE alone would not establish equal reconstructions.

![Side-by-side reconstructions by PCA and ICA using 50 dimensions](outputs/pca_ica_comparison/images/reconstruction_comparison.png)

| Dimensions retained | Compression factor from 4,096 pixels | Dimensionality reduction | PCA variance retained | PCA MSE | ICA MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 409.6× | 99.76% | 65.63% | 0.006622 | 0.006622 |
| 25 | 163.8× | 99.39% | 79.35% | 0.003979 | 0.003979 |
| 50 | 81.9× | 98.78% | 87.38% | 0.002431 | 0.002431 |
| 100 | 41.0× | 97.56% | 93.54% | 0.001246 | 0.001246 |
| 200 | 20.5× | 95.12% | 97.91% | 0.000404 | 0.000404 |

The retained dimension and compression factor are the same for both methods. PCA's cumulative variance is meaningful because its components are variance ordered. ICA has no equivalent ordered variance-retention curve. These matched reconstruction results confirm the shared subspace geometry; they do not test a PCA-versus-ICA quality hypothesis.

![Expected subspace MSE and maximum pixelwise PCA-ICA reconstruction difference](outputs/pca_ica_comparison/images/reconstruction_quality.png)

### Computational performance

Fit-only wall time, with one warm-up and five measured runs at one BLAS thread. PCA is timed with every available `svd_solver` (`full`, `randomized`, and `covariance_eigh` on scikit-learn 1.5+), because `full` is not necessarily the solver a user would choose. Note that `covariance_eigh` is designed for tall matrices (many samples, few features); on this wide 400 × 4,096 matrix it forms a 4,096 × 4,096 covariance and is expected to be much slower, so it is included as a cautionary data point rather than a recommendation. Since its full covariance eigendecomposition is independent of `n_components`, it is measured once at 50 components and that timing is reused across rows. FastICA's fit time includes its internal whitening decomposition, so it is not a pure iteration cost. Transform and inverse-transform steps, plotting, and model construction are excluded. Values depend on this machine, BLAS build, and library versions; this is a descriptive timing experiment, not a general speed ranking, and differences between solvers or between PCA and FastICA should not be read as an algorithmic ranking without checking the library versions recorded below.

<!-- BEGIN:timing -->
Median seconds (quartile range), fit only.

| Components | PCA `full` | PCA `randomized` | PCA `covariance_eigh` | FastICA |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.805 (0.772–1.135) | 0.181 (0.166–0.186) | 41.759 (41.757–46.658) | 1.427 (1.005–2.584) |
| 25 | 0.248 (0.246–0.361) | 0.085 (0.084–0.089) | 41.759 (41.757–46.658) | 0.209 (0.202–0.416) |
| 50 | 0.697 (0.629–0.714) | 0.634 (0.580–0.709) | 41.759 (41.757–46.658) | 1.253 (1.039–1.458) |
| 100 | 1.187 (0.702–1.235) | 0.996 (0.923–1.016) | 41.759 (41.757–46.658) | 1.517 (1.425–1.621) |
| 200 | 1.016 (0.531–1.210) | 0.910 (0.907–1.637) | 41.759 (41.757–46.658) | 3.132 (2.410–3.620) |

`covariance_eigh` was measured at 50 components and reused across rows because it eigendecomposes the full feature covariance independent of the requested count.

Software: python numpy 2.5.5, scipy 1.18.1, scikit learn 1.10.0.
<!-- END:timing -->

![Median PCA and FastICA fit times with interquartile ranges after warm-up](outputs/pca_ica_comparison/images/fit_performance.png)

### Whitening as preprocessing

Whitening centers and rescales the retained feature directions to unit variance before ICA estimates independent directions. In the 50-dimensional PCA subspace, variance before whitening ranged from **0.162** to **18.840** (a condition ratio of about **116**). The whitened score covariance diagonal is approximately 1 for every retained direction. This describes the standard FastICA preprocessing step; it is not an ablation or a test of whether unwhitened FastICA performs worse.

FastICA's internal whitening and explicit PCA whitening are essentially the same operation. Correlation near zero after whitening is guaranteed by the preprocessing and is not an independence result. We therefore retain only the variance-conditioning visualization and do not interpret equal reconstructions or iteration counts as evidence about whitening's effect on ICA quality.

![PCA variance before and after unit-variance whitening](outputs/pca_ica_comparison/images/whitening_effect.png)

Run `python compare_pca_ica.py` after dataset exploration to reproduce the comparison. Figures are saved under `outputs/pca_ica_comparison/images/`, and detailed fit, reconstruction, and whitening measurements are stored in [`comparison_results.json`](outputs/pca_ica_comparison/comparison_results.json).

## Evaluation and analysis

The evaluation script measures **mean squared reconstruction error (MSE)** over all 400 faces and their 4,096 pixels. It also reports RMSE, PCA cumulative explained variance, and ICA convergence at equal component counts. MSE is the average of squared original-minus-reconstructed pixel values; RMSE is its square root. PCA explained variance is the cumulative variance ratio of the retained leading principal components. ICA components do not have a corresponding ordered variance-ratio score.

| Components | PCA explained variance | PCA MSE | ICA MSE | Maximum pixelwise difference |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 65.63% | 0.006622 | 0.006622 | 9.10 × 10⁻¹⁵ |
| 25 | 79.35% | 0.003979 | 0.003979 | 2.03 × 10⁻¹⁴ |
| 50 | 87.38% | 0.002431 | 0.002431 | 3.77 × 10⁻¹⁴ |
| 100 | 93.54% | 0.001246 | 0.001246 | 3.05 × 10⁻¹⁴ |
| 200 | 97.91% | 0.000404 | 0.000404 | 3.45 × 10⁻¹⁴ |

These Markdown values are a snapshot from the current run; the linked JSON outputs are the machine-readable source of exact metrics and are regenerated by the scripts.

For this dataset and implementation, reconstruction error decreases as the dimension count increases. PCA and ICA errors match because FastICA rotates the same retained PCA subspace. The evaluation script also measures the maximum pixel difference between the reconstructions directly. This equality describes subspace geometry, not component interpretability or independence.

![Original faces next to PCA and ICA reconstructions at 10, 50, and 200 components](outputs/evaluation/images/original_vs_reconstructed.png)

![Matched-subspace reconstruction MSE and maximum pixel difference](outputs/evaluation/images/evaluation_metrics.png)

### Observations and limitations

- More components preserve more image detail: PCA retains 65.63% of variance with 10 components and 97.91% with 200; both methods' MSE drops from 0.006622 to 0.000404 across those counts.
- MSE is a pixel-level measure. It does not directly measure perceived image quality, identity preservation, or whether a component is useful for a downstream task.
- This is an **in-sample reconstruction** evaluation: the same faces are used to fit and reconstruct the representations. It measures compression of this dataset, not performance on unseen people or images.
- Olivetti Faces contains only 400 aligned, low-resolution grayscale images from 40 subjects. Repeated captures of each person are related observations, so the images are not 400 independent identities.
- ICA results depend on whitening, initialization, convergence settings, and the independence assumptions. Component order and sign are arbitrary, and ICA has no variance-ordered component curve.
- Reconstruction displays clip values to [0, 1] for visibility, while the error metrics use the un-clipped inverse-transform output. This keeps the metric mathematically consistent with the model's reconstruction.

Run `python evaluate_models.py` after dataset exploration to regenerate these outputs. The script stores the full metric values and limitations in [`evaluation_results.json`](outputs/evaluation/evaluation_results.json), with figures under `outputs/evaluation/images/`.

## Representation analysis

The reconstruction metrics above mostly test a mathematical property of the shared PCA-whitened subspace. This separate experiment examines differences that can depend on the method: marginal non-Gaussianity, pairwise dependence, subject identification, and sensitivity to FastICA initialization. Run it with `python analyze_representations.py`, then refresh the tables with `python update_readme.py`.

### Non-Gaussianity and pairwise mutual information

FastICA is fitted to maximize non-Gaussianity of its sources, so higher kurtosis than PCA is expected by construction and is not by itself a finding. The question is whether the apparent independence survives on images the transform never saw. The transforms are therefore fitted on one half of each subject's images (the “train” half, 5 images per subject) and evaluated on both halves with the same sample size. The same kurtosis statistic and 5-neighbor MI estimator are applied to whitened PCA scores and ICA sources, on 45 random coordinate pairs sampled from all 1,225 pairs among 50 coordinates (identical for both representations; the first ten PCA coordinates are the top-variance directions, while ICA's order is arbitrary, so the first ten are not comparable). A shuffled-coordinate baseline estimates the estimator's finite-sample bias. Mean kurtosis is reported alongside the median because a few extreme components can dominate the mean.

<!-- BEGIN:distribution -->
| Scores | Half | Mean / median \|excess kurtosis\| | Observed MI, mean ± SD (nats) | Shuffled MI, mean ± SD (nats) |
| --- | --- | ---: | ---: | ---: |
| Whitened PCA | train | 0.49 / 0.32 | 0.0233 ± 0.0292 | 0.0128 ± 0.0191 |
| Whitened PCA | test | 0.43 / 0.23 | 0.0232 ± 0.0278 | 0.0167 ± 0.0263 |
| ICA | train | 23.38 / 19.58 | 0.0129 ± 0.0181 | 0.0132 ± 0.0187 |
| ICA | test | 8.17 / 4.68 | 0.0100 ± 0.0175 | 0.0144 ± 0.0212 |

Transforms were fitted on the “train” half (200 images, 5 per subject); “test” is the other half. MI uses 45 random coordinate pairs out of 50, identical for both representations. ICA converged: True (29 iterations).
<!-- END:distribution -->

How to read it: an MI near the shuffled null means the pairs are indistinguishable from independent at this sample size; an MI above the null is dependence. Differences between “train” and “test” for ICA indicate how much of its apparent independence is in-sample optimization. Pairwise MI cannot demonstrate full mutual independence, the spread is the standard deviation across pair estimates (not a confidence interval), and kNN MI from 200 samples is noisy. Linear correlation is not used as evidence because whitening makes it approximately zero by construction.

![PCA and ICA kurtosis plus observed and shuffled mutual-information estimates on fit and unseen images](outputs/representation_analysis/images/non_gaussianity_and_mi.png)

### Subject identification

Subject identification from reduced scores uses repeated (3×) five-fold stratified cross-validation with 8 training and 2 test images per subject per split. Three arms are compared: **PCA (native)**, the leading PCA coefficients with their natural variances; **PCA (whitened)**, the same coefficients divided by the square root of each eigenvalue; and **ICA**, FastICA's unit-variance sources.

FastICA's sources are an *orthogonal rotation of the whitened PCA scores*. Euclidean (and cosine) kNN is invariant to rotations, so kNN on ICA scores is mathematically identical to kNN on whitened PCA scores. Any kNN difference between “PCA (native)” and “ICA” is therefore a **scaling (whitening) effect, not an ICA effect**, and the whitened-PCA arm serves as an exact control (the last column should be zero up to floating-point ties). Whitening gives low-variance, noisy directions the same weight as informative leading ones, which typically hurts distance-based recognition as the dimension grows. To probe a classifier where the rotation can matter, Gaussian naive Bayes is also reported; it treats coordinates axis-by-axis, so ICA's axes can differ from whitened PCA's.

<!-- BEGIN:classification -->
**kNN**

| Dimensions | PCA (native) | PCA (whitened) | ICA | ICA − whitened PCA (max abs, any split) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 86.25% ± 3.13% | 86.58% ± 3.79% | 86.58% ± 3.79% | 0.00% |
| 50 | 91.67% ± 2.78% | 93.00% ± 2.87% | 93.00% ± 2.87% | 0.00% |
| 200 | 92.25% ± 2.23% | 73.17% ± 3.98% | 73.17% ± 3.98% | 0.00% |

**GaussianNB**

| Dimensions | PCA (native) | PCA (whitened) | ICA | ICA − whitened PCA (max abs, any split) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 79.67% ± 3.79% | 79.67% ± 3.79% | 78.92% ± 4.25% | 11.25% |
| 50 | 90.83% ± 3.16% | 90.83% ± 3.16% | 83.42% ± 2.81% | 15.00% |
| 200 | 90.75% ± 2.58% | 90.75% ± 2.58% | 32.67% ± 3.16% | 65.00% |

Mean ± SD over 15 splits. Chance is 2.5%.
<!-- END:classification -->

The splits share training images, so the standard deviations understate true uncertainty; read differences of a few percentage points as noise. Every identity is represented in both training and test images, so this measures recognition of known people, not unseen-identity generalization.

![Subject identification accuracy for native PCA, whitened PCA, and ICA with kNN and Gaussian naive Bayes](outputs/representation_analysis/images/subject_identification.png)

### FastICA stability across seeds

Five 50-component FastICA models were fit with seeds 0 through 4. For each of the 10 seed pairs, a Hungarian assignment matches mixing patterns by maximum absolute cosine similarity, accounting for arbitrary component order and sign. Matched cosines mean little without a floor, because bases that span the same 50-D subspace are already similar. The baseline applies the identical procedure to random orthogonal rotations of that same PCA subspace.

<!-- BEGIN:stability -->
| Statistic | FastICA across seeds | Random-rotation null |
| --- | ---: | ---: |
| Mean matched absolute cosine | 0.872 | 0.566 |
| Median component | 0.957 | 0.568 |
| 10th percentile | 0.579 | 0.396 |
| Fraction of components above 0.9 | 67.2% | 0.0% |

All five FastICA fits converged: True.
<!-- END:stability -->

Similarity clearly above the null means FastICA recovers consistent directions beyond the shared subspace; components in the low tail are less reproducible, and near-degenerate directions can rotate within a stable subspace.

![Distribution of sign- and permutation-aligned FastICA component similarities across seeds against a random-rotation null](outputs/representation_analysis/images/ica_stability.png)

The full pair estimates, shuffled baselines, split scores, convergence results, and stability matches are saved in [`representation_analysis.json`](outputs/representation_analysis/representation_analysis.json). Tables above are generated from the JSON files by `update_readme.py`, so they reflect the most recent run.
