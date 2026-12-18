"""Shared FastICA fitting helpers used by the experiment scripts."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


def make_fastica_model(
    n_components: int,
    *,
    random_state: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-3,
    whiten: str | bool = "unit-variance",
    **kwargs: object,
) -> FastICA:
    """Construct FastICA with the shared experiment defaults."""
    return FastICA(
        n_components=n_components,
        random_state=random_state,
        max_iter=max_iter,
        tol=tol,
        whiten=whiten,
        **kwargs,
    )


def fit_fastica_model(model: FastICA, x: np.ndarray) -> bool:
    """Fit FastICA and detect convergence from its warning, not iteration count."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x)
    return not any(issubclass(item.category, ConvergenceWarning) for item in caught)


def fit_fastica(
    x: np.ndarray,
    n_components: int,
    *,
    random_state: int = 0,
    max_iter: int = 1000,
    tol: float = 1e-3,
    whiten: str | bool = "unit-variance",
    **kwargs: object,
) -> tuple[FastICA, bool]:
    """Construct and fit a model with consistent convergence detection."""
    model = make_fastica_model(
        n_components, random_state=random_state, max_iter=max_iter,
        tol=tol, whiten=whiten, **kwargs,
    )
    return model, fit_fastica_model(model, x)
