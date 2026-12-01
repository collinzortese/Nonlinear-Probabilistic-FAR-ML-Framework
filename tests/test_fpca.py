from __future__ import annotations

import numpy as np

from functional_mlfar.functional.basis import quadrature_weights
from functional_mlfar.functional.fpca import WeightedFPCA


def test_fpca_components_are_l2_orthonormal():
    rng = np.random.default_rng(0)
    grid = np.linspace(0, 1, 80)
    basis = np.column_stack(
        [
            np.sin(2 * np.pi * grid),
            np.cos(2 * np.pi * grid),
            np.sin(4 * np.pi * grid),
        ]
    )
    scores = rng.normal(size=(120, 3))
    values = scores @ basis.T + rng.normal(0, 0.02, size=(120, 80))

    fpca = WeightedFPCA(n_components=3).fit(values, grid)
    weights = quadrature_weights(grid)
    gram = fpca.components_ @ np.diag(weights) @ fpca.components_.T

    assert np.allclose(gram, np.eye(3), atol=1e-10)
    assert fpca.variance_explained > 0.99


def test_fpca_transform_inverse_round_trip():
    rng = np.random.default_rng(1)
    grid = np.linspace(0, 2, 60)
    values = np.sin(grid)[None, :] + rng.normal(size=(40, 1)) * np.cos(grid)[None, :]

    fpca = WeightedFPCA(n_components=2).fit(values, grid)
    scores = fpca.transform(values)
    reconstructed = fpca.inverse(scores)

    assert np.allclose(fpca.transform(reconstructed), scores, atol=1e-10)
    assert fpca.residuals_.shape == values.shape
