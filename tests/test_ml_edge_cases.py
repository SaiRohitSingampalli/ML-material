"""From-scratch ML code vs scikit-learn on edge cases.

These are the cases that tutorials skip and that silently break hand-written
code: singleton clusters, tied scores, constant features/targets, empty
predictions and singular matrices. Each test pins our implementation to the
library's documented convention.
"""
import math

import numpy as np
import pytest
from sklearn import metrics as skm
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from conftest import load_script

M = load_script("ml_from_scratch")
M2 = load_script("ml_from_scratch_part2")


@pytest.mark.parametrize("X, labels", [
    ([[0], [10], [11]], [0, 1, 1]),                      # singleton cluster (reported bug)
    ([[0], [1], [10], [11], [30]], [0, 0, 1, 1, 2]),     # singleton among normal clusters
    ([[0, 0], [1, 0], [5, 5], [6, 5]], [0, 0, 1, 1]),     # ordinary case
])
def test_silhouette_matches_sklearn(X, labels):
    assert M.silhouette_score(X, labels) == pytest.approx(skm.silhouette_score(X, labels), abs=1e-9)


@pytest.mark.parametrize("scores", [
    [0.1, 0.5, 0.5, 0.9, 0.5, 0.5, 0.2, 0.2],            # ties across classes
    [0.3] * 8,                                            # everything tied -> 0.5
    [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6],             # no ties
])
def test_roc_auc_with_ties(scores):
    y = [0, 0, 1, 1, 0, 1, 0, 1]
    assert M.roc_auc(y, scores) == pytest.approx(skm.roc_auc_score(y, scores))


def test_roc_auc_single_class_is_nan():
    assert math.isnan(M.roc_auc([1, 1, 1], [0.2, 0.5, 0.9]))


@pytest.mark.parametrize("module", [M, M2])
@pytest.mark.parametrize("y, p", [([3, 3, 3], [3, 3, 3]), ([3, 3, 3], [2, 3, 4]), ([1, 2, 3], [1, 2, 3.5])])
def test_r2_constant_target_follows_sklearn(module, y, p):
    assert module.r2_score(y, p) == pytest.approx(skm.r2_score(y, p))


@pytest.mark.parametrize("module", [M, M2])
def test_r2_small_scale_target_is_not_treated_as_constant(module):
    y, p = [1e-7, 2e-7, 3e-7], [0.0, 0.0, 0.0]                # reported bug: returned 1.0
    assert module.r2_score(y, p) == pytest.approx(skm.r2_score(y, p)) == pytest.approx(-6.0)


@pytest.mark.parametrize("module", [M, M2])
@pytest.mark.parametrize("scale", [1e-12, 1e-7, 1e-3, 1.0, 1e3, 1e9])
@pytest.mark.parametrize("y, p", [([1, 2, 3], [0, 0, 0]), ([1, 2, 3, 4], [1.1, 1.9, 3.2, 3.7]),
                                  ([5, 5, 5], [5, 5, 5]), ([5, 5, 5], [4, 5, 6])])
def test_r2_is_scale_invariant(module, scale, y, p):
    """Rescaling targets and predictions together must not change R^2 (and must match scikit-learn)."""
    ys, ps = [v * scale for v in y], [v * scale for v in p]
    assert module.r2_score(ys, ps) == pytest.approx(module.r2_score(y, p), rel=1e-9, abs=1e-12)
    assert module.r2_score(ys, ps) == pytest.approx(skm.r2_score(ys, ps), rel=1e-9, abs=1e-12)


def test_precision_recall_f1_with_no_predicted_positives():
    p, r, f = M.precision_recall_f1([1, 0, 1], [0, 0, 0])
    assert (p, r, f) == (0.0, 0.0, 0.0)
    assert f == skm.f1_score([1, 0, 1], [0, 0, 0], zero_division=0)


def test_log_loss_clips_extreme_probabilities():
    assert M.log_loss([1, 0], [1.0, 0.0]) == pytest.approx(skm.log_loss([1, 0], [1.0, 0.0]), abs=1e-6)
    assert math.isfinite(M.log_loss([1, 0], [0.0, 1.0]))


def test_scalers_on_constant_feature():
    X = [[1.0, 5.0], [1.0, 7.0], [1.0, 9.0]]
    np.testing.assert_allclose(M.Standardizer().fit_transform(X), StandardScaler().fit_transform(X), atol=1e-12)
    np.testing.assert_allclose(M.MinMaxScaler().fit_transform(X), MinMaxScaler().fit_transform(X), atol=1e-12)


def test_singular_systems_raise_instead_of_returning_garbage():
    with pytest.raises(ValueError):
        M.solve([[1, 2], [2, 4]], [1, 2])
    with pytest.raises(ValueError):
        M.inverse([[1, 2], [2, 4]])
    with pytest.raises(ValueError):                       # perfectly collinear features
        M.LinearRegression().fit_normal_equation([[1, 2], [2, 4], [3, 6]], [1, 2, 3])


@pytest.mark.parametrize("A", [[[0, 2], [3, 1]], [[1, 2], [2, 4]], [[2, 1, 0], [1, 3, 1], [0, 1, 4]]])
def test_determinant(A):
    assert M.determinant(A) == pytest.approx(np.linalg.det(A), abs=1e-9)


def test_solve_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6)); b = rng.normal(size=6)
    np.testing.assert_allclose(M.solve(A.tolist(), b.tolist()), np.linalg.solve(A, b), atol=1e-9)


def test_pca_matches_sklearn_explained_variance():
    from sklearn.decomposition import PCA as SKPCA
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3)) @ np.array([[3, 0, 0], [1, 1, 0], [0, 0.2, 0.1]])
    ours = M.PCA(2).fit(X.tolist())
    ref = SKPCA(2).fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-6)
    for c_ours, c_ref in zip(ours.components_, ref.components_):      # same directions, up to sign
        assert abs(abs(np.dot(c_ours, c_ref)) - 1) < 1e-6
