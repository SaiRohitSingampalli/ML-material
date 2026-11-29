"""Statistics and linear-algebra code vs SciPy / NumPy."""
import numpy as np
import pytest
from scipy import stats as ss

from conftest import load_script

L = load_script("linear_algebra_from_scratch")
S = load_script("stats_from_scratch")


def test_welch_t_test_matches_scipy():
    a, b = [1, 2, 3, 4], [2, 4, 6, 9]
    t, p, df = S.ttest_welch(a, b)
    ref = ss.ttest_ind(a, b, equal_var=False)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue, rel=1e-6)


def test_one_sample_and_paired_t_tests():
    x, y = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3], [5.0, 5.0, 5.2, 5.5, 5.6, 5.4]
    assert S.ttest_one_sample(x, 5.0)[1] == pytest.approx(ss.ttest_1samp(x, 5.0).pvalue, rel=1e-6)
    assert S.ttest_paired(x, y)[1] == pytest.approx(ss.ttest_rel(x, y).pvalue, rel=1e-6)


def test_chi2_independence_matches_scipy():
    table = [[20, 30, 10], [25, 15, 30]]
    x2, p, df, _ = S.chi2_independence(table)
    ref = ss.chi2_contingency(table, correction=False)
    assert (x2, df) == (pytest.approx(ref.statistic), ref.dof)
    assert p == pytest.approx(ref.pvalue, rel=1e-6)


def test_mann_whitney_with_ties_close_to_scipy():
    # ours is the tie-corrected normal approximation without continuity correction
    a, b = [1, 2, 2, 3, 3, 3], [2, 3, 3, 4, 4, 5]
    u, z, p = S.mann_whitney_u(a, b)
    ref = ss.mannwhitneyu(a, b, alternative="two-sided", use_continuity=False, method="asymptotic")
    assert u == pytest.approx(min(ref.statistic, len(a) * len(b) - ref.statistic))
    assert p == pytest.approx(ref.pvalue, rel=1e-3)


def test_benjamini_hochberg_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    pv = [0.01, 0.04, 0.03, 0.2, 0.001, 0.049, 0.5]
    assert S.benjamini_hochberg(pv, q=0.05) == list(multipletests(pv, 0.05, "fdr_bh")[0])


@pytest.mark.parametrize("q", [0.0, 0.1, 0.25, 0.5, 0.9, 1.0])
def test_quantile_matches_numpy(q):
    xs = [3, 1, 4, 1, 5, 9, 2, 6]
    assert S.quantile(xs, q) == pytest.approx(np.quantile(xs, q))


def test_distribution_functions_match_scipy():
    assert S.t_cdf(1.7, 9) == pytest.approx(ss.t.cdf(1.7, 9), abs=1e-7)
    assert S.chi2_cdf(4.2, 3) == pytest.approx(ss.chi2.cdf(4.2, 3), abs=1e-7)
    assert S.normal_ppf(0.975) == pytest.approx(ss.norm.ppf(0.975), abs=1e-7)


def _rand(n, m, seed):
    return np.random.default_rng(seed).normal(size=(n, m))


def test_qr_svd_eigen_pinv_match_numpy():
    A = _rand(6, 4, 0)
    Q, R = L.householder_qr(A.tolist())
    np.testing.assert_allclose(np.array(Q) @ np.array(R), A, atol=1e-10)
    U, s, V = L.svd_jacobi(A.tolist())
    np.testing.assert_allclose(sorted(s, reverse=True), np.linalg.svd(A, compute_uv=False), atol=1e-10)
    S_ = A.T @ A
    vals, _ = L.symmetric_eigen(S_.tolist())
    np.testing.assert_allclose(sorted(vals), np.linalg.eigvalsh(S_), atol=1e-8)
    np.testing.assert_allclose(L.pinv(A.tolist()), np.linalg.pinv(A), atol=1e-9)


def test_least_squares_and_rank_deficient_pinv():
    A = _rand(10, 3, 1); b = np.random.default_rng(2).normal(size=10)
    np.testing.assert_allclose(L.lstsq_qr(A.tolist(), b.tolist()), np.linalg.lstsq(A, b, rcond=None)[0], atol=1e-10)
    B = np.c_[A[:, :2], A[:, 0] + A[:, 1]]                   # rank 2: third column is a combination
    np.testing.assert_allclose(L.pinv(B.tolist(), rtol=1e-10), np.linalg.pinv(B, rcond=1e-10), atol=1e-8)
    assert L.rank(B.tolist()) == 2


def test_cholesky_and_lu():
    A = _rand(5, 5, 3); SPD = A @ A.T + 5 * np.eye(5)
    Lc = np.array(L.cholesky(SPD.tolist()))
    np.testing.assert_allclose(Lc @ Lc.T, SPD, atol=1e-10)
    perm, Lm, U = L.lu_decompose(A.tolist())
    np.testing.assert_allclose(np.array(Lm) @ np.array(U), A[perm], atol=1e-10)
