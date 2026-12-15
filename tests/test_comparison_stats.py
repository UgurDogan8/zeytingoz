import numpy as np
import pytest
from scipy import stats

from zeytingoz.comparison_stats import corrected_cv_t, holm_adjust, signed_rank


def test_five_positive_pairs_reach_exact_minimum():
    result = signed_rank([1, 2, 3, 4, 5])
    assert result["w_two_sided"] == 0
    assert result["p_raw"] == result["p_scipy_check"] == 0.0625
    assert result["rank_biserial"] == 1


def test_signed_rank_handles_zeros_and_absolute_ties():
    result = signed_rank([0, 0.1, -0.1, 0.2, -0.2])
    assert result["n_zero"] == 1
    assert result["n_absolute_tie_groups_nonzero"] == 2
    assert result["w_positive"] == result["w_negative"] == 5
    assert result["p_raw"] == 1
    assert result["rank_biserial"] == 0
    assert signed_rank([0] * 5)["p_raw"] == 1
    assert signed_rank([0] * 5)["rank_biserial"] is None


def test_one_nonzero_pair_is_verified_with_scipy_exact():
    result = signed_rank([0, 0.1, 0, 0, 0])
    assert result["n_sign_assignments"] == 2
    assert result["p_raw"] == result["p_scipy_check"] == 1
    assert result["scipy_check_method"] == "exact_single_nonzero"


def test_holm_preserves_order_and_enforces_monotonicity():
    assert holm_adjust([0.4, 0.01, 0.025, 0.03]).tolist() == pytest.approx([0.4, 0.04, 0.075, 0.075])
    assert holm_adjust([0.15]).tolist() == [0.15]


def test_corrected_t_uses_actual_mean_ratio_and_paired_difference_variance():
    d = np.array([0.01, 0.02, -0.01, 0.03])
    ratios = [0.21, 0.24, 0.27, 0.29]
    result = corrected_cv_t(d, ratios)
    se = np.sqrt((0.25 + np.mean(ratios)) * np.var(d, ddof=1))
    assert result["df"] == 3
    assert result["corrected_se"] == pytest.approx(se)
    assert result["t"] == pytest.approx(d.mean() / se)
    assert result["p_raw"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / se), 3))
    assert result["ci_low"] < d.mean() < result["ci_high"]
    assert corrected_cv_t([0.0, 0.0], [0.25, 0.25])["p_raw"] is None
