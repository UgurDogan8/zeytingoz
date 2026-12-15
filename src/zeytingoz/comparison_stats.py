"""G10 için eşleşmiş karşılaştırmalar ve Holm düzeltmesi."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy import stats

DIFFERENCE_DECIMALS = 12


def holm_adjust(p_values):
    """Holm adım-indirgeme düzeltmesi, özgün hipotez sırasıyla."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.all((0 <= values) & (values <= 1)):
        raise ValueError("Sonlu [0, 1] p-değerleri gerekli.")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * (len(values) - np.arange(len(values)))))
    return adjusted


def signed_rank(differences):
    """Sıfırları düşürür, bağlarda ortalama sıra ve tüm işaret atamalarını kullanır."""
    values = np.round(np.asarray(differences, dtype=float), DIFFERENCE_DECIMALS)
    if values.ndim != 1 or not 1 <= len(values) <= 5 or not np.isfinite(values).all():
        raise ValueError("G10 Wilcoxon testi için 1–5 sonlu eşleşmiş fark gerekli.")
    nonzero = values[values != 0]
    magnitudes = np.abs(nonzero)
    ranks = stats.rankdata(magnitudes, method="average") if len(nonzero) else np.array([])
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    statistic = min(positive, negative)
    total = positive + negative
    permutations = 2 ** len(nonzero)
    extreme = 0
    for signs in product((False, True), repeat=len(nonzero)):
        plus = float(ranks[np.asarray(signs, dtype=bool)].sum())
        extreme += min(plus, total - plus) <= statistic
    exact = extreme / permutations
    scipy_p = None
    scipy_method = None
    if len(nonzero):
        # SciPy'nin genel permütasyon yordamı en az iki gözlem ister.
        if len(nonzero) == 1:
            scipy_method, method = "exact_single_nonzero", "exact"
        else:
            scipy_method, method = "exhaustive_permutation", stats.PermutationMethod(n_resamples=np.inf)
        check = stats.wilcoxon(
            nonzero, alternative="two-sided", zero_method="wilcox",
            method=method,
        )
        scipy_p = float(check.pvalue)
        if not np.isclose(check.statistic, statistic) or not np.isclose(scipy_p, exact):
            raise ArithmeticError("SciPy ve tam işaret permütasyonu uyuşmuyor.")
    _, counts = np.unique(magnitudes, return_counts=True)
    return {
        "n_pairs": len(values), "n_nonzero": len(nonzero), "n_zero": int(np.count_nonzero(values == 0)),
        "n_positive": int(np.count_nonzero(nonzero > 0)), "n_negative": int(np.count_nonzero(nonzero < 0)),
        "n_absolute_tie_groups_nonzero": int(np.count_nonzero(counts > 1)),
        "n_observations_in_absolute_tie_groups": int(counts[counts > 1].sum()),
        "w_positive": positive, "w_negative": negative, "w_two_sided": statistic,
        "n_sign_assignments": permutations, "p_raw": exact, "p_scipy_check": scipy_p,
        "scipy_check_method": scipy_method,
        "rank_biserial": (positive - negative) / total if total else None,
        "delta_mean": float(values.mean()), "delta_median": float(np.median(values)),
        "delta_min": float(values.min()), "delta_max": float(values.max()),
    }


def corrected_cv_t(differences, validation_to_fit, confidence=0.95):
    """Nadeau–Bengio düzeltmeli iki taraflı t özeti, değişken kat boyutlarıyla."""
    values = np.asarray(differences, dtype=float)
    ratios = np.asarray(validation_to_fit, dtype=float)
    if (values.ndim != 1 or len(values) < 2 or values.shape != ratios.shape
            or not np.isfinite(values).all() or not np.isfinite(ratios).all()
            or np.any(ratios <= 0) or not 0 < confidence < 1):
        raise ValueError("Eşleşmiş sonlu farklar, pozitif kat oranları ve geçerli güven düzeyi gerekli.")
    n = len(values)
    ratio = float(ratios.mean())
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    factor = 1 / n + ratio
    se = float(np.sqrt(factor) * sd)
    df = n - 1
    result = {
        "n_pairs": n, "n_eval_over_n_fit_mean": ratio, "n_eval_over_n_fit_min": float(ratios.min()),
        "n_eval_over_n_fit_max": float(ratios.max()), "correction_factor": factor, "df": df,
        "delta_mean": mean, "delta_sample_std": sd, "corrected_se": se,
        "confidence_level": confidence, "t": None, "p_raw": None, "ci_low": None, "ci_high": None,
    }
    if se == 0:
        return result
    critical = float(stats.t.ppf((1 + confidence) / 2, df))
    return result | {
        "t": mean / se, "p_raw": float(2 * stats.t.sf(abs(mean / se), df)),
        "ci_low": mean - critical * se, "ci_high": mean + critical * se,
    }
