"""Measuring how a basket actually behaved."""
import numpy as np


def phi2(series):
    """Squared lag-1 autocorrelation of a basket's value: the out-of-sample
    analogue of nu. Low = mean-reverting, close to 1 = random walk."""
    p = np.asarray(series, float)
    p = p - p.mean()
    a, b = p[:-1], p[1:]
    denom = a @ a
    if denom <= 0:
        return np.nan
    return float(a @ b / denom) ** 2


def half_life(phi_squared):
    """Days for half the deviation to decay, implied by phi^2."""
    phi = np.sqrt(np.clip(phi_squared, 1e-12, 1 - 1e-12))
    return float(np.log(2) / abs(np.log(phi)))


def basket_series(prices_block, idx, weights):
    """Value path of a basket over a price block."""
    return prices_block[:, idx] @ weights


def condition_numbers(G, subsets):
    return np.array([np.linalg.cond(G[np.ix_(i, i)]) for i in subsets])


def percentile_of(values, reference):
    """Where `values` sit in the distribution of `reference`, in percent.
    Lower is better when the quantity is phi^2."""
    reference = reference[np.isfinite(reference)]
    return 100.0 * np.mean(reference < np.median(values))


def expected_best_by_chance(n_trials):
    """sqrt(2 ln n): how many standard deviations the best of n noisy draws
    looks better than average, with zero real signal."""
    return float(np.sqrt(2 * np.log(n_trials)))


def sign_test(x):
    """Share of positive values and the two-sided sign test p-value against
    1/2. Zeros and NaN are dropped, as in the textbook sign test."""
    from scipy.stats import binomtest
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    k = int((x > 0).sum())
    return k / len(x), float(binomtest(k, len(x), 0.5).pvalue)
