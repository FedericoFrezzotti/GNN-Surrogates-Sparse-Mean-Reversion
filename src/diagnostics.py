"""Measuring how a basket actually behaved."""
import numpy as np


# The out-of-sample criterion of the entire thesis (labels, tables): phi^2 of the basket value.
def phi2(series):
    """Squared lag-1 autocorrelation of a basket's value: the out-of-sample
    analogue of nu. Low = mean-reverting, close to 1 = random walk."""
    p = np.asarray(series, float)
    p = p - p.mean()
    a, b = p[:-1], p[1:]
    denom = a @ a
    if denom <= 0:
        return np.nan
    # phi = OLS slope of p_t on p_{t-1}, both demeaned with the full-sample mean.
    return float(a @ b / denom) ** 2


# phi^h = 1/2 at h = ln 2 / |ln phi|; the clip keeps a random walk (phi -> 1) finite.
def half_life(phi_squared):
    """Days for half the deviation to decay, implied by phi^2."""
    phi = np.sqrt(np.clip(phi_squared, 1e-12, 1 - 1e-12))
    return float(np.log(2) / abs(np.log(phi)))


# (T, N) block, asset indices and weights with (T,) basket value.
def basket_series(prices_block, idx, weights):
    """Value path of a basket over a price block."""
    return prices_block[:, idx] @ weights


# Condition number of Gamma_0 on each subset: large = nearly collinear assets.
def condition_numbers(G, subsets):
    """2-norm condition number of the block G[S, S] for each support S in `subsets` (index lists): (len(subsets),)."""
    return np.array([np.linalg.cond(G[np.ix_(i, i)]) for i in subsets])


# Find the percintile, share of the reference strictly below the median of `values.
def percentile_of(values, reference):
    """Where `values` sit in the distribution of `reference`, in percent.
    Lower is better when the quantity is phi^2."""
    # NaN in the reference (for example a degenerate basket) is dropped, so it counts neither above nor below.
    reference = reference[np.isfinite(reference)]
    return 100.0 * np.mean(reference < np.median(values))


# The selection-bias: the max of n standard normals is about sqrt(2 ln n).
def expected_best_by_chance(n_trials):
    """sqrt(2 ln n): how many standard deviations the best of n noisy draws
    looks better than average, with zero real signal."""
    return float(np.sqrt(2 * np.log(n_trials)))


# Distribution-free: only the signs count, so a few extreme windows cannot drive the result.
def sign_test(x):
    """Share of positive values and the two-sided sign test p-value against
    1/2. Zeros and NaN are dropped, as in the textbook sign test."""
    from scipy.stats import binomtest
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x != 0)]
    k = int((x > 0).sum())
    # Under the null each nonzero value is positive with probability 1/2: k as a  Binomial(len(x), 1/2).
    return k / len(x), float(binomtest(k, len(x), 0.5).pvalue)
