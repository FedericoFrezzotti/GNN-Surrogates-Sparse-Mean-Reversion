"""The market as a graph, from the log prices of one window (T x N).

Nodes are the N assets, with three features; edges are N x N symmetric
matrices with zero diagonal, one per relation. Everything is computed from the
window alone, so a graph can be rebuilt at every step of a walk-forward.

The workbook carries prices only (no sector, volume or capitalisation), so
there is no "same sector" edge and no sector feature.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from statsmodels.tsa.adfvalues import mackinnoncrit

# Trading days per year: annualises the daily volatility of the node features.
DAYS_PER_YEAR = 252


# Correlations and node features use returns (log-price levels are nonstationary), while coint uses levels.
def returns(S):
    """Daily log returns of a (T, N) block of log prices: (T - 1, N)."""
    return np.diff(np.asarray(S, float), axis=0)


# Each unordered pair once (i < j), e.g to correlate the edge matrices of two windows.
def upper(M):
    """Strict upper triangle of an N x N matrix, as a flat vector."""
    return M[np.triu_indices(M.shape[0], k=1)]


# Node features of the GNNs: the data have no sector or volume, so all come from prices.
def node_features(S):
    """Per asset: annualised volatility of daily returns, beta on the
    equal-weighted mean return of the N assets, mean correlation with the
    other N - 1. Returns a dict of length-N arrays."""
    R = returns(S)
    m = R.mean(axis=1)
    # beta = OLS slope of the asset's return on the equal-weighted mean return; avg_corr drops the
    # diagonal 1 of each row of the correlation matrix.
    Rc, mc = R - R.mean(axis=0), m - m.mean()
    C = np.corrcoef(R.T)
    n = C.shape[0]
    return {
        "vol": R.std(axis=0, ddof=1) * np.sqrt(DAYS_PER_YEAR),
        "beta": (Rc.T @ mc) / (mc @ mc),
        "avg_corr": (C.sum(axis=1) - 1) / (n - 1),
    }


# Every ordered pair at once, by hand, instead of N(N-1) calls to statsmodels coint.
def eg_tstats(S):
    """Engle-Granger t-statistics for every ordered pair, vectorised.

    Entry [i, j]: regress y_i on a constant and y_j (log prices), then the ADF
    regression of the residuals e with one lag and no constant,
        de_t = g e_{t-1} + d de_{t-1} + error,   t = 2, ..., T - 1,
    and return the t-statistic of g. Same as statsmodels coint(y_i, y_j,
    trend="c", maxlag=1, autolag=None)[0]. Diagonal NaN.
    """
    Y = np.asarray(S, float)
    # Demeaning plays the constant of the cointegrating regression and C holds the cross-products.
    Yc = Y - Y.mean(axis=0)
    C = Yc.T @ Yc
    b = C / np.diag(C)[None, :] # b[i, j] is the slope of y_i on y_j
    # Residuals of y_i on y_j for all (i, j): N^2 T numbers in memory.
    e = Yc.T[:, None, :] - b[:, :, None] * Yc.T[None, :, :]   # (N, N, T)
    de = np.diff(e, axis=-1)
    y, x0, x1 = de[..., 1:], e[..., 1:-1], de[..., :-1]
    # ADF regression with one lag and no constant, OLS by hand as in features.df_tstat;
    # residual variance on n - 2 degrees of freedom (two regressors).
    s00, s01, s11 = (x0 * x0).sum(-1), (x0 * x1).sum(-1), (x1 * x1).sum(-1)
    s0y, s1y = (x0 * y).sum(-1), (x1 * y).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = s00 * s11 - s01 ** 2
        g = (s11 * s0y - s01 * s1y) / det
        d = (s00 * s1y - s01 * s0y) / det
        rss = ((y - g[..., None] * x0 - d[..., None] * x1) ** 2).sum(-1)
        s2 = rss / (y.shape[-1] - 2)
        t = g / np.sqrt(s2 * s11 / det)
    np.fill_diagonal(t, np.nan)
    return t


# Rows 0, 1, 2 of mackinnoncrit's output are the 1%, 5% and 10% critical values.
def eg_critical(t_obs, size=0.05):
    """Engle-Granger critical value for two variables with a constant, from
    statsmodels (MacKinnon 2010), for a window of t_obs days as coint uses it."""
    # Two variables (the pair), constant in the cointegrating regression, finite-sample correction at nobs.
    crit = mackinnoncrit(N=2, regression="c", nobs=t_obs - 1)
    return float(crit[{0.01: 0, 0.05: 1, 0.10: 2}[size]])


# One window's graph: the GNNs and the pair features of features.py read these matrices.
def edges(S):
    """Edge weights of one window, N x N symmetric with zero diagonal:

    corr      Pearson correlation of daily returns
    pcorr     partial correlation from the Ledoit-Wolf precision P of returns,
              -P_ij / sqrt(P_ii P_jj). When the shrinkage is total (often the
              case for independent series) P is diagonal and every pcorr is 0
    coint     -t, t the more negative Engle-Granger statistic of the two
              directions (constant, one ADF lag): larger = more cointegrated
    mantegna  sqrt(2 (1 - corr)), the Mantegna distance (a monotone
              transform of corr: same ranks, same stability)
    """
    R = returns(S)
    corr = np.corrcoef(R.T)
    # Shrunk precision, invertible and more stable than the inverse of the sample covariance.
    P = LedoitWolf().fit(R).precision_
    dP = np.sqrt(np.diag(P))
    pcorr = -P / np.outer(dP, dP)
    t = eg_tstats(S)
    # Symmetric: the more negative of the two directions, sign flipped so larger = more cointegrated.
    coint = -np.fmin(t, t.T)
    mantegna = np.sqrt(np.clip(2 * (1 - corr), 0, None))
    out = {"corr": corr, "pcorr": pcorr, "coint": coint, "mantegna": mantegna}
    # No self-loops, meaning zero diagonal in every edge matrix.
    for M in out.values():
        np.fill_diagonal(M, 0.0)
    return out
