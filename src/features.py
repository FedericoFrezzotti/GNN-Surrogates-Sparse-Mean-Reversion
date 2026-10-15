"""Features of candidate baskets, for the surrogate (M3).

Every function sees only the log prices BEFORE the decision date t: the caller
passes X_past = X[:t] (rows up to t - 1, columns = the N assets of the
universe). Supports are an (m, K) integer array, and everything is vectorised
over the m supports. The weights of a support are always the minimum-nu
eigenvector, as in src/selection.py (same numerator, cfg.NU_NUMERATOR).

    in-sample basket   nu, phi2, half-life, Dickey-Fuller t (constant, one
                       lag), variance ratios at 5 and 20 days, daily
                       volatility, weight concentration, net exposure,
                       condition number of Gamma_0 on the support
    graph              mean / min / max of corr, pcorr, coint over the
                       K(K-1)/2 pairs; mean / std of the node features over
                       the K assets (src/graph.py, same window)
    previous step      nu of the support on the in-sample window of step
                       s - 1, and the phi2 it realised over [t_{s-1}, t_s)
                       with the weights of step s - 1 (NaN at the first step)
"""
import numpy as np
import config as cfg
from src.estimation import fit_var1, covariance, predictability_matrix
from src.graph import edges, node_features

FEATURES = (
    "nu", "phi2_is", "half_life_is", "df_t", "vr5", "vr20", "basket_vol",
    "w_conc", "net_exposure", "cond_gamma",
    "corr_mean", "corr_min", "corr_max", "pcorr_mean", "pcorr_min", "pcorr_max",
    "coint_mean", "coint_min", "coint_max",
    "node_vol_mean", "node_vol_std", "node_beta_mean", "node_beta_std",
    "node_avg_corr_mean", "node_avg_corr_std",
    "prev_nu", "prev_oos_phi2",
)


def _blocks(M, supports):
    S = np.asarray(supports)
    return M[S[:, :, None], S[:, None, :]]


def support_nu(A, G, supports):
    """Minimum-nu eigenpair on every support at once: M_SS x = nu G_SS x,
    reduced through the Cholesky factor of G_SS. Returns nu (m,) and weights
    (m, K) with unit L2 norm; NaN where G_SS is not positive definite (where
    selection.enumerate_subsets would also return NaN)."""
    if cfg.NU_NUMERATOR == "full":
        Mss = _blocks(predictability_matrix(A, G), supports)
    elif cfg.NU_NUMERATOR == "block":
        As, Gb = _blocks(A, supports), _blocks(G, supports)
        Mss = As @ Gb @ As.transpose(0, 2, 1)
        Mss = (Mss + Mss.transpose(0, 2, 1)) / 2
    else:
        raise ValueError(f"NU_NUMERATOR must be 'full' or 'block', got {cfg.NU_NUMERATOR!r}")
    Gss = _blocks(G, supports)
    Gss = (Gss + Gss.transpose(0, 2, 1)) / 2
    ev = np.linalg.eigvalsh(Gss)
    ok = ev[:, 0] > 1e-14 * np.abs(ev[:, -1])
    Gss[~ok] = np.eye(Gss.shape[1])
    Li = np.linalg.inv(np.linalg.cholesky(Gss))
    C = Li @ Mss @ Li.transpose(0, 2, 1)
    vals, vecs = np.linalg.eigh((C + C.transpose(0, 2, 1)) / 2)
    W = (Li.transpose(0, 2, 1) @ vecs[:, :, :1])[:, :, 0]
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    nu = vals[:, 0].copy()
    nu[~ok], W[~ok] = np.nan, np.nan
    return nu, W


def basket(X, supports, W):
    """Value paths of the baskets over a block of log prices: (m, T)."""
    return np.einsum("tmk,mk->mt", np.asarray(X)[:, supports], W)


def phi2_rows(B):
    """diagnostics.phi2, row by row: squared lag-1 autocorrelation."""
    p = B - B.mean(axis=1, keepdims=True)
    a, b = p[:, :-1], p[:, 1:]
    den = (a * a).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, ((a * b).sum(axis=1) / den) ** 2, np.nan)


def half_life_rows(p2):
    """diagnostics.half_life, element-wise (NaN stays NaN)."""
    phi = np.sqrt(np.clip(p2, 1e-12, 1 - 1e-12))
    return np.log(2) / np.abs(np.log(phi))


def df_tstat(B):
    """Dickey-Fuller t of g in  db_t = a + g b_{t-1} + d db_{t-1} + e, row by
    row (the ADF regression with a constant and one lag)."""
    db = np.diff(B, axis=1)
    y, x0, x1 = db[:, 1:], B[:, 1:-1], db[:, :-1]
    y, x0, x1 = (v - v.mean(axis=1, keepdims=True) for v in (y, x0, x1))   # the constant
    s00, s01, s11 = (x0 * x0).sum(1), (x0 * x1).sum(1), (x1 * x1).sum(1)
    s0y, s1y = (x0 * y).sum(1), (x1 * y).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        det = s00 * s11 - s01 ** 2
        g = (s11 * s0y - s01 * s1y) / det
        d = (s00 * s1y - s01 * s0y) / det
        rss = ((y - g[:, None] * x0 - d[:, None] * x1) ** 2).sum(1)
        return g / np.sqrt(rss / (y.shape[1] - 3) * s11 / det)


def variance_ratio(B, q):
    """Var(b_t - b_{t-q}) / (q Var(b_t - b_{t-1})), overlapping differences."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (B[:, q:] - B[:, :-q]).var(axis=1, ddof=1) / (q * np.diff(B, axis=1).var(axis=1, ddof=1))


def candidate_features(X_past, supports):
    """Every feature of every candidate support at the decision date
    t = len(X_past). Uses X_past only. Returns (dict of (m,) arrays, weights
    (m, K) estimated on the in-sample window, for the labels)."""
    X_past = np.asarray(X_past, float)
    sup = np.asarray(supports)
    T_in, T_out = cfg.T_IN, cfg.T_OUT
    S = X_past[-T_in:]
    A, G = fit_var1(S), covariance(S)
    nu, W = support_nu(A, G, sup)
    B = basket(S, sup, W)
    absw = np.abs(W)
    f = {"nu": nu, "phi2_is": phi2_rows(B)}
    f["half_life_is"] = half_life_rows(f["phi2_is"])
    f["df_t"] = df_tstat(B)
    f["vr5"], f["vr20"] = variance_ratio(B, 5), variance_ratio(B, 20)
    f["basket_vol"] = np.diff(B, axis=1).std(axis=1, ddof=1)
    f["w_conc"] = absw.max(axis=1) / absw.sum(axis=1)
    f["net_exposure"] = np.abs(W.sum(axis=1)) / absw.sum(axis=1)
    f["cond_gamma"] = np.linalg.cond(_blocks(G, sup))

    E, F = edges(S), node_features(S)
    i, j = np.triu_indices(sup.shape[1], k=1)
    for k in ("corr", "pcorr", "coint"):
        P = E[k][sup[:, i], sup[:, j]]
        f[f"{k}_mean"], f[f"{k}_min"], f[f"{k}_max"] = P.mean(1), P.min(1), P.max(1)
    for k in ("vol", "beta", "avg_corr"):
        V = F[k][sup]
        f[f"node_{k}_mean"], f[f"node_{k}_std"] = V.mean(1), V.std(1)

    if len(X_past) >= T_in + T_out:
        S_prev, O_prev = X_past[-(T_in + T_out):-T_out], X_past[-T_out:]
        f["prev_nu"], W_prev = support_nu(fit_var1(S_prev), covariance(S_prev), sup)
        f["prev_oos_phi2"] = phi2_rows(basket(O_prev, sup, W_prev))
    else:
        f["prev_nu"] = f["prev_oos_phi2"] = np.full(len(sup), np.nan)
    assert tuple(f) == FEATURES
    return f, W


def no_leakage(X, t, supports, rng):
    """Features at t computed from X and from a copy whose rows t, t+1, ...
    are replaced by an unrelated path: True if every feature is identical."""
    X2 = np.array(X, float)
    X2[t:] = X2[t - 1] + np.cumsum(rng.normal(0, 0.05, X2[t:].shape), axis=0)
    f1, W1 = candidate_features(np.asarray(X)[:t], supports)
    f2, W2 = candidate_features(X2[:t], supports)
    same = all(np.array_equal(f1[k], f2[k], equal_nan=True) for k in FEATURES)
    return bool(same and np.array_equal(W1, W2, equal_nan=True))
