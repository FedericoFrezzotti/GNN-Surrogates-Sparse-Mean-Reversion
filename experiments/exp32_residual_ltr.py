"""Statistical arbitrage on factor residuals: learning to rank against the
OU s-score of Avellaneda and Lee (2010) and the residual reversal of Blitz et
al. (2013). Pilot of a possible second part. Preregistered in
results/exp32_preregistration.md (committed alone before any computation).

Data: the 345 complete S&P 500 series; the file's US holidays (days on which
every return is exactly zero) are dropped, so t + 1 is the next trading day;
simple returns. Every day t, on the 250 returns up to t: PCA of the
standardised returns, 5 eigenportfolios Q = v / sd (Avellaneda-Lee), OLS of
every stock on the 5 factor returns with an intercept, residual returns.

Three strategies, signal at the close of t, trade at the close of t + 1, each
position the stock hedged with the eigenportfolios (rebalanced daily), costs on
the notional traded netted per stock, hedges included:
  1. OU: AR(1) on the cumulative residual of the last 60 days, centred means,
     s-score; open beyond +-1.25 if kappa > 252/30, close a short below 0.75
     and a long above -0.50. +-1/34 of the capital per open position.
  2. Residual reversal: long the 34 stocks with the lowest residual return of
     the last 5 days (variant: 20), short the 34 highest.
  3. LightGBM LambdaRank (exp10's fixed hyperparameters) on 43 residual
     features, label the quintile of the residual return of t+2..t+6, growing
     window with a 6-day embargo, refitted every 63 days; long the 34 highest
     scores, short the 34 lowest.
Comparison from T0 (at least 3 years of training dates) to the end of the data.
Ledoit-Wolf (2008) HAC test on the difference of Sharpe ratios, Deflated Sharpe
Ratio over the 4 variants, the preregistered stopping rule and predictions.
"""
import sys, pathlib, time, argparse, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.linalg import eigh
from scipy.stats import norm, skew, kurtosis

import config as cfg
from src.data_io import load_prices
from src.reporting import Numbers, p_value

STRATS = ("ou", "rev5", "rev20", "ltr")
TAGS = {"ou": "ou", "rev5": "revfive", "rev20": "revtwenty", "ltr": "ltr"}
COST_TAGS = {2.0: "two", 5.0: "five", 10.0: "ten"}
PERIODS = ("all", "pre", "post")
FEATURES = ([f"cum{k}" for k in range(1, cfg.RESID_LAGS + 1)]
            + ["kappa", "m", "sigma_eq", "r2", "s_score", "rev5", "rev20", "vol"]
            + [f"beta{j}" for j in range(1, cfg.RESID_FACTORS + 1)])
B_MAX = np.exp(-cfg.RESID_KAPPA_MIN / cfg.RESID_YEAR)   # kappa > 252/30  <=>  0 < b < 0.9672
# Euler-Mascheroni constant, in the expected maximum Sharpe ratio of the deflated Sharpe ratio
EULER = 0.5772156649015329


# ---------------------------------------------------------------- data
def trading_panel(prices=None):
    """Simple returns of the complete series on trading days only. The file
    carries the US holidays as days on which every price is unchanged: those
    rows are dropped (the return over a holiday is then the next day's).
    Returns (dates, R, names, holidays) with R[d] the return of day d (R[0] NaN)."""
    lp = load_prices() if prices is None else prices
    # A holiday: every log price equal to the previous day's (the first day is never one)
    holiday = np.r_[False, (np.diff(lp.values, axis=0) == 0).all(axis=1)]
    lp = lp.loc[~holiday]
    R = np.full(lp.shape, np.nan)
    R[1:] = np.expm1(np.diff(lp.values, axis=0))
    return lp.index, R, list(lp.columns), int(holiday.sum())


# ---------------------------------------------------------------- the factor model of one day
def factor_model(Rw, v_prev=None, k=None):
    """PCA factor model of one window Rw (M days, N stocks) of simple returns,
    as in Avellaneda-Lee: correlation of the standardised returns, its k leading
    eigenvectors, eigenportfolios Q = v / sd, factor returns F = Rw Q, OLS of
    every stock on [1, F]. Signs: non-negative sum on the first day, then a
    non-negative dot product with v_prev. Returns v, Q, F, sd, beta0, beta, eps."""
    k = k or cfg.RESID_FACTORS
    M, N = Rw.shape
    mu, sd = Rw.mean(0), Rw.std(0, ddof=1)
    Y = (Rw - mu) / sd
    C = Y.T @ Y / (M - 1)
    _, v = eigh(C, subset_by_index=[N - k, N - 1])
    v = v[:, ::-1]                                         # largest eigenvalue first
    # Sign convention: only the loadings (features) depend on it; hedges and residuals do not
    ref = v.sum(0) if v_prev is None else (v * v_prev).sum(0)
    v = v * np.where(ref < 0, -1.0, 1.0)
    Q = v / sd[:, None]
    F = Rw @ Q
    Z = np.column_stack([np.ones(M), F])
    B = np.linalg.lstsq(Z, Rw, rcond=None)[0]             # (k + 1, N)
    eps = Rw - Z @ B                                       # residual returns, intercept excluded
    return dict(v=v, Q=Q, F=F, sd=sd, beta0=B[0], beta=B[1:].T, eps=eps)


def ou_fit(eps_tail):
    """Avellaneda-Lee's appendix on the cumulative residual X of the rows given
    (one column per stock): OLS X_{n+1} = a + b X_n + zeta, kappa = -252 ln b,
    m = a / (1 - b), sigma_eq = sqrt(Var(zeta) / (1 - b^2)), Var(zeta) with
    n - 2 degrees of freedom. kappa, m, sigma_eq are NaN unless 0 < b < 1."""
    X = np.cumsum(eps_tail, axis=0)
    x0, x1 = X[:-1], X[1:]
    n = len(x0)
    d0, d1 = x0 - x0.mean(0), x1 - x1.mean(0)
    b = (d0 * d1).sum(0) / (d0 * d0).sum(0)
    a = x1.mean(0) - b * x0.mean(0)
    zeta = x1 - a - b * x0
    ssr = (zeta * zeta).sum(0)
    var_z = ssr / (n - 2)
    r2 = 1 - ssr / (d1 * d1).sum(0)
    # OU parameters only where 0 < b < 1 (a mean-reverting AR(1))
    valid = (b > 0) & (b < 1)
    bv = np.where(valid, b, 0.5)                           # placeholder where not valid, masked below
    kappa = np.where(valid, -cfg.RESID_YEAR * np.log(bv), np.nan)
    m = np.where(valid, a / (1 - bv), np.nan)
    sigma_eq = np.where(valid, np.sqrt(var_z / (1 - bv * bv)), np.nan)
    return dict(x=X[-1], a=a, b=b, r2=r2, valid=valid, kappa=kappa, m=m, sigma_eq=sigma_eq)


def s_score(ou):
    """s = (X - m_bar) / sigma_eq with the centred means of Avellaneda-Lee:
    m_bar = m - mean of m over the stocks with 0 < b < 1. NaN where not valid."""
    m = ou["m"]
    centre = np.nanmean(m) if np.isfinite(m).any() else np.nan
    return (ou["x"] - (m - centre)) / ou["sigma_eq"]


def day_state(R, t, v_prev=None):
    """Everything known at the close of t, from R[t - 249 .. t] only: the
    factor model, the OU fit and s-score, the residual returns over 5 and 20
    days and the 43 features of the model, in the order of FEATURES."""
    # The RESID_WINDOW returns ending at t: nothing after the close of t enters
    fm = factor_model(R[t - cfg.RESID_WINDOW + 1:t + 1], v_prev)
    eps = fm["eps"]
    ou = ou_fit(eps[-cfg.RESID_OU_DAYS:])
    s = s_score(ou)
    rev = {L: eps[-L:].sum(0) for L in cfg.RESID_REV_DAYS}
    cum = np.cumsum(eps[-cfg.RESID_LAGS:], axis=0).T       # C_1 .. C_30
    feat = np.column_stack([cum, ou["kappa"], ou["m"], ou["sigma_eq"], ou["r2"], s,
                            rev[5], rev[20], fm["sd"], fm["beta"]])
    return dict(v=fm["v"], Q=fm["Q"], beta=fm["beta"], s=s, valid=ou["valid"], b=ou["b"],
                rev5=rev[5], rev20=rev[20], feat=feat)


def pass_one(R, first, last, log=None):
    """day_state for every day first..last (the eigenvector signs chained from
    `first`). Arrays indexed by day - first."""
    n, N, k = last - first + 1, R.shape[1], cfg.RESID_FACTORS
    P = dict(Q=np.empty((n, N, k)), beta=np.empty((n, N, k)), s=np.empty((n, N)), b=np.empty((n, N)),
             valid=np.empty((n, N), bool), rev5=np.empty((n, N)), rev20=np.empty((n, N)),
             feat=np.empty((n, N, len(FEATURES)), np.float32))
    v, t0 = None, time.perf_counter()
    # Day by day: each day's eigenvector signs follow those of the day before
    for i, t in enumerate(range(first, last + 1)):
        st = day_state(R, t, v)
        v = st["v"]
        for key in P:
            P[key][i] = st[key]
        if log and (i + 1) % 1000 == 0:
            log(f"  residuals: {i + 1}/{n} days ({time.perf_counter() - t0:.0f} s)", flush=True)
    return P


def forward_residual(R, P, first):
    """Label input: residual return of t + 2 .. t + 6 (the close of t + 1 to the
    close of t + 6) with the loadings and eigenportfolios of t, intercept
    excluded. NaN where the data end first."""
    n, N, H = P["Q"].shape[0], R.shape[1], cfg.RESID_HORIZON
    y = np.full((n, N), np.nan)
    for i in range(n):
        t = first + i
        # The label needs R[t + 2 .. t + 1 + H]: the remaining days stay NaN
        if t + 1 + H >= len(R):
            break
        Rf = R[t + 2:t + 2 + H]
        # Residual R - F beta' with the factor returns F = R Q of t's eigenportfolios, summed over the H days
        y[i] = (Rf - (Rf @ P["Q"][i]) @ P["beta"][i].T).sum(0)
    return y


def quintiles(y):
    """Quintile inside each row (date), grades 0-4; ties by position."""
    # Rank 0 .. N - 1 inside the row (argsort of the argsort), then rank * 5 // N
    r = np.argsort(np.argsort(y, axis=1, kind="stable"), axis=1, kind="stable")
    return (r * 5 // y.shape[1]).astype(np.int32)


# ---------------------------------------------------------------- positions
def ou_step(state, s, valid, can_open):
    """One day of the Avellaneda-Lee rule. Long: close if s > -0.50; short:
    close if s < 0.75; any open position closes if s is not defined. Then, flat
    (also just closed): open long if s < -1.25, short if s > 1.25, only if
    can_open (0 < b < 0.9672)."""
    new = state.copy()
    with np.errstate(invalid="ignore"):
        close = (((state == 1) & (~valid | (s > -cfg.RESID_S_CLOSE_LONG)))
                 | ((state == -1) & (~valid | (s < cfg.RESID_S_CLOSE_SHORT))))
        new[close] = 0
        flat = new == 0
        new[flat & can_open & (s < -cfg.RESID_S_OPEN)] = 1
        new[flat & can_open & (s > cfg.RESID_S_OPEN)] = -1
    return new


def decile_weights(score, n_side):
    """+1/n on the n highest scores, -1/n on the n lowest (ties by position)."""
    order = np.argsort(score, kind="stable")
    w = np.zeros(len(score))
    w[order[-n_side:]] = 1.0 / n_side
    w[order[:n_side]] = -1.0 / n_side
    return w


def hedged(w, Q, beta):
    """Stock holdings of the positions w hedged with the eigenportfolios:
    h_j = sum_i w_i beta_ij units of eigenportfolio j, H = w - Q h."""
    return w - Q @ (beta.T @ w)


def target_weights(P, scores, first, days, n_side):
    """Target stock weights (before the hedge) of every strategy on the decision
    days, from the stored day states; the OU state starts flat on days[0].

    P: pass_one's arrays (row t - first); scores: ltr_scores' (None: no ltr).
    Returns strategy -> (len(days), N) weights, +-1/n_side per name."""
    N = P["s"].shape[1]
    W = {k: np.zeros((len(days), N)) for k in STRATS if k != "ltr" or scores is not None}
    state = np.zeros(N, int)
    for j, t in enumerate(days):
        i = t - first
        valid = P["valid"][i]
        # The OU state carries over from day to day; opening also needs b < B_MAX (kappa > 252/30)
        state = ou_step(state, P["s"][i], valid, valid & (P["b"][i] < B_MAX))
        W["ou"][j] = state / n_side
        W["rev5"][j] = decile_weights(-P["rev5"][i], n_side)    # long the lowest residual return
        W["rev20"][j] = decile_weights(-P["rev20"][i], n_side)
        if scores is not None:
            W["ltr"][j] = decile_weights(scores[i], n_side)
    return W


def accounting(W, P, R, first, days):
    """Holdings, daily gross P&L and notional traded. Holdings decided at t are
    traded at the close of t + 1 and earn R[t + 2]; the trade at the close of
    t + 1 is charged to day t + 2. Also the P&L recomputed position by position
    (each hedged position: w_i (R_i - beta_i . F), F = Q' R) and the largest
    in-sample factor exposure of the holdings (OLS slopes, relative).

    The delay is one day between the decision and the trade (what exp33 calls
    timing (b)). Per strategy: holdings H (len(days), N), gross P&L and notional
    traded sum_k |H_k - H_prev,k| per P&L day (fraction of capital, before costs),
    the by-position gap, the exposure, the numbers of long and short names."""
    out = {}
    for key, Wk in W.items():
        H = np.empty_like(Wk)
        prev = np.zeros(Wk.shape[1])
        gross, traded, by_pos, expo = (np.empty(len(days)) for _ in range(4))
        for j, t in enumerate(days):
            i = t - first
            Q, beta = P["Q"][i], P["beta"][i]
            H[j] = hedged(Wk[j], Q, beta)
            # Decided at the close of t with the hedge of t, held from the close of t + 1: earns R[t + 2]
            r = R[t + 2]
            gross[j] = H[j] @ r
            by_pos[j] = Wk[j] @ (r - beta @ (Q.T @ r))
            traded[j] = np.abs(H[j] - prev).sum()
            prev = H[j]
            # In sample the holdings have no factor exposure: slopes of their window return on F
            Rw = R[t - cfg.RESID_WINDOW + 1:t + 1]
            p, F = Rw @ H[j], Rw @ Q
            # Relative exposure: max_j |slope_j| sd(F_j) / sd(portfolio return)
            if np.any(H[j]):
                coef = np.linalg.lstsq(np.column_stack([np.ones(len(F)), F]), p, rcond=None)[0][1:]
                expo[j] = np.max(np.abs(coef) * F.std(0)) / p.std()
            else:
                expo[j] = 0.0
        out[key] = dict(H=H, gross=gross, traded=traded, by_pos_gap=float(np.max(np.abs(gross - by_pos))),
                        exposure=float(np.max(expo)), n_long=(Wk > 0).sum(1), n_short=(Wk < 0).sum(1))
    return out


# ---------------------------------------------------------------- the model
def fit_rank(X, grade, per_query, seed=None, rounds=None):
    """LightGBM LambdaRank with exp10's fixed hyperparameters (cfg.LGBM_PARAMS),
    seed RESID_SEED; one query per date, per_query items each."""
    params = dict(cfg.LGBM_PARAMS, seed=cfg.RESID_SEED if seed is None else seed)
    ds = lgb.Dataset(X, label=grade, group=np.full(len(X) // per_query, per_query), free_raw_data=True)
    return lgb.train(params, ds, num_boost_round=rounds or cfg.LGBM_ROUNDS)


def ltr_scores(P, grades, first, T0, last, rounds=None, log=None):
    """Scores of every day T0..last: refits every RESID_REFIT days from T0 on
    the dates first..t_r - RESID_EMBARGO (growing window; their labels close by
    t_r); the model of t_r scores t_r .. t_r + RESID_REFIT - 1.

    grades: (n, N) label quintiles, row t - first. Returns (scores (n, N), NaN
    before T0; one record per refit: day, training dates, seconds)."""
    n, N, F = P["feat"].shape
    scores = np.full((n, N), np.nan)
    fits = []
    for r in range(T0, last + 1, cfg.RESID_REFIT):
        hi = r - cfg.RESID_EMBARGO - first                  # last training row: its label closes at t_r
        t = time.perf_counter()
        model = fit_rank(P["feat"][:hi + 1].reshape(-1, F), grades[:hi + 1].ravel(), N, rounds=rounds)
        fit_s = time.perf_counter() - t
        days = np.arange(r, min(r + cfg.RESID_REFIT, last + 1)) - first
        scores[days] = model.predict(P["feat"][days].reshape(-1, F)).reshape(len(days), N)
        fits.append(dict(refit=r, train_dates=hi + 1, seconds=fit_s))
        if log:
            log(f"  refit at day {r}: {hi + 1} training dates, {fit_s:.0f} s", flush=True)
    return scores, fits


# ---------------------------------------------------------------- statistics
def perf(x, traded=None):
    """Annualised Sharpe (no risk-free), annual return, maximum drawdown of the
    cumulative P&L (no compounding), mean daily turnover.

    x: daily P&L as a fraction of the capital; traded: daily notional traded."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    cum = np.concatenate([[0.0], np.cumsum(x)])
    return dict(sharpe=x.mean() / sd * np.sqrt(cfg.RESID_YEAR) if sd > 0 else np.nan,
                ann_return=x.mean() * cfg.RESID_YEAR,
                max_dd=float(np.max(np.maximum.accumulate(cum) - cum)),
                turnover=float(np.mean(traded)) if traded is not None else np.nan, days=len(x))


def qs_kernel(x):
    """Quadratic-spectral kernel (Andrews 1991)."""
    x = np.asarray(x, float)
    z = 6 * np.pi * x / 5
    with np.errstate(divide="ignore", invalid="ignore"):
        k = 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(z) / z - np.cos(z))
    return np.where(x == 0, 1.0, k)


def hac_qs_prewhitened(y):
    """Long-run covariance of the rows of y (T, p), mean zero: VAR(1)
    prewhitening (singular values capped at 0.97, Andrews and Monahan 1992),
    quadratic-spectral kernel with Andrews' (1991) automatic bandwidth from
    AR(1) fits of each prewhitened series (equal weights), recolouring."""
    y0, y1 = y[:-1], y[1:]
    A = np.linalg.solve(y0.T @ y0, y0.T @ y1).T            # y_t = A y_{t-1} + e_t
    U, sv, Vt = np.linalg.svd(A)
    if sv.max() > 0.97:
        A = U @ np.diag(np.minimum(sv, 0.97)) @ Vt
    e = y1 - y0 @ A.T
    T, p = e.shape
    rho = np.array([e[1:, a] @ e[:-1, a] / (e[:-1, a] @ e[:-1, a]) for a in range(p)])
    s2 = np.array([np.mean((e[1:, a] - rho[a] * e[:-1, a]) ** 2) for a in range(p)])
    # Andrews' (1991) QS bandwidth 1.3221 (alpha(2) T)^(1/5), alpha(2) from the AR(1) fits
    alpha2 = np.sum(4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8) / np.sum(s2 ** 2 / (1 - rho) ** 4)
    bw = max(1.3221 * (alpha2 * T) ** 0.2, 1e-12)            # no serial correlation left: Gamma_0 only
    # Kernel-weighted sum of the autocovariances of the prewhitened e, then recoloured by (I - A)^-1
    omega = e.T @ e / T
    w = qs_kernel(np.arange(1, T) / bw)
    for j in range(1, T):
        G = e[j:].T @ e[:-j] / T
        omega += w[j - 1] * (G + G.T)
    IA = np.linalg.inv(np.eye(p) - A)
    return IA @ omega @ IA.T


def lw_sharpe_test(r1, r2):
    """Ledoit and Wolf (2008), section 3.1: difference of the Sharpe ratios of
    two return series observed on the same days, delta method on
    (mu1, mu2, E r1^2, E r2^2), HAC long-run covariance (prewhitened QS).
    Returns the daily difference, its standard error and the two-sided p."""
    r1, r2 = np.asarray(r1, float), np.asarray(r2, float)
    T = len(r1)
    m1, m2, g1, g2 = r1.mean(), r2.mean(), (r1 ** 2).mean(), (r2 ** 2).mean()
    v1, v2 = g1 - m1 ** 2, g2 - m2 ** 2
    diff = m1 / np.sqrt(v1) - m2 / np.sqrt(v2)
    y = np.column_stack([r1 - m1, r2 - m2, r1 ** 2 - g1, r2 ** 2 - g2])
    psi = hac_qs_prewhitened(y)
    # Gradient of f = mu1 / sqrt(g1 - mu1^2) - mu2 / sqrt(g2 - mu2^2) with respect to (mu1, mu2, g1, g2)
    grad = np.array([g1 / v1 ** 1.5, -g2 / v2 ** 1.5, -m1 / (2 * v1 ** 1.5), m2 / (2 * v2 ** 1.5)])
    se = np.sqrt(grad @ psi @ grad / T)
    return dict(diff=diff, se=se, p=2 * norm.sf(abs(diff) / se))


def deflated_sharpe(sr, sr_trials, T, g3, g4):
    """Bailey and Lopez de Prado (2014): DSR of a daily Sharpe ratio sr against
    the expected maximum of len(sr_trials) trials with their variance; g3 the
    skewness and g4 the (non-excess) kurtosis of the daily returns.

    T: number of daily returns. Returns (DSR, a probability; sr0, daily)."""
    N = len(sr_trials)
    # Expected maximum of N trials: sqrt(V) ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))
    sr0 = np.sqrt(np.var(sr_trials, ddof=1)) * ((1 - EULER) * norm.ppf(1 - 1 / N)
                                               + EULER * norm.ppf(1 - 1 / (N * np.e)))
    # Probabilistic Sharpe ratio of sr against sr0, with the skewness and kurtosis correction
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(norm.cdf(z)), float(sr0)


# ---------------------------------------------------------------- checks
def simulated_panel(rng, n=60, days=900, kappa=40.0, sigma_eq=0.04, n_fact=3):
    """Returns with a factor structure plus idiosyncratic increments of an OU
    process with known parameters (b = exp(-kappa / 252)); row 0 NaN."""
    b = np.exp(-kappa / cfg.RESID_YEAR)
    f = rng.normal(0, 0.01, (days, n_fact))
    L = np.column_stack([rng.normal(1, 0.3, n), rng.normal(0, 0.5, (n, n_fact - 1))])
    X = np.zeros((days, n))
    for d in range(1, days):
        X[d] = b * X[d - 1] + rng.normal(0, sigma_eq * np.sqrt(1 - b * b), n)
    R = f @ L.T + np.diff(X, axis=0, prepend=X[:1])
    R[0] = np.nan
    return R


def self_test(seed=0, real=None):
    """(1) DSR on the example of Bailey and Lopez de Prado (0.9004); (2) the
    Ledoit-Wolf test: size near 5% on iid returns with equal Sharpe ratios and
    standard error close to the iid formula of Memmel (2003); (3) the AR(1) of
    the OU fit recovers m and sigma_eq of a simulated OU on 60-day paths (the
    small-sample bias of b is reported); (4) the rule opens and closes at the
    thresholds on a given s path; (5) on a simulated panel with OU residuals the
    OU strategy has a positive gross P&L, the holdings no in-sample factor
    exposure, and the P&L by position equals the vectorised one; (6) no future
    information on a subset of the real panel: features, s, OU positions,
    reversal and model scores at t unchanged when the returns after t change."""
    rng = np.random.default_rng((cfg.RESID_SEED, seed))
    out = {}
    # (1) Bailey and Lopez de Prado's example: SR 2.5 a year, T = 1250, skew -3, kurtosis 10, N = 100, V = 1/2
    sr_trials = np.array([1.0, -1.0] * 50)                  # 100 trials, daily variance 0.5 / 250 (ddof 1)
    sr_trials = sr_trials / np.std(sr_trials, ddof=1) * np.sqrt(0.5 / 250)
    dsr, _ = deflated_sharpe(2.5 / np.sqrt(250), sr_trials, 1250, -3.0, 10.0)
    out["dsr_example"] = round(dsr, 4)
    out["dsr_ok"] = abs(dsr - 0.9004) < 1e-3
    # (2) Ledoit-Wolf under the null, and against Memmel's iid formula
    rej, ratio = [], []
    for _ in range(200):
        a, b2 = rng.normal(0.02, 1, 1000), rng.normal(0.02, 1, 1000)
        r = lw_sharpe_test(a, b2)
        rej.append(r["p"] < 0.05)
        s1, s2 = a.mean() / a.std(), b2.mean() / b2.std()
        rho = np.corrcoef(a, b2)[0, 1]
        memmel = np.sqrt((2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / 1000)
        ratio.append(r["se"] / memmel)
    out["lw_size"] = float(np.mean(rej))
    out["lw_se_ratio"] = round(float(np.median(ratio)), 3)
    out["lw_ok"] = bool(0.02 <= out["lw_size"] <= 0.10 and 0.9 <= out["lw_se_ratio"] <= 1.1)
    # (3) AR(1) on 60-day paths of a known OU (in levels X: m = 0.01, sigma_eq = 0.03, kappa = 25)
    kappa, m, seq = 25.0, 0.01, 0.03
    bb = np.exp(-kappa / cfg.RESID_YEAR)
    X = np.empty((cfg.RESID_OU_DAYS, 5000))
    X[0] = m + rng.normal(0, seq, 5000)
    for d in range(1, len(X)):
        X[d] = m + bb * (X[d - 1] - m) + rng.normal(0, seq * np.sqrt(1 - bb * bb), 5000)
    inc = np.diff(X, axis=0, prepend=np.zeros((1, 5000)))  # increments whose cumulative sum is X
    fit = ou_fit(inc)
    ok = fit["valid"]
    out["ou_b_true"], out["ou_b_median"] = round(bb, 4), round(float(np.median(fit["b"])), 4)
    out["ou_m_median"] = round(float(np.median(fit["m"][ok])), 4)
    out["ou_sigma_eq_median"] = round(float(np.median(fit["sigma_eq"][ok])), 4)
    out["ou_ok"] = bool(abs(out["ou_m_median"] - m) < 0.005 and abs(out["ou_sigma_eq_median"] / seq - 1) < 0.25)
    # (4) the rule on a given path (one stock), b always inside the filter
    path = [0.0, 1.3, 1.0, 0.8, 0.7, 0.0, -1.3, -0.6, -0.4, 2.0, 0.74, -2.0, -0.51, -0.49, np.nan, -1.3,
            1.3, -1.3, np.nan]
    expect = [0, -1, -1, -1, 0, 0, 1, 1, 0, -1, 0, 1, 1, 0, 0, 1, -1, 1, 0]   # flips both ways, closes on NaN
    state, got = np.zeros(1, int), []
    for s in path:
        valid = np.array([np.isfinite(s)])
        state = ou_step(state, np.array([s]), valid, valid)
        got.append(int(state[0]))
    out["rule_ok"] = got == expect
    # (5) simulated panel with OU residuals inside the filter
    Rs = simulated_panel(rng)
    first, last = cfg.RESID_WINDOW, len(Rs) - 3
    Ps = pass_one(Rs, first, last)
    days = np.arange(first, last + 1)
    Ws = target_weights(Ps, None, first, days, 6)
    acc = accounting({"ou": Ws["ou"]}, Ps, Rs, first, days)["ou"]
    out["sim_ou_gross_sharpe"] = round(perf(acc["gross"])["sharpe"], 2)
    out["sim_ou_ok"] = out["sim_ou_gross_sharpe"] > 1.0
    out["neutral_ok"] = acc["exposure"] < 1e-10
    out["by_position_ok"] = acc["by_pos_gap"] < 1e-12
    # (6) no future information, real panel, 40 stocks. MKL rounds differently for arrays with a different
    # memory layout (a copy of the same returns differs by ~1e-14), so the continuous outputs are compared
    # within 1e-9 (relative) and the positions exactly; a leak would move them by O(1): after t the returns
    # are an unrelated random walk with 2% daily volatility.
    dates, R, _, _ = trading_panel(real)
    cols = np.sort(rng.choice(R.shape[1], 40, replace=False))
    R = R[:, cols]
    first, t_end = cfg.RESID_WINDOW, cfg.RESID_WINDOW + 160
    ok, gap = True, 0.0
    for t in (first + 100, t_end):
        Rm = R.copy()
        Rm[t + 1:] = rng.normal(0, 0.02, Rm[t + 1:].shape)      # an unrelated random walk after t
        res = []
        for Rx in (R, Rm):
            P = pass_one(Rx, first, t)
            y = quintiles(np.nan_to_num(forward_residual(Rx, P, first)))
            model = fit_rank(P["feat"][:t - cfg.RESID_EMBARGO - first + 1].reshape(-1, len(FEATURES)),
                             y[:t - cfg.RESID_EMBARGO - first + 1].ravel(), R.shape[1], rounds=20)
            score = model.predict(P["feat"][t - first])
            W = target_weights(P, None, first, np.arange(first, t + 1), 4)
            res.append(dict(feat=P["feat"][t - first].astype(float), s=P["s"][t - first], score=score,
                            ou=W["ou"][-1], rev5=W["rev5"][-1], rev20=W["rev20"][-1]))
        a, b = res
        for k in ("feat", "s", "score"):
            ok &= np.array_equal(np.isnan(a[k]), np.isnan(b[k]))
            scale = np.maximum(np.nanmax(np.abs(a[k]), axis=0), 1e-300)     # per feature: its largest value
            gap = max(gap, float(np.nanmax(np.abs(a[k] - b[k]) / scale)))
        ok &= all(np.array_equal(a[k], b[k]) for k in ("ou", "rev5", "rev20"))
    out["no_future_max_rel_gap"] = float(f"{gap:.1e}")
    out["no_future_ok"] = bool(ok and gap < 1e-9)
    return out


# ---------------------------------------------------------------- trial
def trial(prices=None):
    """Times: the day state over 250 days, two LightGBM fits at the sizes of the
    first and of the last refit (features of real days tiled, random grades).
    Writes nothing."""
    dates, R, _, _ = trading_panel(prices)
    D, N = R.shape
    f0 = cfg.RESID_WINDOW
    T0 = f0 + cfg.RESID_TRAIN_DAYS + cfg.RESID_EMBARGO
    last = D - 3
    t = time.perf_counter()
    P = pass_one(R, f0, f0 + 249)
    per_day = (time.perf_counter() - t) / 250
    rng = np.random.default_rng(0)
    sizes = {"first": T0 - cfg.RESID_EMBARGO - f0 + 1, "last": last - cfg.RESID_EMBARGO - f0 + 1}
    fit_s = {}
    for k, nd in sizes.items():
        idx = np.arange(nd) % 250
        X = P["feat"][idx].reshape(-1, len(FEATURES))
        g = rng.integers(0, 5, len(X))
        t = time.perf_counter()
        fit_rank(X, g, N)
        fit_s[k] = time.perf_counter() - t
    refits = np.arange(T0, last + 1, cfg.RESID_REFIT)
    rows = refits - cfg.RESID_EMBARGO - f0 + 1
    slope = (fit_s["last"] - fit_s["first"]) / (sizes["last"] - sizes["first"])
    fits = float(np.sum(fit_s["first"] + slope * (rows - sizes["first"])))
    days = last - f0 + 1
    print(f"days {D} after dropping holidays, first feature day {dates[f0].date()}, T0 {dates[T0].date()}, "
          f"{len(refits)} refits")
    print(f"day state {1000 * per_day:.1f} ms -> {days * per_day / 60:.1f} min; LightGBM fit "
          f"{fit_s['first']:.0f} s ({sizes['first']} dates) to {fit_s['last']:.0f} s ({sizes['last']} dates) "
          f"-> {fits / 60:.0f} min; estimate per run {(days * per_day + fits) / 60 + 2:.0f} min")


# ---------------------------------------------------------------- the whole experiment
def main():
    """The comparison from T0; write results/exp32_residual_ltr.csv, exp32_daily.parquet and the resid_* macros."""
    t_start = time.perf_counter()
    numbers = Numbers()
    log = print
    dates, R, names, holidays = trading_panel()
    D, N = R.shape
    n_side = cfg.RESID_DECILE
    assert N == 345 and n_side == int(round(N / 10)), (N, n_side)
    f0 = cfg.RESID_WINDOW                                   # first day with 250 returns
    T0 = f0 + cfg.RESID_TRAIN_DAYS + cfg.RESID_EMBARGO      # training dates f0 .. T0 - 6: 757 >= 756
    last = D - 3                                            # last decision: traded at D - 2, earns D - 1
    log(f"{N} stocks, {D} trading days ({holidays} holidays dropped), {dates[0].date()} to {dates[-1].date()}; "
        f"first features {dates[f0].date()}, comparison from {dates[T0].date()}", flush=True)

    t = time.perf_counter()
    P = pass_one(R, f0, last, log)
    t_pass = time.perf_counter() - t
    y = forward_residual(R, P, f0)
    # Missing labels (the last days) set to 0 only so that the quintiles run; with the embargo no
    # training date has one
    grades = quintiles(np.where(np.isfinite(y), y, 0.0))
    n_label = int(np.isfinite(y).all(1).sum())
    log(f"residuals and features: {t_pass / 60:.1f} min; {n_label} days with labels", flush=True)

    t = time.perf_counter()
    scores, fits = ltr_scores(P, grades, f0, T0, last, log=log)
    t_ltr = time.perf_counter() - t
    log(f"model: {len(fits)} refits, {t_ltr / 60:.1f} min", flush=True)

    days = np.arange(T0, last + 1)
    W = target_weights(P, scores, f0, days, n_side)
    acc = accounting(W, P, R, f0, days)
    # The P&L of decision day t is dated t + 2 (traded at the close of t + 1)
    pnl_dates = dates[days + 2]
    years = pnl_dates.year

    # ---- performance tables
    masks = {"all": np.ones(len(days), bool), "pre": pnl_dates < cfg.RESID_SPLIT,
             "post": pnl_dates >= cfg.RESID_SPLIT, "from2010": pnl_dates >= cfg.RESID_FROM}
    rows, net = [], {}
    for k in STRATS:
        g, tr = acc[k]["gross"], acc[k]["traded"]
        # Net at c bp per side: c / 1e4 times the notional traded, charged on the P&L day
        for c in ("gross",) + cfg.RESID_COSTS:
            x = g if c == "gross" else g - c / 1e4 * tr
            if c == cfg.RESID_COST_MAIN:
                net[k] = x
            for per, mk in masks.items():
                rows.append(dict(part="summary", strategy=k, cost=str(c), period=per, **perf(x[mk], tr[mk])))
        for yr in np.unique(years):
            mk = years == yr
            x = g[mk] - cfg.RESID_COST_MAIN / 1e4 * tr[mk]
            rows.append(dict(part="year", strategy=k, cost=str(cfg.RESID_COST_MAIN), period=str(yr), **perf(x, tr[mk])))
    S = pd.DataFrame(rows)

    def sh(k, c=cfg.RESID_COST_MAIN, per="all"):
        """Annualised Sharpe of strategy k at cost c ("gross" or bp) over period per, from S."""
        r = S[(S.part == "summary") & (S.strategy == k) & (S.cost == str(c)) & (S.period == per)]
        return float(r.sharpe.iloc[0])

    # ---- Ledoit-Wolf, DSR, stopping rule, predictions
    tests = []
    for k in ("ou", "rev5", "rev20"):
        r = lw_sharpe_test(net["ltr"], net[k])
        tests.append(dict(part="lw", strategy=f"ltr_vs_{k}", diff=r["diff"] * np.sqrt(cfg.RESID_YEAR),
                          se=r["se"] * np.sqrt(cfg.RESID_YEAR), p=r["p"]))
    # DSR: the four variants are the trials, daily Sharpe ratios at 5 bp
    sr_d = {k: net[k].mean() / net[k].std(ddof=1) for k in STRATS}
    for k in STRATS:
        dsr, sr0 = deflated_sharpe(sr_d[k], np.array(list(sr_d.values())), len(net[k]),
                                   float(skew(net[k])), float(kurtosis(net[k], fisher=False)))
        tests.append(dict(part="dsr", strategy=k, sharpe=sr_d[k] * np.sqrt(cfg.RESID_YEAR),
                          sr0=sr0 * np.sqrt(cfg.RESID_YEAR), dsr=dsr,
                          skew=float(skew(net[k])), kurtosis=float(kurtosis(net[k], fisher=False))))
    # Stopping rule: Sharpe(ltr) > max(OU, rev5) + RESID_STOP_MARGIN and > RESID_STOP_MIN, net at 5 bp
    base = max(sh("ou"), sh("rev5"))
    passes = sh("ltr") > base + cfg.RESID_STOP_MARGIN and sh("ltr") > cfg.RESID_STOP_MIN
    margin = {per: sh("ltr", per=per) - max(sh("ou", per=per), sh("rev5", per=per)) for per in ("pre", "post")}
    preds = [
        dict(part="prediction", strategy="1_ou_from2010_le_0.3", value=sh("ou", per="from2010"),
             holds=sh("ou", per="from2010") <= 0.3),
        dict(part="prediction", strategy="2_rev5_between_0_0.5", value=sh("rev5"), holds=0 <= sh("rev5") <= 0.5),
        dict(part="prediction", strategy="3_model_passes_25_30pct", value=float(passes), holds=np.nan),
        dict(part="prediction", strategy="4_if_passes_stronger_before_2016", value=margin["pre"] - margin["post"],
             holds=(margin["pre"] > margin["post"]) if passes else np.nan),
    ]
    stop = dict(part="stop", strategy="ltr", value=sh("ltr"), threshold=max(base + cfg.RESID_STOP_MARGIN,
                                                                             cfg.RESID_STOP_MIN), holds=passes)
    checks = [dict(part="check", strategy=k, by_position_gap=acc[k]["by_pos_gap"], exposure=acc[k]["exposure"],
                   positions_long=float(np.mean(acc[k]["n_long"])), positions_short=float(np.mean(acc[k]["n_short"])))
              for k in STRATS]
    out = pd.concat([S, pd.DataFrame(tests), pd.DataFrame(preds), pd.DataFrame([stop]), pd.DataFrame(checks)],
                    ignore_index=True)
    path = cfg.RESULTS / "exp32_residual_ltr.csv"
    out.to_csv(path, index=False)
    daily = pd.concat([pd.DataFrame(dict(date=pnl_dates, strategy=k, gross=acc[k]["gross"], traded=acc[k]["traded"]))
                       for k in STRATS], ignore_index=True)
    daily.to_parquet(cfg.RESULTS / "exp32_daily.parquet", index=False)

    # ---- printout
    log("\nnet annualised Sharpe (gross | 2 / 5 / 10 bp), annual return and max drawdown at 5 bp (% of capital),"
        " mean daily turnover:")
    for k in STRATS:
        r5 = S[(S.part == "summary") & (S.strategy == k) & (S.cost == "5.0") & (S.period == "all")].iloc[0]
        log(f"  {k:<6} {sh(k, 'gross'):+.2f} | {sh(k, 2.0):+.2f} / {sh(k, 5.0):+.2f} / {sh(k, 10.0):+.2f}   "
            f"return {100 * r5.ann_return:+.1f}%  drawdown {100 * r5.max_dd:.1f}%  turnover {r5.turnover:.2f}")
    log("sub-periods, net at 5 bp: " + "; ".join(f"{k} {sh(k, per='pre'):+.2f} / {sh(k, per='post'):+.2f}"
                                                 for k in STRATS) + " (before 2016 / from 2016)")
    log("Ledoit-Wolf: " + "; ".join(f"{r['strategy']} diff {r['diff']:+.2f} p {r['p']:.3f}" for r in tests
                                    if r["part"] == "lw"))
    log("DSR: " + "; ".join(f"{r['strategy']} {r['dsr']:.3f}" for r in tests if r["part"] == "dsr"))
    log(f"stopping rule: model {sh('ltr'):+.2f} vs max(OU, rev5) + 0.3 = {base + 0.3:+.2f} and 0.5 -> "
        f"{'CONTINUE' if passes else 'STOP'}")
    for p in preds:
        log(f"  prediction {p['strategy']}: {p['value']:+.3f} -> {p['holds']}")
    log("checks: " + "; ".join(f"{c['strategy']} by-position gap {c['by_position_gap']:.1e}, exposure "
                               f"{c['exposure']:.1e}, long/short {c['positions_long']:.1f}/{c['positions_short']:.1f}"
                               for c in checks))

    # ---- macros
    numbers.set("resid_stocks", N, 0).set("resid_holidays", holidays, 0).set("resid_days", len(days), 0)
    numbers.set("resid_start", str(dates[T0].date())).set("resid_end", str(pnl_dates[-1].date()))
    numbers.set("resid_refits", len(fits), 0).set("resid_side", n_side, 0)
    for k in STRATS:
        tag = TAGS[k]
        for c in ("gross",) + cfg.RESID_COSTS:
            ct = "gross" if c == "gross" else COST_TAGS[c]
            for per in PERIODS:
                sfx = "" if per == "all" else f"_{per}"
                numbers.set(f"resid_{tag}_{ct}_sharpe{sfx}", sh(k, c, per), 2)
            r = S[(S.part == "summary") & (S.strategy == k) & (S.cost == str(c)) & (S.period == "all")].iloc[0]
            numbers.set(f"resid_{tag}_{ct}_return", 100 * r.ann_return, 1)
            numbers.set(f"resid_{tag}_{ct}_drawdown", 100 * r.max_dd, 1)
        numbers.set(f"resid_{tag}_five_sharpe_fromten", sh(k, per="from2010"), 2)
        numbers.set(f"resid_{tag}_turnover", float(np.mean(acc[k]["traded"])), 2)
        numbers.set(f"resid_{tag}_long", float(np.mean(acc[k]["n_long"])), 1)
        numbers.set(f"resid_{tag}_short", float(np.mean(acc[k]["n_short"])), 1)
    for r in tests:
        if r["part"] == "lw":
            tag = TAGS[r["strategy"].split("_vs_")[1]]
            numbers.set(f"resid_ltr_vs_{tag}_p", p_value(r["p"])).set(f"resid_ltr_vs_{tag}_diff", r["diff"], 2)
        else:
            numbers.set(f"resid_{TAGS[r['strategy']]}_dsr", r["dsr"], 3)
    numbers.set("resid_stop_threshold", stop["threshold"], 2).set("resid_stop", "passes" if passes else "fails")
    numbers.write()
    log(f"\n{path.name} md5 {hashlib.md5(path.read_bytes()).hexdigest()}")
    log(f"times: residuals {t_pass / 60:.1f} min, model {t_ltr / 60:.1f} min, total "
        f"{(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="self_test and timing only; writes nothing")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    a = ap.parse_args()
    if a.self_test:
        print(self_test())
    elif a.trial:
        print("self_test:", self_test())
        trial()
    else:
        main()
