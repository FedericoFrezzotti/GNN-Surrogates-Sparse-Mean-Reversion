"""Pairs trading as in Gatev, Goetzmann and Rouwenhorst (2006), with a filter
learned on the divergences that do not converge (meta-labeling, Lopez de Prado
2018) and leg weights from each stock's distance from the market.
Preregistered in results/exp35_preregistration.md (committed alone before any
computation on the real data).

Data: the whole sheet of the Bloomberg file (503 series, not the 345 complete
ones), US holidays dropped. One cohort a month: formation = the 12 calendar
months before, trading = that month and the next 5. A stock enters a cohort if
it has a price on every formation and trading day and no stretch of 10 or more
consecutive zero returns in that window. Formation: prices normalised to 1 on
the first formation day, the 50 pairs with the smallest sum of squared
differences, the standard deviation of their spread. Trading: prices
normalised to 1 at the close of the last formation day; open one dollar long
the lower and one dollar short the higher when |spread| > 2 formation standard
deviations, close when the prices cross or on the last trading day; buy and
hold in between. Timing (b), primary: executed at the close of the day after
the signal; (a), diagnostic: at the close of the signal. Costs per side on the
notional traded.

Variants: 1 base; 2-4 base with one formation filter (crossings of the mean
above the median of the 50 pairs; return correlation above the median;
Engle-Granger at 5%); 5 base with a LightGBM filter at each opening (probability
that the trade ends with a profit after 2 bp, three-barrier label, monthly
walk-forward refits on labels resolved at least 5 days before; enter if above
the training share of profitable labels); 6 base with leg weights proportional
to each leg's 20-day cumulative factor residual (each leg 25-75% of the pair's
gross 2, the difference on the equally weighted portfolio of the cohort's
stocks); 7 = 5 + 6, the primary; 8 random pairs, same rule. Also reported,
outside the rule: variant 5 with a logistic regression. Returns on committed
capital (primary) and fully invested.
"""
import sys, pathlib, time, argparse, hashlib, importlib.util, math, pickle, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import lightgbm as lgb
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from statsmodels.tsa.stattools import coint

import config as cfg
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """The module experiments/<name>.py, executed and returned."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP33 = _load("exp33_gpz_replication")       # factor_day, residual_pass, risk_free, perf
EXP32 = EXP33.EXP32                          # lw_sharpe_test
YEAR = EXP33.YEAR
TIMINGS = {"a": 0, "b": 1}                   # execution lag in trading days after the signal
# Timing names for the LaTeX macros (letters only)
T_TAGS = {"a": "now", "b": "next"}
# The 8 variants in the preregistration's order: 1 base, 2-4 formation filters, 5 learned filter, 6 leg weights,
# 7 = 5 + 6 (the primary), 8 random pairs
VARIANTS = ("base", "crossings", "correlation", "coint", "learned", "weights", "both", "random")
SIMPLE = ("base", "crossings", "correlation", "coint")      # variants 1-4, the comparison of the rule
SPEC = {                                     # pair set, leg weights, which openings are taken
    "base": ("top", "base", "all"), "crossings": ("top", "base", "crossings"),
    "correlation": ("top", "base", "correlation"), "coint": ("top", "base", "coint"),
    "learned": ("top", "base", "learned"), "weights": ("top", "tilt", "all"), "both": ("top", "tilt", "learned"),
    "random": ("random", "base", "all"),
    "logit": ("top", "base", "logit"),       # outside the 8: variant 5 with the logistic regression
}
# The formation filters of variants 2-4
PAIR_FILTERS = ("crossings", "correlation", "coint")
# Cost levels (bp per side) and annual borrowing fees spelt in letters for the macros
COST_TAGS = {0.0: "zero", 1.0: "one", 2.0: "two", 5.0: "five"}
BORROW_TAGS = {0.005: "borrowlow", 0.025: "borrowhigh"}
# The 11 features of the filter, all known at the close of the signal day
FEATURES = ("distance", "correlation", "crossings", "phi", "dickey_fuller", "entry_sd", "days_diverging",
            "resid_short", "resid_long", "market_vol", "days_left")


# ---------------------------------------------------------------- data
def raw_panel(path=None):
    """The whole sheet of the Bloomberg file (prices, not logs), the US holidays
    dropped: a day on which every price present on it and on the day before is
    unchanged (the file repeats the previous close). Returns dates, P (days,
    stocks; NaN before a stock's first price), names, holidays."""
    with open(path or cfg.PRICES_PKL, "rb") as fh:
        px = pickle.load(fh)[cfg.UNIVERSE]
    # A holiday: at least one stock priced on the day and the day before, and every such price unchanged (exp32's
    # rule, with the missing prices left out)
    d = np.diff(px.values, axis=0)
    seen = np.isfinite(d)
    holiday = np.r_[False, seen.any(1) & np.where(seen, d == 0, True).all(1)]
    px = px.loc[~holiday]
    v = px.values.astype(float)
    assert (v[np.isfinite(v)] > 0).all()
    return px.index, v, list(px.columns), int(holiday.sum())


def simple_returns(P):
    """R[t] = P[t] / P[t - 1] - 1, NaN on day 0 and where a price is missing."""
    R = np.full(P.shape, np.nan)
    R[1:] = P[1:] / P[:-1] - 1
    return R


def make_cohorts(dates, form=None, trade=None):
    """One cohort per calendar month: formation = the trading days of the
    `form` months before its first trading month, trading = that month and the
    next trade - 1, cut at the end of the data. The last month of the data is
    taken as incomplete: a cohort whose trading period reaches it keeps its
    positions open at the last day (complete = False). Returns the cohorts and
    the first day of every month of the data."""
    form = form or cfg.PAIRSML_FORM_MONTHS
    trade = trade or cfg.PAIRSML_TRADE_MONTHS
    # First and last trading day of every calendar month of the data
    code = dates.year * 12 + dates.month
    _, first = np.unique(np.asarray(code), return_index=True)
    last = np.r_[first[1:] - 1, len(dates) - 1]
    out = []
    # Cohort of month i: formation f0 .. t0 - 1 (months i - form .. i - 1), trading t0 .. T (months i .. j)
    for i in range(form, len(first)):
        j = min(i + trade - 1, len(first) - 1)
        out.append(dict(k=len(out), month=str(dates[first[i]].to_period("M")), month_index=i, f0=int(first[i - form]),
                        t0=int(first[i]), T=int(last[j]), complete=i + trade - 1 < len(first) - 1))
    return out, first


def eligible(P, f0, T, stale=None):
    """Stocks (column indices) with a price on every day f0..T and no stretch of
    `stale` or more consecutive zero returns in that window (chapter 2's rule,
    on the trading days, holidays dropped)."""
    stale = stale or cfg.STALE_RUN
    W = P[f0:T + 1]
    ok = np.isfinite(W).all(0)
    z = np.diff(W[:, ok], axis=0) == 0
    # run: the current stretch of zero returns of each stock; best: its longest stretch
    run, best = np.zeros(z.shape[1], int), np.zeros(z.shape[1], int)
    for row in z:
        run = (run + 1) * row
        np.maximum(best, run, out=best)
    return np.flatnonzero(ok)[best < stale]


# ---------------------------------------------------------------- residuals and market volatility
def residuals(X, log=None):
    """exp33's residual_pass on a panel with missing values (stocks listed
    later): every day t, PCA (exp33.factor_day: correlation of days t-252..t-1,
    5 eigenportfolios v / sd) on the stocks with a return on each of those days;
    loadings by OLS without intercept on the factor returns of days t-60..t-1
    for every stock with a return on each of them and on t; eps_t = X_t -
    beta F_t, out of sample. On a complete panel it is exp33's residual_pass."""
    cd, bd, k = cfg.REPL_CORR_DAYS, cfg.REPL_BETA_DAYS, cfg.REPL_FACTORS
    D, N = X.shape
    fin = np.isfinite(X)
    cs = np.vstack([np.zeros((1, N), int), np.cumsum(fin, axis=0)])   # cs[t] = finite days before t
    eps = np.full((D, N), np.nan)
    t_start = time.perf_counter()
    for t in range(cd + 1, D):
        # u: stocks with a return on each of the cd days before t (the PCA); v: stocks with a return on each of
        # the bd days before t and on t (loadings and residual)
        u = cs[t] - cs[t - cd] == cd
        v = (cs[t] - cs[t - bd] == bd) & fin[t]
        if u.sum() <= k or not v.any():
            continue
        # Factors from the u stocks only; their returns F on the beta window, and on day t for the residual
        Q, _ = EXP33.factor_day(X[t - cd:t][:, u], X[t - bd:t][:, u], k)
        F = X[t - bd:t][:, u] @ Q
        beta = np.linalg.lstsq(F, X[t - bd:t][:, v], rcond=None)[0].T
        eps[t, v] = X[t, v] - beta @ (Q.T @ X[t, u])
        if log and (t - cd) % 1000 == 0:
            log(f"  residuals: {t - cd} days ({time.perf_counter() - t_start:.0f} s)", flush=True)
    return eps


def trailing_sum(x, w):
    """Sum of rows t-w+1..t at row t (NaN if any is missing or t < w - 1)."""
    out = np.full(x.shape, np.nan)
    out[w - 1:] = sliding_window_view(x, w, axis=0).sum(-1)
    return out


def market_vol(R, w=None):
    """Standard deviation (ddof 1) of the last w daily returns of the equally
    weighted portfolio of the stocks with a return that day."""
    w = w or cfg.PAIRSML_VOL_DAYS
    # The equally weighted return of each day (NaN on a day without returns, day 0)
    has = np.isfinite(R).any(1)
    m = np.full(len(R), np.nan)
    m[has] = np.nanmean(R[has], axis=1)
    out = np.full(len(R), np.nan)
    out[w - 1:] = sliding_window_view(m, w).std(-1, ddof=1)
    return out


# ---------------------------------------------------------------- formation
def top_pairs(X, top):
    """The `top` pairs (i < j, column positions of X) with the smallest sum of
    squared differences of the normalised prices X (days, stocks); ties by
    position. Candidates from the Gram matrix, ranked on the direct sums."""
    n = X.shape[1]
    # SSD_ij = |X_i|^2 + |X_j|^2 - 2 X_i' X_j for all pairs at once; rounding can reorder close pairs, so the
    # 4 x top best are ranked again on the direct sums (ties by their position in the pair order)
    sq = (X * X).sum(0)
    S = sq[:, None] + sq[None, :] - 2 * (X.T @ X)
    a, b = np.triu_indices(n, 1)
    cand = np.argsort(S[a, b], kind="stable")[:min(4 * top, len(a))]
    a, b = a[cand], b[cand]
    ssd = ((X[:, a] - X[:, b]) ** 2).sum(0)
    o = np.lexsort((cand, ssd))[:top]
    return a[o], b[o]


def formation_stats(X, Rf, a, b, coint_test=True):
    """Formation statistics of the spread x = X_a - X_b of each pair
    (normalised prices of the formation days): sum of squared differences,
    standard deviation (ddof 1), crossings of its mean, correlation of the daily
    returns Rf, AR(1) coefficient phi and Dickey-Fuller statistic (OLS of
    x_t = c + phi x_{t-1}, t-statistic of phi - 1, no lags), Engle-Granger
    p-value (statsmodels coint, X_a on X_b with a constant, lags by AIC)."""
    x = X[:, a] - X[:, b]
    # Side of the spread against its formation mean: a crossing is a change of side between consecutive days
    d = np.sign(x - x.mean(0))
    ra, rb = Rf[:, a] - Rf[:, a].mean(0), Rf[:, b] - Rf[:, b].mean(0)
    # AR(1) with a constant by OLS on the demeaned pairs (x_{t-1}, x_t); se of phi with n - 2 degrees of freedom
    x0, x1 = x[:-1], x[1:]
    c0 = x0 - x0.mean(0)
    phi = (c0 * (x1 - x1.mean(0))).sum(0) / (c0 * c0).sum(0)
    e = x1 - x1.mean(0) - phi * c0
    se = np.sqrt((e * e).sum(0) / (len(x0) - 2) / (c0 * c0).sum(0))
    if coint_test:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = np.array([coint(X[:, i], X[:, j], trend="c")[1] for i, j in zip(a, b)])
    else:
        p = np.full(len(a), np.nan)
    return dict(distance=(x * x).sum(0), sd=x.std(0, ddof=1), crossings=((d[1:] * d[:-1]) < 0).sum(0).astype(float),
                correlation=(ra * rb).sum(0) / np.sqrt((ra * ra).sum(0) * (rb * rb).sum(0)),
                phi=phi, dickey_fuller=(phi - 1) / se, coint_p=p)


# ---------------------------------------------------------------- trading rule
def signal_path(s, sd, leak=False):
    """Positions decided at the close of each trading day (rows) for each pair
    (columns) from the spread s and the formation standard deviation sd:
    flat -> -1 (short the first stock, long the second) if s > 2 sd, +1 if
    s < -2 sd; -1 -> flat once s <= 0, +1 -> flat once s >= 0 (the prices
    cross); a position closed on a day may be replaced the same day by the
    opposite one. leak=True (self_test only): day t decided on the spread of t + 1."""
    if leak:
        s = np.vstack([s[1:], s[-1:]])
    up = cfg.PAIRSML_OPEN_SD * sd
    sig = np.zeros(s.shape, np.int8)
    state = np.zeros(s.shape[1], np.int8)
    # Each close: first the open positions whose spread has crossed zero are closed, then every flat pair (also one
    # just closed) opens if its spread is beyond the band
    for t in range(len(s)):
        state = state.copy()
        state[((state == -1) & (s[t] <= 0)) | ((state == 1) & (s[t] >= 0))] = 0
        flat = state == 0
        state[flat & (s[t] > up)] = -1
        state[flat & (s[t] < -up)] = 1
        sig[t] = state
    return sig


def runs(H, null=0):
    """Maximal runs of equal values different from `null` in each column of H
    (days, columns): rows (column, first row, row after the last, value),
    ordered by column then first row."""
    n = len(H)
    out = []
    for j in range(H.shape[1]):
        h = H[:, j]
        # The first row of every run of equal values; a run stops where the next one starts
        cut = np.flatnonzero(np.r_[True, h[1:] != h[:-1]])
        stop = np.r_[cut[1:], n]
        keep = h[cut] != null
        out.append(np.column_stack([np.full(keep.sum(), j), cut[keep], stop[keep], h[cut][keep]]))
    return np.vstack(out).astype(np.int64) if out else np.empty((0, 4), np.int64)


def holdings_ids(ids_sig, lag, complete):
    """Event held at the close of each day: the event signalled `lag` days
    before; nothing at the close of the last day of a complete trading period
    (closed at the end of the last trading day, Gatev et al. 2006, sec. 2.2)."""
    H = np.full(ids_sig.shape, -1, np.int64)
    H[lag:] = ids_sig[:len(ids_sig) - lag]
    if complete:
        H[-1] = -1
    return H


def leg_shares(res_long, res_short, lo=None):
    """Variants 6-7: share of the pair's gross capital (2) on the long leg,
    |res_long| / (|res_long| + |res_short|) clipped to [lo, 1 - lo]; 1/2 if a
    residual is missing or both are zero."""
    lo = cfg.PAIRSML_LEG_MIN if lo is None else lo
    tot = np.abs(res_long) + np.abs(res_short)
    with np.errstate(invalid="ignore", divide="ignore"):
        sh = np.abs(res_long) / tot
    return np.where(np.isfinite(sh) & (tot > 0), np.clip(sh, lo, 1 - lo), 0.5)


def trade_cells(Pp, Pu, o, c, lg, sg, aL, aS, m):
    """One trade bought at the close of period day o and sold at the close of
    c (c = len(Pp): still open at the end of the data): aL dollars long the
    stock lg, aS short sg, m on the equally weighted portfolio of the columns
    of Pu (long if m > 0), each held buy and hold (Gatev et al. 2006, eq. 2-3).
    Returns the period days o+1..end, the P&L of each, the value of the short
    positions held into each, the notional traded at the open and at the close
    (NaN if still open)."""
    end = min(c, len(Pp) - 1)
    # Value of one dollar of each leg since the open (buy and hold); the P&L of a day is the change in value of
    # the long minus that of the short; the notional at the close is the current value of each component
    L = Pp[o:end + 1, lg] / Pp[o, lg]
    S = Pp[o:end + 1, sg] / Pp[o, sg]
    pnl = aL * np.diff(L) - aS * np.diff(S)
    short = aS * S[:-1]
    close = aL * L[-1] + aS * S[-1]
    # Market leg: |m| dollars spread equally over the stocks at the open, each held: value = mean price ratio
    if m != 0:
        M = (Pu[o:end + 1] / Pu[o]).mean(1)
        pnl = pnl + m * np.diff(M)
        if m < 0:
            short = short - m * M[:-1]
        close += abs(m) * M[-1]
    return np.arange(o + 1, end + 1), pnl, short, aL + aS + abs(m), close if c < len(Pp) else np.nan


# ---------------------------------------------------------------- one cohort
def cohort_pass(c, P, cols, C20, mvol, top, rand, leak=False, coint_test=True, event0=0):
    """Formation, signals, events and trades of one cohort. `rand` are the
    random pairs (positions in cols). Events are the openings of the top pairs
    (runs of the signal path), with their features, leg weights and three-barrier
    label (timing b, one dollar a leg, net of PAIRSML_COST_MAIN: 1 if positive).
    Trades: every pair set x weighting x timing. Returns pairs, events, trades,
    cells (period-day P&L of each trade) and the signal paths."""
    f0, t0, T, complete, k = c["f0"], c["t0"], c["T"], c["complete"], c["k"]
    n = T - t0 + 1
    # Formation: prices normalised to 1 on the first formation day, and the daily returns of the formation days
    X = P[f0:t0][:, cols] / P[f0, cols]
    Rf = P[f0 + 1:t0][:, cols] / P[f0:t0 - 1][:, cols] - 1
    a, b = top_pairs(X, top)
    st = formation_stats(X, Rf, a, b, coint_test)
    # The two pair sets, each with the sd of its own formation spread
    sets = {"top": (a, b, st["sd"]), "random": (rand[0], rand[1], (X[:, rand[0]] - X[:, rand[1]]).std(0, ddof=1))}
    Y = P[t0 - 1:T + 1][:, cols]                          # row 0: the close of the last formation day
    Y = Y / Y[0]
    Pp = P[t0:T + 1][:, cols]                             # also the cohort's universe of the market leg
    pairs = pd.DataFrame(dict(cohort=k, pair=np.arange(top), a=cols[a], b=cols[b], **st))
    # Filters of variants 2-4: above the median of the cohort's top pairs; Engle-Granger p below PAIRSML_COINT_P
    for f, col in (("crossings", "crossings"), ("correlation", "correlation")):
        pairs[f"pass_{f}"] = pairs[col] > pairs[col].median()
    pairs["pass_coint"] = pairs.coint_p < cfg.PAIRSML_COINT_P
    events, trades, cells, sigs = [], [], [], {}
    cost = cfg.PAIRSML_COST_MAIN / 1e4
    for name, (ia, ib, sd) in sets.items():
        # Trading spread of each pair (rows: trading days, from t0)
        s = Y[1:, ia] - Y[1:, ib]
        sig = signal_path(s, sd, leak)
        sigs[name] = sig
        ev = runs(sig)                                    # (pair, first day, day after, side)
        # ids[t, p]: the event signalled on day t for pair p (-1 if flat)
        ids = np.full(sig.shape, -1, np.int64)
        for e, (p, u0, u1, _) in enumerate(ev):
            ids[u0:u1, p] = e
        # legs of each event: side -1 shorts the first stock of the pair, side +1 buys it
        side = ev[:, 3]
        lg = np.where(side == 1, ia[ev[:, 0]], ib[ev[:, 0]])
        sg = np.where(side == 1, ib[ev[:, 0]], ia[ev[:, 0]])
        t_sig = t0 + ev[:, 1]
        if name == "top":
            # sfull: the spread with a row 0 for the close of the last formation day, where it is 0 by construction
            sfull = np.vstack([np.zeros((1, s.shape[1])), s])
            rows = []
            for e, (p, u0, u1, v) in enumerate(ev):
                # Days diverging: since the spread was last zero or on the other side
                ent = s[u0, p]
                sg_now = np.sign(sfull[u0 + 1, p])
                r = u0
                while np.sign(sfull[r, p]) == sg_now:     # the last day the spread was not on this side
                    r -= 1
                path = s[u0 + 1:u1, p]                    # signal days before the crossing
                # Stop (label only): the first of those days on which the spread reaches STOP_MULT x its value at
                # the signal, on the same side
                hit = np.flatnonzero(path * np.sign(ent) >= cfg.PAIRSML_STOP_MULT * abs(ent))
                stop = u0 + 1 + hit[0] if len(hit) else -1
                # three barriers, executed one day after their signal (timing b); end of the period
                # o: the opening, at the close of the day after the signal; x: the exit, the first barrier
                o = u0 + 1
                cand = [x + 1 for x in (u1 if u1 < n else -1, stop) if x >= 0]
                # A complete period ends at its last day (no label if the opening would fall on it); a period cut
                # by the end of the data gives a label only if the exit is inside the data
                if complete:
                    x = min(cand + [n - 1])
                    resolved = o < n - 1
                else:
                    x = min(cand) if cand else n
                    resolved = o <= n - 1 and x <= n - 1
                # One dollar a leg from o to x; costs on the 2 dollars at the open and the legs' value at the exit
                if resolved:
                    gl, gs = Pp[x, lg[e]] / Pp[o, lg[e]], Pp[x, sg[e]] / Pp[o, sg[e]]
                    lab_pnl = (gl - 1) - (gs - 1) - cost * (2 + gl + gs)
                else:
                    lab_pnl = np.nan
                rows.append(dict(event=event0 + e, cohort=k, pair=p, side=v, t_sig=t0 + u0,
                                 cross=t0 + u1 if u1 < n else -1, stop=t0 + stop if stop >= 0 else -1,
                                 t1=t0 + x if resolved else -1, label_pnl=lab_pnl,
                                 label=float(lab_pnl > 0) if resolved else np.nan,
                                 entry_sd=abs(ent) / sd[p], days_diverging=float(u0 + 1 - r), days_left=float(n - 1 - u0)))
            E = pd.DataFrame(rows, columns=["event", "cohort", "pair", "side", "t_sig", "cross", "stop", "t1",
                                            "label_pnl", "label", "entry_sd", "days_diverging", "days_left"])
            # The pair's formation statistics, then the legs' 20-day residuals and the market volatility at the
            # close of the signal day; the leg shares of variants 6-7 from those residuals
            for f in ("distance", "correlation", "crossings", "phi", "dickey_fuller"):
                E[f] = st[f][ev[:, 0]] if len(ev) else []
            E["resid_short"] = C20[t_sig, cols[sg]] if len(ev) else []
            E["resid_long"] = C20[t_sig, cols[lg]] if len(ev) else []
            E["market_vol"] = mvol[t_sig] if len(ev) else []
            E["share_long"] = leg_shares(E.resid_long.values, E.resid_short.values)
            events.append(E)
            # Dollars long and short of each event: base one and one; tilt a_L = 2 s_L, a_S = 2 - a_L
            weightings = {"base": (np.ones(len(ev)), np.ones(len(ev))),
                          "tilt": (2 * E.share_long.values, 2 - 2 * E.share_long.values)}
        else:
            weightings = {"base": (np.ones(len(ev)), np.ones(len(ev)))}
        for tm, lag in TIMINGS.items():
            tr = runs(holdings_ids(ids, lag, complete), null=-1)   # (pair, open day, close day, event)
            for wname, (aLs, aSs) in weightings.items():
                for p, o, cc, e in tr:
                    aL, aS = aLs[e], aSs[e]
                    # The market leg m = a_S - a_L on all the cohort's stocks makes long = short in every pair
                    days, pnl, short, op, cl = trade_cells(Pp, Pp, o, cc, lg[e], sg[e], aL, aS, aS - aL)
                    # Converged: the signal ended inside the period and the trade closed on its execution day
                    conv = bool(ev[e, 2] < n and ev[e, 2] + lag == cc)
                    trades.append((name, wname, tm, k, p, event0 + e if name == "top" else -1, t0 + o,
                                   t0 + cc if cc < n else -1, cols[lg[e]], cols[sg[e]], aL, aS, aS - aL, op, cl,
                                   pnl.sum(), conv))
                    cells.append((t0 + days, pnl, short))
    pairs_r = pd.DataFrame(dict(cohort=k, pair=np.arange(len(rand[0])), a=cols[rand[0]], b=cols[rand[1]]))
    return pairs, pairs_r, events[0], trades, cells, sigs


# ---------------------------------------------------------------- all cohorts
def build(dates, P, R_ex, top=None, universes=None, leak=False, coint_test=True, cohorts=None, eps=None, log=None,
          seed=None):
    """Everything that does not depend on the filter: cohorts and their stocks,
    residuals, market volatility, and for every cohort the pairs, signals,
    events and trades. universes fixes the stocks of each cohort (self_test);
    cohorts and eps (residuals given) only for the trial; seed of the random
    pairs (default PAIRSML_SEED; exp36 passes its own)."""
    top = top or cfg.PAIRSML_TOP
    seed = cfg.PAIRSML_SEED if seed is None else seed
    R = simple_returns(P)
    allc, first = make_cohorts(dates)
    cohorts = allc if cohorts is None else cohorts
    t = time.perf_counter()
    # Residuals of the excess returns and their 20-day sums (features, leg weights); market volatility of the
    # simple returns
    eps = residuals(R_ex, log) if eps is None else eps
    C20 = trailing_sum(eps, cfg.PAIRSML_RESID_DAYS)
    mvol = market_vol(R)
    t_res = time.perf_counter() - t
    t = time.perf_counter()
    unis, P_, PR_, E_, TR_, CE_, SIG = {}, [], [], [], [], [], {}
    n_ev = 0
    for c in cohorts:
        cols = universes[c["k"]] if universes is not None else eligible(P, c["f0"], c["T"])
        unis[c["k"]] = cols
        N = len(cols)
        # Random pairs of variant 8: a generator of their own per cohort, (seed, 8, cohort)
        rng = np.random.default_rng([seed, 8, c["k"]])
        iu = np.triu_indices(N, 1)
        pick = rng.choice(len(iu[0]), top, replace=False)
        pr, pr_r, ev, tr, ce, sig = cohort_pass(c, P, cols, C20, mvol, top, (iu[0][pick], iu[1][pick]),
                                                leak, coint_test, n_ev)
        # Event ids run over all cohorts
        n_ev += len(ev)
        P_.append(pr), PR_.append(pr_r), E_.append(ev), TR_.extend(tr), CE_.extend(ce)
        for name, s in sig.items():
            SIG[(c["k"], name)] = s
        if log and (c["k"] + 1) % 50 == 0:
            log(f"  cohorts: {c['k'] + 1}/{len(cohorts)} ({time.perf_counter() - t:.0f} s)", flush=True)
    TR = pd.DataFrame(TR_, columns=["set", "weighting", "timing", "cohort", "pair", "event", "o", "c", "long", "short",
                                    "a_long", "a_short", "market", "open_notional", "close_notional", "gross",
                                    "converged"])
    # One cell per trade and day held: the trade's row in TR, the day, its P&L and the value of its short positions
    lens = np.array([len(x[0]) for x in CE_], np.int64)
    cells = dict(trade=np.repeat(np.arange(len(CE_)), lens), day=np.concatenate([x[0] for x in CE_]),
                 pnl=np.concatenate([x[1] for x in CE_]), short=np.concatenate([x[2] for x in CE_]))
    EV = pd.concat(E_, ignore_index=True)
    # The month of each signal: the monthly refit that scores the event
    month = np.searchsorted(first, EV.t_sig.values, side="right") - 1
    EV["month_index"] = month
    return dict(dates=dates, P=P, R=R, cohorts=cohorts, first=first, universes=unis, pairs=pd.concat(P_, ignore_index=True),
                pairs_random=pd.concat(PR_, ignore_index=True), events=EV, trades=TR, cells=cells, sig=SIG, eps=eps,
                C20=C20, mvol=mvol, times=dict(residuals=t_res, cohorts=time.perf_counter() - t))


# ---------------------------------------------------------------- the learned filter
def fit_lgbm(X, y, rounds=None):
    """LightGBM with the fixed PAIRSML_LGBM parameters (no tuning) on features X and labels y, `rounds` boosting
    rounds (default PAIRSML_ROUNDS). Returns the booster."""
    ds = lgb.Dataset(X, label=y, free_raw_data=True)
    return lgb.train(cfg.PAIRSML_LGBM, ds, num_boost_round=rounds or cfg.PAIRSML_ROUNDS)


def fit_logit(X, y):
    """Logistic regression (L2, C = PAIRSML_LOGIT_C) on the features imputed with
    the training medians and standardised with the training means and sds.
    Returns a function of the features giving the probabilities."""
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Z = np.where(np.isfinite(X), X, med)
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    m = LogisticRegression(C=cfg.PAIRSML_LOGIT_C, max_iter=5000).fit((Z - mu) / sd, y)
    return lambda W: m.predict_proba((np.where(np.isfinite(W), W, med) - mu) / sd)[:, 1]


def walk_forward(EV, first, min_train=None, features=FEATURES, rounds=None, log=None):
    """Monthly refits on the first trading day R of each month: training = the
    events with a resolved label and t1 <= R - PAIRSML_EMBARGO; LightGBM and the
    logistic regression fitted on the features; the events whose signal falls in
    that month scored; threshold = the share of profitable labels in the training
    set. The first month with min_train or more training labels (M) starts the
    evaluation; nothing is fitted before it. Returns per-event probabilities and
    thresholds (NaN where not scored), M and one record per refit."""
    min_train = min_train or cfg.PAIRSML_MIN_TRAIN
    t1, lab = EV.t1.values, EV.label.values
    F = EV[list(features)].values.astype(float)
    month = EV.month_index.values
    # Resolved labels available at the refit of every month (unresolved events have t1 = -1)
    n_train = np.array([int(((t1 >= 0) & (t1 <= R - cfg.PAIRSML_EMBARGO)).sum()) for R in first])
    M = int(np.flatnonzero(n_train >= min_train)[0])
    out = {k: np.full(len(EV), np.nan) for k in ("p_lgbm", "p_logit", "thr")}
    recs = []
    # Refit of month i: trained only on events resolved by first[i] - embargo, of any cohort; it scores the
    # openings signalled in month i, whose features are known at their signal close
    for i in range(M, len(first)):
        score = np.flatnonzero(month == i)
        if not len(score):
            continue
        tr = (t1 >= 0) & (t1 <= first[i] - cfg.PAIRSML_EMBARGO)
        y = lab[tr]
        model = fit_lgbm(F[tr], y, rounds)
        logit = fit_logit(F[tr], y)
        out["p_lgbm"][score] = model.predict(F[score])
        out["p_logit"][score] = logit(F[score])
        out["thr"][score] = y.mean()
        # Share of the total gain of each feature in this refit
        gain = model.feature_importance("gain")
        recs.append(dict(month_index=i, refit_day=int(first[i]), n_train=int(tr.sum()), base_rate=float(y.mean()),
                         n_scored=len(score), accepted_lgbm=float(np.mean(out["p_lgbm"][score] > y.mean())),
                         accepted_logit=float(np.mean(out["p_logit"][score] > y.mean())),
                         **{f"gain_{f}": g / max(gain.sum(), 1e-300) for f, g in zip(features, gain)}))
        if log and len(recs) % 50 == 0:
            log(f"  refits: {len(recs)} (month {i}, {int(tr.sum())} labels)", flush=True)
    return out, M, pd.DataFrame(recs), n_train


def acceptance(B, wf):
    """Which openings each variant takes (by event id): all; the pair filters of
    the formation; LightGBM or logistic probability above the training share."""
    EV, PR = B["events"], B["pairs"].set_index(["cohort", "pair"])
    idx = pd.MultiIndex.from_arrays([EV.cohort, EV.pair])
    acc = {"all": np.ones(len(EV), bool)}
    for f in PAIR_FILTERS:
        acc[f] = PR[f"pass_{f}"].reindex(idx).values.astype(bool)
    # An event never scored (NaN probability) compares False: not taken
    with np.errstate(invalid="ignore"):
        acc["learned"] = wf["p_lgbm"] > wf["thr"]
        acc["logit"] = wf["p_logit"] > wf["thr"]
    return acc


# ---------------------------------------------------------------- daily series of a variant
def variant_series(B, acc, variant, timing, eval_cohorts):
    """Daily P&L of a variant on all days, its notional traded, value of the
    short positions, committed capital (pairs the variant may trade, summed over
    the evaluation cohorts active that day) and fully invested capital (pairs of
    those cohorts that opened at least once in their trading period, Gatev et al.
    2006, sec. 2.3), and the trades taken."""
    st, wt, flt = SPEC[variant]
    TR, cells = B["trades"], B["cells"]
    D = len(B["dates"])
    # The variant's trades: its pair set, weighting and timing in the evaluated cohorts; on the top pairs only the
    # openings its filter takes (a skipped opening leaves the pair flat until the base position would close)
    sel = ((TR.set == st) & (TR.weighting == wt) & (TR.timing == timing) & TR.cohort.isin(eval_cohorts)).values
    if st == "top":
        ev = TR.event.values
        sel &= np.where(ev >= 0, acc[flt][np.maximum(ev, 0)], False)
    # Daily P&L and short value summed over the cells of those trades
    cm = sel[cells["trade"]]
    pnl = np.bincount(cells["day"][cm], cells["pnl"][cm], minlength=D)
    short = np.bincount(cells["day"][cm], cells["short"][cm], minlength=D)
    T = TR[sel]
    # Notional traded on the open day and on the close day; a trade still open at the end of the data pays no close
    closed = T.c.values >= 0
    notional = (np.bincount(T.o.values, T.open_notional.values, minlength=D)
                + np.bincount(T.c.values[closed], T.close_notional.values[closed], minlength=D))
    # Capital by difference arrays: + on a cohort's first trading day, - the day after its last, then cumulated
    cap, inv = np.zeros(D + 1), np.zeros(D + 1)
    PR = B["pairs"]
    traded = T.groupby("cohort").pair.nunique()
    for c in B["cohorts"]:
        if c["k"] not in eval_cohorts:
            continue
        if st == "top" and flt in PAIR_FILTERS:
            n = int(PR[(PR.cohort == c["k"])][f"pass_{flt}"].sum())
        else:
            n = int((PR.cohort == c["k"]).sum()) if st == "top" else int((B["pairs_random"].cohort == c["k"]).sum())
        cap[c["t0"]] += n
        cap[c["T"] + 1] -= n
        m = int(traded.get(c["k"], 0))
        inv[c["t0"]] += m
        inv[c["T"] + 1] -= m
    return dict(pnl=pnl, short=short, notional=notional, cap=np.cumsum(cap)[:D], inv=np.cumsum(inv)[:D], trades=T)


def returns_on(s, base, days):
    """Gross return, turnover and short side per unit of capital on the days `days`
    (0 where the capital is 0)."""
    cap = s[base][days]
    f = lambda x: np.divide(x[days], cap, out=np.zeros(len(days)), where=cap > 0)
    return dict(gross=f(s["pnl"]), turnover=f(s["notional"]), short=f(s["short"]))


def net(r, c_bp, fee=0.0):
    """Net daily returns: gross - c_bp bp per side x turnover - fee (annual) / 252 x short side."""
    return r["gross"] - c_bp / 1e4 * r["turnover"] - fee / YEAR * r["short"]


def trade_stats(T, cost=None):
    """Closed trades: number, mean days held, share closed at the end of the period
    (not converged), share with a profit net of `cost` bp per side, mean market leg
    relative to the pair's gross capital 2."""
    cost = cfg.PAIRSML_COST_MAIN if cost is None else cost
    # Closed trades only; each pays its cost on the notional at the open and at the close
    T = T[T.c >= 0]
    netp = T.gross - cost / 1e4 * (T.open_notional + T.close_notional)
    return dict(trades=len(T), duration=float((T.c - T.o).mean()), nonconverged=float(1 - T.converged.mean()),
                profitable=float((netp > 0).mean()), market_leg=float((T.market.abs() / 2).mean()))


# ---------------------------------------------------------------- checks
def check_by_day(B, cohort_ids=None):
    """The daily P&L recomputed trade by trade with values updated day by day
    (each leg, and each stock of the market leg: V_t = V_{t-1} (1 + r_t), P&L
    of the day = sum V_{t-1} r_t), summed with a plain loop, against the
    vectorised one (price ratios, bincount), for every pair set, weighting and
    timing. Returns the largest absolute gap."""
    TR, cells, R = B["trades"], B["cells"], B["R"]
    D = len(R)
    ends = {c["k"]: c["T"] for c in B["cohorts"]}
    keep = TR.cohort.isin(set(B["universes"]) if cohort_ids is None else set(cohort_ids))
    gap = 0.0
    for _, T in TR[keep].groupby(["set", "weighting", "timing"]):
        loop = np.zeros(D)
        # Values at the open: a_long, a_short, and |m| / n in each of the n stocks of the market leg (side sign m);
        # the days after the open up to the close, or to the end of the cohort if still open
        for tr in T.itertuples():
            VL, VS = tr.a_long, tr.a_short
            U = B["universes"][tr.cohort]
            VM = np.full(len(U), abs(tr.market) / len(U))
            for t in range(tr.o + 1, (tr.c if tr.c >= 0 else ends[tr.cohort]) + 1):
                x = VL * R[t, tr.long] - VS * R[t, tr.short]
                VL, VS = VL * (1 + R[t, tr.long]), VS * (1 + R[t, tr.short])
                if tr.market != 0:
                    rm = R[t, U]
                    x += np.sign(tr.market) * (VM * rm).sum()
                    VM = VM * (1 + rm)
                loop[t] += x
        m = np.isin(cells["trade"], T.index.values)
        gap = max(gap, float(np.max(np.abs(loop - np.bincount(cells["day"][m], cells["pnl"][m], minlength=D)))))
    return gap


def simulated(rng, n_pairs=20, n_noise=20, half_lives=(5.0,), years=8, sd=0.03, vol=0.015):
    """Prices on business days from 2010: n_pairs pairs whose log prices share
    a random walk plus an OU deviation of each stock (half-life in days drawn
    from half_lives, stationary sd `sd`), then n_noise independent random walks.
    Returns dates, prices and the half-life of each stock (inf for the walks)."""
    from scipy.signal import lfilter
    dates = pd.bdate_range("2010-01-01", periods=252 * years)
    D = len(dates)
    logp, hl = [], []
    # Each pair: a common random walk f and, for each of its two stocks, an AR(1) deviation y_t = b y_{t-1} + e_t
    # started from its stationary distribution
    for _ in range(n_pairs):
        f = np.cumsum(rng.normal(0, vol, D))
        h = float(rng.choice(half_lives))
        b = 0.5 ** (1 / h)
        for _ in range(2):
            e = rng.normal(0, sd * math.sqrt(1 - b * b), D)
            e[0] = rng.normal(0, sd)
            logp.append(f + lfilter([1.0], [1.0, -b], e))
            hl.append(h)
    for _ in range(n_noise):
        logp.append(np.cumsum(rng.normal(0, vol, D)))
        hl.append(np.inf)
    return dates, 100 * np.exp(np.column_stack(logp)), np.array(hl)


def sim_run(dates, P, top, min_train, log=None):
    """build + walk_forward on a synthetic panel (no risk-free)."""
    B = build(dates, P, simple_returns(P), top=top, log=log)
    wf, M, _, _ = walk_forward(B["events"], B["first"], min_train=min_train)
    return B, wf, M


def sharpe_of(B, wf, M, variant="base", timing="b"):
    """Gross Sharpe (committed capital) of a variant from the first month M, the
    number of days and the trades."""
    # As in analyze: the cohorts that start from month M, the days from its first trading day
    eval_c = {c["k"] for c in B["cohorts"] if c["month_index"] >= M}
    s = variant_series(B, acceptance(B, wf), variant, timing, eval_c)
    days = np.arange(B["first"][M], len(B["dates"]))
    r = returns_on(s, "cap", days)["gross"]
    return EXP33.perf(r)["sharpe"], len(r), s["trades"]


def no_future(rng, t_day="2008-06-16"):
    """Real panel up to mid-2009, 60 random stocks of the 503, 10 pairs a cohort:
    the prices after day t multiplied by an unrelated random walk (3% a day),
    the stocks of each cohort fixed. Every decision at t must be unchanged:
    signal paths up to t of every cohort and pair set; the events signalled up
    to t (features, leg shares, the filter's probabilities and thresholds, within
    1e-9 relative); the labels resolved by t. Then a deliberate one-day leak
    (day t decided on the spread of t + 1), which must be seen."""
    dates, P, _, _ = raw_panel()
    end = int(np.searchsorted(dates, pd.Timestamp("2009-07-01")))
    cols = np.sort(rng.choice(P.shape[1], 60, replace=False))
    d, Pd = dates[:end], P[:end][:, cols]
    rf = EXP33.risk_free(dates)[:end]
    t = int(np.searchsorted(d, pd.Timestamp(t_day)))
    # The same panel up to day t, a different one from t + 1
    Pm = Pd.copy()
    Pm[t + 1:] *= np.exp(np.cumsum(rng.normal(0, 0.03, Pm[t + 1:].shape), axis=0))

    def run(Px, leak, unis=None):
        """build on the prices Px (10 pairs a cohort, stocks fixed by unis if given) and, without the leak, the
        walk-forward filter (30 training labels to start)."""
        B = build(d, Px, simple_returns(Px) - rf[:, None], top=10, universes=unis, leak=leak)
        return B, (None if leak else walk_forward(B["events"], B["first"], min_train=30)[0])

    def sig_changes(A, Bm):
        """Number of positions decided up to day t that differ between two builds, over the cohorts started by
        t and both pair sets."""
        diff = 0
        for (k, name), s in A["sig"].items():
            c0 = A["cohorts"][k]["t0"]
            if c0 <= t:
                diff += int((s[:t - c0 + 1] != Bm["sig"][(k, name)][:t - c0 + 1]).sum())
        return diff

    # The stocks of each cohort fixed to those of the original panel: eligibility looks at the whole trading
    # period (the declared look-ahead of the universe), which is not under test here
    A, wa = run(Pd, False)
    Bm, wb = run(Pm, False, A["universes"])
    out = {"sig_changes": sig_changes(A, Bm)}
    # The events signalled up to t matched by (cohort, pair, signal day): all must be found in both builds
    ea, eb = A["events"].assign(**wa), Bm["events"].assign(**wb)
    m = ea[ea.t_sig <= t].merge(eb[eb.t_sig <= t], on=["cohort", "pair", "t_sig"], how="outer",
                                suffixes=("_a", "_b"), indicator=True)
    out["events_up_to_t"] = len(m)
    out["events_unmatched"] = int((m._merge != "both").sum())
    # Largest relative gap of every feature, leg share, probability and threshold; NaN must be NaN in both
    gap = 0.0
    for f in (*FEATURES, "share_long", "p_lgbm", "p_logit", "thr"):
        x, y = m[f"{f}_a"].values.astype(float), m[f"{f}_b"].values.astype(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            gap = np.inf
            continue
        ok = np.isfinite(x)
        if ok.any():
            gap = max(gap, float(np.max(np.abs(x[ok] - y[ok]) / np.maximum(np.abs(x[ok]), 1e-12))))
    out["scored_up_to_t"] = int(np.isfinite(m["p_lgbm_a"]).sum())
    # The labels resolved by t: same resolution day and same label
    res = m[(m.t1_a >= 0) & (m.t1_a <= t)]
    out["labels_resolved_by_t"] = len(res)
    labels_ok = bool((res.t1_a == res.t1_b).all() and (res.label_a == res.label_b).all())
    out["no_future_max_rel_gap"] = float(f"{gap:.1e}")
    out["no_future_ok"] = bool(out["sig_changes"] == 0 and out["events_unmatched"] == 0 and gap < 1e-9
                               and labels_ok and out["scored_up_to_t"] > 0)
    # The leak: day t decided on the spread of t + 1, so the decisions up to t must now differ
    La, _ = run(Pd, True, A["universes"])
    Lb, _ = run(Pm, True, A["universes"])
    out["leak_sig_changes"] = sig_changes(La, Lb)
    out["leak_seen"] = out["leak_sig_changes"] > 0
    return out


def self_test(seed=0, real=True):
    """(1) Cointegrated synthetic pairs: the base strategy gains (gross Sharpe > 1,
    timings b and a); random walks: within 2 standard errors of zero. (2) No
    look-ahead on the real panel, and a deliberate one-day leak that must be
    seen (real=False skips it). (3) The filter on pure-noise features does not
    raise the share of profitable trades (one-sided, 2 standard errors) and its
    AUC is not above 0.5 + 2 null standard deviations; reported: the AUC with
    the real features and with the true half-life as a feature. (4) P&L
    recomputed trade by trade equals the vectorised one (1e-12). (5) The
    residuals equal exp33's residual_pass on a complete panel (1e-12)."""
    rng = np.random.default_rng([cfg.PAIRSML_SEED, seed])
    out = {}
    # (1), (4), (5): cointegrated pairs (half-life 5 days) plus random walks
    dates, P, _ = simulated(rng)
    B, wf, M = sim_run(dates, P, top=20, min_train=200)
    for tm in TIMINGS:
        out[f"coint_sharpe_{tm}"] = round(sharpe_of(B, wf, M, timing=tm)[0], 2)
    out["coint_ok"] = all(out[f"coint_sharpe_{tm}"] > 1.0 for tm in TIMINGS)
    out["pnl_gap"] = check_by_day(B)
    out["pnl_ok"] = out["pnl_gap"] < 1e-12
    # (5) the synthetic panel is complete: the two residual passes must agree, NaN where NaN
    R = simple_returns(P)
    mine, ref = residuals(R), EXP33.residual_pass(R, EXP33.Spec())[2]
    same = np.array_equal(np.isnan(mine), np.isnan(ref))
    out["residual_gap"] = float(np.nanmax(np.abs(mine - ref))) if same else np.inf
    out["residual_ok"] = out["residual_gap"] < 1e-12
    # (1) random walks
    dates, P, _ = simulated(rng, n_pairs=0, n_noise=40)
    B, wf, M = sim_run(dates, P, top=20, min_train=200)
    sh, T, _ = sharpe_of(B, wf, M)
    # i.i.d. standard error of the Sharpe ratio, sqrt(252 / T) sqrt(1 + SR^2 / 2) with SR annualised (as in exp33)
    se = math.sqrt(YEAR / T) * math.sqrt(1 + sh * sh / 2)
    out["rw_sharpe_b"], out["rw_two_se"] = round(sh, 2), round(2 * se, 2)
    out["rw_ok"] = abs(sh) <= 2 * se
    # (3) half-lives of 3 and 300 days, so that some divergences do not converge
    dates, P, hl = simulated(rng, n_pairs=30, n_noise=0, half_lives=(3.0, 300.0))
    B, wf, M = sim_run(dates, P, top=20, min_train=200)
    EV = B["events"]
    # Noise features; planted: the same noise with the log half-life of the pair's first stock (plus noise) in
    # place of phi
    noise = rng.normal(size=(len(EV), len(FEATURES)))
    first_stock = B["pairs"].set_index(["cohort", "pair"]).a.reindex(pd.MultiIndex.from_arrays([EV.cohort, EV.pair]))
    planted = noise.copy()
    planted[:, FEATURES.index("phi")] = np.log(hl[first_stock.values]) + rng.normal(0, 0.5, len(EV))
    eval_c = {c["k"] for c in B["cohorts"] if c["month_index"] >= M}
    # The filter refitted on each feature set (the labels and M do not change); AUC on the evaluated labels
    for name, feats in (("real", None), ("noise", noise), ("planted", planted)):
        if feats is not None:
            EV[list(FEATURES)] = feats
            wf, M2, _, _ = walk_forward(EV, B["first"], min_train=200)
            assert M2 == M
        sel = EV.cohort.isin(eval_c).values & EV.label.notna().values
        y, p = EV.label.values[sel], wf["p_lgbm"][sel]
        out[f"{name}_auc"] = round(float(roc_auc_score(y, p)), 3)
        if name == "noise":
            acc = acceptance(B, wf)
            base = trade_stats(variant_series(B, acc, "base", "b", eval_c)["trades"])
            filt = trade_stats(variant_series(B, acc, "learned", "b", eval_c)["trades"])
            q, n1, n0 = base["profitable"], int(y.sum()), int((1 - y).sum())
            # se of the share in a random subset of the base trades minus the base share; null sd of the AUC
            # sqrt((n1 + n0 + 1) / (12 n1 n0))
            se_q = math.sqrt(q * (1 - q) * max(1 / filt["trades"] - 1 / base["trades"], 0.0))
            out["noise_profitable_gain"] = round(filt["profitable"] - q, 4)
            out["noise_two_se"] = round(2 * se_q, 4)
            out["noise_auc_bound"] = round(0.5 + 2 * math.sqrt((n1 + n0 + 1) / (12 * n1 * n0)), 3)
            out["noise_ok"] = bool(filt["profitable"] - q <= 2 * se_q and out["noise_auc"] <= out["noise_auc_bound"])
    # (2) no look-ahead on the real panel
    if real:
        out.update(no_future(rng))
    out["all_ok"] = bool(all(v for k, v in out.items() if k.endswith("_ok") or k == "leak_seen"))
    return out


# ---------------------------------------------------------------- analysis
def analyze(B, wf, M, fits, n_train, holidays, numbers, log, times, write=True):
    """Tables of the 8 variants (and the logistic filter) from the first month M
    to the end of the data, on the cohorts that start from M: both timings, both
    capital measures, the cost curve, borrowing fees, sub-periods and years;
    trade statistics; the filter's out-of-sample AUC and rejections; the rule,
    Ledoit-Wolf tests, predictions, outputs and macros."""
    dates, D, first = B["dates"], len(B["dates"]), B["first"]
    # The evaluation: the cohorts that start trading from month M, the days from the first trading day of M
    eval_c = {c["k"] for c in B["cohorts"] if c["month_index"] >= M}
    d0 = int(first[M])
    days = np.arange(d0, D)
    acc = acceptance(B, wf)
    ev_dates = dates[days]
    years = ev_dates.year
    split = pd.Timestamp(cfg.PAIRSML_SPLIT)
    masks = {"all": np.ones(len(days), bool), "pre": ev_dates < split, "post": ev_dates >= split}
    # (label, bp per side, annual borrowing fee): the cost curve, then 2 bp with each fee
    costs = ([(str(c), c, 0.0) for c in cfg.PAIRSML_COSTS]
             + [(f"2+borrow{f}", cfg.PAIRSML_COST_MAIN, f) for f in cfg.PAIRSML_BORROW])
    S = {(v, tm): variant_series(B, acc, v, tm, eval_c) for v in SPEC for tm in TIMINGS}
    rows, yrows, daily, tstats = [], [], [], {}
    # One row per variant, timing, capital measure, cost and sub-period; years and daily series on committed capital
    for (v, tm), s in S.items():
        ts = tstats[(v, tm)] = trade_stats(s["trades"])
        for cap, base in (("committed", "cap"), ("invested", "inv")):
            r = returns_on(s, base, days)
            to = float(r["turnover"].mean())
            for lab, c, fee in costs:
                x = net(r, c, fee)
                for per, mk in masks.items():
                    rows.append(dict(variant=v, timing=tm, capital=cap, cost=lab, period=per, **EXP33.perf(x[mk]),
                                     turnover=to, breakeven_bp=r["gross"].mean() / to * 1e4 if to > 0 else np.nan, **ts))
            if cap == "committed":
                for yr in np.unique(years):
                    mk = years == yr
                    yrows.append(dict(variant=v, timing=tm, year=int(yr), sharpe_gross=EXP33.perf(r["gross"][mk])["sharpe"],
                                      sharpe_net_two=EXP33.perf(net(r, cfg.PAIRSML_COST_MAIN)[mk])["sharpe"]))
                daily.append(pd.DataFrame(dict(date=ev_dates, variant=v, timing=tm, gross=r["gross"],
                                               turnover=r["turnover"], short=r["short"], capital=s["cap"][days],
                                               invested=s["inv"][days])))
    T = pd.DataFrame(rows)
    Y = pd.DataFrame(yrows)

    def stat(v, tm="b", cost=None, period="all", capital="committed", col="sharpe"):
        """A column of the summary; by default the rule's measure: timing b, 2 bp, whole period, committed."""
        cost = cfg.PAIRSML_COST_MAIN if cost is None else cost
        r = T[(T.variant == v) & (T.timing == tm) & (T.cost == str(cost)) & (T.period == period) & (T.capital == capital)]
        return float(r[col].iloc[0])

    # ---- the filter out of sample: the openings of the evaluated cohorts
    EV = B["events"]
    sel = EV.cohort.isin(eval_c).values
    assert np.isfinite(wf["p_lgbm"][sel]).all() and np.isfinite(wf["p_logit"][sel]).all()
    lab = sel & EV.label.notna().values
    auc = {k: float(roc_auc_score(EV.label.values[lab], wf[f"p_{k}"][lab])) for k in ("lgbm", "logit")}
    rej = {"lgbm": float(1 - acc["learned"][sel].mean()), "logit": float(1 - acc["logit"][sel].mean())}

    # ---- rule, Ledoit-Wolf, predictions
    # Variant 7 against the best of variants 1-4 on the same measure; rb: the net daily returns of a variant at
    # 2 bp, timing b, committed capital (the series of the Ledoit-Wolf tests)
    best = max(SIMPLE, key=lambda v: stat(v))
    s7 = stat("both")
    success = s7 >= cfg.PAIRSML_MIN_SHARPE and s7 - stat(best) >= cfg.PAIRSML_MARGIN
    rb = lambda v: net(returns_on(S[(v, "b")], "cap", days), cfg.PAIRSML_COST_MAIN)
    lw = []
    for tag, other in (("best", best), ("random", "random")):
        t_ = EXP32.lw_sharpe_test(rb("both"), rb(other))
        lw.append(dict(part="lw", item=f"both_vs_{other}", tag=tag, value=t_["diff"] * math.sqrt(YEAR),
                       se=t_["se"] * math.sqrt(YEAR), p=t_["p"]))
    # Share of trades profitable at 2 bp, variant 5 minus variant 1 (timing b)
    gain = tstats[("learned", "b")]["profitable"] - tstats[("base", "b")]["profitable"]
    preds = [
        dict(part="prediction", item="base_net_two_b_-0.3_0.3", value=stat("base"), holds=-0.3 <= stat("base") <= 0.3),
        dict(part="prediction", item="base_pre2017_above_post", value=stat("base", period="pre") - stat("base", period="post"),
             holds=stat("base", period="pre") > stat("base", period="post")),
        dict(part="prediction", item="learned_profitable_gain_2_6pts", value=gain, holds=0.02 <= gain <= 0.06),
        dict(part="prediction", item="auc_lgbm_0.52_0.60", value=auc["lgbm"], holds=0.52 <= auc["lgbm"] <= 0.60),
        dict(part="prediction", item="weights_minus_base_within_0.2", value=stat("weights") - stat("base"),
             holds=abs(stat("weights") - stat("base")) <= 0.2),
        dict(part="prediction", item="p_success_10_15pct", value=float(success), holds=np.nan),
    ]
    rule = [dict(part="rule", item="both_net_two_ge_0.5", value=s7, holds=s7 >= cfg.PAIRSML_MIN_SHARPE),
            dict(part="rule", item=f"both_minus_{best}_ge_0.3", value=s7 - stat(best),
                 holds=s7 - stat(best) >= cfg.PAIRSML_MARGIN),
            dict(part="rule", item="success", value=float(success), holds=success)]
    filt = [dict(part="filter", item="auc_lgbm", value=auc["lgbm"]), dict(part="filter", item="auc_logit", value=auc["logit"]),
            dict(part="filter", item="rejected_lgbm", value=rej["lgbm"]), dict(part="filter", item="rejected_logit", value=rej["logit"]),
            dict(part="filter", item="openings_evaluated", value=float(sel.sum())),
            dict(part="filter", item="labels_evaluated", value=float(lab.sum())),
            dict(part="filter", item="label_profitable_share", value=float(EV.label.values[lab].mean())),
            dict(part="filter", item="train_labels_first_month", value=float(n_train[M])),
            dict(part="filter", item="refits", value=float(len(fits)))]
    checks = [dict(part="check", item="pnl_trade_by_trade_max_gap", value=times["pnl_gap"])]
    RU = pd.DataFrame(rule + lw + preds + filt + checks)

    # One row per cohort: its dates, stocks, pairs passing each formation filter and openings of the top pairs
    PR = B["pairs"]
    CO = pd.DataFrame([dict(cohort=c["k"], month=c["month"], formation_start=str(dates[c["f0"]].date()),
                            trading_start=str(dates[c["t0"]].date()), trading_end=str(dates[c["T"]].date()),
                            complete=c["complete"], evaluated=c["k"] in eval_c, stocks=len(B["universes"][c["k"]]))
                       for c in B["cohorts"]])
    CO = CO.merge(PR.groupby("cohort")[[f"pass_{f}" for f in PAIR_FILTERS]].sum().reset_index(), on="cohort")
    CO = CO.merge(EV.groupby("cohort").size().rename("openings").reset_index(), on="cohort", how="left").fillna({"openings": 0})
    FI = fits.assign(refit_date=[str(dates[d].date()) for d in fits.refit_day])
    if write:
        T.to_csv(cfg.RESULTS / "exp35_summary.csv", index=False)
        Y.to_csv(cfg.RESULTS / "exp35_years.csv", index=False)
        RU.to_csv(cfg.RESULTS / "exp35_rules.csv", index=False)
        CO.to_csv(cfg.RESULTS / "exp35_cohorts.csv", index=False)
        FI.to_csv(cfg.RESULTS / "exp35_fits.csv", index=False)
        B["trades"].to_parquet(cfg.RESULTS / "exp35_trades.parquet", index=False)
        EV.assign(**wf, take_lgbm=acc["learned"], take_logit=acc["logit"]).to_parquet(
            cfg.RESULTS / "exp35_events.parquet", index=False)
        pd.concat(daily, ignore_index=True).to_parquet(cfg.RESULTS / "exp35_daily.parquet", index=False)

    # ---- printout
    st = CO[CO.evaluated].stocks
    log(f"\nevaluation {dates[d0].date()} .. {dates[-1].date()} ({len(days)} days), {len(eval_c)} cohorts from "
        f"{B['cohorts'][min(eval_c)]['month']}; stocks per cohort {st.min()} - {int(st.median())} - {st.max()} "
        f"(first cohort of the data: {CO.stocks.iloc[0]}); {int(n_train[M])} training labels at the first refit")
    log("Sharpe on committed capital, gross / net 2 bp, timing (a) and (b); invested at 2 bp (b); trades (b): number, "
        "days, not converged, profitable at 2 bp")
    for v in SPEC:
        ts = tstats[(v, "b")]
        log(f"  {v:<12} (a) {stat(v, 'a', 0.0):+.2f} / {stat(v, 'a'):+.2f}  (b) {stat(v, 'b', 0.0):+.2f} / {stat(v):+.2f}"
            f"  inv {stat(v, capital='invested'):+.2f}  pre/post {stat(v, period='pre'):+.2f} / {stat(v, period='post'):+.2f}"
            f"  turnover {stat(v, col='turnover'):.3f}, break-even {stat(v, col='breakeven_bp'):.1f} bp | "
            f"{ts['trades']} trades, {ts['duration']:.1f} d, {100 * ts['nonconverged']:.1f}% not conv., "
            f"{100 * ts['profitable']:.1f}% profitable")
    log("cost curve (b, committed): " + "; ".join(
        f"{v} " + "/".join(f"{stat(v, cost=c):+.2f}" for c in cfg.PAIRSML_COSTS) for v in VARIANTS))
    log(f"borrowing 0.5% / 2.5% a year (b, 2 bp): " + "; ".join(
        f"{v} {stat(v, cost=f'2+borrow{cfg.PAIRSML_BORROW[0]}'):+.2f}/{stat(v, cost=f'2+borrow{cfg.PAIRSML_BORROW[1]}'):+.2f}"
        for v in VARIANTS))
    log(f"filter: AUC LightGBM {auc['lgbm']:.3f}, logistic {auc['logit']:.3f}; rejected {100 * rej['lgbm']:.1f}% / "
        f"{100 * rej['logit']:.1f}%; market leg {100 * tstats[('weights', 'b')]['market_leg']:.1f}% of the pair's capital")
    log(f"rule: variant 7 {s7:+.2f} (>= 0.5: {s7 >= 0.5}); best of 1-4 {best} {stat(best):+.2f}; difference "
        f"{s7 - stat(best):+.2f} (>= 0.3) -> {'SUCCESS' if success else 'FAILURE'}")
    log("Ledoit-Wolf (b, 2 bp): " + "; ".join(f"{r['item']} {r['value']:+.2f} p {r['p']:.3f}" for r in lw))
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.3f} -> {p['holds']}")
    log(f"check: P&L trade by trade vs vectorised {times['pnl_gap']:.1e}")

    # ---- macros
    numbers.set("pairsml_series", B["P"].shape[1], 0).set("pairsml_holidays", holidays, 0)
    numbers.set("pairsml_stocks_min", int(st.min()), 0).set("pairsml_stocks_median", int(st.median()), 0)
    numbers.set("pairsml_stocks_max", int(st.max()), 0).set("pairsml_stocks_first", int(CO.stocks.iloc[0]), 0)
    numbers.set("pairsml_eval_start", str(dates[d0].date())).set("pairsml_eval_end", str(dates[-1].date()))
    numbers.set("pairsml_eval_days", len(days), 0).set("pairsml_cohorts", len(eval_c), 0)
    numbers.set("pairsml_train_start", int(n_train[M]), 0).set("pairsml_refits", len(fits), 0)
    numbers.set("pairsml_openings", int(sel.sum()), 0)
    for v in SPEC:
        for tm in TIMINGS:
            key = f"pairsml_{v}_{T_TAGS[tm]}"
            for c in cfg.PAIRSML_COSTS:
                numbers.set(f"{key}_{COST_TAGS[c]}", stat(v, tm, c), 2)
            numbers.set(f"{key}_invested", stat(v, tm, capital="invested"), 2)
        key = f"pairsml_{v}_next"
        numbers.set(f"{key}_two_pre", stat(v, period="pre"), 2).set(f"{key}_two_post", stat(v, period="post"), 2)
        for f, tag in BORROW_TAGS.items():
            numbers.set(f"{key}_{tag}", stat(v, cost=f"2+borrow{f}"), 2)
        numbers.set(f"{key}_gross_mu", 100 * stat(v, cost=0.0, col="mu"), 1)
        numbers.set(f"{key}_mu", 100 * stat(v, col="mu"), 1).set(f"{key}_sigma", 100 * stat(v, col="sigma"), 1)
        numbers.set(f"{key}_turnover", stat(v, col="turnover"), 3).set(f"{key}_breakeven", stat(v, col="breakeven_bp"), 1)
        ts = tstats[(v, "b")]
        numbers.set(f"{key}_trades", ts["trades"], 0).set(f"{key}_duration", ts["duration"], 1)
        numbers.set(f"{key}_nonconverged", 100 * ts["nonconverged"], 1).set(f"{key}_profitable", 100 * ts["profitable"], 1)
    numbers.set("pairsml_weights_market", 100 * tstats[("weights", "b")]["market_leg"], 1)
    numbers.set("pairsml_both_market", 100 * tstats[("both", "b")]["market_leg"], 1)
    numbers.set("pairsml_auc_lgbm", auc["lgbm"], 3).set("pairsml_auc_logit", auc["logit"], 3)
    numbers.set("pairsml_rejected_lgbm", 100 * rej["lgbm"], 1).set("pairsml_rejected_logit", 100 * rej["logit"], 1)
    numbers.set("pairsml_learned_gain", 100 * gain, 1)
    numbers.set("pairsml_best_simple", best).set("pairsml_rule_diff", s7 - stat(best), 2)
    numbers.set("pairsml_success", "yes" if success else "no")
    for r in lw:
        numbers.set(f"pairsml_lw_{r['tag']}_diff", r["value"], 2).set(f"pairsml_lw_{r['tag']}_p", p_value(r["p"]))
    if write:
        numbers.write()
        md5 = hashlib.md5(b"".join((cfg.RESULTS / f).read_bytes() for f in (
            "exp35_summary.csv", "exp35_years.csv", "exp35_rules.csv", "exp35_cohorts.csv", "exp35_fits.csv"))).hexdigest()
        log(f"\nCSV md5 {md5}")
    log(f"times: residuals {times['residuals'] / 60:.1f} min, cohorts {times['cohorts'] / 60:.1f} min, filter "
        f"{times['filter'] / 60:.1f} min, check {times['check'] / 60:.1f} min, total "
        f"{(time.perf_counter() - times['start']) / 60:.1f} min")


# ---------------------------------------------------------------- trial
def trial():
    """Times on the real panel: eligibility of every cohort, the residual pass on
    1,000 days, 6 cohorts spread over the sample (formation with the Engle-Granger
    tests, signals, events, trades; residuals replaced by zeros), the trade-by-
    trade check of those cohorts, one LightGBM and one logistic fit on 20,000
    random rows; the estimate of a full run. Writes nothing."""
    dates, P, names, holidays = raw_panel()
    R_ex = simple_returns(P) - EXP33.risk_free(dates)[:, None]
    D = len(dates)
    cohorts, first = make_cohorts(dates)
    t = time.perf_counter()
    sizes = [len(eligible(P, c["f0"], c["T"])) for c in cohorts]
    t_el = time.perf_counter() - t
    t = time.perf_counter()
    # The residual pass timed on its first 1,000 days and scaled to the whole panel
    residuals(R_ex[:cfg.REPL_CORR_DAYS + 1 + 1000])
    t_res = (time.perf_counter() - t) * (D - cfg.REPL_CORR_DAYS - 1) / 1000
    # 6 cohorts evenly spread; their times scaled to all cohorts
    pick = [cohorts[i] for i in np.linspace(0, len(cohorts) - 1, 6).astype(int)]
    t = time.perf_counter()
    B = build(dates, P, R_ex, cohorts=pick, eps=np.zeros_like(R_ex))
    t_coh = B["times"]["cohorts"] / len(pick) * len(cohorts)
    t = time.perf_counter()
    check_by_day(B)
    t_chk = (time.perf_counter() - t) / len(pick) * len(cohorts)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20_000, len(FEATURES))), rng.integers(0, 2, 20_000).astype(float)
    t = time.perf_counter()
    fit_lgbm(X, y)
    fit_logit(X, y)
    # Refits counted as the months of the data less the 12 of the first formation and 12 more
    n_months = len(first) - cfg.PAIRSML_FORM_MONTHS - 12
    t_fit = (time.perf_counter() - t) * n_months
    print(f"{P.shape[1]} series, {D} trading days {dates[0].date()} to {dates[-1].date()} ({holidays} holidays "
          f"dropped); {len(cohorts)} cohorts from {cohorts[0]['month']} to {cohorts[-1]['month']}, stocks per cohort "
          f"{min(sizes)} - {int(np.median(sizes))} - {max(sizes)}; openings in the 6 cohorts timed: {len(B['events'])}")
    print(f"eligibility {t_el:.0f} s; residuals {t_res / 60:.1f} min; cohorts {t_coh / 60:.1f} min; trade-by-trade "
          f"check {t_chk / 60:.1f} min; {n_months} refits (upper bound, 20,000 rows each) {t_fit / 60:.1f} min")
    print(f"estimate per run: {(t_el + t_res + t_coh + t_chk + t_fit) / 3600:.2f} h")


# ---------------------------------------------------------------- the whole experiment
def main():
    """The whole experiment: the raw panel and its excess returns, build, the walk-forward filter, the trade-by-
    trade check on all trades, then analyze (results/exp35_* and the Pairsml macros)."""
    t_start = time.perf_counter()
    numbers, log = Numbers(), print
    dates, P, names, holidays = raw_panel()
    # Excess returns over DGS1MO of the previous day (exp33's risk_free): residuals only; trading uses prices
    R_ex = simple_returns(P) - EXP33.risk_free(dates)[:, None]
    log(f"{P.shape[1]} series, {len(dates)} trading days {dates[0].date()} to {dates[-1].date()} "
        f"({holidays} holidays dropped)", flush=True)
    B = build(dates, P, R_ex, log=log)
    log(f"residuals {B['times']['residuals'] / 60:.1f} min, cohorts {B['times']['cohorts'] / 60:.1f} min: "
        f"{len(B['cohorts'])} cohorts, {len(B['events'])} openings of the top pairs, {len(B['trades'])} trades", flush=True)
    t = time.perf_counter()
    wf, M, fits, n_train = walk_forward(B["events"], B["first"], log=log)
    t_wf = time.perf_counter() - t
    log(f"filter: first month {dates[B['first'][M]].to_period('M')} ({int(n_train[M])} labels), {len(fits)} refits, "
        f"{t_wf / 60:.1f} min", flush=True)
    t = time.perf_counter()
    gap = check_by_day(B)
    t_chk = time.perf_counter() - t
    analyze(B, wf, M, fits, n_train, holidays, numbers, log,
            dict(start=t_start, residuals=B["times"]["residuals"], cohorts=B["times"]["cohorts"], filter=t_wf,
                 check=t_chk, pnl_gap=gap))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time the pieces on the real panel; writes nothing")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    ap.add_argument("--synthetic", action="store_true", help="with --self-test: skip the checks on the real panel")
    a = ap.parse_args()
    if a.self_test:
        print(self_test(real=not a.synthetic))
    elif a.trial:
        trial()
    else:
        main()
