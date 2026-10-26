"""exp35's design, unchanged, on European stocks never used for pairs or
residual strategies: does the edge of the learned filter over the simple filters
found in the US come back on a new market? Preregistered in
results/exp36_preregistration.md (committed alone before any computation on the
real data).

Data: the Euro Stoxx 50 and the five sector sheets of the Bloomberg file, merged
(a stock in more than one sheet kept once); the days on which at least 90% of
the stocks with a price have a zero return dropped (exchanges closed: the file
repeats the last price). Everything else is exp35's code, imported: cohorts,
stocks of a cohort, pairs, rule, timing, costs, residuals (simple returns: no
euro risk-free in our data), features, labels, walk-forward filter, variants 1-8.
Two more variants: 9, base with a simple volatility filter (enter if the 20-day
volatility of the equally weighted portfolio is above its median of the 252
days before), among the simple filters; 10, exp35's LightGBM trained on the US
openings resolved by the same decision date, applied to the European openings
without retraining (secondary).

Main measure: D = net Sharpe (b, 2 bp, committed capital) of variant 5 minus the
best of variants 2, 3, 4, 9, with exp32's Ledoit-Wolf HAC interval; the same D on
the US (exp35 recomputed, variant 9 added), and the two combined with inverse-
variance weights.
"""
import sys, pathlib, time, argparse, hashlib, importlib.util, math, pickle, warnings
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

import config as cfg
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Execute experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP35 = _load("exp35_pairs_filter")          # the whole design
EXP33, EXP32 = EXP35.EXP33, EXP35.EXP32      # perf, risk_free; lw_sharpe_test
# exp35's constants: trading days a year (252), the timings (a: execution on the signal day, b: the day after) and
# their macro tags, the 11 features of the filter, the macro tags of the costs and of the borrowing fees
YEAR, TIMINGS, T_TAGS, FEATURES = EXP35.YEAR, EXP35.TIMINGS, EXP35.T_TAGS, EXP35.FEATURES
COST_TAGS, BORROW_TAGS = EXP35.COST_TAGS, EXP35.BORROW_TAGS
# Variants 9 and 10 join exp35's table: filters of the openings (base weights, committed capital 50 a cohort)
EXP35.SPEC.update(volatility=("top", "base", "volatility"), transfer=("top", "base", "transfer"))
VARIANTS = (*EXP35.VARIANTS, "volatility", "transfer")
REPORTED = (*VARIANTS, "logit")
D_SIMPLE = ("crossings", "correlation", "coint", "volatility")              # the competitors of D: variants 2, 3, 4, 9
RULE_SIMPLE = ("base", "crossings", "correlation", "coint", "volatility")   # exp35's rule: variants 1-4, and 9
# The six European sheets of the Bloomberg file and the index each holds (not used in this file: europe_panel
# reads cfg.PAIRSEU_SHEETS)
SHEETS = {"SX5E_last": "eurostoxx", "SX6E_last": "utilities", "SX7E_last": "banks", "SX8E_last": "technology",
          "SXEE_last": "energy", "SXNE_last": "industrials"}


# ---------------------------------------------------------------- data
def holidays_mask(P, share=None):
    """A day (row) on which at least `share` of the stocks with a price on it
    and on the day before have a zero return: the exchanges were closed and the
    file repeats the last price. The first day is never one."""
    share = cfg.PAIRSEU_HOLIDAY if share is None else share
    # d[t - 1] = P[t] - P[t - 1], finite only where the stock has a price on both days; per day, n = such stocks and
    # z = those whose price did not change
    d = np.diff(P, axis=0)
    seen = np.isfinite(d)
    n, z = seen.sum(1), ((d == 0) & seen).sum(1)
    return np.r_[False, (n > 0) & (z >= share * n)]


def europe_panel(path=None):
    """The six European sheets merged on the file's calendar: a stock in more
    than one sheet kept once (its prices checked equal), the closed days dropped
    (holidays_mask). Returns dates, P (prices; NaN before a stock's first price),
    names, holidays dropped, columns of the six sheets before merging."""
    with open(path or cfg.PRICES_PKL, "rb") as fh:
        panel = pickle.load(fh)
    parts = [panel[s] for s in cfg.PAIRSEU_SHEETS]
    # The sheets share the file's calendar: their columns are put side by side
    assert all(p.index.equals(parts[0].index) for p in parts)
    px = pd.concat(parts, axis=1)
    # A name in more than one sheet: every copy must carry the same prices; the first copy is kept
    dup = px.columns.duplicated()
    for c in px.columns[dup].unique():
        v = px.loc[:, px.columns == c].values
        assert all(np.array_equal(v[:, 0], v[:, j], equal_nan=True) for j in range(1, v.shape[1])), c
    px = px.loc[:, ~dup]
    # The closed days are dropped; every price left must be positive (the simple returns divide by it)
    hol = holidays_mask(px.values.astype(float))
    px = px.loc[~hol]
    v = px.values.astype(float)
    assert (v[np.isfinite(v)] > 0).all()
    return px.index, v, list(px.columns), int(hol.sum()), sum(p.shape[1] for p in parts)


# ---------------------------------------------------------------- variants 9 and 10
def vol_filter(mvol, t_sig, days=None):
    """Variant 9: at the signal day t, the 20-day volatility of the equally
    weighted portfolio (exp35.market_vol) above its median over the `days`
    days before t (the values available). False where either is missing."""
    days = days or cfg.PAIRSEU_VOL_DAYS
    t_sig = np.asarray(t_sig, np.int64)                    # float if a cohort had no opening (empty frames concatenated)
    med = np.full(len(mvol), np.nan)
    # med[t]: median of the volatility on days t - days .. t - 1, so day t itself and later days never enter
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # all-NaN windows at the start of the data
        for t in range(1, len(mvol)):
            med[t] = np.nanmedian(mvol[max(0, t - days):t])
    # A comparison with NaN is False: no entry where either value is missing
    with np.errstate(invalid="ignore"):
        return mvol[t_sig] > med[t_sig]


def transfer(EV, first, dates, M, EVus, dates_us, rounds=None, log=None):
    """Variant 10: on the first trading day R of each European month from M,
    exp35's LightGBM (same parameters) trained only on the US openings whose
    label was resolved by the date of the European day R - PAIRSML_EMBARGO; it
    scores the European openings signalled in that month; threshold = the share
    of profitable labels in that US training set. No European label is used."""
    # Calendar date on which each US label was resolved (t1 = day index of the resolution, -1 if never: NaT)
    t1u = EVus.t1.values.astype(np.int64)
    ok = t1u >= 0
    d1u = np.full(len(EVus), np.datetime64("NaT"), "datetime64[ns]")
    d1u[ok] = dates_us.values[t1u[ok]]
    Fu, yu = EVus[list(FEATURES)].values.astype(float), EVus.label.values
    F, month = EV[list(FEATURES)].values.astype(float), EV.month_index.values
    out = {k: np.full(len(EV), np.nan) for k in ("p_transfer", "thr_transfer")}
    recs = []
    # One refit per European month from M (the months with no opening skipped); the two calendars differ, so the
    # cut is a date: the European day R - PAIRSML_EMBARGO, R = first[i] the month's first trading day
    for i in range(M, len(first)):
        score = np.flatnonzero(month == i)
        if not len(score):
            continue
        cut = dates.values[first[i] - cfg.PAIRSML_EMBARGO]
        tr = ok & (d1u <= cut)
        model = EXP35.fit_lgbm(Fu[tr], yu[tr], rounds)
        out["p_transfer"][score] = model.predict(F[score])
        out["thr_transfer"][score] = yu[tr].mean()
        recs.append(dict(month_index=i, refit_day=int(first[i]), us_labels=int(tr.sum()), us_base_rate=float(yu[tr].mean()),
                         n_scored=len(score), accepted=float(np.mean(out["p_transfer"][score] > yu[tr].mean()))))
        if log and len(recs) % 50 == 0:
            log(f"  transfer refits: {len(recs)} ({int(tr.sum())} US labels)", flush=True)
    return out, pd.DataFrame(recs)


def acceptance(B, wf, tr=None):
    """exp35's acceptance plus variant 9 (volatility) and, if given, 10 (transfer)."""
    acc = EXP35.acceptance(B, wf)
    acc["volatility"] = vol_filter(B["mvol"], B["events"].t_sig.values)
    # An opening not scored (NaN probability) compares False: not taken
    if tr is not None:
        with np.errstate(invalid="ignore"):
            acc["transfer"] = tr["p_transfer"] > tr["thr_transfer"]
    return acc


# ---------------------------------------------------------------- tables of one market
def tables(B, acc, M, variants):
    """exp35's tables for one market and a list of variants, from the first month
    M on the cohorts that start from M: Sharpe, mu, sigma by timing, capital
    measure, cost (with the borrowing fees) and period; Sharpe by year; trade
    statistics; daily series."""
    dates, D, first = B["dates"], len(B["dates"]), B["first"]
    # Evaluation: the cohorts whose first trading month is M or later, every day from M's first trading day
    eval_c = {c["k"] for c in B["cohorts"] if c["month_index"] >= M}
    days = np.arange(int(first[M]), D)
    ev_dates = dates[days]
    years = ev_dates.year
    # Sub-periods: before and from PAIRSML_SPLIT (2017-01-01)
    split = pd.Timestamp(cfg.PAIRSML_SPLIT)
    masks = {"all": np.ones(len(days), bool), "pre": ev_dates < split, "post": ev_dates >= split}
    # Cost cases (label, bp per side, annual borrowing fee): the cost curve, then the main cost with each fee
    costs = ([(str(c), c, 0.0) for c in cfg.PAIRSML_COSTS]
             + [(f"2+borrow{f}", cfg.PAIRSML_COST_MAIN, f) for f in cfg.PAIRSML_BORROW])
    S = {(v, tm): EXP35.variant_series(B, acc, v, tm, eval_c) for v in variants for tm in TIMINGS}
    rows, yrows, daily, tstats = [], [], [], {}
    # One row per variant x timing x capital measure x cost x period; the years and the daily series on committed
    # capital only
    for (v, tm), s in S.items():
        ts = tstats[(v, tm)] = EXP35.trade_stats(s["trades"])
        for cap, base in (("committed", "cap"), ("invested", "inv")):
            r = EXP35.returns_on(s, base, days)
            to = float(r["turnover"].mean())
            for lab, c, fee in costs:
                x = EXP35.net(r, c, fee)
                for per, mk in masks.items():
                    rows.append(dict(variant=v, timing=tm, capital=cap, cost=lab, period=per, **EXP33.perf(x[mk]),
                                     turnover=to, breakeven_bp=r["gross"].mean() / to * 1e4 if to > 0 else np.nan, **ts))
            if cap == "committed":
                for yr in np.unique(years):
                    mk = years == yr
                    yrows.append(dict(variant=v, timing=tm, year=int(yr), sharpe_gross=EXP33.perf(r["gross"][mk])["sharpe"],
                                      sharpe_net_two=EXP33.perf(EXP35.net(r, cfg.PAIRSML_COST_MAIN)[mk])["sharpe"]))
                daily.append(pd.DataFrame(dict(date=ev_dates, variant=v, timing=tm, gross=r["gross"],
                                               turnover=r["turnover"], short=r["short"], capital=s["cap"][days],
                                               invested=s["inv"][days])))
    T = pd.DataFrame(rows)

    def stat(v, tm="b", cost=None, period="all", capital="committed", col="sharpe"):
        """One cell of T: column `col` of variant v at timing tm, cost (a label of `costs`; default the main
        2 bp), period and capital measure; by default the annualised net Sharpe of the main comparison."""
        cost = cfg.PAIRSML_COST_MAIN if cost is None else cost
        r = T[(T.variant == v) & (T.timing == tm) & (T.cost == str(cost)) & (T.period == period) & (T.capital == capital)]
        return float(r[col].iloc[0])

    # Daily net returns (timing b, 2 bp, committed capital) of every variant: the series that D compares
    net_b = {v: EXP35.net(EXP35.returns_on(S[(v, "b")], "cap", days), cfg.PAIRSML_COST_MAIN) for v in variants}
    return dict(T=T, Y=pd.DataFrame(yrows), daily=pd.concat(daily, ignore_index=True), tstats=tstats, stat=stat,
                net_b=net_b, dates=ev_dates, days=days, eval_c=eval_c)


def d_measure(tb, target, competitors):
    """D = net Sharpe (b, 2 bp, committed) of `target` minus the best of the
    competitors on the same days; exp32's Ledoit-Wolf HAC test of the difference
    (annualised), its 95% interval and p. Also the daily difference of the two
    net return series (for the correlation between markets)."""
    # The best competitor on the whole evaluation period (the strictest comparison, as preregistered)
    best = max(competitors, key=lambda v: tb["stat"](v))
    # lw_sharpe_test returns the difference of the daily Sharpe ratios and its se: annualised by sqrt(YEAR)
    t_ = EXP32.lw_sharpe_test(tb["net_b"][target], tb["net_b"][best])
    D, se = t_["diff"] * math.sqrt(YEAR), t_["se"] * math.sqrt(YEAR)
    return dict(target=target, best=best, D=D, se=se, low=D - cfg.PAIRSEU_Z * se, high=D + cfg.PAIRSEU_Z * se,
                p=t_["p"], sharpe_target=tb["stat"](target), sharpe_best=tb["stat"](best),
                diff=pd.Series(tb["net_b"][target] - tb["net_b"][best], index=tb["dates"]))


def combine(a, b):
    """Inverse-variance combination of two estimates (independent by assumption)."""
    # Weights 1 / se^2; combined se = 1 / sqrt(sum of the weights); p two-sided from the normal
    w = np.array([1 / a["se"] ** 2, 1 / b["se"] ** 2])
    est = float((w[0] * a["D"] + w[1] * b["D"]) / w.sum())
    se = float(1 / math.sqrt(w.sum()))
    return dict(D=est, se=se, low=est - cfg.PAIRSEU_Z * se, high=est + cfg.PAIRSEU_Z * se,
                p=float(2 * norm.sf(abs(est) / se)), weight_eu=float(w[0] / w.sum()))


# ---------------------------------------------------------------- the US side (exp35 recomputed)
def us_side(log=None):
    """exp35's run on the US panel (the same code and data), with variant 9's
    acceptance added: its D needs variant 9, variant 10 needs its openings."""
    dates, P, _, _ = EXP35.raw_panel()
    # exp35's residuals are computed on the returns in excess of the US 1-month Treasury
    R_ex = EXP35.simple_returns(P) - EXP33.risk_free(dates)[:, None]
    B = EXP35.build(dates, P, R_ex, log=log)
    wf, M, _, _ = EXP35.walk_forward(B["events"], B["first"], log=log)
    return B, wf, M, acceptance(B, wf)


# ---------------------------------------------------------------- checks
def holiday_check(rng):
    """holidays_mask on a synthetic panel of 20 stocks (one listed on day 50):
    a day with every return zero is dropped, one with 50% zero returns is not;
    at the threshold, 90% (18 of 20) is dropped and 85% (17 of 20) is not."""
    P = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 20)), axis=0))
    P[:50, 19] = np.nan
    # Prices repeated from the day before: day 100 all 20 stocks, day 200 10 (50%), day 250 18 (90%), day 270 17 (85%)
    P[100] = P[99]
    P[200, :10] = P[199, :10]
    P[250, :18] = P[249, :18]
    P[270, :17] = P[269, :17]
    m = holidays_mask(P)
    return {"holiday_flags_100_50_90_85": [int(m[i]) for i in (100, 200, 250, 270)], "holiday_count": int(m.sum()),
            "holiday_ok": bool(m[100] and not m[200] and m[250] and not m[270] and m.sum() == 2)}


def no_future_eu(rng, t_day="2008-06-16"):
    """exp35's no-look-ahead check on the European panel (all its stocks up to
    mid-2009, 10 pairs a cohort) with the transfer source (60 random US stocks,
    same period): the European prices after day t and the US prices after its
    date multiplied by unrelated random walks, the stocks of each cohort fixed.
    Unchanged: signal paths up to t; for the openings signalled up to t the
    features, leg shares, the filter's, the transfer's and the volatility
    filter's decisions (1e-9 relative); the labels resolved by t. Then the
    deliberate one-day leak on the European signals, which must be seen."""
    # The European panel up to mid-2009; t = the index of t_day, the last day whose decisions must not change
    dates, P, _, _, _ = europe_panel()
    end = int(np.searchsorted(dates, pd.Timestamp("2009-07-01")))
    d, Pe = dates[:end], P[:end]
    t = int(np.searchsorted(d, pd.Timestamp(t_day)))
    # The transfer's source: 60 random US stocks over the same period, excess returns as in exp35
    du_all, Pu_all, _, _ = EXP35.raw_panel()
    endu = int(np.searchsorted(du_all, pd.Timestamp("2009-07-01")))
    cols = np.sort(rng.choice(Pu_all.shape[1], 60, replace=False))
    du, Pu = du_all[:endu], Pu_all[:endu][:, cols]
    rfu = EXP33.risk_free(du_all)[:endu]
    tu = int(np.searchsorted(du, d[t], side="right"))      # the first US day after the date of t
    # The perturbed copies: every price after t (Europe) and after the date of t (US) multiplied by an independent
    # geometric random walk (3% daily)
    Pe_m, Pu_m = Pe.copy(), Pu.copy()
    Pe_m[t + 1:] *= np.exp(np.cumsum(rng.normal(0, 0.03, Pe_m[t + 1:].shape), axis=0))
    Pu_m[tu:] *= np.exp(np.cumsum(rng.normal(0, 0.03, Pu_m[tu:].shape), axis=0))

    def run(Pe_x, Pu_x, leak, ue=None, uu=None):
        """exp35's build on the European prices Pe_x (10 pairs a cohort, simple returns; ue fixes the stocks of each
        cohort); with leak, exp35's deliberate one-day leak and the build only. Otherwise also exp35's walk-forward
        (from 30 training labels), the US source built from Pu_x (uu fixes its stocks), the transfer and the
        volatility filter. Returns the European build, the per-opening decisions (or None) and the US build."""
        Be = EXP35.build(d, Pe_x, EXP35.simple_returns(Pe_x), top=10, universes=ue, leak=leak, seed=cfg.PAIRSEU_SEED)
        if leak:
            return Be, None, None
        wf, M, _, _ = EXP35.walk_forward(Be["events"], Be["first"], min_train=30)
        Bu = EXP35.build(du, Pu_x, EXP35.simple_returns(Pu_x) - rfu[:, None], top=10, universes=uu)
        tr, _ = transfer(Be["events"], Be["first"], d, M, Bu["events"], du)
        return Be, dict(wf, **tr, take_vol=vol_filter(Be["mvol"], Be["events"].t_sig.values).astype(float)), Bu

    def sig_changes(A, Bm):
        """Signal values on days up to t that differ between two builds, over the cohorts trading by t
        (t0 = first trading day of the cohort)."""
        diff = 0
        for (k, name), s in A["sig"].items():
            c0 = A["cohorts"][k]["t0"]
            if c0 <= t:
                diff += int((s[:t - c0 + 1] != Bm["sig"][(k, name)][:t - c0 + 1]).sum())
        return diff

    # The original run and the perturbed one, the second with the stocks of each cohort of the first
    A, xa, Au = run(Pe, Pu, False)
    Bm, xb, _ = run(Pe_m, Pu_m, False, A["universes"], Au["universes"])
    out = {"eu_sig_changes": sig_changes(A, Bm)}
    # The openings signalled up to t matched by (cohort, pair, signal day): none may appear or vanish
    ea, eb = A["events"].assign(**xa), Bm["events"].assign(**xb)
    m = ea[ea.t_sig <= t].merge(eb[eb.t_sig <= t], on=["cohort", "pair", "t_sig"], how="outer",
                                suffixes=("_a", "_b"), indicator=True)
    out["eu_events_up_to_t"] = len(m)
    out["eu_events_unmatched"] = int((m._merge != "both").sum())
    # Largest relative gap of features, leg shares and decisions over the matched openings; a value missing in one
    # run and not in the other is an infinite gap
    gap = 0.0
    for f in (*FEATURES, "share_long", "p_lgbm", "p_logit", "thr", "p_transfer", "thr_transfer", "take_vol"):
        x, y = m[f"{f}_a"].values.astype(float), m[f"{f}_b"].values.astype(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            gap = np.inf
            continue
        ok = np.isfinite(x)
        if ok.any():
            gap = max(gap, float(np.max(np.abs(x[ok] - y[ok]) / np.maximum(np.abs(x[ok]), 1e-12))))
    out["eu_scored_up_to_t"] = int(np.isfinite(m["p_lgbm_a"]).sum())
    out["eu_transfer_scored_up_to_t"] = int(np.isfinite(m["p_transfer_a"]).sum())
    # The labels resolved by t must be equal (resolution day and value); the check needs openings actually scored
    res = m[(m.t1_a >= 0) & (m.t1_a <= t)]
    labels_ok = bool((res.t1_a == res.t1_b).all() and (res.label_a == res.label_b).all())
    out["eu_no_future_max_rel_gap"] = float(f"{gap:.1e}")
    out["eu_no_future_ok"] = bool(out["eu_sig_changes"] == 0 and out["eu_events_unmatched"] == 0 and gap < 1e-9
                                  and labels_ok and out["eu_scored_up_to_t"] > 0 and out["eu_transfer_scored_up_to_t"] > 0)
    # With the deliberate leak the same perturbation must change some signal up to t: the check can see a leak
    La, _, _ = run(Pe, Pu, True, A["universes"])
    Lb, _, _ = run(Pe_m, Pu_m, True, A["universes"])
    out["eu_leak_sig_changes"] = sig_changes(La, Lb)
    out["eu_leak_seen"] = out["eu_leak_sig_changes"] > 0
    return out


def self_test(seed=0, real=True):
    """exp35's self_test (its synthetic checks, and its look-ahead check on the
    US panel when real), the removal of the European holidays (holiday_check),
    and with real the look-ahead check on the European panel with the transfer
    and the volatility filter (no_future_eu)."""
    out = {"exp35": EXP35.self_test(seed, real)}
    # exp36's own stream for the synthetic panel and the random walks of the look-ahead check
    rng = np.random.default_rng([cfg.PAIRSEU_SEED, seed])
    out.update(holiday_check(rng))
    if real:
        out.update(no_future_eu(rng))
    # Everything passes: exp35's all_ok and every *_ok and *_seen flag of this file
    out["all_ok"] = bool(out["exp35"]["all_ok"] and all(v for k, v in out.items() if k.endswith("_ok") or k.endswith("_seen")))
    return out


# ---------------------------------------------------------------- analysis
US_VARIANTS = ("base", "crossings", "correlation", "coint", "volatility", "learned", "both")


def analyze(Be, wf, M, acc, tr, fits, tr_fits, n_train, holidays, n_cols, us, numbers, log, times, write=True):
    """Tables of the 10 variants (and the logistic filter) on Europe; D on Europe
    and on the US, their combination, D for variant 7, exp35's rule on Europe,
    predictions, checks, outputs and macros."""
    dates = Be["dates"]
    tb = tables(Be, acc, M, REPORTED)
    stat, tstats = tb["stat"], tb["tstats"]
    EV = Be["events"]
    # The openings of the evaluated cohorts: every one must have been scored by the filters and by the transfer
    sel = EV.cohort.isin(tb["eval_c"]).values
    for k in ("p_lgbm", "p_logit"):
        assert np.isfinite(wf[k][sel]).all()
    assert np.isfinite(tr["p_transfer"][sel]).all()
    # AUC on the evaluated openings with a label; share of the evaluated openings each filter skips
    lab = sel & EV.label.notna().values
    y = EV.label.values[lab]
    auc = {k: float(roc_auc_score(y, p[lab])) for k, p in
           (("lgbm", wf["p_lgbm"]), ("logit", wf["p_logit"]), ("transfer", tr["p_transfer"]))}
    rej = {k: float(1 - acc[a][sel].mean()) for k, a in
           (("lgbm", "learned"), ("logit", "logit"), ("transfer", "transfer"), ("volatility", "volatility"))}

    # ---- D, its combination with the US, D for variant 7, exp35's rule on Europe
    tu = us["tables"]
    d = {("eu", "learned"): d_measure(tb, "learned", D_SIMPLE), ("eu", "both"): d_measure(tb, "both", D_SIMPLE),
         ("us", "learned"): d_measure(tu, "learned", D_SIMPLE), ("us", "both"): d_measure(tu, "both", D_SIMPLE)}
    comb = {v: combine(d[("eu", v)], d[("us", v)]) for v in ("learned", "both")}
    j = pd.concat([d[("eu", "learned")]["diff"].rename("eu"), d[("us", "learned")]["diff"].rename("us")], axis=1, join="inner")
    corr = float(j.eu.corr(j.us))
    # exp35's rule on Europe: variant 7 net >= PAIRSML_MIN_SHARPE and >= the best of variants 1-4 and 9 + PAIRSML_MARGIN
    best_rule = max(RULE_SIMPLE, key=stat)
    s7 = stat("both")
    rule_ok = s7 >= cfg.PAIRSML_MIN_SHARPE and s7 - stat(best_rule) >= cfg.PAIRSML_MARGIN
    # The best of exp35's simple filters (variants 2-4) on each market: the yardstick of variant 9
    best24 = {m: max(t_["stat"](v) for v in ("crossings", "correlation", "coint")) for m, t_ in (("eu", tb), ("us", tu))}
    # the US side must give back exp35's numbers
    us_gap = np.nan
    p35 = cfg.RESULTS / "exp35_summary.csv"
    if p35.exists():
        old = pd.read_csv(p35)
        old = old[(old.timing == "b") & (old.capital == "committed") & (old.cost == "2.0") & (old.period == "all")]
        us_gap = max(abs(float(old[old.variant == v].sharpe.iloc[0]) - tu["stat"](v)) for v in US_VARIANTS if v != "volatility")
    deu = d[("eu", "learned")]
    # The author's preregistered predictions; holds is NaN where the prediction is a probability, not a range
    preds = [
        dict(part="prediction", item="base_net_two_b_eu_-0.3_0.3", value=stat("base"), holds=-0.3 <= stat("base") <= 0.3),
        dict(part="prediction", item="d_eu_positive_about_50pct", value=deu["D"], holds=np.nan),
        dict(part="prediction", item="d_eu_-0.3_0.4", value=deu["D"], holds=-0.3 <= deu["D"] <= 0.4),
        dict(part="prediction", item="rule_eu_about_10pct", value=float(rule_ok), holds=np.nan),
        dict(part="prediction", item="volatility_ge_best_of_2_4_eu", value=stat("volatility") - best24["eu"],
             holds=stat("volatility") >= best24["eu"]),
        dict(part="prediction", item="combined_significant_5pct_about_15pct", value=comb["learned"]["p"], holds=np.nan),
    ]
    # The rows of exp36_rules.csv: D, the combination, exp35's rule, the filters, the US side, the checks, predictions
    rows = []
    for (mk, v), x in d.items():
        rows.append(dict(part="d", item=f"{mk}_{v}_vs_{x['best']}", value=x["D"], se=x["se"], low=x["low"], high=x["high"],
                         p=x["p"], sharpe_target=x["sharpe_target"], sharpe_best=x["sharpe_best"]))
    for v, x in comb.items():
        rows.append(dict(part="combined", item=v, value=x["D"], se=x["se"], low=x["low"], high=x["high"], p=x["p"],
                         weight_eu=x["weight_eu"]))
    rows.append(dict(part="combined", item="corr_daily_differences_eu_us", value=corr))
    rows += [dict(part="rule", item="both_net_two_ge_0.5", value=s7, holds=s7 >= cfg.PAIRSML_MIN_SHARPE),
             dict(part="rule", item=f"both_minus_{best_rule}_ge_0.3", value=s7 - stat(best_rule),
                  holds=s7 - stat(best_rule) >= cfg.PAIRSML_MARGIN),
             dict(part="rule", item="success", value=float(rule_ok), holds=rule_ok)]
    rows += [dict(part="filter", item=f"auc_{k}", value=v) for k, v in auc.items()]
    rows += [dict(part="filter", item=f"rejected_{k}", value=v) for k, v in rej.items()]
    rows += [dict(part="filter", item="openings_evaluated", value=float(sel.sum())),
             dict(part="filter", item="labels_evaluated", value=float(lab.sum())),
             dict(part="filter", item="label_profitable_share", value=float(y.mean())),
             dict(part="filter", item="train_labels_first_month", value=float(n_train[M])),
             dict(part="filter", item="refits", value=float(len(fits)))]
    rows += [dict(part="us", item="volatility_minus_best_of_2_4_us", value=tu["stat"]("volatility") - best24["us"],
                  holds=tu["stat"]("volatility") >= best24["us"])]
    rows += [dict(part="check", item="pnl_trade_by_trade_max_gap", value=times["pnl_gap"]),
             dict(part="check", item="us_side_vs_exp35_max_sharpe_gap", value=us_gap)]
    RU = pd.DataFrame(rows + preds)

    # One row per European cohort: its dates and stocks, the pairs passing each formation filter, its openings
    PR = Be["pairs"]
    CO = pd.DataFrame([dict(cohort=c["k"], month=c["month"], formation_start=str(dates[c["f0"]].date()),
                            trading_start=str(dates[c["t0"]].date()), trading_end=str(dates[c["T"]].date()),
                            complete=c["complete"], evaluated=c["k"] in tb["eval_c"], stocks=len(Be["universes"][c["k"]]))
                       for c in Be["cohorts"]])
    CO = CO.merge(PR.groupby("cohort")[[f"pass_{f}" for f in EXP35.PAIR_FILTERS]].sum().reset_index(), on="cohort")
    CO = CO.merge(EV.groupby("cohort").size().rename("openings").reset_index(), on="cohort", how="left").fillna({"openings": 0})
    # The tables of both markets in one file each, with a market column
    T = pd.concat([tb["T"].assign(market="eu"), tu["T"].assign(market="us")], ignore_index=True)
    Y = pd.concat([tb["Y"].assign(market="eu"), tu["Y"].assign(market="us")], ignore_index=True)
    if write:
        T.to_csv(cfg.RESULTS / "exp36_summary.csv", index=False)
        Y.to_csv(cfg.RESULTS / "exp36_years.csv", index=False)
        RU.to_csv(cfg.RESULTS / "exp36_rules.csv", index=False)
        CO.to_csv(cfg.RESULTS / "exp36_cohorts.csv", index=False)
        fits.assign(refit_date=[str(dates[x].date()) for x in fits.refit_day]).to_csv(cfg.RESULTS / "exp36_fits.csv", index=False)
        tr_fits.assign(refit_date=[str(dates[x].date()) for x in tr_fits.refit_day]).to_csv(
            cfg.RESULTS / "exp36_transfer.csv", index=False)
        Be["trades"].to_parquet(cfg.RESULTS / "exp36_trades.parquet", index=False)
        EV.assign(**wf, **tr, take_lgbm=acc["learned"], take_logit=acc["logit"], take_vol=acc["volatility"],
                  take_transfer=acc["transfer"]).to_parquet(cfg.RESULTS / "exp36_events.parquet", index=False)
        pd.concat([tb["daily"].assign(market="eu"), tu["daily"].assign(market="us")], ignore_index=True).to_parquet(
            cfg.RESULTS / "exp36_daily.parquet", index=False)

    # ---- printout
    st = CO[CO.evaluated].stocks
    log(f"\nEurope: {n_cols} columns in the six sheets, {Be['P'].shape[1]} stocks once merged, {holidays} closed days dropped; "
        f"evaluation {tb['dates'][0].date()} .. {tb['dates'][-1].date()} ({len(tb['days'])} days), {len(tb['eval_c'])} "
        f"cohorts; stocks per cohort {st.min()} - {int(st.median())} - {st.max()} (first cohort: {CO.stocks.iloc[0]}); "
        f"{int(n_train[M])} training labels at the first refit")
    log("Sharpe on committed capital, gross / net 2 bp, timing (a) and (b); invested at 2 bp (b); trades (b)")
    for v in REPORTED:
        ts = tstats[(v, "b")]
        log(f"  {v:<12} (a) {stat(v, 'a', 0.0):+.2f} / {stat(v, 'a'):+.2f}  (b) {stat(v, 'b', 0.0):+.2f} / {stat(v):+.2f}"
            f"  inv {stat(v, capital='invested'):+.2f}  pre/post {stat(v, period='pre'):+.2f} / {stat(v, period='post'):+.2f}"
            f"  turnover {stat(v, col='turnover'):.3f}, break-even {stat(v, col='breakeven_bp'):.1f} bp | "
            f"{ts['trades']} trades, {ts['duration']:.1f} d, {100 * ts['nonconverged']:.1f}% not conv., "
            f"{100 * ts['profitable']:.1f}% profitable")
    log("cost curve 0/1/2/5 bp (b): " + "; ".join(
        f"{v} " + "/".join(f"{stat(v, cost=c):+.2f}" for c in cfg.PAIRSML_COSTS) for v in VARIANTS))
    log("borrowing 0.5% / 2.5% (b, 2 bp): " + "; ".join(
        f"{v} {stat(v, cost=f'2+borrow{cfg.PAIRSML_BORROW[0]}'):+.2f}/{stat(v, cost=f'2+borrow{cfg.PAIRSML_BORROW[1]}'):+.2f}"
        for v in VARIANTS))
    log(f"filter: AUC LightGBM {auc['lgbm']:.3f}, logistic {auc['logit']:.3f}, transfer {auc['transfer']:.3f}; skipped "
        + ", ".join(f"{k} {100 * v:.1f}%" for k, v in rej.items())
        + f"; market leg {100 * tstats[('weights', 'b')]['market_leg']:.1f}% of the pair's capital")
    for (mk, v), x in d.items():
        log(f"D {mk} {v} vs {x['best']}: {x['D']:+.2f} (se {x['se']:.2f}, 95% {x['low']:+.2f} .. {x['high']:+.2f}, "
            f"p {x['p']:.3f}); {x['sharpe_target']:+.2f} against {x['sharpe_best']:+.2f}")
    for v, x in comb.items():
        log(f"combined {v}: {x['D']:+.2f} (se {x['se']:.2f}, 95% {x['low']:+.2f} .. {x['high']:+.2f}, p {x['p']:.3f}; "
            f"weight of Europe {100 * x['weight_eu']:.0f}%)")
    log(f"correlation of the daily differences Europe / US (common days): {corr:+.3f}")
    log(f"US variant 9 {tu['stat']('volatility'):+.2f} against the best of 2-4 {best24['us']:+.2f}")
    log(f"exp35's rule on Europe: variant 7 {s7:+.2f}; best of 1-4 and 9 {best_rule} {stat(best_rule):+.2f}; difference "
        f"{s7 - stat(best_rule):+.2f} -> {'SUCCESS' if rule_ok else 'FAILURE'}")
    for p in preds:
        log(f"  prediction {p['item']}: {p['value']:+.3f} -> {p['holds']}")
    log(f"checks: P&L trade by trade {times['pnl_gap']:.1e}; US side against exp35 {us_gap:.1e}")

    # ---- macros
    numbers.set("pairseu_columns", n_cols, 0).set("pairseu_series", Be["P"].shape[1], 0)
    numbers.set("pairseu_holidays", holidays, 0).set("pairseu_trading_days", len(dates), 0)
    numbers.set("pairseu_stocks_min", int(st.min()), 0).set("pairseu_stocks_median", int(st.median()), 0)
    numbers.set("pairseu_stocks_max", int(st.max()), 0).set("pairseu_stocks_first", int(CO.stocks.iloc[0]), 0)
    numbers.set("pairseu_eval_start", str(tb["dates"][0].date())).set("pairseu_eval_end", str(tb["dates"][-1].date()))
    numbers.set("pairseu_eval_days", len(tb["days"]), 0).set("pairseu_cohorts", len(tb["eval_c"]), 0)
    numbers.set("pairseu_train_start", int(n_train[M]), 0).set("pairseu_refits", len(fits), 0)
    numbers.set("pairseu_openings", int(sel.sum()), 0)
    for v in REPORTED:
        for tm in TIMINGS:
            key = f"pairseu_{v}_{T_TAGS[tm]}"
            for c in cfg.PAIRSML_COSTS:
                numbers.set(f"{key}_{COST_TAGS[c]}", stat(v, tm, c), 2)
            numbers.set(f"{key}_invested", stat(v, tm, capital="invested"), 2)
        key = f"pairseu_{v}_next"
        numbers.set(f"{key}_two_pre", stat(v, period="pre"), 2).set(f"{key}_two_post", stat(v, period="post"), 2)
        for f, tag in BORROW_TAGS.items():
            numbers.set(f"{key}_{tag}", stat(v, cost=f"2+borrow{f}"), 2)
        numbers.set(f"{key}_gross_mu", 100 * stat(v, cost=0.0, col="mu"), 1)
        numbers.set(f"{key}_mu", 100 * stat(v, col="mu"), 1).set(f"{key}_sigma", 100 * stat(v, col="sigma"), 1)
        numbers.set(f"{key}_turnover", stat(v, col="turnover"), 3).set(f"{key}_breakeven", stat(v, col="breakeven_bp"), 1)
        ts = tstats[(v, "b")]
        numbers.set(f"{key}_trades", ts["trades"], 0).set(f"{key}_duration", ts["duration"], 1)
        numbers.set(f"{key}_nonconverged", 100 * ts["nonconverged"], 1).set(f"{key}_profitable", 100 * ts["profitable"], 1)
    numbers.set("pairseu_weights_market", 100 * tstats[("weights", "b")]["market_leg"], 1)
    numbers.set("pairseu_both_market", 100 * tstats[("both", "b")]["market_leg"], 1)
    for k in auc:
        numbers.set(f"pairseu_auc_{k}", auc[k], 3)
    for k in rej:
        numbers.set(f"pairseu_rejected_{k}", 100 * rej[k], 1)
    tags = {("eu", "learned"): "d", ("eu", "both"): "dboth", ("us", "learned"): "dus", ("us", "both"): "dusboth"}
    for key, x in d.items():
        tg = f"pairseu_{tags[key]}"
        numbers.set(tg, x["D"], 2).set(f"{tg}_se", x["se"], 2).set(f"{tg}_low", x["low"], 2)
        numbers.set(f"{tg}_high", x["high"], 2).set(f"{tg}_p", p_value(x["p"])).set(f"{tg}_best", x["best"])
    for v, tg in (("learned", "combined"), ("both", "combinedboth")):
        x = comb[v]
        numbers.set(f"pairseu_{tg}", x["D"], 2).set(f"pairseu_{tg}_se", x["se"], 2).set(f"pairseu_{tg}_low", x["low"], 2)
        numbers.set(f"pairseu_{tg}_high", x["high"], 2).set(f"pairseu_{tg}_p", p_value(x["p"]))
        numbers.set(f"pairseu_{tg}_weight", 100 * x["weight_eu"], 0)
    numbers.set("pairseu_d_corr", corr, 2)
    numbers.set("pairseu_us_volatility", tu["stat"]("volatility"), 2).set("pairseu_us_best", best24["us"], 2)
    numbers.set("pairseu_rule_best", best_rule).set("pairseu_rule_diff", s7 - stat(best_rule), 2)
    numbers.set("pairseu_success", "yes" if rule_ok else "no")
    if write:
        numbers.write()
        # One md5 of the CSVs: the two full runs must print the same (preregistered)
        md5 = hashlib.md5(b"".join((cfg.RESULTS / f).read_bytes() for f in (
            "exp36_summary.csv", "exp36_years.csv", "exp36_rules.csv", "exp36_cohorts.csv", "exp36_fits.csv",
            "exp36_transfer.csv"))).hexdigest()
        log(f"\nCSV md5 {md5}")
    log(f"times: Europe {times['europe'] / 60:.1f} min, US {times['us'] / 60:.1f} min, transfer {times['transfer'] / 60:.1f} "
        f"min, check {times['check'] / 60:.1f} min, total {(time.perf_counter() - times['start']) / 60:.1f} min")


# ---------------------------------------------------------------- trial
def trial():
    """Times: the European panel, its residual pass, 6 European cohorts spread
    over the sample (residuals replaced by zeros), extrapolated; exp35's trial
    for the US side; one transfer fit on 15,000 random rows times the months.
    Writes nothing."""
    t = time.perf_counter()
    dates, P, names, holidays, n_cols = europe_panel()
    t_load = time.perf_counter() - t
    # Stocks per cohort: those eligible on its formation and trading days
    cohorts, first = EXP35.make_cohorts(dates)
    sizes = [len(EXP35.eligible(P, c["f0"], c["T"])) for c in cohorts]
    t = time.perf_counter()
    EXP35.residuals(EXP35.simple_returns(P))
    t_res = time.perf_counter() - t
    # 6 cohorts evenly spread over the sample, residuals replaced by zeros; their time scaled to every cohort
    pick = [cohorts[i] for i in np.linspace(0, len(cohorts) - 1, 6).astype(int)]
    R = EXP35.simple_returns(P)
    B = EXP35.build(dates, P, R, cohorts=pick, eps=np.zeros_like(R), seed=cfg.PAIRSEU_SEED)
    t_coh = B["times"]["cohorts"] / len(pick) * len(cohorts)
    # One LightGBM and one logistic fit on 15,000 random rows, times an estimate of the monthly refits (the months
    # of the data less the formation months and 12 more)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(15_000, len(FEATURES))), rng.integers(0, 2, 15_000).astype(float)
    t = time.perf_counter()
    EXP35.fit_lgbm(X, y)
    EXP35.fit_logit(X, y)
    n_months = len(first) - cfg.PAIRSML_FORM_MONTHS - 12
    t_fit = (time.perf_counter() - t) * n_months * 1.5            # the European filter, plus the transfer (LightGBM only)
    print(f"Europe: {n_cols} columns, {P.shape[1]} stocks, {len(dates)} days {dates[0].date()} to {dates[-1].date()} "
          f"({holidays} closed days dropped); {len(cohorts)} cohorts, stocks per cohort {min(sizes)} - "
          f"{int(np.median(sizes))} - {max(sizes)}; openings in the 6 cohorts timed: {len(B['events'])}")
    print(f"load {t_load:.0f} s, residuals {t_res / 60:.1f} min, cohorts {t_coh / 60:.1f} min, fits {t_fit / 60:.1f} min; "
          f"Europe {(t_load + t_res + t_coh + t_fit) / 3600:.2f} h; the US side (exp35 recomputed):")
    EXP35.trial()


# ---------------------------------------------------------------- the whole experiment
def main():
    """The full run: the European panel; exp35's build (simple returns, exp36's seed) and walk-forward filter on it;
    exp35's US run recomputed with variant 9; the transfer; the acceptance of every variant; the trade-by-trade
    check of the European P&L; then analyze (tables, D, outputs, macros). Times in seconds, printed in minutes."""
    t_start = time.perf_counter()
    numbers, log = Numbers(), print
    dates, P, names, holidays, n_cols = europe_panel()
    log(f"Europe: {n_cols} columns, {P.shape[1]} stocks once merged, {len(dates)} trading days {dates[0].date()} to "
        f"{dates[-1].date()} ({holidays} closed days dropped)", flush=True)
    t = time.perf_counter()
    Be = EXP35.build(dates, P, EXP35.simple_returns(P), log=log, seed=cfg.PAIRSEU_SEED)   # no euro risk-free in our data
    wf, M, fits, n_train = EXP35.walk_forward(Be["events"], Be["first"], log=log)
    t_eu = time.perf_counter() - t
    log(f"Europe: {len(Be['cohorts'])} cohorts, {len(Be['events'])} openings; filter from "
        f"{dates[Be['first'][M]].to_period('M')} ({int(n_train[M])} labels), {t_eu / 60:.1f} min", flush=True)
    # The US side: its tables give D on the US, its openings train the transfer
    t = time.perf_counter()
    Bu, wfu, Mu, accu = us_side(log)
    us = dict(tables=tables(Bu, accu, Mu, US_VARIANTS))
    t_us = time.perf_counter() - t
    t = time.perf_counter()
    tr, tr_fits = transfer(Be["events"], Be["first"], dates, M, Bu["events"], Bu["dates"], log=log)
    t_tr = time.perf_counter() - t
    acc = acceptance(Be, wf, tr)
    # The daily P&L recomputed trade by trade against the vectorised one, on every European trade
    t = time.perf_counter()
    gap = EXP35.check_by_day(Be)
    t_chk = time.perf_counter() - t
    analyze(Be, wf, M, acc, tr, fits, tr_fits, n_train, holidays, n_cols, us, numbers, log,
            dict(start=t_start, europe=t_eu, us=t_us, transfer=t_tr, check=t_chk, pnl_gap=gap))


# Command line: --self-test (with --synthetic: synthetic checks only), --trial (times), or the full run
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time the pieces; writes nothing")
    ap.add_argument("--self-test", action="store_true", help="run self_test only")
    ap.add_argument("--synthetic", action="store_true", help="with --self-test: skip the checks on the real panels")
    a = ap.parse_args()
    if a.self_test:
        print(self_test(real=not a.synthetic))
    elif a.trial:
        trial()
    else:
        main()
