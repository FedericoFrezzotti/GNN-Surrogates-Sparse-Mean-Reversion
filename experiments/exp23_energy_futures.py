"""The energy futures curve as a second real dataset: persistence (as exp14 on
the Treasury yields) and trading (as exp04).

Data: data_io.load_futures, the log prices of contracts 1-4 of WTI, RBOB,
heating oil and Henry Hub natural gas (16 series), on the days where all of
them are present and positive, glued across the roll days of the NYMEX
calendar (corrected) or as observed (raw).

0. Checks: days kept and dropped, roll days per year and commodity (calendar;
   the data criterion futures_rolls for comparison), mean |log return| on the
   roll days against the other days, raw and corrected, the largest corrected
   returns.
A. As exp14 (its walk): premise (Spearman of in-sample nu with out-of-sample
   phi2 over every support) and split-half reliability at ENERGY_HORIZONS, for
   K in ENERGY_KS, corrected and raw, against TSY_NOISE_PANELS random-walk
   panels of the same size (daily std = median std of the corrected daily log
   returns). The minimum-nu basket of every step: commodities, contracts of the
   same commodity, signs, out-of-sample half-life.
B. As exp04, backtest.run on the corrected log prices: the minimum-nu basket
   (K = 5) and WF_RANDOM random supports with eigenvector weights, the frozen
   rule, ENERGY_COST_BPS per side and ENERGY_COST_FIXED per leg on CAPITAL. A
   position open across a roll day of one of its commodities pays one more
   round trip on those legs (the roll), at the close before the roll day.
   Variants: costs ENERGY_COST_GRID, delay 0, oil only (no natural gas).

--trial runs ENERGY_TRIAL_STEPS steps of everything and writes nothing.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src import backtest
from src.data_io import load_futures
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows, half_life_rows
from src.simulate import random_walks
from src.diagnostics import sign_test
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Load a sibling experiment script by file path, to reuse its functions and constants
def _load(name):
    """Import experiments/<name>.py as a module (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP04 = _load("exp04_walkforward")           # sharpe
EXP11 = _load("exp11_target_reliability")    # full_length
EXP14 = _load("exp14_treasury")              # walk, MEASURES
# Commodity short names (wti, rbob, ho, ng); random supports per step, days of the z-score window
COMMODITIES = tuple(cfg.FUT_SERIES)
R, L = cfg.WF_RANDOM, cfg.Z_LOOKBACK
# Macro-name tags, and the base costs passed to every backtest
K_TAGS = {5: "five", 3: "three"}
H_TAGS = {125: "halfyear", 250: "year"}
BASE = dict(cost_bps=cfg.ENERGY_COST_BPS, cost_fixed_leg=cfg.ENERGY_COST_FIXED)


# Commodity of a series: its name without the trailing contract number
def commodity(col):
    """Commodity of a series name, e.g. "wti2" -> "wti"."""
    return col.rstrip("0123456789")


# Decision days: every T_OUT days after T_IN, each with a full out-of-sample block
def steps(n_days):
    """Decision days t (row indices) of a panel of n_days rows: T_IN, T_IN + T_OUT, ..., while T_OUT days follow."""
    return list(range(cfg.T_IN, n_days - cfg.T_OUT + 1, cfg.T_OUT))


# Median, 25th and 75th percentiles, ignoring NaN
def q3(x):
    """Array [median, 25th, 75th percentile] of x, NaN ignored."""
    return np.nanpercentile(x, [50, 25, 75])


# ---------------------------------------------------------------- 0
# Part 0: load the futures and report the data checks; returns corrected, raw, roll days
def part0(numbers):
    """Part 0: load the futures, print the data checks and set their macros.

    Returns X (days x 16, log prices glued across the roll days), raw (the same, as observed) and
    rolls (days x commodities, True on a roll day of the NYMEX calendar).
    """
    X, d = load_futures(details=True)
    raw, rolls, rolls_data = d["raw"], d["rolls"], d["rolls_data"]
    # Calendar years spanned, for the roll days per year
    yrs = (X.index[-1] - X.index[0]).days / 365.25
    print(f"date column types: {d['date_types']}")
    print(f"{len(X)} days kept, {X.index[0].date()} to {X.index[-1].date()}; dropped: {d['missing']} with a series "
          f"missing, {d['nonpositive']} with a price <= 0 ({', '.join(map(str, d['nonpositive_days']))}); "
          f"no stale-price rule")
    print("days kept per year: " + ", ".join(f"{y} {n}" for y, n in X.index.year.value_counts().sort_index().items()))
    print("\nroll days per year (NYMEX calendar; the data criterion of futures_rolls in brackets, for comparison)")
    # Roll days per year and commodity: the NYMEX calendar, the data criterion in brackets
    by_year = rolls.groupby(rolls.index.year).sum()
    by_year_d = rolls_data.groupby(rolls_data.index.year).sum()
    print("  " + " " * 5 + "".join(f"{y:>10}" for y in by_year.index))
    for c in COMMODITIES:
        print(f"  {c:<5}" + "".join(f"{a:>4} ({b:>3})" for a, b in zip(by_year[c], by_year_d[c])))
        numbers.set(f"energy_rolls_{c}_per_year", rolls[c].sum() / yrs, 1)
        numbers.set(f"energy_rolls_data_{c}_per_year", rolls_data[c].sum() / yrs, 0)
    print("  per year over the whole period: " + ", ".join(
        f"{c} {rolls[c].sum() / yrs:.1f} (data criterion {rolls_data[c].sum() / yrs:.0f})" for c in COMMODITIES))
    print("\nmean |daily log return| on the roll days vs the other days, contracts 1-4: raw -> corrected")
    # Roll jumps: mean |return| on roll days, raw vs corrected, against the other days
    for c in COMMODITIES:
        cols = [f"{c}{k}" for k in range(1, 5)]
        # The return from day t - 1 to day t counts as a roll-day return if t is a roll day
        on = rolls[c].values[1:]
        rr, ra = np.abs(np.diff(raw[cols].values, axis=0)), np.abs(np.diff(X[cols].values, axis=0))
        print(f"  {c:<5} roll days: " + " ".join(f"{a:.4f}->{b:.4f}" for a, b in zip(rr[on].mean(0), ra[on].mean(0)))
              + "   other days: " + " ".join(f"{a:.4f}" for a in ra[~on].mean(0)))
        # Macros: contract 1 only, in percent
        numbers.set(f"energy_jump_{c}_raw", 100 * rr[on, 0].mean(), 2).set(f"energy_jump_{c}_corrected", 100 * ra[on, 0].mean(), 2)
        numbers.set(f"energy_jump_{c}_other", 100 * ra[~on, 0].mean(), 2)
    # The five largest corrected returns, flagged when on a roll day of their commodity
    r = X.diff().iloc[1:]
    top = r.abs().stack().sort_values(ascending=False).head(5)
    print("\nlargest |corrected daily log return|:")
    for (day, col), _ in top.items():
        print(f"  {day.date()} {col:<6} {r.loc[day, col]:+.4f}{'  (roll day)' if rolls.loc[day, commodity(col)] else ''}")
    (numbers.set("energy_days", len(X), 0).set("energy_dropped_missing", d["missing"], 0)
     .set("energy_dropped_nonpositive", d["nonpositive"], 0).set("energy_series", X.shape[1], 0)
     .set("energy_first_day", str(X.index[0].date())).set("energy_last_day", str(X.index[-1].date())))
    return X, raw, rolls


# ---------------------------------------------------------------- A
def composition(X, cols, K, source):
    """The minimum-nu basket of every step."""
    subsets = np.array(list(combinations(range(X.shape[1]), K)))
    rows = []
    for s, t in enumerate(steps(len(X)), 1):
        S_in = X[t - cfg.T_IN:t]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        valid = np.flatnonzero(np.isfinite(nu))
        b = int(valid[np.argmin(nu[valid])])
        idx, w = subsets[b], W[b] * np.sign(W[b][np.argmax(np.abs(W[b]))])   # largest weight > 0
        # Out of sample: phi2 of the basket over the T_OUT days from t
        f2 = phi2_rows(basket(X[t:t + cfg.T_OUT], idx[None], w[None]))[0]
        # Legs per commodity, and the commodities with legs of both signs (spreads inside)
        names = [cols[i] for i in idx]
        cnt = Counter(commodity(n) for n in names)
        both = [c for c in cnt if len({np.sign(wi) for n, wi in zip(names, w) if commodity(n) == c}) == 2]
        rows.append(dict(part="composition", source=source, K=K, step=s,
                         legs=" ".join(f"{'+' if wi > 0 else '-'}{n}" for n, wi in zip(names, w)),
                         commodities="+".join(sorted(cnt)), n_commodities=len(cnt), max_same=max(cnt.values()),
                         n_pos=int((w > 0).sum()), n_neg=int((w < 0).sum()), spread_within=len(both) > 0,
                         nu=nu[b], phi2_oos=f2, half_life_oos=half_life_rows(np.array([f2]))[0]))
    return rows


# Part A: exp14's walk on corrected, raw and noise panels, then the composition of the
# minimum-nu basket; prints, stores macros, returns all the rows
def persistence(Xc, Xr, rng, numbers):
    """Part A on the corrected (Xc) and raw (Xr) log prices, (days x 16) DataFrames, and on noise
    panels drawn from rng. Returns one DataFrame: exp14's walk records (part "walk": premise and
    split-half reliability per step, horizon and measure) and the composition rows (part "composition")."""
    rows = []
    # exp14's walk with the premise records, per data source and cardinality
    for src, X in (("corrected", Xc.values), ("raw", Xr.values)):
        for K in cfg.ENERGY_KS:
            rows += EXP14.walk(X, K, cfg.ENERGY_HORIZONS, True, dict(source=src, panel=0))
    # Noise panels: random walks with the median daily std of the corrected log returns
    vol = float(np.median(np.diff(Xc.values, axis=0).std(axis=0, ddof=1)))
    # Same size as the data (days x series), no drift, started at the median log price
    for p in range(1, cfg.TSY_NOISE_PANELS + 1):
        Z = random_walks(len(Xc), Xc.shape[1], rng, vol=vol, drift=0.0, level=float(np.median(Xc.values)))
        for K in cfg.ENERGY_KS:
            rows += EXP14.walk(Z, K, cfg.ENERGY_HORIZONS, True, dict(source="noise", panel=p))
    df = pd.DataFrame(rows).assign(part="walk")
    print(f"noise: {cfg.TSY_NOISE_PANELS} panels of {Xc.shape[1]} random walks x {len(Xc)} days, daily std {vol:.4f}")
    print(f"\npremise: Spearman(in-sample nu, out-of-sample phi2) over every support, per step (noise: every panel); "
          f"percentile of the minimum-nu basket out of sample (lower = better); split-half Spearman of phi2 "
          f"(median over steps), full length and ceiling sqrt(r_full)")
    print(f"  {'source':<10}{'K':>2}{'supports':>9}{'steps':>6}  {'premise':>25}{'> 0':>6}{'sign p':>8}{'pct best':>9}"
          + "".join(f"{'H=' + str(h) + ' r':>9}{'full':>7}{'ceil':>6}" for h in cfg.ENERGY_HORIZONS))
    # Per source and K: premise with sign test, then the split-half r per horizon,
    # its full-length (Spearman-Brown) value and the ceiling sqrt(full)
    for (src, K), g in df.groupby(["source", "K"], sort=False):
        pr = g[g.measure == "premise"]
        m, lo, hi = q3(pr.value)
        share, sp = sign_test(pr.value)
        line = (f"  {src:<10}{K:>2}{int(pr.n.iloc[0]):>9,}{pr.step.nunique():>6}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                f"{100 * share:5.0f}%{sp:8.4f}{pr.pct_best.median():9.0f}")
        key = f"energy_{src}_{K_TAGS[K]}"
        (numbers.set(f"{key}_premise", m, 3).set(f"{key}_premise_positive", 100 * share, 0)
         .set(f"{key}_premise_sign_p", p_value(sp)).set(f"{key}_pct_best", pr.pct_best.median(), 0)
         .set(f"{key}_supports", int(pr.n.iloc[0]), 0))
        for h in cfg.ENERGY_HORIZONS:
            r = g[(g.measure == "phi2") & (g.horizon == h)].value.median()
            full = EXP11.full_length(r)
            ceil = np.sqrt(full) if full > 0 else 0.0
            line += f"{r:+9.3f}{full:+7.3f}{ceil:6.2f}"
            (numbers.set(f"{key}_within_{H_TAGS[h]}", r, 3).set(f"{key}_full_{H_TAGS[h]}", full, 3)
             .set(f"{key}_ceiling_{H_TAGS[h]}", ceil, 2))
        print(line)
    numbers.set("energy_steps", df[(df.source == "corrected") & (df.measure == "premise")].step.nunique(), 0)

    # Composition of the minimum-nu basket per step, corrected and raw, every K
    comp = []
    for src, X in (("corrected", Xc), ("raw", Xr)):
        for K in cfg.ENERGY_KS:
            comp += composition(X.values, list(X.columns), K, src)
    C = pd.DataFrame(comp)
    print("\nminimum-nu basket per step: distinct commodities, most legs of one commodity, legs + / -, share with a "
          "spread inside a commodity (legs of both signs), out-of-sample half-life (median)")
    for (src, K), g in C.groupby(["source", "K"], sort=False):
        signs = Counter(f"{max(a, b)}/{min(a, b)}" for a, b in zip(g.n_pos, g.n_neg))
        print(f"  {src:<10}K={K}: commodities {dict(sorted(Counter(g.n_commodities).items()))}; most of one "
              f"{dict(sorted(Counter(g.max_same).items()))}; signs {dict(signs.most_common())}; spread inside "
              f"{100 * g.spread_within.mean():.0f}%; half-life {g.half_life_oos.median():.1f} d")
        print("      most frequent commodity sets: " + ", ".join(f"{k} {v}" for k, v in g.commodities.value_counts().head(4).items()))
        key = f"energy_comp_{src}_{K_TAGS[K]}"
        (numbers.set(f"{key}_commodities", g.n_commodities.median(), 0).set(f"{key}_max_same", g.max_same.median(), 0)
         .set(f"{key}_spread_within", 100 * g.spread_within.mean(), 0).set(f"{key}_half_life", g.half_life_oos.median(), 1)
         .set(f"{key}_single", 100 * (g.n_commodities == 1).mean(), 0))
    # Every step's basket listed, corrected data at K = cfg.K
    g = C[(C.source == "corrected") & (C.K == cfg.K)]
    print(f"\n  corrected, K = {cfg.K}, every step:")
    for r in g.itertuples():
        hl = f"{r.half_life_oos:5.1f} d" if r.half_life_oos < 1000 else "> 1000 d (phi2 out of sample >= 1)"
        print(f"    step {r.step:2d}: {r.legs:<45} half-life {hl}")
    return pd.concat([df, C], ignore_index=True)


# ---------------------------------------------------------------- B
def trade_one(S_in, S_out, idx, w, RM, ov):
    """backtest.run plus the rolls: per round trip, every roll day d with
    entry < d <= exit of a commodity of the basket costs one more round trip
    on its legs, at the close of d - 1. Returns the metrics and the daily net
    P&L with the rolls; also the largest gap between the round trips
    recomputed here and run's own totals (accounting check)."""
    r = backtest.run(S_in, S_out, idx, w, **ov)
    p = backtest._params(ov)
    rate, fixed = p["cost_bps"] / 1e4, p["cost_fixed_leg"]
    # Prices and capital per leg, to rebuild the shares of every round trip
    # (unit: signed dollars per leg, the gross capital split in proportion to |w|)
    P = np.exp(S_out[:, idx])
    unit = p["capital"] * w / np.abs(w).sum()
    legs = np.count_nonzero(w)
    extra = np.zeros(len(S_out))
    nets, cases, leg_rolls, check = [], 0, 0, 0.0
    for tr in r["trades"]:
        a, b = tr["entry"], tr["exit"]
        # Shares per leg, bought or sold at the entry close a and held to the exit close b
        sh = tr["side"] * unit / P[a]
        # Net P&L of the round trip before rolls; summed into check against run's total
        net = sh @ (P[b] - P[a]) - rate * (np.abs(sh * P[a]).sum() + np.abs(sh * P[b]).sum()) - 2 * legs * fixed
        check += net
        # Roll day while open: one more round trip on the rolled legs, at d - 1's close
        # (a round trip: close and reopen, twice the proportional cost and twice the fixed cost per leg)
        for d in range(a + 1, b + 1):
            on = RM[d, idx]
            if on.any():
                c = 2 * (rate * np.abs(sh[on] * P[d - 1, on]).sum() + on.sum() * fixed)
                extra[d - 1] += c
                net -= c
                cases += 1
                leg_rolls += int(on.sum())
        nets.append(net)
    daily = r["daily_net_pnl"] - extra
    n = r["n_trades"]
    return dict(gross_pnl=r["gross_pnl"], costs=r["costs"], roll_costs=extra.sum(), net_pnl=r["net_pnl"] - extra.sum(),
                net_return=(r["net_pnl"] - extra.sum()) / p["capital"], n_trades=n, n_stops=r["n_stops"],
                days_in_market=r["days_in_market"], days_per_trade=r["days_in_market"] / n if n else np.nan,
                win_share=np.mean(np.array(nets) > 0) if n else np.nan, roll_cases=cases, leg_rolls=leg_rolls,
                sharpe=EXP04.sharpe(daily)), daily, nets, abs(check - r["net_pnl"])


def trade_walk(X, cols, RM, rng, n_steps=None, **ov):
    """Every step: the minimum-nu basket and R random supports, K = 5."""
    subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
    rows, daily, nets, err = [], {}, {}, 0.0
    for s, t in enumerate(steps(len(X))[:n_steps], 1):
        S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        valid = np.flatnonzero(np.isfinite(nu))
        best = int(valid[np.argmin(nu[valid])])
        # The minimum-nu support, then R distinct random supports with a finite nu, drawn from rng
        picks = [("best", best)] + [(f"random_{j}", int(i)) for j, i in
                                    enumerate(rng.choice(valid, min(R, len(valid)), replace=False), 1)]
        # Trade each pick on the out-of-sample block with the roll mask of those days
        for name, i in picks:
            m, d, ns, e = trade_one(S_in, S_out, subsets[i], W[i], RM[t:t + cfg.T_OUT], {**BASE, **ov})
            err = max(err, e)
            rows.append(dict(step=s, basket=name, legs=" ".join(cols[j] for j in subsets[i]), nu=nu[i], **m))
            daily.setdefault(name, {})[s] = d
            nets.setdefault(name, {})[s] = ns
    return pd.DataFrame(rows), daily, nets, err


# Best vs random: whole-period and per-step measures, roll costs, Wilcoxon per step
def trading_summary(df, daily, nets):
    """Summary of one walk of trade_walk: a dict for "best" and one for "random" (whole-period medians
    over the R random series, per-step medians over the random baskets), with the Wilcoxon p of best
    against the median random basket per step, on the net P&L and on the Sharpe."""
    st = sorted(df.step.unique())
    # Whole period of one basket series: Sharpe, net P&L, annualised return, win share
    def whole(k):
        """Whole-period measures of basket series k: Sharpe, net P&L (dollars), annualised return
        (% of CAPITAL, 252 days a year) and the share of round trips with a positive net P&L."""
        d = np.concatenate([daily[k][s] for s in st])
        tr = [x for s in st for x in nets[k][s]]
        return dict(sharpe=EXP04.sharpe(d), net=d.sum(), ann_return=100 * d.mean() * 252 / cfg.CAPITAL,
                    win=np.mean(np.array(tr) > 0) if tr else np.nan)
    rnd = [k for k in daily if k.startswith("random_")]
    out = {"best": whole("best"), "random": pd.DataFrame([whole(k) for k in rnd]).median().to_dict()}
    # Per step: the best basket's row against the median over that step's random baskets
    per = {"best": df[df.basket == "best"].set_index("step"),
           "random": df[df.basket != "best"].groupby("step").median(numeric_only=True)}
    for k in ("best", "random"):
        g = per[k]
        sel = df[df.basket.eq("best") if k == "best" else df.basket.ne("best")]
        out[k].update(step_sharpe=g.sharpe.median(), trades=g.n_trades.mean(), days=g.days_per_trade.median(),
                      rolls=g.roll_cases.mean(),
                      roll_cost_share=sel.roll_costs.sum() / (sel.costs.sum() + sel.roll_costs.sum()))
    # pw(col): Wilcoxon signed-rank p of the per-step differences best - median random of col (1 if all zero)
    pw = lambda col: (lambda d: wilcoxon(d).pvalue if (d != 0).any() else 1.0)((per["best"][col] - per["random"][col]).dropna())
    out["best"].update(vs_random_net_p=pw("net_pnl"), vs_random_sharpe_p=pw("sharpe"))
    return out


# Part B: base walk and variants (costs, delay 0, oil only); accounting check, table, macros
def trading(X, rolls, rng_all, rng_oil, numbers, n_steps=None):
    """Part B on the corrected log prices X (days x 16) with the roll days rolls (days x commodities):
    the base walk, the cost and delay variants (16 series, stream rng_all) and oil only (rng_oil),
    the first n_steps steps (None = all). Returns the dict of walks and the per-step rows of all variants."""
    cols = list(X.columns)
    # Roll mask (day x series) from each series' commodity, all series and oil only
    RM = np.column_stack([rolls[commodity(c)].values for c in cols])
    oil = [c for c in cols if commodity(c) != "ng"]
    RMo = np.column_stack([rolls[commodity(c)].values for c in oil])
    seq_all = rng_all.bit_generator.state                  # the same random supports for base, costs, delay
    variants, err = {}, 0.0
    # Base, costs and delay 0: the stream restarts from the saved state before each walk
    for name, ov in (("base", {}), *((f"cost {c:g} bp", dict(cost_bps=c)) for c in cfg.ENERGY_COST_GRID),
                     ("delay 0", dict(exec_delay=0))):
        rng_all.bit_generator.state = seq_all
        variants[name] = trade_walk(X.values, cols, RM, rng_all, n_steps, **ov)
        err = max(err, variants[name][3])
    variants["oil only"] = trade_walk(X[oil].values, oil, RMo, rng_oil, n_steps)
    err = max(err, variants["oil only"][3])
    print(f"accounting: round trips recomputed from the trade log vs backtest.run, max |diff| {err:.1e} $")
    assert err < 1e-6
    print(f"\ntrading, out of sample, contiguous steps; {cfg.ENERGY_COST_BPS:g} bp per side + {cfg.ENERGY_COST_FIXED:g} $ per "
          f"leg on {cfg.CAPITAL:,.0f} $ unless stated; random = median over the {R} random series (whole period) or "
          f"over the {R} baskets of the step; p = Wilcoxon per step, best vs median random, on the net P&L (and Sharpe)")
    print(f"  {'variant':<12}{'basket':<8}{'Sharpe':>8}{'per step':>9}{'net $':>10}{'ann. %':>8}{'trades':>8}{'days':>6}"
          f"{'win':>6}{'rolls':>7}{'roll cost':>10}   p vs random")
    # Letters-only tags of the variants, for the macro names
    tags = {"base": "base", "cost 1 bp": "costlow", "cost 5 bp": "costhigh", "delay 0": "delayzero", "oil only": "oil"}
    # One line per variant and basket (best, median random), with the macros
    rows = []
    for name, (df, daily, nets, _) in variants.items():
        S = trading_summary(df, daily, nets)
        for k in ("best", "random"):
            m = S[k]
            pv = f"{m['vs_random_net_p']:.4f} ({m['vs_random_sharpe_p']:.4f})" if k == "best" else ""
            print(f"  {name:<12}{k:<8}{m['sharpe']:+8.2f}{m['step_sharpe']:+9.2f}{m['net']:+10.0f}{m['ann_return']:+8.2f}"
                  f"{m['trades']:8.2f}{m['days']:6.1f}{100 * m['win']:5.0f}%{m['rolls']:7.2f}{100 * m['roll_cost_share']:9.0f}%   {pv}")
            key = f"energy_trade_{tags[name]}_{k}"
            (numbers.set(f"{key}_sharpe", m["sharpe"], 2).set(f"{key}_step_sharpe", m["step_sharpe"], 2)
             .set(f"{key}_net", m["net"], 0).set(f"{key}_ann_return", m["ann_return"], 2)
             .set(f"{key}_trades", m["trades"], 2).set(f"{key}_days", m["days"], 1).set(f"{key}_win", 100 * m["win"], 0)
             .set(f"{key}_rolls", m["rolls"], 2).set(f"{key}_roll_cost_share", 100 * m["roll_cost_share"], 0))
            if k == "best":
                numbers.set(f"{key}_vs_random_p", p_value(m["vs_random_net_p"]))
                numbers.set(f"{key}_vs_random_sharpe_p", p_value(m["vs_random_sharpe_p"]))
        rows.append(df.assign(variant=name))
    print("  (rolls = positions open across a roll day per step, mean; roll cost = share of all costs)")
    return variants, pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- figures
# Figure: split-half Spearman per measure (median and IQR) at K = cfg.K, per horizon;
# energy corrected and raw, Treasury from exp14's CSV, noise
def figure_reliability(P):
    """Figure energy_reliability from part A's walk records P; returns the path of the saved figure."""
    use_thesis_style()
    tsy = pd.read_csv(cfg.RESULTS / "exp14_treasury.csv")
    groups = [("energy, corrected", P[P.source == "corrected"], ACCENT, "D"),
              ("energy, raw", P[P.source == "raw"], INK, "o"),
              ("Treasury (exp14)", tsy[tsy.source == "real"], MUTED, "s"),
              ("noise", P[P.source == "noise"], CLOUD, "^")]
    fig, axes = plt.subplots(1, len(cfg.ENERGY_HORIZONS), figsize=(5.4, 2.9), sharey=True)
    for ax, h in zip(axes, cfg.ENERGY_HORIZONS):
        for k, (label, g, color, mk) in enumerate(groups):
            v = np.array([q3(g[(g.K == cfg.K) & (g.measure == m) & (g.horizon == h)].value) for m in EXP14.MEASURES])
            # The four groups side by side around each measure
            xs = np.arange(len(EXP14.MEASURES)) + (k - 1.5) * 0.18
            ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=color,
                        ms=3.5, lw=0.8, capsize=0, label=label)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(range(len(EXP14.MEASURES)), ["$\\varphi^2$", "VR", "cross", "DF", "vol"], fontsize=7)
        ax.set_title(f"H = {h} days")
    axes[0].set_ylabel("Spearman, half 1 vs half 2")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save_figure(fig, "energy_reliability")


# Figure: cumulative net P&L (USD) of the minimum-nu basket, 16 series and oil only,
# against the 5th-95th percentile band of the random supports
def figure_equity(X, variants):
    """Figure energy_equity from the base and oil-only walks; returns the path of the saved figure."""
    use_thesis_style()
    df, daily, _, _ = variants["base"]
    st = sorted(df.step.unique())
    first = steps(len(X))[0]
    # Contiguous out-of-sample blocks: the dates run from the first decision day, len(st) x T_OUT of them
    dates = X.index[first:first + len(st) * cfg.T_OUT]
    # cum(k, dl): cumulative daily net P&L of basket series k over the steps
    cum = lambda k, dl: np.cumsum(np.concatenate([dl[k][s] for s in st]))
    cr = np.array([cum(k, daily) for k in daily if k.startswith("random_")])
    lo, mid, hi = np.percentile(cr, [5, 50, 95], axis=0)
    fig, ax = plt.subplots()
    ax.fill_between(dates, lo, hi, color=CLOUD, lw=0, label=f"{R} random supports, 5th-95th percentile")
    ax.plot(dates, mid, color=MUTED, lw=0.9, ls="--", label="random supports, median")
    ax.plot(dates, cum("best", variants["oil only"][1]), color=INK, lw=0.9, ls="-.", label=r"minimum-$\nu$, oil only")
    ax.plot(dates, cum("best", daily), color=ACCENT, lw=1.2, label=r"minimum-$\nu$, 16 series")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_ylabel("cumulative net P&L out of sample (USD)")
    ax.set_title(f"Energy futures, {len(st)} steps of {cfg.T_OUT} days, capital {cfg.CAPITAL:,.0f} USD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)   # below: the band fills the axes
    return save_figure(fig, "energy_equity")


# Part 0, then A and B (or a timed trial); CSVs, macros and the two figures
def main(trial=False):
    """Run part 0, then A and B, and write the two CSVs, the macros and the two figures. With
    trial=True, time A and B on a few steps, print an estimate for the full run and write nothing."""
    t0 = time.perf_counter()
    numbers = Numbers()
    print("=================== 0. data", flush=True)
    Xc, Xr, rolls = part0(numbers)
    # Separate streams: noise panels, random supports (16 series), oil-only supports
    s_noise, s_all, s_oil = np.random.SeedSequence(cfg.ENERGY_SEED).spawn(3)
    # Trial: A on the first n days, B on ENERGY_TRIAL_STEPS steps; timed, writes nothing
    if trial:
        # n: T_IN, then ENERGY_TRIAL_STEPS blocks of T_OUT days, plus the longest split-half horizon;
        # the throwaway Numbers() keep the trial's macros out of the store
        n = cfg.T_IN + cfg.T_OUT * cfg.ENERGY_TRIAL_STEPS + max(cfg.ENERGY_HORIZONS)
        full_steps = len(steps(len(Xc)))
        t1 = time.perf_counter()
        persistence(Xc.iloc[:n], Xr.iloc[:n], np.random.default_rng(s_noise), Numbers())
        ta = time.perf_counter() - t1
        t1 = time.perf_counter()
        trading(Xc, rolls, np.random.default_rng(s_all), np.random.default_rng(s_oil), Numbers(), cfg.ENERGY_TRIAL_STEPS)
        tb = time.perf_counter() - t1
        trial_steps = len(steps(n))
        print(f"\ntrial: part A {ta:.0f} s on {trial_steps} steps, part B {tb:.0f} s on {cfg.ENERGY_TRIAL_STEPS} steps; "
              f"estimate for {full_steps} steps: {(ta / trial_steps + tb / cfg.ENERGY_TRIAL_STEPS) * full_steps / 60:.1f} min")
        return
    t1 = time.perf_counter()
    print("\n=================== A. persistence", flush=True)
    P = persistence(Xc, Xr, np.random.default_rng(s_noise), numbers)
    print(f"({time.perf_counter() - t1:.0f} s)", flush=True)
    t2 = time.perf_counter()
    print("\n=================== B. trading", flush=True)
    variants, T = trading(Xc, rolls, np.random.default_rng(s_all), np.random.default_rng(s_oil), numbers)
    print(f"({time.perf_counter() - t2:.0f} s)", flush=True)
    # Outputs: the two CSVs, the macros, the two figures
    P.to_csv(cfg.RESULTS / "exp23_energy_persistence.csv", index=False)
    lead = ["variant", "step", "basket", "legs"]
    T[lead + [c for c in T.columns if c not in lead]].to_csv(cfg.RESULTS / "exp23_energy_trading.csv", index=False)
    numbers.write()
    print("\nfigure:", figure_reliability(P[P.part == "walk"]))
    print("figure:", figure_equity(Xc, variants))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time a few steps, write nothing")
    main(ap.parse_args().trial)
