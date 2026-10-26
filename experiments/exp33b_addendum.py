"""Addendum to exp33, descriptive, decided after its results: it changes
neither R1 nor R2. No training, no data after 2016-12-31.

On exp33's residuals and test period (decisions from 2010-02-08, returns on the
common days 2010-02-09 .. 2016-12-30), timings (a) and (b):
  1. Simple rules: residual reversal over 5 and 20 days (+1 on the 34 most
     negative cumulative residuals, -1 on the 34 most positive, exp32's
     construction on exp33's residuals), stock weights Phi' w / ||Phi' w||_1 as
     for the networks. Sharpe, mu, sigma, turnover, break-even. Ledoit-Wolf HAC
     between CNN+Transformer (each seed and the mean of their daily returns) and
     the better of the two rules, per timing.
  2. Cost curve: net Sharpe at 0, 0.5, 1, 2 and 5 bp per side. OU and the rules
     from their daily turnover. exp33 did not save the networks' weights or daily
     turnover, only their daily returns and mean turnover: their curve is exact
     in the mean and approximate in the volatility (sd of the net = sd of the
     gross); the error of that approximation is measured on OU and the rules.
  3. Scale: where the paper normalises; volatility of our residuals and stocks
     in the test period and in 2006-2009; equally weighted residuals and stocks
     against the paper's Table A.VI; OU (no training) in 2006-2009 and on random
     sub-universes of 100 and 200 stocks; gross stock exposure per unit of
     residual exposure, effective number of stocks.
  4. Correlation of the daily P&L of CNN, Fourier, OU and the two rules.
"""
import sys, pathlib, time, importlib.util, math
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd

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


EXP33 = _load("exp33_gpz_replication")       # residuals, OU, stock weights, perf
EXP32 = EXP33.EXP32                          # lw_sharpe_test
TIMINGS = EXP33.TIMINGS
SEED_TAGS = EXP33.SEED_TAGS
YEAR = EXP33.YEAR
# The reversal rules by name, with their window in days
RULES = {f"rev{L}": L for L in cfg.REPL_REV_DAYS}
# Names and numbers spelt in letters for the LaTeX macros (letters only)
TAGS = {"ou": "ou", "fourier": "fourier", "cnn": "cnn", "rev5": "revfive", "rev20": "revtwenty"}
COST_TAGS = {0.0: "zero", 0.5: "half", 1.0: "one", 2.0: "two", 5.0: "five"}
N_TAGS = {100: "hundred", 200: "twohundred"}


def reversal_weights(x, L, n_side):
    """Residual weights of the reversal over L days on windows x (days, N, 30):
    the cumulative residual of the last L days; +1 on the n_side lowest, -1 on
    the n_side highest (ties by position)."""
    # x is the cumulated path: the last value minus the one L days before it is the sum of the last L residuals
    c = x[..., -1] - x[..., -1 - L] if L < x.shape[-1] else x[..., -1]
    # Rank the stocks of each day: long the residuals that fell most, short those that rose most
    order = np.argsort(c, axis=1, kind="stable")
    w = np.zeros(c.shape)
    rows = np.arange(len(c))[:, None]
    w[rows, order[:, :n_side]] = 1.0
    w[rows, order[:, -n_side:]] = -1.0
    return w


def rule_returns(w_eps, Q, B, X, days):
    """Stock weights on the decision days `days` (the first one only for the
    turnover of timing (b)); returns on days[2:] with timing (a) (weights of the
    same day) and (b) (weights of the day before), each with its turnover,
    and the ratio ||Phi' w||_1 / ||w||_1 and the effective number of stocks."""
    WR = EXP33.stock_weights(w_eps, Q[days], B[days])
    # Turnover of each decision, ||w^R_d - w^R_{d-1}||_1 (NaN for the first)
    to = np.r_[np.nan, np.abs(np.diff(WR, axis=0)).sum(1)]
    # Gross stock exposure per unit of residual exposure ||Phi' w||_1 / ||w||_1, and the effective number of
    # stocks 1 / sum (w^R)^2 (the stock weights have ||w^R||_1 = 1)
    raw = w_eps - np.einsum("dnk,dk->dn", Q[days], np.einsum("dnk,dn->dk", B[days], w_eps))
    l1w = np.abs(w_eps).sum(1)
    gross = np.divide(np.abs(raw).sum(1), l1w, out=np.full(len(days), np.nan), where=l1w > 0)
    eff = np.divide(1.0, (WR ** 2).sum(1), out=np.full(len(days), np.nan), where=(WR ** 2).sum(1) > 0)
    # Returns on days[2:]: (a) the weights of the same row, (b) those of the row before; active = mean number of
    # residual positions
    return dict(paper=((WR[2:] * X[days[2:]]).sum(1), to[2:]),
                delay=((WR[1:-1] * X[days[2:]]).sum(1), to[1:-1]),
                gross_ratio=float(np.nanmean(gross[2:])), eff_n=float(np.nanmean(eff[2:])),
                active=float(np.mean((w_eps[2:] != 0).sum(1))))


def main():
    """Parts 1-4 of the addendum on exp33's residuals and test period; reads exp33's daily returns and summary,
    writes results/exp33b_* and the Repl macros of the addendum."""
    t0 = time.perf_counter()
    numbers, log, spec = Numbers(), print, EXP33.Spec()
    dates, X, names, holidays = EXP33.stage1_data()
    D, N = X.shape
    assert dates.max() <= pd.Timestamp(cfg.REPL_END)
    T0 = spec.first_test
    days = np.arange(T0 - 1, D)                            # decisions; returns on T0 + 1 .. D - 1
    ret_days = dates[days[2:]]
    log(f"{N} stocks, test returns {ret_days[0].date()} to {ret_days[-1].date()} ({len(ret_days)} days)", flush=True)
    Q, B, eps = EXP33.residual_pass(X, spec)
    x = EXP33.signal_inputs(eps, spec)
    log(f"residuals: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    # ---- daily returns and turnover: OU and the two rules recomputed, networks from exp33
    ex = {"ou": rule_returns(EXP33.ou_weights(x[days]), Q, B, X, days)}
    for k, L in RULES.items():
        ex[k] = rule_returns(reversal_weights(x[days], L, cfg.RESID_DECILE), Q, B, X, days)
    # exp33 saved the networks' daily returns and, in its summary, their mean turnover only
    saved = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet")
    summ = pd.read_csv(cfg.RESULTS / "exp33_summary.csv")
    for tm in TIMINGS:                                     # OU recomputed here = OU of exp33
        old = saved[(saved.model == "ou") & (saved.timing == tm)].sort_values("date")
        assert np.array_equal(old.date.values, ret_days.values)
        gap = float(np.max(np.abs(old.ret.values - ex["ou"][tm][0])))
        assert gap < 1e-12, gap
    # nets[(model, timing, seed)] = (daily returns on the test days, mean turnover); the turnover is that of the
    # weights, the same in both timings (exp33's timing (a) row)
    nets = {}
    for k in ("fourier", "cnn"):
        for tm in TIMINGS:
            sub = saved[(saved.model == k) & (saved.timing == tm)]
            for s in range(cfg.REPL_SEEDS):
                r = sub[sub.seed == s + 1].sort_values("date")
                assert np.array_equal(r.date.values, ret_days.values)
                to = float(summ[(summ.model == k) & (summ.timing == "paper") & (summ.seed == str(s + 1))].turnover.iloc[0])
                nets[(k, tm, s)] = (r.ret.values, to)

    # ---- 1. simple rules and Ledoit-Wolf
    rows = []
    for k in ("ou", *RULES):
        for tm in TIMINGS:
            r, to = ex[k][tm]
            rows.append(dict(model=k, timing=tm, **EXP33.perf(r), turnover=float(to.mean()),
                             breakeven_bp=r.mean() / to.mean() * 1e4))
    R = pd.DataFrame(rows)
    # The better of the two reversals by gross Sharpe, per timing; the CNN against it, each seed and the mean of the
    # seeds' daily returns
    best = {tm: max(RULES, key=lambda k: float(R[(R.model == k) & (R.timing == tm)].sharpe.iloc[0])) for tm in TIMINGS}
    lw = []
    for tm in TIMINGS:
        rule = ex[best[tm]][tm][0]
        cnn = [nets[("cnn", tm, s)][0] for s in range(cfg.REPL_SEEDS)]
        for tag, r in [*zip(SEED_TAGS, cnn), ("mean", np.mean(cnn, axis=0))]:
            t = EXP32.lw_sharpe_test(r, rule)
            lw.append(dict(timing=tm, cnn=tag, rule=best[tm], sharpe_cnn=EXP33.perf(r)["sharpe"],
                           sharpe_rule=EXP33.perf(rule)["sharpe"], diff=t["diff"] * math.sqrt(YEAR), p=t["p"]))
    LW = pd.DataFrame(lw)

    # ---- 2. cost curves (networks: exact mean, sd of the gross; the error measured on OU and the rules)
    crow, approx_err = [], 0.0
    for k in ("ou", *RULES):
        for tm in TIMINGS:
            r, to = ex[k][tm]
            for c in cfg.REPL_COSTS_BP:
                # Net = gross - c bp x turnover: exact with the daily turnover, approximate with its mean (the
                # networks' case)
                exact = EXP33.perf(r - c / 1e4 * to)["sharpe"]
                approx = EXP33.perf(r - c / 1e4 * to.mean())["sharpe"]
                approx_err = max(approx_err, abs(exact - approx))
                crow.append(dict(model=k, timing=tm, seed="-", cost_bp=c, sharpe=exact, exact=True))
    for k in ("fourier", "cnn"):
        for tm in TIMINGS:
            for c in cfg.REPL_COSTS_BP:
                per = [EXP33.perf(nets[(k, tm, s)][0] - c / 1e4 * nets[(k, tm, s)][1])["sharpe"]
                       for s in range(cfg.REPL_SEEDS)]
                for s, v in enumerate(per):
                    crow.append(dict(model=k, timing=tm, seed=str(s + 1), cost_bp=c, sharpe=v, exact=False))
                crow.append(dict(model=k, timing=tm, seed="mean", cost_bp=c, sharpe=float(np.mean(per)), exact=False))
    C = pd.DataFrame(crow)

    # ---- 3. scale
    pre = np.arange(spec.first_residual, T0)               # residuals before the test period (2006-01 .. 2010-02)
    test = days[2:]
    sc = {}
    for tag, dd in (("pre", pre), ("test", test)):
        sc[f"resid_vol_{tag}"] = float(np.mean(eps[dd].std(0) * math.sqrt(YEAR)))
        sc[f"stock_vol_{tag}"] = float(np.mean(X[dd].std(0) * math.sqrt(YEAR)))
        for name, series in (("ew_resid", eps[dd].mean(1)), ("ew_stocks", X[dd].mean(1))):
            p = EXP33.perf(series)
            sc[f"{name}_mu_{tag}"], sc[f"{name}_sigma_{tag}"], sc[f"{name}_sharpe_{tag}"] = p["mu"], p["sigma"], p["sharpe"]
    # OU before the test period (no training needed): decisions from the day before the first full input (no
    # position there), returns from the third decision day as in rule_returns
    ou_pre_days = np.arange(spec.first_residual + spec.lookback - 1, T0)
    ou_pre = rule_returns(EXP33.ou_weights(x[ou_pre_days]), Q, B, X, ou_pre_days)["paper"][0]
    p = EXP33.perf(ou_pre)
    sc["ou_pre_sharpe"], sc["ou_pre_mu"], sc["ou_pre_sigma"] = p["sharpe"], p["mu"], p["sigma"]
    sc["ou_pre_start"] = str(dates[ou_pre_days[2]].date())
    for k in ("ou", "rev5"):
        sc[f"gross_ratio_{k}"], sc[f"eff_n_{k}"] = ex[k]["gross_ratio"], ex[k]["eff_n"]
    sc["ou_active"] = ex["ou"]["active"]
    p = EXP33.perf(ex["ou"]["paper"][0])
    sc["ou_n_full_sharpe"], sc["ou_n_full_mu"], sc["ou_n_full_sigma"] = p["sharpe"], p["mu"], p["sigma"]
    sc["eff_n_ou_full"] = ex["ou"]["eff_n"]
    # Random sub-universes (a seed per size): residuals recomputed on their stocks only, then OU on the test days
    for n in cfg.REPL_SUBSETS:
        cols = np.sort(np.random.default_rng((cfg.REPL_SEED, 1, n)).choice(N, n, replace=False))
        Qn, Bn, en = EXP33.residual_pass(X[:, cols], spec)
        xn = EXP33.signal_inputs(en, spec)
        res = rule_returns(EXP33.ou_weights(xn[days]), Qn, Bn, X[:, cols], days)
        p = EXP33.perf(res["paper"][0])
        sc[f"ou_n_{n}_sharpe"], sc[f"ou_n_{n}_mu"], sc[f"ou_n_{n}_sigma"] = p["sharpe"], p["mu"], p["sigma"]
        sc[f"eff_n_ou_{n}"] = res["eff_n"]
        sc[f"resid_vol_test_{n}"] = float(np.mean(en[test].std(0) * math.sqrt(YEAR)))
        log(f"  sub-universe {n}: OU SR {p['sharpe']:+.2f} mu {100 * p['mu']:.1f}% sigma {100 * p['sigma']:.1f}%",
            flush=True)
    SC = pd.DataFrame([dict(item=k, value=v) for k, v in sc.items()])

    # ---- 4. correlations of the daily P&L
    corr = {}
    # The networks enter with the mean of the daily returns of their 3 seeds
    for tm in TIMINGS:
        series = {"cnn": np.mean([nets[("cnn", tm, s)][0] for s in range(cfg.REPL_SEEDS)], axis=0),
                  "fourier": np.mean([nets[("fourier", tm, s)][0] for s in range(cfg.REPL_SEEDS)], axis=0),
                  "ou": ex["ou"][tm][0], **{k: ex[k][tm][0] for k in RULES}}
        corr[tm] = pd.DataFrame(series).corr()
    CR = pd.concat({tm: c for tm, c in corr.items()}, names=["timing", "model"]).reset_index()

    # ---- outputs
    R.to_csv(cfg.RESULTS / "exp33b_rules.csv", index=False)
    LW.to_csv(cfg.RESULTS / "exp33b_lw.csv", index=False)
    C.to_csv(cfg.RESULTS / "exp33b_costs.csv", index=False)
    SC.to_csv(cfg.RESULTS / "exp33b_scale.csv", index=False)
    CR.to_csv(cfg.RESULTS / "exp33b_corr.csv", index=False)

    pd.set_option("display.width", 200)
    log("\n1. simple rules (gross):")
    log(R.round(4).to_string(index=False))
    log("\nLedoit-Wolf, CNN+Transformer against the better rule:")
    log(LW.round(4).to_string(index=False))
    log(f"\n2. net Sharpe (networks: mean of the 3 seeds, sd of the gross; largest error of that approximation on "
        f"OU and the rules {approx_err:.4f}):")
    cm = C[C.seed.isin(["-", "mean"])].pivot_table(index=["model", "timing"], columns="cost_bp", values="sharpe")
    log(cm.round(2).to_string())
    log("\n3. scale:")
    for k, v in sc.items():
        log(f"  {k}: {v if isinstance(v, str) else round(v, 4)}")
    log("\n4. correlations of the daily P&L:")
    for tm in TIMINGS:
        log(f"  timing {tm}:\n{corr[tm].round(2).to_string()}")

    # ---- macros
    for _, r in R.iterrows():
        if r.model == "ou":
            continue
        key = f"repl_{TAGS[r.model]}_{r.timing}"
        numbers.set(f"{key}_sharpe", r.sharpe, 2).set(f"{key}_mu", 100 * r.mu, 1)
        numbers.set(f"{key}_sigma", 100 * r.sigma, 1).set(f"{key}_breakeven", r.breakeven_bp, 2)
        numbers.set(f"repl_{TAGS[r.model]}_turnover", r.turnover, 2)
    for _, r in LW.iterrows():
        numbers.set(f"repl_lw_rule_{r.timing}_{r.cnn}_p", p_value(r.p))
        numbers.set(f"repl_lw_rule_{r.timing}_{r.cnn}_diff", r["diff"], 2)
    for tm in TIMINGS:
        numbers.set(f"repl_best_rule_{tm}", RULES[best[tm]], 0)
    for _, r in C[C.seed.isin(["-", "mean"])].iterrows():
        sfx = "" if r.exact else "_approx"
        numbers.set(f"repl_cost_{TAGS[r.model]}_{r.timing}_{COST_TAGS[r.cost_bp]}{sfx}", r.sharpe, 2)
    numbers.set("repl_cost_approx_error", approx_err, 3)
    # Scale items: mu, sigma and volatilities in percent with one decimal, the others with two; digits in the
    # names spelt in letters
    pct = ("mu", "sigma", "vol")
    for k, v in sc.items():
        if isinstance(v, str):
            numbers.set(f"repl_scale_{k}", v)
            continue
        name = k.replace("rev5", TAGS["rev5"])
        for n, t in N_TAGS.items():
            name = name.replace(f"_{n}", f"_{t}")
        numbers.set(f"repl_scale_{name}", 100 * v if any(p in k for p in pct) else v,
                    1 if any(p in k for p in pct) else 2)
    for k, (sr, mu, sd) in cfg.REPL_PAPER_EW.items():
        numbers.set(f"repl_paper_ew_{k}_sharpe", sr, 2).set(f"repl_paper_ew_{k}_mu", 100 * mu, 1)
        numbers.set(f"repl_paper_ew_{k}_sigma", 100 * sd, 1)
    # Correlation macros for timing (a) only
    tm = "paper"
    for a, b in combinations(["cnn", "fourier", "ou", *RULES], 2):
        numbers.set(f"repl_corr_{TAGS[a]}_{TAGS[b]}", float(corr[tm].loc[a, b]), 2)
    numbers.write()
    log(f"\ntotal {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
