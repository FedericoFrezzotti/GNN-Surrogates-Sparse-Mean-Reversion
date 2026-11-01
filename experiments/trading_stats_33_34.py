"""Trading statistics of exp33 and exp34, as in slide 19 of deck 06 of Statistics of Financial Markets.

A descriptive addition decided after the results: no test, no new run, no success rule. It reads only the daily series
already saved by exp33 (results/exp33_daily.parquet: gross returns per model, timing and seed) and exp34
(results/exp34_daily.parquet: gross returns and turnover per configuration, timing and seed). A strategy whose daily
series is not saved is skipped: exp33's residual reversals over 5 and 20 days (exp33b computed them without saving
the daily returns).

Convention of the deck: daily returns summed, not compounded. For each series of daily net returns r_t (gross minus
c bp per side times the turnover; c = 0 for exp33, 0 and 2 for exp34):
    net profit           sum of r_t (% of the capital), and its annual mean (sum / years, 252 days a year)
    maximum drawdown     the largest fall of the cumulative sum (starting at 0) from an earlier maximum, with the dates
                         of that maximum and of the minimum
    longest drawdown     the longest stretch of trading days below an earlier maximum (to the end of the period if
                         the curve never gets back)
    RRR                  annual net profit / maximum drawdown
    positive days        share of days with r_t > 0
    gross, cost          mean daily gross return and mean daily cost (c x turnover), in bp
For the networks every statistic is the mean over the 3 seeds of the statistic of each seed, as exp33's and exp34's
tables do for the Sharpe ratio; the drawdown dates are those of the seed whose maximum drawdown is the median of the
three. Check: the Sharpe ratio of each series (exp33's perf: 252 x mean / (sqrt(252) x population sd)) must equal the
one in exp33's and exp34's summaries within 0.01, or the script stops.

Outputs: results/trading_stats_33_34.csv (every series, the seeds one by one included) and the log; macros with the
prefix Tradstat.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src.reporting import Numbers

YEAR = 252
COSTS34 = (0.0, 2.0)                         # bp per side for exp34
TOL = 0.01                                   # the check on the Sharpe ratio
TIMINGS = {"paper": "(a)", "delay": "(b)"}
# Names in the tables and letters for the macros
NAMES33 = {"cnn": "CNN+Transformer", "fourier": "Fourier+FFN", "ou": "OU+threshold"}
NAMES34 = {"cnncost": "CNN with costs", "cnn": "CNN without costs", "rev20": "reversal 20 (k = 1)",
           "rev5": "reversal 5 (k = 10)", "ou": "OU (k = 20)"}
TAG33 = {"cnn": "cnn", "fourier": "fourier", "ou": "ou"}
TAG34 = {"cnncost": "cnnwith", "cnn": "cnnwithout", "rev20": "revtwenty", "rev5": "revfive", "ou": "ou"}
CTAG = {0.0: "zero", 2.0: "two"}


def sharpe(r):
    """exp33's perf: 252 x mean over sqrt(252) x population standard deviation."""
    r = np.asarray(r, float)
    return YEAR * r.mean() / (np.sqrt(YEAR) * r.std())


def stats(dates, net, gross, cost):
    """The deck's statistics of one series of daily net returns (fractions), with its gross returns and costs."""
    C = np.concatenate([[0.0], np.cumsum(net)])          # the cumulative sum, 0 before the first day
    peak = np.maximum.accumulate(C)
    dd = peak - C
    t = int(np.argmax(dd))                                # the trough of the largest drawdown
    p = int(np.argmax(C[:t + 1]))                         # its earlier maximum (the first, if several)
    # Days under water: C below its earlier maximum; the longest run (rows 1.. are the trading days)
    under = dd[1:] > 0
    longest, run_, open_end = 0, 0, False
    for i, u in enumerate(under):
        run_ = run_ + 1 if u else 0
        if run_ > longest:
            longest, open_end = run_, i == len(under) - 1
        elif run_ == longest and i == len(under) - 1 and u:
            open_end = True
    years = len(net) / YEAR
    day = lambda i: str(pd.Timestamp(dates[max(i - 1, 0)]).date())    # C[i] is the close of day i - 1 (C[0]: the start)
    return dict(days=len(net), net_sum=100 * net.sum(), net_annual=100 * net.sum() / years, max_dd=100 * dd[t],
                dd_peak=day(p) if p > 0 else f"start ({day(1)})", dd_trough=day(t), dd_longest=longest,
                dd_longest_open=open_end, rrr=(net.sum() / years) / dd[t] if dd[t] > 0 else np.nan,
                positive=100 * (net > 0).mean(), gross_day_bp=1e4 * gross.mean(), cost_day_bp=1e4 * cost.mean(), sharpe=sharpe(net))


def series33():
    """exp33's saved series: (model, timing, seed) -> dates, gross returns (no costs in exp33)."""
    d = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet").sort_values("date")
    return {(m, tm, str(s)): g for (m, tm, s), g in d.groupby(["model", "timing", "seed"])}


def series34():
    """exp34's saved series: (configuration, timing, seed) -> dates, gross returns and turnover."""
    d = pd.read_parquet(cfg.RESULTS / "exp34_daily.parquet").sort_values("date")
    return {(c, tm, str(s)): g for (c, tm, s), g in d.groupby(["config", "timing", "seed"])}


def one_row(exp, strat, tm, cost, seeds, frames, ref, log):
    """The statistics of a strategy at one timing and cost: per seed, then the mean over the seeds (networks); every
    Sharpe ratio checked against the summary (ref: seed -> Sharpe)."""
    rows = []
    for s in seeds:
        g = frames[s]
        gross = g[g.columns[g.columns.isin(["ret", "gross"])][0]].to_numpy()
        cost_d = cost / 1e4 * g.turnover.to_numpy() if "turnover" in g else np.zeros(len(g))
        r = stats(g.date.to_numpy(), gross - cost_d, gross, cost_d)
        want = ref[s]
        if abs(r["sharpe"] - want) > TOL:
            log(f"CHECK FAILED: {exp} {strat} {tm} {cost} bp seed {s}: Sharpe {r['sharpe']:.4f} against the summary's {want:.4f}")
            raise SystemExit("the Sharpe ratio of a series does not match its summary: stopped")
        rows.append(dict(exp=exp, strategy=strat, timing=tm, cost_bp=cost, seed=s, **r, sharpe_summary=want))
    if len(rows) == 1:
        return rows
    S = pd.DataFrame(rows)
    num = ["days", "net_sum", "net_annual", "max_dd", "dd_longest", "rrr", "positive", "gross_day_bp", "cost_day_bp", "sharpe"]
    mean = {c: S[c].mean() for c in num}
    # The drawdown dates: those of the seed whose maximum drawdown is the median of the three
    mid = S.iloc[int(np.argsort(S.max_dd.to_numpy())[len(S) // 2])]
    want = ref["mean"]
    if abs(mean["sharpe"] - want) > TOL:
        log(f"CHECK FAILED: {exp} {strat} {tm} {cost} bp, mean over seeds: Sharpe {mean['sharpe']:.4f} against {want:.4f}")
        raise SystemExit("the mean Sharpe ratio over the seeds does not match the summary: stopped")
    rows.append(dict(exp=exp, strategy=strat, timing=tm, cost_bp=cost, seed="mean", **mean, dd_peak=mid.dd_peak,
                     dd_trough=mid.dd_trough, dd_longest_open=bool(S.dd_longest_open.any()), sharpe_summary=want,
                     dd_seed=mid.seed))
    return rows


def main(log=print):
    t0 = time.perf_counter()
    rows = []
    # exp33: gross, timings (a) and (b); the summary's Sharpe per seed and their mean ("-" for OU)
    F = series33()
    S33 = pd.read_csv(cfg.RESULTS / "exp33_summary.csv", dtype={"seed": str})
    for m in NAMES33:
        for tm in TIMINGS:
            seeds = sorted(s for (mm, t, s) in F if mm == m and t == tm)
            frames = {s: F[(m, tm, s)] for s in seeds}
            sel = S33[(S33.model == m) & (S33.timing == tm)]
            ref = dict(zip(sel.seed, sel.sharpe))
            if m == "ou":                                     # one series, stored with seed 1; its summary row is "-"
                ref = {seeds[0]: ref["-"]}
            rows += one_row("exp33", m, tm, 0.0, seeds, frames, ref, log)
    # exp34: timings (a) and (b), net at 0 and 2 bp per side
    F = series34()
    S34 = pd.read_csv(cfg.RESULTS / "exp34_summary.csv", dtype={"seed": str, "cost_bp": str})
    for c in NAMES34:
        for tm in TIMINGS:
            seeds = sorted(s for (cc, t, s) in F if cc == c and t == tm)
            frames = {s: F[(c, tm, s)] for s in seeds}
            for cost in COSTS34:
                sel = S34[(S34.config == c) & (S34.timing == tm) & (S34.cost_bp == str(cost))]
                rows += one_row("exp34", c, tm, cost, seeds, frames, dict(zip(sel.seed, sel.sharpe)), log)
    T = pd.DataFrame(rows)
    T.to_csv(cfg.RESULTS / "trading_stats_33_34.csv", index=False)
    n_series = int((T.seed != "mean").sum())
    log(f"trading statistics of exp33 and exp34 (descriptive, decided after the results; no test, no new run)\n"
        f"series read: {n_series}; every Sharpe ratio within {TOL} of its summary (largest gap "
        f"{(T.sharpe - T.sharpe_summary).abs().max():.2e})\n"
        f"skipped: exp33's residual reversals over 5 and 20 days (exp33b did not save their daily returns)\n")
    pd.set_option("display.width", 250)
    # One row per strategy, timing and cost: the mean over the seeds for a network, the single series otherwise
    single = T.groupby(["exp", "strategy", "timing", "cost_bp"]).seed.transform("nunique") == 1
    shown = T[(T.seed == "mean") | single].assign(timing=lambda x: x.timing.map(TIMINGS),
                                                  dd_longest=lambda x: [f"{v:.0f}" + (" (open)" if o else "")
                                                                        for v, o in zip(x.dd_longest, x.dd_longest_open)])
    cols = ["strategy", "timing", "cost_bp", "net_sum", "net_annual", "max_dd", "dd_peak", "dd_trough", "dd_longest", "rrr",
            "positive", "gross_day_bp", "cost_day_bp", "sharpe"]
    for exp, names in (("exp33", NAMES33), ("exp34", NAMES34)):
        X = shown[shown.exp == exp].assign(strategy=lambda x: x.strategy.map(names))
        log(f"=================== {exp}" + (" (gross)" if exp == "exp33" else " (net at 0 and 2 bp per side)") +
            ": net_sum and net_annual in % of the capital (sums of daily returns), max_dd in %, dd_longest in trading days "
            "(open: not recovered by the end), rrr = net_annual / max_dd, positive = % of days, gross and cost: mean per "
            "day in bp; networks: mean over the 3 seeds (drawdown dates: the seed with the median drawdown)")
        log(X[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        log("")
    log("per seed (networks), with the summary's Sharpe:")
    log(T[~T.seed.isin(["mean"]) & ~single][["exp", "strategy", "timing", "cost_bp", "seed", "net_sum", "max_dd", "dd_peak",
                                              "dd_trough", "dd_longest", "rrr", "positive", "sharpe", "sharpe_summary"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    write_macros(T)
    log(f"\ntime: {time.perf_counter() - t0:.1f} s")
    return T


def write_macros(T):
    """Macros with the prefix Tradstat (letters only): exp33 (Repl) gross, exp34 (Cost) at 0 and 2 bp."""
    n = Numbers()
    single = T.groupby(["exp", "strategy", "timing", "cost_bp"]).seed.transform("nunique") == 1
    X = T[(T.seed == "mean") | single]
    for r in X.itertuples():
        if r.exp == "exp33":
            k = f"tradstat_repl_{TAG33[r.strategy]}_{r.timing}"
        else:
            k = f"tradstat_cost_{TAG34[r.strategy]}_{r.timing}_{CTAG[r.cost_bp]}"
        (n.set(f"{k}_netsum", r.net_sum, 1).set(f"{k}_netannual", r.net_annual, 2).set(f"{k}_maxdd", r.max_dd, 1)
         .set(f"{k}_ddpeak", r.dd_peak).set(f"{k}_ddtrough", r.dd_trough).set(f"{k}_dddays", r.dd_longest, 0)
         .set(f"{k}_rrr", r.rrr, 2).set(f"{k}_positive", r.positive, 1).set(f"{k}_grossbp", r.gross_day_bp, 2)
         .set(f"{k}_costbp", r.cost_day_bp, 2))
    n.write()


if __name__ == "__main__":
    main()
