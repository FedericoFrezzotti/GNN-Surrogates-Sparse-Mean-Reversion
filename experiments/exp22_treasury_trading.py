"""Trading the minimum-nu basket on the Treasury curve: does it pay?

In exp14 / exp16 nu predicts the out-of-sample persistence on the Treasury
yields, and the minimum-nu basket is a butterfly that reverts in a couple of
days out of sample. Here it is traded, with the P&L in rates (src.rates):
basket value b_t = sum_i w_i y_i in basis points, positions in DV01
(RATES_DV01 dollars per basis point of b), cost RATES_COST_BP basis points of
yield per leg per execution. The signal is the frozen rule of src.backtest.

Walk-forward on exp14's steps (T_IN in sample, T_OUT out, contiguous out of
sample, all the series of load_yields). At every step:
    best     the minimum-nu support among all C(N, K), eigenvector weights
    random   WF_RANDOM random supports, eigenvector weights (as exp04)
    fly      the textbook butterfly TSYTRADE_FLY, unit norm, the same at every step
    insample the best basket traded in sample, after Z_LOOKBACK warm-up days
             (the collapse, as exp04)
Whole period: daily net P&L concatenated over the steps, Sharpe (flat days
included, as exp04), t of the mean daily P&L, net P&L, round trips per step,
days per round trip, share of round trips with a positive net P&L. Per step:
Wilcoxon of best against the median of the random baskets and against fly.

Robustness at RATES_COST_BP: costs RATES_COST_GRID, execution delay 0,
without the short maturities TSY_SHORT, only the steps whose in-sample and
out-of-sample days avoid the zero-rate years TSY_ZLB, K = 3.

Checks first: src.rates.self_test (positions identical to backtest.run,
accounting, signal, noise); backtest.self_test; exp03's first window (delay 0
and default) and exp04's first step of its first universe, recomputed and
compared with their CSVs; every out-of-sample position of the base run
compared with backtest.run on the same series.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src import rates, backtest
from src.data_io import load_yields, load_prices, draw_window
from src.estimation import fit_var1, covariance
from src.selection import all_subsets, enumerate_subsets
from src.features import support_nu, basket, phi2_rows, half_life_rows
from src.diagnostics import phi2, basket_series
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Load a sibling experiment script by file path, to reuse its functions and constants
def _load(name):
    """Import experiments/<name>.py as a module (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP03 = _load("exp03_trading")               # N_TOP, KEEP
EXP04 = _load("exp04_walkforward")           # sharpe, trade
EXP16 = _load("exp16_treasury_deep")         # steps, maturity
# Shorthands: random supports per step, days of the z-score window (also the in-sample warm-up)
R = cfg.WF_RANDOM
L = cfg.Z_LOOKBACK
SELECTIONS = ("best", "random", "fly", "insample")
# Letters-only tags of the selections, for the LaTeX macro names
SEL_TAGS = {"best": "best", "random": "random", "fly": "fly", "insample": "insample"}
# Caveats of the rates P&L, printed with the results
WARNINGS = (
    "P&L from yield changes only: no carry, roll-down, financing (repo) or convexity.",
    "Constant-maturity yields are not traded instruments: each series is a rolling par-yield fit, so a "
    "position here stands for a DV01-matched position in the bonds nearest to each maturity.",
    "DV01 per leg is fixed at entry (RATES_DV01 x w_i) and not rebalanced while yields move.",
    "Positions are sized in DV01, not in capital: dollar figures are per $100/bp of basket DV01; "
    "Sharpe and t do not depend on the size.",
    "Costs are a flat bid-ask in bp of yield per leg; no market impact, no fees; execution at the "
    "end-of-day fix, EXEC_DELAY days after the signal.",
    "The z-score rule is the frozen equity rule (20-day window, entry 2, exit 0, stop 4), not tuned "
    "to baskets that revert in two or three days.",
    "t assumes independent daily P&L; positions last several days, so the daily P&L is autocorrelated "
    "and t overstates the evidence.",
)


# Column indices and unit-norm weights of the textbook butterfly TSYTRADE_FLY
def fly(cols):
    """Butterfly TSYTRADE_FLY on the yield columns cols: (column indices, weights scaled to unit L2 norm)."""
    idx = [cols.index(c) for c, _ in cfg.TSYTRADE_FLY]
    w = np.array([x for _, x in cfg.TSYTRADE_FLY])
    return idx, w / np.linalg.norm(w)


# The overrides without the rates-only ones (rates_*), for backtest's own functions
def bt_overrides(ov):
    """Copy of the overrides ov without the rates_* keys, which backtest would reject as unknown."""
    return {k: v for k, v in ov.items() if not k.startswith("rates_")}


# ---------------------------------------------------------------- checks
def legacy_checks():
    """backtest.self_test, exp03's first window (delay 0 and default) and
    exp04's first step of its first universe, against their CSVs."""
    st = backtest.self_test(cfg.SEED)
    flags = {k: v for k, v in st.items() if k.endswith("_ok")}
    # exp03's first window: the N_TOP lowest-nu supports and N_TOP random ones
    prices, subsets = load_prices(), all_subsets()
    rng = np.random.default_rng(cfg.SEED)                    # exp03 = exp01's stream
    S_in, S_out, _, start = draw_window(prices, rng)
    nu, W, _ = enumerate_subsets(fit_var1(S_in), covariance(S_in), subsets)
    f2 = np.array([phi2(basket_series(S_out, subsets[i], W[i])) for i in range(len(subsets))])
    ok = np.isfinite(nu) & np.isfinite(f2)
    top = np.argsort(np.where(ok, nu, np.inf))[:EXP03.N_TOP]
    rand = rng.choice(np.flatnonzero(ok), EXP03.N_TOP, False)
    # Trade them again at delay 0 and at the default delay; largest gap to exp03's CSVs
    dev03 = {}
    for delay, name in ((0, "exp03_trading_delay0.csv"), (cfg.EXEC_DELAY, "exp03_trading.csv")):
        ref = pd.read_csv(cfg.RESULTS / name)
        ref = ref[ref.window == 1][EXP03.KEEP].to_numpy(float)
        mine = np.array([[run_[k] for k in EXP03.KEEP] for run_ in
                         (backtest.run(S_in, S_out, subsets[i], W[i], exec_delay=delay)
                          for i in np.concatenate([top, rand]))], float)
        dev03[delay] = float(np.max(np.abs(mine - ref)))
    rng = np.random.default_rng(cfg.WF_SEED)                 # exp04's stream: universes, then the picks
    # Every universe is drawn, as exp04 does, so the picks below start at the same point of the stream;
    # the first universe is kept
    cols = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)][0]
    X = prices[cols].values
    # exp04's first decision day: T_IN days in sample before it, T_OUT out of sample from it
    t = cfg.T_IN
    S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
    nu, W, _ = enumerate_subsets(fit_var1(S_in), covariance(S_in), subsets)
    valid = np.isfinite(nu)
    # exp04's first step: best and R random baskets, traded in and out of sample as exp04
    picks = [int(np.argmin(np.where(valid, nu, np.inf)))] + list(rng.choice(np.flatnonzero(valid), R, replace=False))
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    ref = wf[(wf.universe == 1) & (wf.step == 1)]
    # The numeric metrics of exp04's CSV, in and out of sample (oos_start is a date)
    keys = [c for c in ref.columns if c.startswith(("is_", "oos_")) and c != "oos_start"]
    mine = []
    for i in picks:
        m_is, _ = EXP04.trade("is", S_in[:L], S_in[L:], subsets[i], W[i])
        m_oos, _ = EXP04.trade("oos", S_in, S_out, subsets[i], W[i])
        mine.append([{**m_is, **m_oos}[k] for k in keys])
    a, b = np.array(mine, float), ref[keys].to_numpy(float)
    dev04 = float(np.nanmax(np.abs(a - b)))
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    return flags, dev03, dev04, same_nan, str(start.date())


# ---------------------------------------------------------------- walk-forward
def walk(Y, K, rng, check=False, **ov):
    """Every step: best, R random, fly out of sample, best in sample. Per-step
    rows, and per selection the daily net P&L and the round trips of every step."""
    X, cols = Y.values, list(Y.columns)
    subsets = np.array(list(combinations(range(X.shape[1]), K)))
    f_idx, f_w = fly(cols)
    rows, daily, trades, mismatch = [], {}, {}, 0
    # Step s, decision day t: estimate on the T_IN days before t, trade the T_OUT days from t; the
    # steps move by T_OUT, so the out-of-sample blocks are contiguous. Every support of C(N, K) is scored
    for s, t in enumerate(EXP16.steps(len(X)), 1):
        S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        valid = np.flatnonzero(np.isfinite(nu))
        best = int(valid[np.argmin(nu[valid])])
        rand = rng.choice(valid, min(R, len(valid)), replace=False)
        # This step's baskets: best, R random, the fixed butterfly, best again in sample
        chosen = [("best", "best", subsets[best], W[best], nu[best])]
        chosen += [("random", f"random_{j}", subsets[i], W[i], nu[i]) for j, i in enumerate(rand, 1)]
        chosen += [("fly", "fly", f_idx, f_w, np.nan)]
        chosen += [("insample", "insample", subsets[best], W[best], nu[best])]
        for sel, name, idx, w, v in chosen:
            # In sample: warm up on the first Z_LOOKBACK days, trade the rest of the window
            warm, block = (S_in[:L], S_in[L:]) if sel == "insample" else (S_in, S_out)
            r = rates.run(warm, block, idx, w, **ov)
            # Optional check: positions and stops must equal backtest.run's
            if check:
                held_bt, stops_bt = rates.backtest_positions(warm, block, idx, w, **bt_overrides(ov))
                mismatch += int(np.sum(held_bt != r["held"])) + int(stops_bt != [tr["stop"] for tr in r["trades"]])
            # phi2 and half-life of the traded block (in-sample block for insample)
            f2 = phi2_rows(basket(block, np.asarray(idx)[None], np.asarray(w)[None]))[0]
            n_tr = r["n_trades"]
            rows.append(dict(step=s, start=str(Y.index[t].date()), selection=sel, basket=name,
                             maturities="-".join(EXP16.maturity(cols[i]) for i in idx),
                             weights=" ".join(f"{x:+.4f}" for x in w), nu=v,
                             gross_bp=r["gross_bp"], net_bp=r["net_bp"], gross_pnl=r["gross_pnl"],
                             net_pnl=r["net_pnl"], costs=r["costs"], n_trades=n_tr, n_stops=r["n_stops"],
                             days_in_market=r["days_in_market"],
                             days_per_trade=r["days_in_market"] / n_tr if n_tr else np.nan,
                             win_share=np.mean([tr["net"] > 0 for tr in r["trades"]]) if n_tr else np.nan,
                             sharpe=EXP04.sharpe(r["daily_net_pnl"]), phi2=f2,
                             half_life=half_life_rows(np.array([f2]))[0]))
            # Per basket name, per step: daily net P&L (dollars) and round trips, for the whole-period measures
            daily.setdefault(name, {})[s] = r["daily_net_pnl"]
            trades.setdefault(name, {})[s] = r["trades"]
    return pd.DataFrame(rows), daily, trades, mismatch


def whole(daily, trades, steps):
    """Whole-period measures of one basket series over the given steps."""
    d = np.concatenate([daily[s] for s in steps])
    tr = [x for s in steps for x in trades[s]]
    # t of the mean daily net P&L (independent days assumed, see WARNINGS); net_bp = dollars / RATES_DV01
    sd = d.std(ddof=1)
    return dict(sharpe=EXP04.sharpe(d), t=d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else np.nan,
                net_bp=d.sum() / cfg.RATES_DV01, net_pnl=d.sum(), trades_per_step=len(tr) / len(steps),
                days_per_trade=np.mean([x["exit"] - x["entry"] for x in tr]) if tr else np.nan,
                win_share=np.mean([x["net"] > 0 for x in tr]) if tr else np.nan)


def summarise(df, daily, trades, steps):
    """Per selection: whole-period measures (random: median over the R
    series), per-step medians, and the per-step Wilcoxon tests."""
    df = df[df.step.isin(steps)]
    rnd = [k for k in daily if k.startswith("random_")]
    out = {}
    for sel in SELECTIONS:
        if sel == "random":
            m = pd.DataFrame([whole(daily[k], trades[k], steps) for k in rnd]).median().to_dict()
        else:
            m = whole(daily[sel], trades[sel], steps)
        out[sel] = m
    # Per-step values (random: median of the step's R baskets); Wilcoxon on differences
    step = {sel: df[df.selection == sel].groupby("step")[["net_bp", "sharpe"]].median() for sel in SELECTIONS}
    for sel in SELECTIONS:
        out[sel].update(step_sharpe=step[sel].sharpe.median(), step_net_bp=step[sel].net_bp.median())
    # p(a, b, k): Wilcoxon signed-rank p of the per-step differences a - b of measure k (1 if all zero)
    p = lambda a, b, k: (lambda d: wilcoxon(d).pvalue if (d != 0).any() else 1.0)((step[a][k] - step[b][k]).dropna())
    for k, tag in (("net_bp", "net"), ("sharpe", "sharpe")):
        out["best"][f"vs_random_{tag}_p"] = p("best", "random", k)
        out["best"][f"vs_fly_{tag}_p"] = p("best", "fly", k)
        out["fly"][f"vs_random_{tag}_p"] = p("fly", "random", k)
        out["random"][f"vs_fly_{tag}_p"] = p("random", "fly", k)
    out["insample"]["vs_best_sharpe_p"] = p("insample", "best", "sharpe")
    return out


# True if the step's in- and out-of-sample days fall outside every TSY_ZLB period
def avoids_zlb(Y, t):
    """True if the days [t - T_IN, t + T_OUT) of step t (decision day t) avoid every period of TSY_ZLB."""
    a, b = Y.index[t - cfg.T_IN], Y.index[t + cfg.T_OUT - 1]
    return all(b < pd.Timestamp(lo) or a > pd.Timestamp(hi) for lo, hi in cfg.TSY_ZLB)


# Checks, base walk and robustness walks; tables, CSV, macros and the cumulative P&L figure
def main(trial=False):
    """Run the checks, the base walk and the robustness walks; print the tables and write
    results/exp22_treasury_trading.csv, the macros and the figure treasury_equity. With trial=True only
    one walk with the position check is timed and nothing is written."""
    t0 = time.perf_counter()
    # Checks first: src.rates against backtest, then exp03 / exp04 recomputed unchanged
    st = rates.self_test(cfg.SEED)
    print("src.rates.self_test:")
    for k, v in st.items():
        print(f"  {k:24s} {v}")
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    Y = load_yields()
    print(f"\nyields: {Y.shape[1]} series, {len(Y)} days ({Y.index[0].date()} to {Y.index[-1].date()})")
    seqs = np.random.SeedSequence(cfg.TSYTRADE_SEED).spawn(3)   # all 11 series K = 5; no short; K = 3
    # --trial: time the base walk with the position check, then stop
    if trial:
        t1 = time.perf_counter()
        df, daily, trades, mm = walk(Y, cfg.K, np.random.default_rng(seqs[0]), check=True)
        print(f"trial: one walk with the position check, {time.perf_counter() - t1:.0f} s; mismatches {mm}")
        return
    t1 = time.perf_counter()
    flags, dev03, dev04, same_nan, start = legacy_checks()
    print(f"\nexp03 / exp04 unchanged: backtest.self_test {flags}; exp03 window 1 ({start}), max |diff| vs CSV "
          f"{dev03[0]:.1e} at delay 0, {dev03[cfg.EXEC_DELAY]:.1e} at delay {cfg.EXEC_DELAY}; exp04 universe 1 "
          f"step 1, {R + 1} baskets in and out of sample, max |diff| {dev04:.1e} (NaN in the same places: "
          f"{same_nan}) ({time.perf_counter() - t1:.0f} s)", flush=True)
    assert all(flags.values()) and max(dev03.values()) < 1e-9 and dev04 < 1e-9 and same_nan

    # Base walk with the position check, then one walk per robustness variant
    t2 = time.perf_counter()
    long_only = [c for c in Y.columns if c not in cfg.TSY_SHORT]
    base = walk(Y, cfg.K, np.random.default_rng(seqs[0]), check=True)
    print(f"\nbase walk: {base[0].step.nunique()} steps; positions against backtest.run on the same series: "
          f"{base[3]} mismatches ({time.perf_counter() - t2:.0f} s)", flush=True)
    assert base[3] == 0
    # Costs and delay reuse the base stream, so the random supports are the base ones
    # Each variant: (output of walk, steps kept; None = every step)
    variants = {"base": (base, None)}
    for c in cfg.RATES_COST_GRID:
        variants[f"cost {c:g}"] = (walk(Y, cfg.K, np.random.default_rng(seqs[0]), rates_cost_bp=c), None)
    variants["delay 0"] = (walk(Y, cfg.K, np.random.default_rng(seqs[0]), exec_delay=0), None)
    variants["no 1m 3m 6m"] = (walk(Y[long_only], cfg.K, np.random.default_rng(seqs[1])), None)
    # No zero rates: the base walk itself, restricted to the steps clear of TSY_ZLB
    keep = [s for s, t in enumerate(EXP16.steps(len(Y)), 1) if avoids_zlb(Y, t)]
    variants["no zero rates"] = (base, keep)
    variants["K = 3"] = (walk(Y, 3, np.random.default_rng(seqs[2])), None)
    print(f"robustness walks: {time.perf_counter() - t2:.0f} s", flush=True)

    # Whole-period table of the base run, with macros
    df, daily, trades, _ = base
    steps = sorted(df.step.unique())
    S = summarise(df, daily, trades, steps)
    b = df[df.selection == "best"]
    print(f"\nminimum-nu basket: out-of-sample half-life median {b.half_life.median():.1f} d; in sample traded "
          f"{df[df.selection == 'insample'].sharpe.median():+.2f} Sharpe per step (median)")
    print(f"\nwhole out-of-sample period {Y.index[EXP16.steps(len(Y))[0]].date()} to "
          f"{Y.index[EXP16.steps(len(Y))[-1] + cfg.T_OUT - 1].date()}, {len(steps)} steps, cost "
          f"{cfg.RATES_COST_BP:g} bp per leg; random = median over the {R} random series; insample = the best "
          f"basket on its own in-sample days (overlapping windows). p: Wilcoxon per step on the net bp "
          f"(and on the Sharpe)")
    print(f"  {'selection':<10}{'Sharpe':>8}{'per step':>9}{'t':>7}{'net bp':>9}{'per step':>9}{'trades':>8}"
          f"{'days':>6}{'win':>6}   {'p vs random':>16}   {'p vs fly':>16}")
    numbers = Numbers()
    # One row per selection; p-values only where summarise computed them
    fmt = lambda m, k: f"{m[k]:.4f}" if k in m else "     -"
    for sel in SELECTIONS:
        m = S[sel]
        print(f"  {sel:<10}{m['sharpe']:+8.2f}{m['step_sharpe']:+9.2f}{m['t']:+7.2f}{m['net_bp']:+9.1f}"
              f"{m['step_net_bp']:+9.1f}{m['trades_per_step']:8.2f}{m['days_per_trade']:6.1f}{100 * m['win_share']:5.0f}%"
              f"   {fmt(m, 'vs_random_net_p')} ({fmt(m, 'vs_random_sharpe_p')})"
              f"   {fmt(m, 'vs_fly_net_p')} ({fmt(m, 'vs_fly_sharpe_p')})")
        key = f"tsy_trade_{SEL_TAGS[sel]}"
        (numbers.set(f"{key}_sharpe", m["sharpe"], 2).set(f"{key}_step_sharpe", m["step_sharpe"], 2)
         .set(f"{key}_t", m["t"], 2).set(f"{key}_net_bp", m["net_bp"], 1).set(f"{key}_step_net_bp", m["step_net_bp"], 1)
         .set(f"{key}_net_dollars", m["net_pnl"], 0).set(f"{key}_trades", m["trades_per_step"], 2)
         .set(f"{key}_days", m["days_per_trade"], 1).set(f"{key}_win", 100 * m["win_share"], 0))
        for k in ("vs_random_net_p", "vs_random_sharpe_p", "vs_fly_net_p", "vs_fly_sharpe_p", "vs_best_sharpe_p"):
            if k in m:
                numbers.set(f"{key}_{k}", p_value(m[k]))
    print(f"  insample vs best, Wilcoxon per step on the Sharpe (the collapse): p = {S['insample']['vs_best_sharpe_p']:.4f}")
    # Gross bp summed over the steps; random: the sum over the R series divided by R
    gross = {sel: df[df.selection == sel].gross_bp.sum() / (R if sel == "random" else 1) for sel in ("best", "random", "fly")}
    print("  gross bp over the period (random: mean of the series): " + ", ".join(f"{k} {v:+.1f}" for k, v in gross.items()))
    numbers.set("tsy_trade_best_gross_bp", gross["best"], 1).set("tsy_trade_fly_gross_bp", gross["fly"], 1)
    numbers.set("tsy_trade_half_life", b.half_life.median(), 1).set("tsy_trade_steps", len(steps), 0)
    numbers.set("tsy_trade_cost_bp", cfg.RATES_COST_BP, 2).set("tsy_trade_dv", cfg.RATES_DV01, 0)

    # Robustness: the same summary per variant; best against random and fly
    print(f"\nrobustness: best = minimum-nu basket; p = Wilcoxon per step on the net bp")
    print(f"  {'variant':<15}{'steps':>6}{'best Sharpe':>12}{'t':>7}{'net bp':>9}{'random Sharpe':>14}{'fly Sharpe':>11}"
          f"{'p vs random':>12}{'p vs fly':>10}")
    rob = []
    # Letters-only tags of the variants, for the macro names
    tags = {"base": "base", "cost 0.25": "costlow", "cost 1": "costhigh", "delay 0": "delayzero",
            "no 1m 3m 6m": "noshort", "no zero rates": "nozlb", "K = 3": "three"}
    for name, ((d, dl, tr, _), only) in variants.items():
        st_ = only if only is not None else sorted(d.step.unique())
        m = summarise(d, dl, tr, st_)
        mb = m["best"]
        print(f"  {name:<15}{len(st_):>6}{mb['sharpe']:+12.2f}{mb['t']:+7.2f}{mb['net_bp']:+9.1f}"
              f"{m['random']['sharpe']:+14.2f}{m['fly']['sharpe']:+11.2f}{mb['vs_random_net_p']:12.4f}"
              f"{mb['vs_fly_net_p']:10.4f}")
        key = f"tsy_trade_rob_{tags[name]}"
        (numbers.set(f"{key}_steps", len(st_), 0).set(f"{key}_sharpe", mb["sharpe"], 2).set(f"{key}_t", mb["t"], 2)
         .set(f"{key}_net_bp", mb["net_bp"], 1).set(f"{key}_random_sharpe", m["random"]["sharpe"], 2)
         .set(f"{key}_fly_sharpe", m["fly"]["sharpe"], 2).set(f"{key}_vs_random_p", p_value(mb["vs_random_net_p"]))
         .set(f"{key}_vs_fly_p", p_value(mb["vs_fly_net_p"])))
        rob.append(d[d.step.isin(st_)].assign(variant=name))

    print("\nwarnings:")
    for w in WARNINGS:
        print(f"  - {w}")
    # CSV: the per-step rows of every variant
    out = pd.concat(rob, ignore_index=True)
    lead = ["variant", "step", "start", "selection", "basket"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp22_treasury_trading.csv", index=False)
    numbers.write()

    # Figure: cumulative net P&L in bp, best and fly against the band of the random supports
    use_thesis_style()
    first = EXP16.steps(len(Y))[0]
    # Contiguous out-of-sample blocks: the dates run from the first decision day, len(steps) x T_OUT of them
    dates = Y.index[first:first + len(steps) * cfg.T_OUT]
    to_bp = 1 / cfg.RATES_DV01                       # dollars -> basis points of basket value
    cum = {sel: to_bp * np.cumsum(np.concatenate([daily[sel][s] for s in steps])) for sel in ("best", "fly")}
    cr = to_bp * np.array([np.cumsum(np.concatenate([daily[k][s] for s in steps])) for k in daily
                           if k.startswith("random_")])
    # Day by day, across the R random series
    lo, mid, hi = np.percentile(cr, [5, 50, 95], axis=0)
    fig, ax = plt.subplots()
    ax.fill_between(dates, lo, hi, color=CLOUD, lw=0, label=f"{R} random supports, 5th-95th percentile")
    ax.plot(dates, mid, color=MUTED, lw=0.9, ls="--", label="random supports, median")
    ax.plot(dates, cum["fly"], color=INK, lw=0.9, ls="-.", label="2-5-10 butterfly")
    ax.plot(dates, cum["best"], color=ACCENT, lw=1.2, label=r"minimum-$\nu$ basket")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_ylabel("cumulative net P&L out of sample\n(bp of basket value)")
    ax.set_title(f"Treasury curve, {len(steps)} steps of {cfg.T_OUT} days, cost {cfg.RATES_COST_BP:g} bp per leg")
    ax.legend(loc="lower left")
    print("\nfigure:", save_figure(fig, "treasury_equity"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time one walk, write nothing")
    main(ap.parse_args().trial)
