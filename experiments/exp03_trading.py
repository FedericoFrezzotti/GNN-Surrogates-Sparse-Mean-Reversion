"""Does the in-sample ranking pay? The economic counterpart of exp01.

Same windows and the same 100 random baskets as exp01. In each window the 100
best baskets by in-sample nu and the 100 random ones are traded out of sample
with the z-score rule of src/backtest.py, net of proportional and fixed costs.

Robustness: --exec-delay D (D != EXEC_DELAY) reruns the same windows and
baskets with the execution delay overridden to D, writes
results/exp03_trading_delay{D}.csv and the printed tables only: numbers.json
and the figures are not touched. Without the option nothing changes.
"""
import sys, pathlib, argparse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src.data_io import load_prices, draw_window
from src.estimation import fit_var1, covariance, test_convention
from src.selection import all_subsets, enumerate_subsets
from src.diagnostics import phi2, basket_series, percentile_of, sign_test
from src.backtest import run, self_test, round_trip_cost
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED

N_TOP = 100
# Fields of backtest.run's result kept for each traded basket (dollars, except net_return and counts)
KEEP = ["net_return", "gross_pnl", "costs", "n_trades", "n_stops",
        "days_in_market", "max_drawdown"]


def main(exec_delay=None):
    """Trade exp01's top-100 and random-100 baskets of every window out of sample.

    exec_delay: closes between signal and execution; None or cfg.EXEC_DELAY is the main run, any other
    value the robustness run (own csv, no macros, no figure). Each basket is traded over the T_OUT
    out-of-sample days with backtest.run (gross notional CAPITAL dollars, net of costs); net_return is
    net P&L / CAPITAL. Writes results/exp03_trading.csv (one row per traded basket) and, in the main
    run, the trade_* macros and figures/trading_net_returns.pdf. Needs results/exp01_premise.csv.
    """
    # A robustness run only when the delay differs from the config; otherwise run() keeps its defaults
    robust = exec_delay is not None and exec_delay != cfg.EXEC_DELAY
    override = {"exec_delay": exec_delay} if robust else {}
    # Check the VAR convention and the trading layer's self-test before trading anything
    assert test_convention(), "VAR convention check failed"
    st = self_test(cfg.SEED)
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    print("self-test:")
    for k, v in st.items():
        print(f"  {k:22s} {v}")

    # exp01's output, used below to assert that windows and random baskets match
    exp01 = pd.read_csv(cfg.RESULTS / "exp01_premise.csv")
    rng = np.random.default_rng(cfg.SEED)
    prices = load_prices()
    subsets = all_subsets()
    rows = []

    # same calls, same order as exp01: the rng stream must not diverge
    for w in range(cfg.N_WINDOWS):
        S_in, S_out, cols, start = draw_window(prices, rng)
        A, G = fit_var1(S_in), covariance(S_in)
        nu, W, _ = enumerate_subsets(A, G, subsets)

        f2 = np.array([phi2(basket_series(S_out, subsets[i], W[i]))
                       for i in range(len(subsets))])
        ok = np.isfinite(nu) & np.isfinite(f2)
        order = np.argsort(np.where(ok, nu, np.inf))
        top = order[:N_TOP]
        rand = rng.choice(np.flatnonzero(ok), N_TOP, False)

        assert str(start.date()) == exp01.start[w], (start.date(), exp01.start[w])
        assert np.isclose(percentile_of(f2[rand], f2[ok]), exp01.pct_random[w]), \
            "random baskets differ from exp01"

        # Out-of-sample: trade every top and random basket with the frozen z-score rule;
        # nu_rank 1 = lowest in-sample nu
        rank = np.empty(len(subsets), int)
        rank[order] = np.arange(1, len(subsets) + 1)
        for group, chosen in (("top", top), ("random", rand)):
            for i in chosen:
                r = run(S_in, S_out, subsets[i], W[i], **override)
                rows.append(dict(window=w + 1, group=group, nu_rank=rank[i],
                                 **{k: r[k] for k in KEEP}))
        # Progress line: medians over this window's 2 x N_TOP baskets
        done = pd.DataFrame(rows[-2 * N_TOP:])
        print(f"  window {w+1}/{cfg.N_WINDOWS}  {start.date()}  valid={ok.sum()}  "
              f"net top={100 * done[done.group == 'top'].net_return.median():+.2f}%  "
              f"random={100 * done[done.group == 'random'].net_return.median():+.2f}%",
              flush=True)

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / (f"exp03_trading_delay{exec_delay}.csv" if robust
                              else "exp03_trading.csv"), index=False)

    # Median over the baskets of each group within a window, then median over windows
    df["gross_return"] = df.gross_pnl / cfg.CAPITAL
    per_window = (df.groupby(["window", "group"])[["net_return", "gross_return", "n_trades"]]
                  .median().unstack("group"))
    across = per_window.median()                    # median over windows of the medians
    top, rnd = df[df.group == "top"], df[df.group == "random"]

    table = pd.DataFrame({
        "start": exp01.start.values,
        "net_top_%": 100 * per_window["net_return"]["top"].values,
        "net_random_%": 100 * per_window["net_return"]["random"].values,
        "trades_top": per_window["n_trades"]["top"].values,
        "trades_random": per_window["n_trades"]["random"].values,
    }, index=per_window.index)
    print("\n" + table.to_string(formatters={
        c: ("{:+.2f}" if c.startswith("net") else "{:.1f}").format
        for c in table.columns if c != "start"}))

    # Paired across windows: does the top-100 median beat the random median?
    diff = 100 * (per_window["net_return"]["top"] - per_window["net_return"]["random"])
    beat_share, beat_p = sign_test(diff)
    diff_wilcoxon_p = wilcoxon(diff).pvalue
    d1, d2, d3 = np.percentile(diff, [25, 50, 75])
    print(f"\nnet return, top - random per window (% points): median {d2:+.2f} "
          f"[{d1:+.2f}, {d3:+.2f}]; top ahead in {100 * beat_share:.0f}% of windows, "
          f"sign test p = {beat_p:.4f}; Wilcoxon p = {diff_wilcoxon_p:.4f}")
    if robust:
        print(f"exec delay {exec_delay}: numbers.json and figures left untouched")
        return

    # LaTeX macros: returns, tests, trade counts and the parameters of the trading rule
    # (returns in % of CAPITAL; the round-trip cost of a K-leg basket in bp of CAPITAL)
    ntr = across["n_trades"]["top"]
    (Numbers()
     .set("trade_net_top", 100 * across["net_return"]["top"], 2)
     .set("trade_top_beats_random", 100 * beat_share, 0)
     .set("trade_top_beats_random_sign_p", p_value(beat_p))
     .set("trade_diff_wilcoxon_p", p_value(diff_wilcoxon_p))
     .set("trade_diff_median", d2, 2)
     .set("trade_diff_low_quartile", d1, 2)
     .set("trade_diff_high_quartile", d3, 2)
     .set("trade_net_random", 100 * across["net_return"]["random"], 2)
     .set("trade_gross_top", 100 * across["gross_return"]["top"], 2)
     .set("trade_gross_random", 100 * across["gross_return"]["random"], 2)
     .set("trade_ntrades_top", ntr, 0 if float(ntr).is_integer() else 1)
     .set("trade_stop_share_top", 100 * top.n_stops.sum() / top.n_trades.sum(), 0)
     .set("trade_cost_roundtrip_bps", round_trip_cost(cfg.K, cfg.CAPITAL) / cfg.CAPITAL * 1e4, 0)
     .set("trade_pos_top", 100 * (top.net_return > 0).mean(), 0)
     .set("trade_pos_random", 100 * (rnd.net_return > 0).mean(), 0)
     .set("z_lookback", cfg.Z_LOOKBACK, 0)
     .set("z_entry", cfg.Z_ENTRY, 1)
     .set("z_exit", cfg.Z_EXIT, 1)
     .set("z_stop", cfg.Z_STOP, 1)
     .set("exec_delay", cfg.EXEC_DELAY, 0)
     .set("capital", cfg.CAPITAL, 0)
     .set("cost_bps", cfg.COST_BPS, 1)
     .set("cost_fixed_leg", cfg.COST_FIXED_LEG, 2)
     .write())

    # Figure: net returns of every traded basket, pooled over windows, top vs random
    use_thesis_style()
    x_top, x_rnd = 100 * top.net_return.values, 100 * rnd.net_return.values
    bins = np.histogram_bin_edges(np.concatenate([x_top, x_rnd]), bins=40)
    fig, ax = plt.subplots()
    ax.hist(x_rnd, bins=bins, histtype="stepfilled", color=CLOUD, lw=0,
            label=f"{N_TOP} random per window")
    ax.hist(x_top, bins=bins, histtype="step", color=ACCENT, lw=1.3,
            label=f"best {N_TOP} by in-sample $\\nu$ per window")
    ax.axvline(0, color=INK, lw=0.6)
    ax.axvline(np.median(x_rnd), color=MUTED, lw=0.8, ls="--")
    ax.axvline(np.median(x_top), color=ACCENT, lw=0.8, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_xlabel("net return over the out-of-sample window (%)")
    ax.set_ylabel("baskets")
    ax.set_title(f"Net of costs, {cfg.N_WINDOWS} windows pooled (dashed: medians)")
    ax.legend(loc="upper left")
    print("\nfigure:", save_figure(fig, "trading_net_returns"))
    print("numbers:", cfg.NUMBERS_TEX)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec-delay", type=int, default=None,
                    help="override the execution delay (robustness run, own csv)")
    main(ap.parse_args().exec_delay)
