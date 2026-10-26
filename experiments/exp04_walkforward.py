"""Walk-forward backtest of the classical benchmark.

Does the minimum-nu basket keep out of sample the trading performance it shows
in sample? On WF_UNIVERSES random universes of N_ASSETS series, consecutive
steps cover the whole sample: estimate on the T_IN days before t, trade the
T_OUT days from t, move t forward by T_OUT, so the out-of-sample periods are
contiguous and do not overlap. At each step the best basket by nu and
WF_RANDOM random supports are traded with the frozen z-score rule twice: in
sample (after a Z_LOOKBACK warm-up) and out of sample, as in exp03.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance, test_convention
from src.selection import all_subsets, enumerate_subsets
from src.diagnostics import phi2, half_life, basket_series, percentile_of
from src.backtest import run, self_test
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED

DAYS_PER_YEAR = 252


def sharpe(daily):
    """Annualised Sharpe of a daily net P&L, flat days included. NaN if flat."""
    sd = np.std(daily, ddof=1)
    return float(np.mean(daily) / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else np.nan


def trade(prefix, S_warm, S_trade, idx, w):
    """Backtest one basket on S_trade (S_warm only warms up z) and describe the
    basket series over the same days. Returns (metrics, daily net P&L)."""
    r = run(S_warm, S_trade, idx, w)
    f2 = phi2(basket_series(S_trade, idx, w))
    return {
        f"{prefix}_net_return": r["net_return"],
        f"{prefix}_sharpe": sharpe(r["daily_net_pnl"]),
        f"{prefix}_n_trades": r["n_trades"],
        f"{prefix}_stop_share": r["n_stops"] / r["n_trades"] if r["n_trades"] else np.nan,
        f"{prefix}_phi2": f2,
        f"{prefix}_half_life": half_life(f2) if np.isfinite(f2) else np.nan,
    }, r["daily_net_pnl"]


def main():
    """The walk-forward of the module docstring on WF_UNIVERSES universes.

    Writes results/exp04_walkforward.csv (one row per universe, step and traded basket: in- and
    out-of-sample net return, annualised Sharpe, trades, stop share, phi^2, half-life in days), the
    wf_* macros, figures/walkforward_is_vs_oos.pdf and figures/walkforward_equity.pdf.
    """
    t_start = time.perf_counter()
    # Sanity checks: VAR convention and the trading layer's self-test
    assert test_convention(), "VAR convention check failed"
    st = self_test(cfg.SEED)
    assert all(v for k, v in st.items() if k.endswith("_ok")), st

    # Fixed random universes (own seed); out-of-sample blocks of T_OUT days tile the panel
    # One stream (WF_SEED): the universes first, then the random supports step by step; alt_labels and
    # later experiments rebuild the universes from the first WF_UNIVERSES draws.
    # Decision days t = T_IN, T_IN + T_OUT, ...: the last step ends on or before the last day of the panel
    prices = load_prices()
    subsets = all_subsets()
    rng = np.random.default_rng(cfg.WF_SEED)
    universes = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False)
                 for _ in range(cfg.WF_UNIVERSES)]
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    n_steps, L, U, R = len(starts), cfg.Z_LOOKBACK, cfg.WF_UNIVERSES, cfg.WF_RANDOM
    # Daily out-of-sample net P&L over the whole period: the best, and each random slot
    oos_best = np.zeros((U, n_steps * cfg.T_OUT))
    oos_rand = np.zeros((U, R, n_steps * cfg.T_OUT))
    labels = ["best"] + [f"random_{j}" for j in range(1, R + 1)]
    rows = []

    # Walk forward: at each step fit on the T_IN days before t, trade the next T_OUT days
    # Non-anticipation: nu, the weights and the choice use rows t - T_IN, ..., t - 1 only
    for u, cols in enumerate(universes):
        X = prices[cols].values
        prev = None
        for s, t in enumerate(starts):
            S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
            A, G = fit_var1(S_in), covariance(S_in)
            nu, W, _ = enumerate_subsets(A, G, subsets)
            # Best = minimum in-sample nu; R random supports drawn among the valid ones
            valid = np.isfinite(nu)
            best = int(np.argmin(np.where(valid, nu, np.inf)))
            picks = [best] + list(rng.choice(np.flatnonzero(valid), R, replace=False))
            # Where this step's T_OUT days sit in the chained daily P&L of the whole period
            days = slice(s * cfg.T_OUT, (s + 1) * cfg.T_OUT)

            # Same frozen rule twice: in sample (first L days warm up z) and out of sample
            # (the last L in-sample days warm up z, so trading starts on day t itself)
            for j, (name, i) in enumerate(zip(labels, picks)):
                idx, w = subsets[i], W[i]
                m_is, _ = trade("is", S_in[:L], S_in[L:], idx, w)
                m_oos, daily = trade("oos", S_in, S_out, idx, w)
                if j == 0:
                    oos_best[u, days] = daily
                else:
                    oos_rand[u, j - 1, days] = daily
                # Stability of the best basket: assets shared with the previous best
                common = len(set(idx) & set(prev)) if j == 0 and prev is not None else np.nan
                rows.append(dict(universe=u + 1, step=s + 1,
                                 oos_start=str(prices.index[t].date()), basket=name,
                                 assets=" ".join(map(str, idx)), nu=nu[i],
                                 common_prev=common, **m_is, **m_oos))
            prev = subsets[best]
            # Progress line on this step's best basket (the first of its R + 1 rows)
            b = rows[-(R + 1)]
            print(f"  universe {u+1}/{U}  step {s+1:2d}/{n_steps}  {b['oos_start']}  "
                  f"Sharpe best in={b['is_sharpe']:+.2f} out={b['oos_sharpe']:+.2f}",
                  flush=True)

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp04_walkforward.csv", index=False)

    # Medians over universes x steps: in vs out of sample, best vs every random basket
    best, rnd = df[df.basket == "best"], df[df.basket != "best"]
    cols = ["is_sharpe", "oos_sharpe", "is_half_life", "oos_half_life", "is_net_return",
            "oos_net_return", "is_n_trades", "oos_n_trades"]
    medians = pd.DataFrame({"best": best[cols].median(), "random": rnd[cols].median()})
    print("\nmedians over universes x steps (random: every random basket)")
    print(medians.to_string(float_format=lambda x: f"{x:.3f}"))

    # Per step: does the best beat the median random basket out of sample?
    rnd_med = rnd.groupby(["universe", "step"]).oos_sharpe.median()
    beats = best.set_index(["universe", "step"]).oos_sharpe > rnd_med
    print(f"\nsteps where the best beats the median random out of sample: "
          f"{100 * beats.mean():.1f}%  ({beats.sum()} of {len(beats)}; "
          f"best Sharpe NaN in {best.oos_sharpe.isna().sum()})")

    # Whole period per universe: Sharpe of the chained daily P&L, best vs the random slots
    # pct: share of the random slots with a Sharpe below the best's (NaN dropped); annual returns in %
    # of CAPITAL, from the mean daily net P&L in dollars
    sh_best = np.array([sharpe(oos_best[u]) for u in range(U)])
    sh_rand = np.array([[sharpe(oos_rand[u, j]) for j in range(R)] for u in range(U)])
    pct = np.array([percentile_of(sh_best[u:u + 1], sh_rand[u]) for u in range(U)])
    ann_best = 100 * oos_best.mean(axis=1) * DAYS_PER_YEAR / cfg.CAPITAL
    ann_rand = 100 * oos_rand.mean(axis=2) * DAYS_PER_YEAR / cfg.CAPITAL
    per_u = pd.DataFrame({"sharpe_best": sh_best, "pct_among_random": pct,
                          "sharpe_random_median": np.nanmedian(sh_rand, axis=1),
                          "ann_return_best_%": ann_best,
                          "ann_return_random_median_%": np.median(ann_rand, axis=1)},
                         index=pd.Index(range(1, U + 1), name="universe"))
    print(f"\nwhole out-of-sample period, {prices.index[starts[0]].date()} to "
          f"{prices.index[starts[-1] + cfg.T_OUT - 1].date()}")
    print(per_u.to_string(float_format=lambda x: f"{x:+.2f}"))

    common = best.common_prev.median()
    print(f"\nassets in common with the previous step (best): median {common:g} of {cfg.K}")

    # LaTeX macros for the manuscript
    (Numbers()
     .set("wf_universes", U, 0)
     .set("wf_steps", n_steps, 0)
     .set("wf_random", R, 0)
     .set("wf_first_oos", str(prices.index[starts[0]].date()))
     .set("wf_sharpe_is_best", medians.loc["is_sharpe", "best"], 2)
     .set("wf_sharpe_oos_best", medians.loc["oos_sharpe", "best"], 2)
     .set("wf_sharpe_is_random", medians.loc["is_sharpe", "random"], 2)
     .set("wf_sharpe_oos_random", medians.loc["oos_sharpe", "random"], 2)
     .set("wf_half_life_is_best", medians.loc["is_half_life", "best"], 1)
     .set("wf_half_life_oos_best", medians.loc["oos_half_life", "best"], 1)
     .set("wf_common_assets", common, 0 if float(common).is_integer() else 1)
     .set("wf_sharpe_full_best", np.median(sh_best), 2)
     .set("wf_sharpe_full_pct", np.median(pct), 0)
     .set("wf_ann_return_best", np.median(ann_best), 2)
     .set("wf_ann_return_random", np.median(ann_rand), 2)
     .write())

    # Figure 1: in- vs out-of-sample Sharpe of every traded basket and step
    use_thesis_style()
    fig, ax = plt.subplots()
    ax.scatter(rnd.is_sharpe, rnd.oos_sharpe, s=1, c=CLOUD, lw=0, rasterized=True)
    ax.scatter(best.is_sharpe, best.oos_sharpe, s=11, c=ACCENT, lw=0, marker="D")
    ax.axline((0, 0), slope=1, color=MUTED, lw=0.8, ls="--")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlabel("in-sample Sharpe (annualised)")
    ax.set_ylabel("out-of-sample Sharpe (annualised)")
    ax.set_title(f"{U} universes x {n_steps} steps; dashed: out = in")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=CLOUD, mec="none"),
               plt.Line2D([], [], ls="", marker="D", ms=4, mfc=ACCENT, mec="none")]
    ax.legend(handles, [f"{R} random supports per step", r"best by in-sample $\nu$"],
              loc="upper left")
    print("\nfigure:", save_figure(fig, "walkforward_is_vs_oos"))

    # Figure 2: cumulative out-of-sample P&L, best per universe vs the random-basket band
    dates = prices.index[starts[0]:starts[0] + n_steps * cfg.T_OUT]
    cum_rand = np.cumsum(oos_rand.reshape(U * R, -1), axis=1)
    lo, mid, hi = np.percentile(cum_rand, [5, 50, 95], axis=0)
    fig, ax = plt.subplots()
    ax.fill_between(dates, lo, hi, color=CLOUD, lw=0,
                    label="random baskets, 5th-95th percentile")
    ax.plot(dates, mid, color=MUTED, lw=0.8, ls="--", label="random baskets, median")
    cum_best = np.cumsum(oos_best, axis=1)
    for u in range(U):
        ax.plot(dates, cum_best[u], color=ACCENT, lw=0.9,
                label=r"best by in-sample $\nu$, one line per universe" if u == 0 else None)
    ax.axhline(0, color=INK, lw=0.5)
    ends = cum_best[:, -1].copy()                  # end labels, pushed apart if too close
    gap = 0.045 * np.ptp(ax.get_ylim())
    order = np.argsort(ends)
    for lo_u, hi_u in zip(order[:-1], order[1:]):
        ends[hi_u] = max(ends[hi_u], ends[lo_u] + gap)
    for u in range(U):
        ax.annotate(f"U{u + 1}", (dates[-1], ends[u]), xytext=(3, 0),
                    textcoords="offset points", fontsize=7, color=INK, va="center")
    ax.set_ylabel("cumulative net P&L out of sample ($)")
    ax.set_title(f"Walk-forward, {U} universes, {n_steps} steps of {cfg.T_OUT} days")
    ax.legend(loc="lower left")
    print("figure:", save_figure(fig, "walkforward_equity"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


def var1_with_constant(S):
    """fit_var1's OLS, keeping the intercept: (c, A)."""
    X = np.column_stack([np.ones(len(S) - 1), S[:-1]])
    B = np.linalg.lstsq(X, S[1:], rcond=None)[0]
    return B[0], B[1:].T


def alt_measures(S_in, S_out, sups):
    """Two other labels for every support (rows of `sups`):
    r2_oos   predictive R^2 out of sample with c and A estimated in sample and
             kept fixed: 1 - MSE(x'(c + A s_{t-1}) vs x's_t) / Var(x's_t) over
             the out-of-sample days, x the in-sample minimum-nu weights;
    phi2_re  phi2 (and half-life) out of sample with the weights re-estimated on
             the support over the out-of-sample days (minimum-nu eigenvector);
    r2_delta R^2 of the daily changes with the same c and A: predicted change
             x'(c + A s_{t-1}) - x's_{t-1}; 1 - SSE / total sum of squares of
             the changes around their mean."""
    from src.features import support_nu, basket, phi2_rows, half_life_rows
    c, A = var1_with_constant(S_in)
    assert np.allclose(A, fit_var1(S_in), rtol=0, atol=1e-12)
    # In-sample min-nu weights, scattered into full-length weight vectors (rows of X)
    W = support_nu(A, covariance(S_in), sups)[1]
    X = np.zeros((len(sups), S_in.shape[1]))
    np.put_along_axis(X, sups, W, axis=1)
    # One-step-ahead predictions out of sample; the first lag is the last in-sample day
    prev = np.vstack([S_in[-1:], S_out[:-1]])
    Y, P = S_out @ X.T, (c + prev @ A.T) @ X.T
    r2 = 1 - ((Y - P) ** 2).mean(0) / Y.var(0)
    Y0 = prev @ X.T                                    # x's_{t-1}
    dY, dP = Y - Y0, P - Y0                            # the changes and their prediction
    r2d = 1 - ((dY - dP) ** 2).sum(0) / ((dY - dY.mean(0)) ** 2).sum(0)
    # Weights re-estimated on the out-of-sample days themselves, same supports
    W_re = support_nu(fit_var1(S_out), covariance(S_out), sups)[1]
    p2 = phi2_rows(basket(S_out, sups, W_re))
    return r2, p2, half_life_rows(p2), r2d


def alt_labels():
    """Alternative labels on exp04's steps (its universes and baskets, read
    from its CSV) and, as a control, on the Treasury yields (exp14's steps, the
    minimum-nu basket and exp22's random supports). Writes
    results/exp04_alt_labels.csv; exp04's own results are not touched."""
    from scipy.stats import wilcoxon
    from itertools import combinations
    from src.data_io import load_yields
    from src.features import support_nu
    from src.reporting import p_value
    t0 = time.perf_counter()
    prices = load_prices()
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    # Rebuild exp04's universes and steps (same seed); the baskets come from its CSV
    rng = np.random.default_rng(cfg.WF_SEED)
    universes = [rng.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)]
    starts = list(range(cfg.T_IN, len(prices) - cfg.T_OUT + 1, cfg.T_OUT))
    rows = []
    for u, cols in enumerate(universes, 1):
        X = prices[cols].values
        for s, t in enumerate(starts, 1):
            g = wf[(wf.universe == u) & (wf.step == s)]
            assert g.oos_start.iloc[0] == str(prices.index[t].date())
            sups = np.array([[int(i) for i in a.split()] for a in g.assets])
            r2, p2, hl, r2d = alt_measures(X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT], sups)
            rows += [dict(dataset="spx", universe=u, step=s, basket=b, r2_oos=a, phi2_re=c, half_life_re=d, r2_delta=e)
                     for b, a, c, d, e in zip(g.basket, r2, p2, hl, r2d)]
    # Control: Treasury yields, every K-subset; min-nu basket plus exp22's random supports
    Y = load_yields().values
    sub = np.array(list(combinations(range(Y.shape[1]), cfg.K)))
    rng22 = np.random.default_rng(np.random.SeedSequence(cfg.TSYTRADE_SEED).spawn(3)[0])   # exp22's draws
    for s, t in enumerate(range(cfg.T_IN, len(Y) - cfg.T_OUT + 1, cfg.T_OUT), 1):
        S_in = Y[t - cfg.T_IN:t]
        nu = support_nu(fit_var1(S_in), covariance(S_in), sub)[0]
        valid = np.flatnonzero(np.isfinite(nu))
        best = valid[np.argmin(nu[valid])]
        rand = rng22.choice(valid, min(cfg.WF_RANDOM, len(valid)), replace=False)
        sups = sub[np.concatenate([[best], rand])]
        r2, p2, hl, r2d = alt_measures(S_in, Y[t:t + cfg.T_OUT], sups)
        names = ["best"] + [f"random_{j}" for j in range(1, len(rand) + 1)]
        rows += [dict(dataset="tsy", universe=0, step=s, basket=b, r2_oos=a, phi2_re=c, half_life_re=d, r2_delta=e)
                 for b, a, c, d, e in zip(names, r2, p2, hl, r2d)]
    df = pd.DataFrame(rows)
    df.to_csv(cfg.RESULTS / "exp04_alt_labels.csv", index=False)

    # Per dataset and label: min-nu basket vs the median random of each step, Wilcoxon
    numbers = Numbers()
    print("alternative labels: medians over the steps (random: median over the random baskets of each step, then over "
          "the steps); 'better' = share of steps where the minimum-nu basket beats the median random basket of its "
          "step: lower R^2 (the R^2 of the level is the out-of-sample nu: the share of the variance the in-sample "
          "VAR predicts, which nu minimises; a random walk has it close to 1), lower phi2, shorter half-life, "
          "higher R^2 of the changes (1 - SSE / sum of squares of the daily changes around their mean: positive if "
          "the in-sample VAR predicts the moves that then happen); "
          "p = Wilcoxon per step on the minimum-nu basket minus the median random")
    print(f"  {'dataset':<9}{'label':<26}{'nu min':>9}{'random':>9}{'better':>8}{'p':>9}")
    for ds, g in df.groupby("dataset", sort=False):
        best = g[g.basket == "best"].set_index(["universe", "step"])
        rnd = g[g.basket != "best"].groupby(["universe", "step"]).median(numeric_only=True)
        # sign -1: lower is better; +1: higher is better. Wilcoxon needs a nonzero difference, else p = 1
        for col, label, sign, tag in (("r2_oos", "R^2 out of sample", -1, "rtwo"),
                                      ("phi2_re", "phi2, weights re-estimated", -1, "phi"),
                                      ("half_life_re", "half-life, re-estimated", -1, "hl"),
                                      ("r2_delta", "R^2 of the changes", 1, "rdelta")):
            d = (best[col] - rnd[col]).dropna()
            better = float((sign * d > 0).mean())          # lower R^2, lower phi2, shorter half-life
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            print(f"  {ds:<9}{label:<26}{best[col].median():9.3f}{rnd[col].median():9.3f}{100 * better:7.0f}%{p:9.4f}")
            key = f"wf_alt_{ds}_{tag}"
            (numbers.set(f"{key}_numin", best[col].median(), 3).set(f"{key}_random", rnd[col].median(), 3)
             .set(f"{key}_better", 100 * better, 0).set(f"{key}_p", p_value(p)))
        numbers.set(f"wf_alt_{ds}_steps", len(best), 0)
    numbers.write()
    print(f"\nresults/exp04_alt_labels.csv; numbers: {cfg.NUMBERS_TEX}; {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt-labels", action="store_true",
                    help="only the alternative labels (exp04_alt_labels.csv); the walk-forward is not rerun")
    alt_labels() if ap.parse_args().alt_labels else main()
