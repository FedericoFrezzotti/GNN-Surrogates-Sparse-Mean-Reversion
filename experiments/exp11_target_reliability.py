"""Is there an out-of-sample measure of mean reversion that is stable, i.e.
measurable, for a given basket?

Universes and steps as in exp08 (the S&P 500 universes of exp04 and the
sectors of exp07). At every step REL_N random supports, weights estimated in
sample as in exp08. For each horizon H in REL_HORIZONS (only steps with t + H
inside the data) the period [t, t + H) is split in two halves, and on each
half, for every candidate:

    phi2         as diagnostics.phi2
    vr10         variance ratio at REL_VR_LAG days
    crossings    zero crossings per day of the basket demeaned on the half
    df_t         Dickey-Fuller t with one lag (as src.features)
    sharpe       frozen trading rule; the second half warms up on the last
                 Z_LOOKBACK days of the first
    vol          daily volatility of the basket value: positive control

Within-query reliability: Spearman between halves over the candidates of a
query, Spearman-Brown to full length, ceiling sqrt(r_full). Between-query
reliability: the median of each half over the candidates of a query, then the
Spearman between halves over the queries of a family.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows, df_tstat, variance_ratio
from src.backtest import run
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, INK, MUTED


def _exp08():
    """exp08's machinery (universes, sharpe), loaded from its file."""
    path = pathlib.Path(__file__).with_name("exp08_dataset.py")
    spec = importlib.util.spec_from_file_location("exp08_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP08 = _exp08()
# Measures in table order; TAGS and H_TAGS build the LaTeX macro names
MEASURES = ("phi2", "vr10", "crossings", "df_t", "sharpe", "vol")
TAGS = {"phi2": "phi", "vr10": "vr", "crossings": "cross", "df_t": "df", "sharpe": "sharpe", "vol": "vol"}
H_TAGS = {125: "halfyear", 250: "year", 500: "twoyears"}


def crossing_rate(B):
    """Zero crossings per day of each row, demeaned on its own mean."""
    x = B - B.mean(axis=1, keepdims=True)
    return (x[:, 1:] * x[:, :-1] < 0).sum(axis=1) / (B.shape[1] - 1)


def half_measures(S_warm, O, sup, W):
    """Every measure on one half O; S_warm only warms up the trading rule."""
    B = basket(O, sup, W)
    return {"phi2": phi2_rows(B), "vr10": variance_ratio(B, cfg.REL_VR_LAG),
            "crossings": crossing_rate(B), "df_t": df_tstat(B),
            "sharpe": np.array([EXP08.sharpe(run(S_warm, O, c, w)["daily_net_pnl"])
                                for c, w in zip(sup, W)]),
            "vol": np.diff(B, axis=1).std(axis=1, ddof=1)}


# Spearman-Brown: reliability r of one half projected to the doubled (full) length
def full_length(r):
    """Spearman-Brown prophecy for a doubled length: 2 r / (1 + r)."""
    return 2 * r / (1 + r)


def main():
    """Split-half reliability of every measure, per query (universe, step) and horizon H in days.

    Writes results/exp11_target_reliability.csv (one row per query, horizon and measure: candidates
    used, within-query Spearman, half medians), the rel_* macros and figures/target_reliability.pdf.
    """
    t_start = time.perf_counter()
    # One candidate stream across all universes, in order (exp12 and exp20 replay it)
    rng = np.random.default_rng(cfg.REL_SEED)
    recs = []
    for family, name, px in EXP08.universes():
        t_u = time.perf_counter()
        X = px.values
        # Every K-asset support; walk-forward steps of T_OUT days starting at t = T_IN
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))
        for s, t in enumerate(starts, 1):
            # REL_N random supports, in-sample nu weights; drop invalid nu
            # (drawn at every step, whichever horizons fit, so the stream does not depend on H)
            pick = rng.choice(len(subsets), min(cfg.REL_N, len(subsets)), replace=False)
            S_in = X[t - cfg.T_IN:t]
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets[pick])
            ok_nu = np.isfinite(nu)
            sup, W = subsets[pick][ok_nu], W[ok_nu]
            for H in cfg.REL_HORIZONS:
                if t + H > len(X):
                    continue
                # Halves of [t, t + H); the rule warms up on the days just before each
                # (half 1: the first H // 2 days, half 2: the rest; weights stay the in-sample ones)
                h = H // 2
                O1, O2 = X[t:t + h], X[t + h:t + H]
                m1, m2 = half_measures(S_in, O1, sup, W), half_measures(O1, O2, sup, W)
                # Within-query Spearman between halves (>= 10 candidates), half medians
                for m in MEASURES:
                    a, b = m1[m], m2[m]
                    ok = np.isfinite(a) & np.isfinite(b)
                    recs.append(dict(family=family, universe=name, step=s, horizon=H, measure=m,
                                     n=int(ok.sum()),
                                     r_within=spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan,
                                     median_h1=np.nanmedian(a), median_h2=np.nanmedian(b)))
        print(f"  {name:<10} {len(starts)} steps, {time.perf_counter() - t_u:.0f} s", flush=True)

    # Per-query records; exp12, exp13, exp14 and exp20 read this csv
    df = pd.DataFrame(recs)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp11_target_reliability.csv", index=False)

    # Per family, measure and horizon: median within-query r, full length, ceiling,
    # and the between-query Spearman of the half medians
    rows = []
    for (family, m, H), g in df.groupby(["family", "measure", "horizon"], sort=False):
        r = g.r_within.median()
        rf = full_length(r)
        ok = g.median_h1.notna() & g.median_h2.notna()
        rows.append(dict(family=family, measure=m, horizon=H, queries=len(g),
                         within=r, q25=g.r_within.quantile(0.25), q75=g.r_within.quantile(0.75),
                         full=rf, ceiling=np.sqrt(rf) if rf > 0 else 0.0,
                         between=spearmanr(g.median_h1[ok], g.median_h2[ok]).statistic))
    summ = pd.DataFrame(rows)
    summ["measure"] = pd.Categorical(summ.measure, MEASURES, ordered=True)
    summ = summ.sort_values(["family", "measure", "horizon"], ascending=[False, True, True])
    for family, g in summ.groupby("family", sort=False):
        print(f"\n{family}: within query = Spearman between halves over the candidates "
              f"(median [25%, 75%] over queries); between = over the queries")
        print(g.drop(columns="family").to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # LaTeX macros for the manuscript
    numbers = Numbers()
    for r in summ.itertuples():
        key = f"rel_{r.family}_{TAGS[r.measure]}_{H_TAGS[r.horizon]}"
        numbers.set(f"{key}_within", r.within, 3)
        numbers.set(f"{key}_full", r.full, 3)
        numbers.set(f"{key}_between", r.between, 3)
    numbers.write()

    # Figure: within-query reliability per measure, one panel per family, offset by H
    use_thesis_style()
    shades = {125: "#9cc3ef", 250: ACCENT, 500: "#16407a"}
    marks = {125: "o", 250: "D", 500: "s"}
    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.0), sharex=True, sharey=True)
    for ax, family in zip(axes, ("spx", "sector")):
        g = summ[summ.family == family]
        for k, H in enumerate(cfg.REL_HORIZONS):
            gh = g[g.horizon == H].set_index("measure").reindex(MEASURES)
            x = np.arange(len(MEASURES)) + (k - 1) * 0.22
            ax.errorbar(x, gh.within, yerr=[gh.within - gh.q25, gh.q75 - gh.within], fmt=marks[H],
                        color=shades[H], ms=4, lw=0.9, capsize=0, label=f"H = {H} days")
        ax.axhline(0, color=INK, lw=0.5)
        # Dotted line sets the volatility control apart from the mean-reversion measures
        ax.axvline(len(MEASURES) - 1.5, color=MUTED, lw=0.6, ls=":")
        ax.set_ylabel("Spearman, half 1 vs half 2")
        ax.set_title(f"{'S&P 500 universes' if family == 'spx' else 'Euro Stoxx sectors'}: "
                     "within-query reliability (median, 25th-75th)")
    axes[1].set_xticks(range(len(MEASURES)), ["$\\varphi^2$", "VR(10)", "zero\ncrossings",
                                               "DF $t$", "Sharpe", "volatility\n(control)"])
    axes[0].legend(loc="upper left", ncol=3)
    fig.tight_layout()
    print("\nfigure:", save_figure(fig, "target_reliability"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
