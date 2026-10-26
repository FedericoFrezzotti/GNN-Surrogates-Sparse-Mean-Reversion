"""Positive control on US Treasury yields. In a market where mean reversion has
an economic reason (the yield curve: spreads and butterflies between
maturities), is the out-of-sample mean reversion of a basket a stable
property, unlike in equities?

The yields of load_yields, in LEVELS (percent). Steps as in exp04 (T_IN in
sample, forward by T_OUT, to the end of the data); at every step VAR and
Gamma_0 on the in-sample levels, nu and weights for every support with
src.features.support_nu (valid = finite nu). No trading layer: a capital in
dollars has no meaning here.

(a) Premise as exp01: Spearman between in-sample nu and out-of-sample phi2
    over all supports, and the out-of-sample percentile of the minimum-nu one.
(b) Stability as exp11: horizons REL_HORIZONS split in two halves; phi2,
    VR(10), zero crossings, DF t, and volatility as the positive control.
(c) Reference: TSY_NOISE_PANELS panels of independent random walks, as long
    as the data, daily volatility = median std of the daily yield changes;
    same steps and measures.
(d) The same stability for K = TSY_SMALL_K at TSY_SMALL_K_HORIZONS.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import config as cfg
from src.data_io import load_yields
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows, df_tstat, variance_ratio
from src.diagnostics import percentile_of, sign_test
from src.simulate import random_walks
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP11 = _load("exp11_target_reliability")       # crossing_rate, full_length, tags
# exp11's measures without the Sharpe ratio; K_TAGS names the cardinality in the macros
MEASURES = ("phi2", "vr10", "crossings", "df_t", "vol")
K_TAGS = {5: "five", 3: "three"}


# exp11's split-half measures (no Sharpe: no trading layer) for every basket row of B
def measures(B):
    """Dict measure -> (m,) values for the m basket paths B (m, T): phi2, VR(10),
    zero crossings per day, DF t, daily std of the changes (percentage points)."""
    return {"phi2": phi2_rows(B), "vr10": variance_ratio(B, cfg.REL_VR_LAG),
            "crossings": EXP11.crossing_rate(B), "df_t": df_tstat(B),
            "vol": np.diff(B, axis=1).std(axis=1, ddof=1)}


# Spearman on the pairs where both values are finite; NaN with fewer than 10 pairs
def rho(a, b):
    """Spearman correlation of two (n,) arrays on the pairs where both are finite."""
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


def walk(X, K, horizons, premise, tag):
    """Every step of one panel: premise records (optional) and split-half
    reliability records.

    X is (T, N) yield levels (or a noise panel), K the cardinality, horizons the
    split-half horizons in days, premise whether to add the exp01 record, tag
    the columns that identify the panel. Returns a list of dicts, one per (step,
    horizon, measure); the premise rows have measure "premise".
    """
    subsets = np.array(list(combinations(range(X.shape[1]), K)))
    rows = []
    # exp04's steps: decision day t, T_IN days before it in sample, forward by T_OUT
    for s, t in enumerate(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT), 1):
        # nu and weights of every support on the in-sample levels; valid nu only
        S_in = X[t - cfg.T_IN:t]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        ok = np.isfinite(nu)
        sup, W, nu = subsets[ok], W[ok], nu[ok]
        # Premise: Spearman(nu, phi2 over the next T_OUT days), min-nu percentile
        if premise:
            f2 = phi2_rows(basket(X[t:t + cfg.T_OUT], sup, W))
            best = int(np.argmin(nu))
            # pct_best: percentile of the minimum-nu basket's phi2 among all supports (low = good)
            rows.append(dict(**tag, K=K, step=s, horizon=cfg.T_OUT, measure="premise",
                             value=rho(nu, f2), pct_best=percentile_of(f2[best:best + 1], f2),
                             n=len(sup)))
        # Split-half Spearman of every measure on the two halves of [t, t + H)
        for H in horizons:
            # Only steps with t + H inside the data, as in exp11
            if t + H > len(X):
                continue
            h = H // 2
            m1, m2 = measures(basket(X[t:t + h], sup, W)), measures(basket(X[t + h:t + H], sup, W))
            rows += [dict(**tag, K=K, step=s, horizon=H, measure=m, value=rho(m1[m], m2[m]),
                          pct_best=np.nan, n=len(sup)) for m in MEASURES]
    return rows


# Median, 25th and 75th percentiles, ignoring NaN
def q(x):
    """Median and 25th-75th percentiles, ignoring NaN."""
    return np.nanpercentile(x, [50, 25, 75])


def main():
    """Run (a)-(d) on the yields and on the noise panels; write results/exp14_treasury.csv,
    the tsy_* macros of manuscript/numbers.tex and figures/treasury_reliability.pdf."""
    t_start = time.perf_counter()
    # Yield levels; the noise panels use the median daily std of the yield changes
    Y = load_yields()
    X = Y.values
    vol = float(np.median(np.diff(X, axis=0).std(axis=0, ddof=1)))
    print(f"yields: {Y.shape[1]} series {list(Y.columns)}, {len(Y)} days; noise vol {vol:.4f} pp/day")

    # Real yields: K = 5 with the premise, then K = TSY_SMALL_K (stability only)
    rows = []
    for K, horizons, premise in ((5, cfg.REL_HORIZONS, True), (cfg.TSY_SMALL_K, cfg.TSY_SMALL_K_HORIZONS, False)):
        rows += walk(X, K, horizons, premise, dict(source="real", panel=0))
    # Reference: independent random walks, same length, width, vol and median level
    # (one stream, TSY_SEED, for the panels in order; no drift)
    rng = np.random.default_rng(cfg.TSY_SEED)
    for p in range(1, cfg.TSY_NOISE_PANELS + 1):
        Z = random_walks(len(X), X.shape[1], rng, vol=vol, drift=0.0, level=float(np.median(X)))
        for K, horizons, premise in ((5, cfg.REL_HORIZONS, True), (cfg.TSY_SMALL_K, cfg.TSY_SMALL_K_HORIZONS, False)):
            rows += walk(Z, K, horizons, premise, dict(source="noise", panel=p))
    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp14_treasury.csv", index=False)
    numbers = Numbers().set("tsy_series", Y.shape[1], 0).set("tsy_days", len(Y), 0)

    # (a) Premise per source: quartiles over steps, sign test, best-nu percentile; macros
    print("\n(a) premise: Spearman(in-sample nu, out-of-sample phi2) per step, K = 5")
    for src, g in df[df.measure == "premise"].groupby("source", sort=False):
        m, lo, hi = q(g.value)
        share, sp = sign_test(g.value)
        pct = g.pct_best.median()
        print(f"  {src:<5} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  positive in {100 * share:.0f}% of "
              f"{len(g)} steps (sign test p = {sp:.4f}); best-nu out-of-sample percentile, median {pct:.0f}")
        key = "tsy_premise" if src == "real" else "tsy_noise_premise"
        (numbers.set(f"{key}_spearman", m, 3).set(f"{key}_spearman_low_quartile", lo, 3)
         .set(f"{key}_spearman_high_quartile", hi, 3).set(f"{key}_positive", 100 * share, 0)
         .set(f"{key}_sign_p", p_value(sp)).set(f"{key}_pct_best", pct, 0))

    # Equity benchmark: exp11's median within-query Spearman per family, measure, horizon
    eq = pd.read_csv(cfg.RESULTS / "exp11_target_reliability.csv")
    eq = eq.groupby(["family", "measure", "horizon"]).r_within.median()
    # (b)-(d) Split-half Spearman summarised over steps, by source, K, measure and H
    st = df[df.measure != "premise"]
    summ = st.groupby(["source", "K", "measure", "horizon"]).value.agg(
        median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75), queries="size")
    print("\n(b)-(d) split-half Spearman over the supports, median over steps "
          "(full length by Spearman-Brown, ceiling); equities from exp11 (300 random supports, K = 5)")
    hdr = f"  {'measure':<10}{'H':>4}  {'Treasury K=5':>28}  {'SPX':>7} {'sector':>7}  {'noise K=5':>9}  {'Tsy K=3':>8} {'noise K=3':>9}"
    print(hdr)
    for m in MEASURES:
        for H in cfg.REL_HORIZONS:
            r = summ.loc[("real", 5, m, H)]
            # Spearman-Brown to the full length H, and the ceiling sqrt(r_full) as in exp11
            full = EXP11.full_length(r["median"])
            ceil = np.sqrt(full) if full > 0 else 0.0
            nz = summ.loc[("noise", 5, m, H)]["median"]
            k3 = summ["median"].get(("real", 3, m, H), np.nan)
            n3 = summ["median"].get(("noise", 3, m, H), np.nan)
            print(f"  {m:<10}{H:>4}  {r['median']:+.3f} [{r.q25:+.3f},{r.q75:+.3f}] "
                  f"{full:+.2f} {ceil:.2f}  {eq.get(('spx', m, H), np.nan):+.3f} "
                  f"{eq.get(('sector', m, H), np.nan):+.3f}  {nz:+9.3f}  {k3:+8.3f} {n3:+9.3f}")
    # Macros for every source, K, measure and horizon
    for (src, K, m, H), r in summ.iterrows():
        key = f"tsy_{src}_{K_TAGS[K]}_{EXP11.TAGS[m]}_{EXP11.H_TAGS[H]}"
        numbers.set(f"{key}_within", r["median"], 3)
        numbers.set(f"{key}_full", EXP11.full_length(r["median"]), 3)
    numbers.write()

    # Figure: split-half reliability, Treasury vs equities vs noise, one panel per H
    eq_q = pd.read_csv(cfg.RESULTS / "exp11_target_reliability.csv")
    use_thesis_style()
    groups = [("Treasury", ACCENT, "D"), ("S&P 500", INK, "o"), ("sectors", MUTED, "s"), ("noise", CLOUD, "^")]
    fig, axes = plt.subplots(1, len(cfg.REL_HORIZONS), figsize=(5.4, 2.9), sharey=True)
    for ax, H in zip(axes, cfg.REL_HORIZONS):
        for k, (label, color, mk) in enumerate(groups):
            vals = []
            for m in MEASURES:
                if label == "Treasury":
                    x = st[(st.source == "real") & (st.K == 5) & (st.measure == m) & (st.horizon == H)].value
                elif label == "noise":
                    x = st[(st.source == "noise") & (st.K == 5) & (st.measure == m) & (st.horizon == H)].value
                else:
                    fam = "spx" if label == "S&P 500" else "sector"
                    x = eq_q[(eq_q.family == fam) & (eq_q.measure == m) & (eq_q.horizon == H)].r_within
                vals.append(q(x))
            v = np.array(vals)
            # The four groups side by side around each measure; bars from the 25th to the 75th percentile
            xs = np.arange(len(MEASURES)) + (k - 1.5) * 0.18
            ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=color,
                        ms=3.5, lw=0.8, capsize=0, label=label)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(range(len(MEASURES)), ["$\\varphi^2$", "VR", "cross", "DF", "vol"], fontsize=7)
        ax.set_title(f"H = {H} days")
    axes[0].set_ylabel("Spearman, half 1 vs half 2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    print("\nfigure:", save_figure(fig, "treasury_reliability"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
