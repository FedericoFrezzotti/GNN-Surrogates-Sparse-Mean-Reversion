"""The premise of the thesis: in-sample predictability does not survive.

Enumerates every C(N,K) subset on N_WINDOWS random windows of the real panel,
and asks whether the in-sample criterion says anything about what happens next.

Headline result: Spearman(nu in-sample, phi^2 out-of-sample) ~ 0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import matplotlib.pyplot as plt

import config as cfg
from src.data_io import load_prices, draw_window
from src.estimation import fit_var1, covariance, test_convention
from src.selection import all_subsets, enumerate_subsets
from src.diagnostics import (phi2, half_life, basket_series, condition_numbers,
                             percentile_of, expected_best_by_chance, sign_test)
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, MUTED

N_TOP = 100


def main():
    """Score every K-subset in sample and measure it out of sample, on N_WINDOWS random windows.

    Per window: N_ASSETS assets and T_IN + T_OUT contiguous trading days of log prices (draw_window);
    VAR(1) and Gamma_0 on the T_IN in-sample days; nu and minimum-nu weights of all C(N_ASSETS, K)
    supports; phi^2 of every basket over the T_OUT out-of-sample days with the weights frozen.
    Writes results/exp01_premise.csv (one row per window), the premise_* macros and
    figures/premise_scatter.pdf.
    """
    assert test_convention(), "VAR convention check failed"
    # One stream (cfg.SEED): each window, then its random baskets, in this order. exp03 repeats the
    # same calls in the same order to get the same windows and baskets.
    rng = np.random.default_rng(cfg.SEED)
    prices = load_prices()
    subsets = all_subsets()
    cond_all = None
    rows, keep = [], None

    # Per window: draw assets and dates, fit VAR(1) in sample, score every K-subset by nu
    for w in range(cfg.N_WINDOWS):
        S_in, S_out, cols, start = draw_window(prices, rng)
        A, G = fit_var1(S_in), covariance(S_in)
        nu, W, _ = enumerate_subsets(A, G, subsets)

        # Out-of-sample: phi^2 of each basket, weights frozen at their in-sample values
        f2 = np.array([phi2(basket_series(S_out, subsets[i], W[i]))
                       for i in range(len(subsets))])
        # Valid supports: finite nu and phi^2. Invalid ones sort last, so top = the N_TOP lowest valid nu
        ok = np.isfinite(nu) & np.isfinite(f2)
        order = np.argsort(np.where(ok, nu, np.inf))
        top = order[:N_TOP]
        # Condition numbers of this window's Gamma0 blocks, one per support (corrected on 2026-10-26: they were
        # computed on the first window only and reused, i.e. on other assets, for every later window)
        cond_all = condition_numbers(G, subsets)

        # Spearman, and phi^2 percentiles of the top-100 vs 100 random baskets
        # (percentile_of: share of the valid baskets below the group's median phi^2, lower = better).
        # The random baskets are drawn here from rng; cond_ratio = median condition number of the top-100 over
        # that of every valid support, both on this window's Gamma0.
        rows.append(dict(
            window=w + 1, start=str(start.date()),
            spearman=spearmanr(nu[ok], f2[ok]).statistic,
            nu_best=nu[top[0]],
            half_life_best=half_life(nu[top[0]]),
            pct_top=percentile_of(f2[top], f2[ok]),
            pct_random=percentile_of(f2[rng.choice(np.flatnonzero(ok), N_TOP, False)], f2[ok]),
            cond_ratio=np.median(cond_all[top]) / np.median(cond_all[ok]),
        ))
        print(f"  window {w+1}/{cfg.N_WINDOWS}  {start.date()}  "
              f"rho={rows[-1]['spearman']:+.3f}  pct={rows[-1]['pct_top']:.0f}", flush=True)
        # Keep the first window's cloud for the scatter figure
        if w == 0:
            keep = (nu[ok], f2[ok], np.isin(np.flatnonzero(ok), top))

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp01_premise.csv", index=False)
    print("\n" + df.to_string(index=False))

    # Across windows: sign test on Spearman; do the top-100 beat random baskets?
    med = df.median(numeric_only=True)
    q1, q3 = np.percentile(df.spearman, [25, 75])
    pos_share, pos_p = sign_test(df.spearman)
    gap = df.pct_random - df.pct_top            # > 0: the top-100 sit below random (better)
    below_share, below_sign_p = sign_test(gap)
    gap_wilcoxon_p = wilcoxon(gap).pvalue
    # Are the top-100 worse conditioned than the median candidate? Tests on the log of the ratio (0 = as conditioned)
    c1, c3 = np.percentile(df.cond_ratio, [25, 75])
    cond_above_share, cond_sign_p = sign_test(np.log(df.cond_ratio))
    cond_wilcoxon_p = wilcoxon(np.log(df.cond_ratio)).pvalue
    print(f"\nSpearman across windows: median {med.spearman:+.3f} [{q1:+.3f}, {q3:+.3f}]; "
          f"positive in {100 * pos_share:.0f}% of windows, sign test p = {pos_p:.4f}")
    print(f"top-100 percentile below random in {100 * below_share:.0f}% of windows "
          f"(sign test p = {below_sign_p:.4f}); Wilcoxon on random - top, "
          f"median {gap.median():+.1f} points: p = {gap_wilcoxon_p:.4f}")
    print(f"condition number of the top-100 / median candidate: median {med.cond_ratio:.3f} [{c1:.3f}, {c3:.3f}], above 1 in "
          f"{100 * cond_above_share:.0f}% of windows (sign test p = {cond_sign_p:.3g}; Wilcoxon on the log p = {cond_wilcoxon_p:.3g})")

    # LaTeX macros for the manuscript (medians across windows, tests, design parameters)
    (Numbers()
     .set("premise_spearman", med.spearman)
     .set("premise_spearman_low_quartile", q1)
     .set("premise_spearman_high_quartile", q3)
     .set("premise_spearman_positive", 100 * pos_share, 0)
     .set("premise_spearman_sign_p", p_value(pos_p))
     .set("premise_top_below_random", 100 * below_share, 0)
     .set("premise_top_below_random_wilcoxon_p", p_value(gap_wilcoxon_p))
     .set("premise_pct_top", med.pct_top, 0)
     .set("premise_pct_random", med.pct_random, 0)
     .set("premise_cond_ratio", med.cond_ratio, 1)
     .set("premise_cond_ratio_low_quartile", c1, 1)
     .set("premise_cond_ratio_high_quartile", c3, 1)
     .set("premise_cond_ratio_above_one", 100 * cond_above_share, 0)
     .set("premise_cond_ratio_sign_p", p_value(cond_sign_p))
     .set("premise_cond_ratio_wilcoxon_p", p_value(cond_wilcoxon_p))
     .set("premise_windows", cfg.N_WINDOWS, 0)
     .set("premise_subsets", len(subsets), 0)
     .set("premise_best_by_chance", expected_best_by_chance(len(subsets)), 1)
     .set("n_assets", cfg.N_ASSETS, 0).set("cardinality", cfg.K, 0)
     .set("t_in", cfg.T_IN, 0).set("t_out", cfg.T_OUT, 0)
     .write())

    # Figure: in-sample nu vs out-of-sample phi^2 on the first window, top-100 highlighted
    use_thesis_style()
    nu0, f20, is_top = keep
    fig, ax = plt.subplots()
    ax.scatter(nu0[~is_top], f20[~is_top], s=1, c=CLOUD, lw=0, rasterized=True)
    ax.scatter(nu0[is_top], f20[is_top], s=11, c=ACCENT, lw=0, marker="D")
    ax.axhline(np.median(f20), color=MUTED, lw=0.8, ls="--")
    ax.text(0.985, np.median(f20), "out-of-sample median", fontsize=7.5,
            color=MUTED, va="center", ha="right",
            transform=ax.get_yaxis_transform(),
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xlabel(r"in-sample $\nu$  (lower = more mean-reverting)")
    ax.set_ylabel(r"out-of-sample $\varphi^2$")
    ax.set_title(f"No relationship: Spearman = {med.spearman:.3f}")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=CLOUD, mec="none"),
               plt.Line2D([], [], ls="", marker="D", ms=4, mfc=ACCENT, mec="none")]
    ax.legend(handles, ["all baskets", f"best {N_TOP} in sample"],
              loc="lower right")
    print("\nfigure:", save_figure(fig, "premise_scatter"))
    print("numbers:", cfg.NUMBERS_TEX)


if __name__ == "__main__":
    main()
