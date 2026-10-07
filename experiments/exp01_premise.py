"""The premise of the thesis: in-sample predictability does not survive.

Enumerates every C(N,K) subset on N_WINDOWS random windows of the real panel,
and asks whether the in-sample criterion says anything about what happens next.

Headline result: Spearman(nu in-sample, phi^2 out-of-sample) ~ 0.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt

import config as cfg
from src.data_io import load_prices, draw_window
from src.estimation import fit_var1, covariance, test_convention
from src.selection import all_subsets, enumerate_subsets
from src.diagnostics import (phi2, half_life, basket_series, condition_numbers,
                             percentile_of, expected_best_by_chance)
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, CLOUD, MUTED

N_TOP = 100


def main():
    assert test_convention(), "VAR convention check failed"
    rng = np.random.default_rng(cfg.SEED)
    prices = load_prices()
    subsets = all_subsets()
    cond_all = None
    rows, keep = [], None

    for w in range(cfg.N_WINDOWS):
        S_in, S_out, cols, start = draw_window(prices, rng)
        A, G = fit_var1(S_in), covariance(S_in)
        nu, W, _ = enumerate_subsets(A, G, subsets)

        f2 = np.array([phi2(basket_series(S_out, subsets[i], W[i]))
                       for i in range(len(subsets))])
        ok = np.isfinite(nu) & np.isfinite(f2)
        order = np.argsort(np.where(ok, nu, np.inf))
        top = order[:N_TOP]
        if cond_all is None:
            cond_all = condition_numbers(G, subsets)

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
        if w == 0:
            keep = (nu[ok], f2[ok], np.isin(np.flatnonzero(ok), top))

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp01_premise.csv", index=False)
    print("\n" + df.to_string(index=False))

    med = df.median(numeric_only=True)
    (Numbers()
     .set("premise_spearman", med.spearman)
     .set("premise_pct_top", med.pct_top, 0)
     .set("premise_pct_random", med.pct_random, 0)
     .set("premise_cond_ratio", med.cond_ratio, 1)
     .set("premise_windows", cfg.N_WINDOWS, 0)
     .set("premise_subsets", len(subsets), 0)
     .set("premise_best_by_chance", expected_best_by_chance(len(subsets)), 1)
     .set("n_assets", cfg.N_ASSETS, 0).set("cardinality", cfg.K, 0)
     .set("t_in", cfg.T_IN, 0).set("t_out", cfg.T_OUT, 0)
     .write())

    use_thesis_style()
    nu0, f20, is_top = keep
    fig, ax = plt.subplots()
    ax.scatter(nu0[~is_top], f20[~is_top], s=1, c=CLOUD, lw=0, rasterized=True)
    ax.scatter(nu0[is_top], f20[is_top], s=11, c=ACCENT, lw=0, marker="D")
    ax.axhline(np.median(f20), color=MUTED, lw=0.8, ls="--")
    ax.text(0.985, np.median(f20), "mediana fuori campione", fontsize=7.5,
            color=MUTED, va="center", ha="right",
            transform=ax.get_yaxis_transform(),
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xlabel(r"$\nu$ in campione  (basso = mean-reverting)")
    ax.set_ylabel(r"$\varphi^2$ fuori campione")
    ax.set_title("Nessuna relazione: Spearman = "
                 + f"{med.spearman:.3f}".replace(".", ","))
    handles = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=CLOUD, mec="none"),
               plt.Line2D([], [], ls="", marker="D", ms=4, mfc=ACCENT, mec="none")]
    ax.legend(handles, ["tutti i panieri", f"i {N_TOP} migliori in campione"],
              loc="lower right")
    print("\nfigure:", save_figure(fig, "premise_scatter"))
    print("numbers:", cfg.NUMBERS_TEX)


if __name__ == "__main__":
    main()
