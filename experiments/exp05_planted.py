"""Planted basket: does the minimum-nu enumeration find a basket that is there?

N_ASSETS simulated log-price series, K of which hide a mean-reverting basket
with a known half-life (src/simulate.py); every other direction is a random
walk. For each half-life in PLANTED_HALF_LIVES and PLANTED_REPS replicas:
estimate on the first T_IN days, enumerate every support as in exp01 (valid =
finite nu, no out-of-sample filter) and ask where the planted support ranks,
up to which half-life it comes first.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

import config as cfg
from src.estimation import fit_var1, covariance, predictability_matrix, test_convention
from src.selection import all_subsets, enumerate_subsets
from src.diagnostics import phi2, basket_series
from src.simulate import planted_universe, self_test
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, INK, MUTED

MIN_RECOVERY_FASTEST = 0.9      # at the shortest half-life the planted support must come first
SPELLED = {1: "one", 2: "two", 5: "five", 10: "ten"}   # LaTeX macro names take letters only


def threshold(half_lives, share, level=0.5):
    """Half-life at which the recovery share first drops below `level`,
    interpolated linearly in log(half-life). NaN if it never does."""
    for i in range(len(half_lives) - 1):
        if share[i] >= level > share[i + 1]:
            x0, x1 = np.log(half_lives[i]), np.log(half_lives[i + 1])
            frac = (share[i] - level) / (share[i] - share[i + 1])
            return float(np.exp(x0 + frac * (x1 - x0)))
    return np.nan


def main():
    """Plant, estimate, enumerate and rank, for every half-life (days) and replica.

    Each replica: planted_universe over T_IN + T_OUT days, VAR(1) and Gamma_0 on the first T_IN, every
    K-subset scored by nu. Writes results/exp05_planted.csv (one row per replica: planted rank,
    overlap with the best, cosines with the true weights, nu, out-of-sample phi^2), the planted_*
    macros and figures/planted_recovery.pdf. Fails if recovery at the shortest half-life is below
    MIN_RECOVERY_FASTEST.
    """
    t_start = time.perf_counter()
    # Sanity checks: VAR convention and the simulator's self-test
    assert test_convention(), "VAR convention check failed"
    st = self_test()
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    print("simulator self-test:")
    for k, v in st.items():
        print(f"  {k:20s} {v}")

    # Own seed stream; `position` maps a sorted support to its index in the enumeration
    # The replicas draw from it in loop order (half-life, then replica): exp25 and exp27 replay the
    # same loop to get the same universes
    rng = np.random.default_rng(cfg.PLANTED_SEED)
    subsets = all_subsets()
    position = {tuple(s): i for i, s in enumerate(subsets)}
    R = cfg.PLANTED_REPS
    rows = []

    # Each half-life x replica: simulate, fit on the first T_IN days, rank supports by nu
    for h in cfg.PLANTED_HALF_LIVES:
        for rep in range(R):
            X, S, w = planted_universe(cfg.N_ASSETS, cfg.K, cfg.T_IN + cfg.T_OUT, h, rng)
            S_in, S_out = X[:cfg.T_IN], X[cfg.T_IN:]
            A, G = fit_var1(S_in), covariance(S_in)
            nu, W, _ = enumerate_subsets(A, G, subsets)
            score = np.where(np.isfinite(nu), nu, np.inf)
            order = np.argsort(score)
            rank = np.empty(len(subsets), int)
            rank[order] = np.arange(1, len(subsets) + 1)
            # p = planted support, b = best by nu; `others` excludes the planted one
            p, b = position[tuple(S.tolist())], order[0]
            others = score.copy()
            others[p] = np.inf
            # Best basket's weights on all N assets, to compare with the true w
            w_best = np.zeros(cfg.N_ASSETS)
            w_best[subsets[b]] = W[b]
            M = predictability_matrix(A, G)
            # Planted rank, overlap with the best, cosines with true w, nu vs true phi^2
            # phi = 2^(-1/h), so the true phi^2 is 2^(-2/h); weights have unit norm, so a cosine of 1 is
            # the true basket up to sign; nu_at_true_w is the Rayleigh quotient of A G A' at the true w
            rows.append(dict(
                half_life=h, rep=rep + 1,
                planted=" ".join(map(str, S)), best=" ".join(map(str, subsets[b])),
                planted_rank=rank[p], found=bool(rank[p] == 1),
                common_best=len(set(subsets[b]) & set(S.tolist())),
                nu_planted=nu[p], nu_min_others=others.min(),
                phi2_true=2.0 ** (-2.0 / h),
                cosine=abs(W[p] @ w[S]),
                cosine_best=abs(w_best @ w),
                nu_at_true_w=(w @ M @ w) / (w @ G @ w),
                oos_phi2_best=phi2(basket_series(S_out, subsets[b], W[b])),
                oos_phi2_planted=phi2(basket_series(S_out, subsets[p], W[p])),
            ))
        # Progress line over the R replicas of this half-life
        done = pd.DataFrame(rows[-R:])
        print(f"  half-life {h:>4g}  found {done.found.sum():2d}/{R}  "
              f"median rank {done.planted_rank.median():g}  "
              f"common {done.common_best.median():g}/{cfg.K}", flush=True)
        # Guard: at the shortest half-life recovery must reach MIN_RECOVERY_FASTEST
        if h == min(cfg.PLANTED_HALF_LIVES):
            assert done.found.mean() >= MIN_RECOVERY_FASTEST, (
                f"planted support found in {done.found.sum()}/{R} replicas at half-life "
                f"{h}: the simulator or the pipeline is wrong")

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp05_planted.csv", index=False)

    # Medians over replicas per half-life; nu_excess = bias of nu over the true phi^2
    summary = df.groupby("half_life").agg(
        found=("found", "mean"), common_best=("common_best", "median"),
        planted_rank=("planted_rank", "median"), nu_planted=("nu_planted", "median"),
        nu_min_others=("nu_min_others", "median"), phi2_true=("phi2_true", "first"),
        cosine=("cosine", "median"), cosine_best=("cosine_best", "median"),
        nu_at_true_w=("nu_at_true_w", "median"),
        oos_phi2_best=("oos_phi2_best", "median"),
        oos_phi2_planted=("oos_phi2_planted", "median"))
    summary["nu_excess"] = (df.nu_planted - df.phi2_true).groupby(df.half_life).median()
    print("\n" + summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"nu_excess = median(nu_planted - true phi^2); "
          f"N_ASSETS / (T_IN - 1) = {cfg.N_ASSETS / (cfg.T_IN - 1):.3f}")
    # Half-life at which recovery falls below 50%
    hl = summary.index.values.astype(float)
    thr = threshold(hl, summary.found.values)
    print(f"\nrecovery drops below 50% at half-life {thr:.2f} days (log-interpolated)")

    # LaTeX macros: recovery at a few half-lives and the 50% threshold
    numbers = Numbers().set("planted_reps", R, 0)
    for h, name in SPELLED.items():
        numbers.set(f"planted_recovery_{name}", 100 * summary.found.loc[h], 0)
    numbers.set("planted_half_life_threshold", thr if np.isfinite(thr) else "n/a", 1)
    numbers.write()

    # Figure: recovery (left) and median in-sample nu vs the true phi^2 (right)
    use_thesis_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 3.1), sharex=True)
    ax1.plot(hl, summary.found, color=ACCENT, marker="D", ms=3.5, lw=1.2,
             label="planted support ranked first")
    ax1.plot(hl, summary.common_best / cfg.K, color=MUTED, marker="o", ms=3, lw=1, ls="--",
             label=f"best basket: assets of $S$ / {cfg.K}")
    ax1.axhline(0.5, color=INK, lw=0.5, ls=":")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_ylabel("share / median over replicas")
    ax1.set_title("Recovery")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24))
    ax2.plot(hl, summary.nu_planted, color=ACCENT, marker="D", ms=3.5, lw=1.2,
             label="planted support")
    ax2.plot(hl, summary.nu_min_others, color=MUTED, marker="o", ms=3, lw=1,
             label="best other support")
    ax2.plot(hl, summary.phi2_true, color=INK, lw=0.9, ls="--", label=r"true $\varphi^2$")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel(r"median $\nu$")
    ax2.set_title(r"In-sample $\nu$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24))
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 5, 10, 20])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("planted half-life (days)")
    fig.tight_layout()
    print("\nfigure:", save_figure(fig, "planted_recovery"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
