"""Where does the stability of VR(10) at long horizons come from, and can it
be predicted from the in-sample data?

Same universes, steps and REL_N candidates per step as exp11 (same REL_SEED
and sequence; checked against exp11's csv). Horizons 250 and 500 days.

1. Decomposition. For a basket b = sum_i w_i s_i, if the assets were
   independent its VR(10) would be the average of the assets' VR(10) weighted
   by w_i^2 sigma_i^2 (sigma_i^2: variance of daily returns of asset i on the
   same block): the implied VR. The cross-asset part is VR - implied VR.
   Within-query reliability (Spearman between the two out-of-sample halves)
   of each of the three.
2. Predictability. Within each query, the Spearman between in-sample
   features (T_IN days, same weights) and the out-of-sample VR(10) over the
   whole horizon: in-sample VR, its cross-asset part and implied VR; nu, vr20
   and coint_max from src.features. Reference: exp09's honest null (noise per
   asset averaged over the support), DIAG_NULL_REPS draws.
3. The same, sector by sector.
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
from src.features import support_nu, candidate_features, basket, variance_ratio
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """The module experiments/<name>.py, executed without running its main()."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP08 = _load("exp08_dataset")                  # universes
EXP09 = _load("exp09_dataset_diagnostics")      # rank_corr, summaries (the honest null)
HORIZONS = (250, 500)
H_TAGS = {250: "year", 500: "twoyears"}
# The three VR parts and the in-sample predictors; the tags build the macro names
PARTS = ("basket", "implied", "cross")
PRED = ("vr_is", "cross_is", "implied_is", "nu", "vr20", "coint_max")
PRED_TAGS = {"vr_is": "vrin", "cross_is": "crossin", "implied_is": "impliedin",
             "nu": "nu", "vr20": "vrtwenty", "coint_max": "cointmax"}


def vr_parts(Xb, sup, W):
    """On a block of log prices: VR(REL_VR_LAG) of every basket, the VR its
    assets would give if independent, and the cross-asset part."""
    vr_b = variance_ratio(basket(Xb, sup, W), cfg.REL_VR_LAG)
    # Per asset (rows of Xb.T): VR and the variance of daily log returns; weights w_i^2 sigma_i^2, (m, K)
    vr_a = variance_ratio(Xb.T, cfg.REL_VR_LAG)
    s2 = np.diff(Xb, axis=0).var(axis=0, ddof=1)
    wt = W ** 2 * s2[sup]
    implied = (wt * vr_a[sup]).sum(axis=1) / wt.sum(axis=1)
    return vr_b, implied, vr_b - implied


# Spearman on the pairs where both values are finite; NaN with fewer than 10 pairs
def rho(a, b):
    """Spearman of a and b on their jointly finite entries; NaN with fewer than 10."""
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


# "median [q25, q75]" of x as a string, for the printed tables
def iqr(x):
    """Median and quartiles of x as "q2 [q1, q3]", signed, three decimals."""
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f"{q2:+.3f} [{q1:+.3f}, {q3:+.3f}]"


def null_bar(null, keys):
    """95th percentiles of |median| and of the same-sign share under the null."""
    med, share = EXP09.summaries(np.array([null[k] for k in keys]).T)
    return np.percentile(np.abs(med), 95), np.percentile(share, 95)


def main():
    """Parts 1-3 of the module docstring on exp08's universes, horizons HORIZONS (days).

    Needs results/exp11_target_reliability.csv (the candidates are checked against it). Writes
    results/exp12_vr_decomposition.csv (one row per query and horizon: split-half Spearman of each VR
    part, Spearman of each in-sample predictor with the out-of-sample VR), the vr_* macros and
    figures/vr_decomposition.pdf.
    """
    t_start = time.perf_counter()
    # Two streams: exp11's candidates (same seed, same order of draws) and the null, its own
    rng = np.random.default_rng(cfg.REL_SEED)                 # exp11's candidate stream
    null_rng = np.random.default_rng([cfg.REL_SEED, 12])
    # exp11's VR(10) half medians, to check that the candidates are the same
    ref = pd.read_csv(cfg.RESULTS / "exp11_target_reliability.csv")
    ref = ref[ref.measure == "vr10"].set_index(["universe", "step", "horizon"])
    recs, null = [], {}

    for family, name, px in EXP08.universes():
        X = px.values
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))
        for s, t in enumerate(starts, 1):
            # Same draw as exp11: REL_N random supports, nu weights, valid nu only
            pick = rng.choice(len(subsets), min(cfg.REL_N, len(subsets)), replace=False)
            S_in = X[t - cfg.T_IN:t]
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets[pick])
            ok = np.isfinite(nu)
            sup, W = subsets[pick][ok], W[ok]
            # In-sample features (same weights, asserted) and in-sample VR parts
            f, W_f = candidate_features(X[:t], sup)
            assert np.allclose(W_f, W, rtol=0, atol=1e-12), (name, s)
            vr_is, imp_is, cross_is = vr_parts(S_in, sup, W)
            feats = {"vr_is": vr_is, "cross_is": cross_is, "implied_is": imp_is,
                     "nu": f["nu"], "vr20": f["vr20"], "coint_max": f["coint_max"]}
            # Honest null: one noise value per asset, averaged over each support's assets
            # (F: (DIAG_NULL_REPS, candidates); one draw per step, shared by the horizons)
            F = null_rng.normal(size=(cfg.DIAG_NULL_REPS, X.shape[1]))[:, sup].mean(axis=2)
            for H in HORIZONS:
                if t + H > len(X):
                    continue
                # VR parts on each half; basket medians must match exp11's csv
                h = H // 2
                p1, p2 = vr_parts(X[t:t + h], sup, W), vr_parts(X[t + h:t + H], sup, W)
                r = ref.loc[(name, s, H)]
                assert np.isclose(np.nanmedian(p1[0]), r.median_h1, rtol=1e-10) and \
                       np.isclose(np.nanmedian(p2[0]), r.median_h2, rtol=1e-10), \
                       f"{name} step {s}: candidates differ from exp11"
                # Target: out-of-sample VR(10) over the whole horizon [t, t + H)
                y = variance_ratio(basket(X[t:t + H], sup, W), cfg.REL_VR_LAG)
                rec = dict(family=family, universe=name, step=s, horizon=H, n=len(sup))
                rec.update({f"r_{k}": rho(a, b) for k, a, b in zip(PARTS, p1, p2)})
                rec.update({f"pred_{k}": rho(x, y) for k, x in feats.items()})
                recs.append(rec)
                # Null Spearman draws against the same target, kept per query
                okY = np.isfinite(y)
                null[(name, s, H)] = EXP09.rank_corr(F[:, okY], y[okY])
        print(f"  {name:<10} done", flush=True)

    df = pd.DataFrame(recs)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp12_vr_decomposition.csv", index=False)
    numbers = Numbers()

    # 1. Split-half reliability of the basket VR, the implied VR and the cross-asset part
    print("\n1. within-query reliability of VR(10): Spearman between halves, median [25%, 75%]")
    for (family, H), g in df.groupby(["family", "horizon"], sort=False):
        print(f"  {family:<6} H={H}: " + "   ".join(f"{k} {iqr(g[f'r_{k}'])}" for k in PARTS)
              + f"   ({len(g)} queries)")
        for k in PARTS:
            numbers.set(f"vr_{family}_{H_TAGS[H]}_{k}", g[f"r_{k}"].median(), 3)

    # 2. In-sample predictors of out-of-sample VR; "*" = beyond both 95th pcts of the null
    print("\n2. in-sample feature vs out-of-sample VR(10) over H: Spearman per query")
    for (family, H), g in df.groupby(["family", "horizon"], sort=False):
        keys = list(zip(g.universe, g.step, g.horizon))
        q_med, q_share = null_bar(null, keys)
        print(f"  {family} H={H}: null 95th pct |median| {q_med:.3f}, same sign {q_share:.3f}")
        for k in PRED:
            x = g[f"pred_{k}"]
            med = x.median()
            share = np.mean(np.sign(x.dropna()) == np.sign(med))
            flag = "  *" if abs(med) > q_med and share > q_share else ""
            print(f"      {k:<11} {iqr(x)}  same sign {share:.2f}{flag}")
            numbers.set(f"vr_{family}_{H_TAGS[H]}_pred_{PRED_TAGS[k]}", med, 3)
        numbers.set(f"vr_{family}_{H_TAGS[H]}_null_median", q_med, 3)
        numbers.set(f"vr_{family}_{H_TAGS[H]}_null_share", 100 * q_share, 0)

    # 3. Reliability and the in-sample VR predictor per sector, each with its own null
    print("\n3. by sector (40 queries at H=250, 38 at H=500)")
    sec = df[df.family == "sector"]
    for (name, H), g in sec.groupby(["universe", "horizon"], sort=False):
        q_med, q_share = null_bar(null, list(zip(g.universe, g.step, g.horizon)))
        x = g.pred_vr_is
        med = x.median()
        share = np.mean(np.sign(x.dropna()) == np.sign(med))
        print(f"  {name:<10} H={H}: " + "  ".join(f"{k} {g[f'r_{k}'].median():+.3f}" for k in PARTS)
              + f"   pred vr_is {iqr(x)} same sign {share:.2f} "
              f"(null {q_med:.3f} / {q_share:.2f}){'  *' if abs(med) > q_med and share > q_share else ''}")
        key = f"vr_{cfg.SECTOR_SHEETS[name]}_{H_TAGS[H]}"
        numbers.set(f"{key}_basket", g.r_basket.median(), 3)
        numbers.set(f"{key}_pred_vrin", med, 3)
    numbers.write()

    # Figure: split-half reliability of the three VR parts, one panel per family
    use_thesis_style()
    shades = {250: ACCENT, 500: "#16407a"}
    marks = {250: "D", 500: "s"}
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True)
    for ax, family in zip(axes, ("spx", "sector")):
        for k, H in enumerate(HORIZONS):
            g = df[(df.family == family) & (df.horizon == H)]
            q = np.array([np.nanpercentile(g[f"r_{p}"], [25, 50, 75]) for p in PARTS])
            x = np.arange(len(PARTS)) + (k - 0.5) * 0.25
            ax.errorbar(x, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt=marks[H],
                        color=shades[H], ms=4, lw=0.9, capsize=0, label=f"H = {H} days")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xticks(range(len(PARTS)), ["basket\nVR(10)", "implied\n(own assets)", "cross-asset\npart"])
        ax.set_title("S&P 500 universes" if family == "spx" else "Euro Stoxx sectors")
    axes[0].set_ylabel("Spearman, half 1 vs half 2")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    print("\nfigure:", save_figure(fig, "vr_decomposition"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
