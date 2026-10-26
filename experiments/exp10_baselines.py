"""First models for the surrogate, on the families spx, sector and noise
separately: random, nu (the literature's floor), the best single feature,
ridge, LightGBM lambdarank.

Temporal split: to test step s, train on every row of the family with step
<= s - 1 (the labels of step s - 1 close exactly at t_s, so nothing leaks).
First test step BASE_FIRST_TEST_STEP, growing window, refit at every test
step. Objectives, separately: phi2 out of sample (lower is better) and Sharpe
out of sample (higher is better); scores are always "higher = better".
Predictors: the features of exp08 except half_life_is (a monotone copy of
phi2_is); no identifiers. Ranking metrics per test query (universe, step) on
the non-"top" candidates; economic metrics on every candidate.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from scipy.stats import rankdata, spearmanr, kendalltau, wilcoxon

import config as cfg
from src.features import FEATURES
from src.diagnostics import sign_test
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED

PREDICTORS = [f for f in FEATURES if f != "half_life_is"]
# objective -> (label column, sign): sign * label is "higher = better"
OBJECTIVES = {"phi": ("oos_phi2", -1.0), "sharpe": ("oos_sharpe", 1.0)}
MODELS = ("random", "nu", "single", "ridge", "lgbm")
# spx and sector from exp08's dataset, the random-walk family from exp09's
SOURCES = {"spx": cfg.RESULTS / "exp08_dataset.parquet",
           "sector": cfg.RESULTS / "exp08_dataset.parquet",
           "noise": cfg.RESULTS / "exp09_noise_dataset.parquet"}


def load(family):
    """Rows of one family, sorted by step then universe: the training set of
    any test step is a prefix, and every query is a contiguous block."""
    cols = ["universe", "step", "origin", *PREDICTORS, *(l for l, _ in OBJECTIVES.values())]
    df = pq.read_table(SOURCES[family], columns=cols, filters=[("family", "=", family)]).to_pandas()
    df = df.sort_values(["step", "universe"], kind="stable").reset_index(drop=True)
    df[PREDICTORS] = df[PREDICTORS].astype(np.float32)
    df["drawn"] = df.origin != "top"
    return df


def query_spearman(df):
    """Per query and objective, the Spearman of every predictor with the
    oriented label, on the non-"top" candidates (for the single-feature model)."""
    recs = []
    for (s, u), g in df[df.drawn].groupby(["step", "universe"], sort=False):
        for obj, (label, sign) in OBJECTIVES.items():
            sp = g[PREDICTORS].corrwith(sign * g[label], method="spearman")
            recs.append(dict(step=s, universe=u, objective=obj, **sp.to_dict()))
    return pd.DataFrame(recs)


def blocks(keys):
    """Sizes of the runs of equal consecutive keys."""
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return np.diff(np.concatenate([[0], change, [len(keys)]]))


def quintiles(y, sizes):
    """Relevance 0-4: quintile of y inside each query (4 = best)."""
    out, start = np.empty(len(y), np.int32), 0
    for n in sizes:
        r = rankdata(y[start:start + n])
        out[start:start + n] = np.minimum(((r - 1) * 5 / n).astype(np.int32), 4)
        start += n
    return out


# Ridge (alpha 1) on standardised features, NaN set to the mean; returns a scorer
def fit_ridge(X, y):
    """Fit ridge on (n, p) features X and the oriented label y (n,); returns Z -> predicted scores.

    Means and stds come from the training rows; a constant or all-NaN column gets std 1 (mean 0 if
    all NaN), and missing values become 0 after standardisation, i.e. the training mean.
    """
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    model = Ridge(alpha=1.0).fit(np.nan_to_num((X - mu) / sd), y)
    return lambda Z: model.predict(np.nan_to_num((Z - mu) / sd))


# LightGBM lambdarank on the label's quintiles within each query; fixed params, no tuning
def fit_lgbm(X, y, keys):
    """Train LGBM_PARAMS for LGBM_ROUNDS rounds; queries are the runs of equal keys ("step|universe").

    X (n, p), y (n,) oriented label, rows of a query contiguous; returns the booster.
    """
    sizes = blocks(keys)
    ds = lgb.Dataset(X, label=quintiles(y, sizes), group=sizes, feature_name=PREDICTORS)
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def query_metrics(score, g, label, sign):
    """Ranking metrics on the drawn candidates, economic ones on all."""
    score = np.where(np.isfinite(score), score, -np.inf)
    order = np.argsort(-score, kind="stable")
    phi2, sh = g.oos_phi2.to_numpy(), g.oos_sharpe.to_numpy()
    # Economic: first pick and mean of the top 10 by score; median of the drawn candidates
    out = dict(first_phi2=phi2[order[0]], first_sharpe=sh[order[0]],
               top10_phi2=np.nanmean(phi2[order[:10]]), top10_sharpe=np.nanmean(sh[order[:10]]),
               random_median_phi2=np.nanmedian(phi2[g.drawn]),
               random_median_sharpe=np.nanmedian(sh[g.drawn]))
    # Ranking metrics on the drawn candidates: Spearman, Kendall, ndscore, precision@K
    # (ndscore: Kendall's tau times one minus its p-value, floored at 0; p_at_k: share of the K best
    # by score that are also among the K best by the oriented label)
    d = g.drawn.to_numpy()
    y, s = sign * g[label].to_numpy()[d], score[d]          # s: -inf where no score
    ok = np.isfinite(y)
    y, s = y[ok], s[ok]
    tau, p = kendalltau(s, y)
    k = cfg.BASE_TOP_K
    out.update(n=len(y), spearman=spearmanr(s, y).statistic, kendall=tau, kendall_p=p,
               ndscore=max(0.0, tau * (1 - p)),
               p_at_k=len(np.intersect1d(np.argsort(-s, kind="stable")[:k],
                                         np.argsort(-y, kind="stable")[:k])) / k)
    return out


# Growing window on one family: per test step s, fit on all earlier steps and score s;
# returns (per-query metrics, LightGBM gains per step)
def run_family(family, rng, log=print):
    """Every model and objective on the test steps BASE_FIRST_TEST_STEP, ..., last step of `family`.

    rng draws the random model's scores; log prints one line per test step. Returns a frame with
    one row per objective, model and test query (query_metrics), and one with the LightGBM gain of
    every predictor per objective and test step.
    """
    df = load(family)
    steps, keys = df.step.to_numpy(), (df.step.astype(str) + "|" + df.universe).to_numpy()
    X = df[PREDICTORS].to_numpy()
    qsp = query_spearman(df)
    rows, imp = [], []
    for s in range(cfg.BASE_FIRST_TEST_STEP, steps.max() + 1):
        t_s = time.perf_counter()
        n_tr = int(np.searchsorted(steps, s))               # rows with step <= s - 1
        te = np.flatnonzero(steps == s)
        test = df.iloc[te]
        for obj, (label, sign) in OBJECTIVES.items():
            # Training rows: the prefix of steps <= s - 1 with a finite label (rows sorted by step, see load)
            y = sign * df[label].to_numpy()[:n_tr]
            ok = np.isfinite(y)
            # Single feature: largest mean |Spearman| over past queries, with its sign
            past = qsp[(qsp.step <= s - 1) & (qsp.objective == obj)][PREDICTORS].mean()
            best = past.abs().idxmax()
            booster = fit_lgbm(X[:n_tr][ok], y[ok], keys[:n_tr][ok])
            imp.append(dict(family=family, objective=obj, step=s,
                            **dict(zip(PREDICTORS, booster.feature_importance("gain")))))
            # Scores on the test rows, higher = better (nu enters with a minus sign)
            scores = {"random": rng.random(len(te)),
                      "nu": -test.nu.to_numpy(np.float64),
                      "single": np.sign(past[best]) * test[best].to_numpy(np.float64),
                      "ridge": fit_ridge(X[:n_tr][ok], y[ok])(X[te]),
                      "lgbm": booster.predict(X[te])}
            # Metrics per query (one universe at step s), for every model
            for u, idx in test.groupby("universe", sort=True).indices.items():
                g = test.iloc[idx]
                for model, sc in scores.items():
                    rows.append(dict(family=family, objective=obj, model=model, universe=u, step=s,
                                     single_feature=best if model == "single" else "",
                                     **query_metrics(sc[idx], g, label, sign)))
        log(f"  {family} step {s}: {n_tr} training rows, {time.perf_counter() - t_s:.0f} s")
    return pd.DataFrame(rows), pd.DataFrame(imp)


# "median [q1, q3]" text for the console tables
def iqr(x):
    """Median and quartiles of x as "q2 [q1, q3]", signed, three decimals."""
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    return f"{q2:+.3f} [{q1:+.3f}, {q3:+.3f}]"


def main():
    """The baselines on the spx, sector and noise families, then tables, macros and the figure.

    Needs results/exp08_dataset.parquet and results/exp09_noise_dataset.parquet. Writes
    results/exp10_baselines.csv (one row per family, objective, model and test query),
    results/exp10_importance.csv (mean LightGBM gain per feature and its share), the base_* macros
    and figures/baselines_spearman.pdf.
    """
    t_start = time.perf_counter()
    # Seeded stream for the random model's scores
    rng = np.random.default_rng([cfg.DIAG_SEED, 10])
    res, imps = [], []
    # One rng for all families, used in this order: spx, sector, noise
    for family in ("spx", "sector", "noise"):
        t_f = time.perf_counter()
        r, i = run_family(family, rng, log=lambda m: print(m, flush=True))
        res.append(r)
        imps.append(i)
        print(f"{family}: {time.perf_counter() - t_f:.0f} s", flush=True)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(cfg.RESULTS / "exp10_baselines.csv", index=False)
    # LightGBM gain per feature, averaged over test steps, and its share of the total
    imp = pd.concat(imps, ignore_index=True)
    gain = imp.groupby(["family", "objective"])[PREDICTORS].mean()
    imp_long = gain.stack().rename("gain").reset_index().rename(columns={"level_2": "feature"})
    imp_long["share"] = imp_long.gain / imp_long.groupby(["family", "objective"]).gain.transform("sum")
    imp_long.to_csv(cfg.RESULTS / "exp10_importance.csv", index=False)

    # Per family and objective: each model vs nu, paired Wilcoxon over test queries
    numbers = Numbers()
    pd.set_option("display.width", 200)
    for (family, obj), g in res.groupby(["family", "objective"], sort=False):
        nu = g[g.model == "nu"].set_index(["universe", "step"])
        table = []
        for model in MODELS:
            m = g[g.model == model].set_index(["universe", "step"])
            share, sp = sign_test(m.spearman)
            w_sp = w_sh = np.nan
            if model != "nu":
                d = (m.spearman - nu.spearman).dropna()
                w_sp = wilcoxon(d).pvalue
                d = (m.first_sharpe - nu.first_sharpe).dropna()
                w_sh = wilcoxon(d).pvalue
            table.append({"model": model, "spearman": iqr(m.spearman), "ndscore": iqr(m.ndscore),
                          "p@100": iqr(m.p_at_k), "rho>0": f"{100 * share:.0f}% (p={sp:.3f})",
                          "vs nu rho p": w_sp, "vs nu Sharpe1 p": w_sh})
            key = f"base_{family}_{obj}_{model}"
            numbers.set(f"{key}_spearman", m.spearman.median(), 3)
            numbers.set(f"{key}_first_sharpe", m.first_sharpe.median(), 2)
            if model != "nu":
                numbers.set(f"{key}_vs_nu_p", p_value(w_sp))
                numbers.set(f"{key}_vs_nu_sharpe_p", p_value(w_sh))
        print(f"\n{family}, objective {obj}: {len(nu)} test queries")
        print(pd.DataFrame(table).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Economic view: first and top-10 picks vs the random median, median over queries
    econ = res.groupby(["family", "objective", "model"])[
        ["first_sharpe", "top10_sharpe", "first_phi2", "top10_phi2",
         "random_median_sharpe", "random_median_phi2"]].median()
    print("\neconomic, median over test queries:")
    print(econ.to_string(float_format=lambda x: f"{x:+.3f}"))
    print("\nLightGBM gain, top 5:")
    for (family, obj), g in imp_long.groupby(["family", "objective"], sort=False):
        top = g.sort_values("share", ascending=False).head(5)
        print(f"  {family:<6} {obj:<6} " + ", ".join(f"{f} {100 * s:.1f}%" for f, s in zip(top.feature, top.share)))
    numbers.write()

    # Figure: per-query Spearman of each model, by family and objective
    use_thesis_style()
    fams, objs = ["spx", "sector", "noise"], list(OBJECTIVES)
    fig, axes = plt.subplots(len(fams), len(objs), figsize=(5.4, 6.0), sharey=True)
    for i, family in enumerate(fams):
        for j, obj in enumerate(objs):
            ax = axes[i, j]
            data = [res[(res.family == family) & (res.objective == obj) & (res.model == m)].spearman.dropna()
                    for m in MODELS]
            bp = ax.boxplot(data, widths=0.55, whis=(5, 95), patch_artist=True, showfliers=False)
            for k, box in enumerate(bp["boxes"]):
                box.set(facecolor=ACCENT if MODELS[k] == "lgbm" else CLOUD, edgecolor=MUTED, linewidth=0.6)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=MUTED, linewidth=0.6)
            for line in bp["medians"]:
                line.set(color=INK, linewidth=1.0)
            ax.axhline(0, color=INK, lw=0.5)
            ax.set_xticks(range(1, len(MODELS) + 1), MODELS, fontsize=7)
            ax.set_title(f"{family}, {'phi$^2$' if obj == 'phi' else 'Sharpe'} out of sample", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("Spearman per query")
    fig.tight_layout()
    print("\nfigure:", save_figure(fig, "baselines_spearman"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
