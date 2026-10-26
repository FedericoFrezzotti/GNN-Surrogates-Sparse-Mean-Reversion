"""Treasury yields, deeper: robustness of exp14, what the mean reversion found
looks like, and whether features or models beat nu. K = 5, steps as exp14.

1. Robustness: premise (Spearman of in-sample nu with out-of-sample phi2) and
   split-half stability of phi2 and VR(10) at TSY2_HORIZONS, in three variants:
   (a) without the short maturities TSY_SHORT, (b) all series but only the steps
   whose in-sample window avoids the zero-rate years TSY_ZLB, (c) both.
2. The minimum-nu basket at every step: out-of-sample half-life, maturities,
   sign pattern of the weights along the curve, overlap with the previous best.
3. Every support at every step: the features of src.features (on levels) and
   the out-of-sample phi2. (a) Univariate Spearman per step against exp09's
   honest null (noise per series averaged over the support). (b) Models with
   exp10's temporal split from step BASE_FIRST_TEST_STEP: nu, best single
   feature, ridge, LightGBM lambdarank (config parameters, nothing added).
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon

import config as cfg
from src.data_io import load_yields
from src.estimation import fit_var1, covariance
from src.features import FEATURES, candidate_features, support_nu, basket, phi2_rows, half_life_rows
from src.diagnostics import sign_test
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP14 = _load("exp14_treasury")             # walk, rho
EXP09 = _load("exp09_dataset_diagnostics")  # rank_corr, summaries (honest null)
EXP10 = _load("exp10_baselines")            # PREDICTORS, fit_ridge, fit_lgbm
# Basket cardinality of exp14's main analysis; every csv goes to results/
K = 5
OUT = cfg.RESULTS
# Median and quartiles ignoring NaN; fmt prints them as "median [q25, q75]"
q3 = lambda x: np.nanpercentile(x, [50, 25, 75])
fmt = lambda a: f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]"


def maturity(col):
    """DGS3MO -> 3m, DGS10 -> 10y."""
    m = col[3:]
    return m.replace("MO", "m") if m.endswith("MO") else m + "y"


# Decision dates t: from T_IN forward by T_OUT, while T_OUT days still follow (as exp14)
def steps(n_days):
    """Decision days (row indices) for a panel of n_days days."""
    return list(range(cfg.T_IN, n_days - cfg.T_OUT + 1, cfg.T_OUT))


def outside_zlb(dates, t):
    """True if the in-sample window [t - T_IN, t) avoids every zero-rate period."""
    # First and last in-sample day; the window avoids [lo, hi] if it ends before lo or starts after hi
    a, b = dates[t - cfg.T_IN], dates[t - 1]
    return all(b < pd.Timestamp(lo) or a > pd.Timestamp(hi) for lo, hi in cfg.TSY_ZLB)


# ---------------------------------------------------------------- 1
# Part 1: exp14's premise and split-half stability without short maturities and/or ZLB
def robustness(Y, numbers):
    """Part 1 on the yields Y (days, maturities; percent). Writes
    results/exp16_treasury_deep_robustness.csv and sets the tsyd_variant_* macros on `numbers`."""
    dates = Y.index
    # Steps whose in-sample window avoids every zero-rate period
    keep = {s: outside_zlb(dates, t) for s, t in enumerate(steps(len(Y)), 1)}
    long_only = [c for c in Y.columns if c not in cfg.TSY_SHORT]
    variants = {"a": (long_only, False), "b": (list(Y.columns), True), "c": (long_only, True)}
    # exp14's own real-data rows (all series, all steps) as the reference variant
    ex14 = pd.read_csv(OUT / "exp14_treasury.csv")
    ex14 = ex14[(ex14.source == "real") & (ex14.K == K)].assign(variant="exp14", series=Y.shape[1])
    # The premise rows carry horizon T_OUT = 125, hence 125 in the filter
    recs = [ex14[ex14.measure.isin(["premise", "phi2", "vr10"]) & ex14.horizon.isin([125, *cfg.TSY2_HORIZONS])]]
    # Rerun exp14's walk on each variant; the ZLB variants keep only the clean steps
    for v, (cols, zlb) in variants.items():
        rows = pd.DataFrame(EXP14.walk(Y[cols].values, K, cfg.TSY2_HORIZONS, True, dict(source="real", panel=0)))
        rows = rows[rows.measure.isin(["premise", "phi2", "vr10"])]
        if zlb:
            rows = rows[rows.step.map(keep)]
        recs.append(rows.assign(variant=v, series=len(cols)))
    df = pd.concat(recs, ignore_index=True)
    df.to_csv(OUT / "exp16_treasury_deep_robustness.csv", index=False)
    print("variant: exp14 = 11 series, all steps; a = without short maturities; "
          "b = without zero-rate in-sample windows; c = both")
    print(f"  {'variant':<7}{'series':>7}{'steps':>6}  {'premise Spearman':>25}  {'>0 (sign p)':>13}  "
          f"{'phi2 H125':>9} {'phi2 H250':>9} {'VR H125':>8} {'VR H250':>8}")
    for v, g in df.groupby("variant", sort=False):
        pr = g[g.measure == "premise"].value
        share, sp = sign_test(pr)
        st = {(m, H): g[(g.measure == m) & (g.horizon == H)].value.median()
              for m in ("phi2", "vr10") for H in cfg.TSY2_HORIZONS}
        print(f"  {v:<7}{g.series.iloc[0]:>7}{len(pr):>6}  {fmt(q3(pr)):>25}  {100 * share:5.0f}% ({sp:.3f})  "
              f"{st[('phi2', 125)]:+9.3f} {st[('phi2', 250)]:+9.3f} {st[('vr10', 125)]:+8.3f} {st[('vr10', 250)]:+8.3f}")
        # Macros only for the new variants
        if v != "exp14":
            key = f"tsyd_variant_{v}"
            (numbers.set(f"{key}_steps", len(pr), 0).set(f"{key}_series", int(g.series.iloc[0]), 0)
             .set(f"{key}_premise", q3(pr)[0], 3).set(f"{key}_positive", 100 * share, 0)
             .set(f"{key}_sign_p", p_value(sp)))
            for (m, H), x in st.items():
                numbers.set(f"{key}_{EXP14.EXP11.TAGS[m]}_{EXP14.EXP11.H_TAGS[H]}", x, 3)


# ---------------------------------------------------------------- 2
# Part 2: the minimum-nu basket per step: oos half-life, maturities, sign pattern, overlap
def best_baskets(Y, numbers):
    """Part 2 on the yields Y (days, maturities; percent). Writes results/exp16_treasury_deep_best.csv,
    figures/treasury_best_baskets.pdf and the tsyd_half_life, tsyd_alternating, tsyd_common* macros."""
    X, cols = Y.values, np.array(Y.columns)
    subsets = np.array(list(combinations(range(X.shape[1]), K)))
    rows, prev = [], None
    for s, t in enumerate(steps(len(X)), 1):
        S_in = X[t - cfg.T_IN:t]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets)
        valid = np.flatnonzero(np.isfinite(nu))
        b = valid[np.argmin(nu[valid])]
        sup, w = subsets[b], W[b]                       # columns are in maturity order
        w = w * np.sign(w[0])                           # sign fixed: shortest maturity positive
        # Out-of-sample phi2, and the number of sign changes along the maturities
        f2 = phi2_rows(basket(X[t:t + cfg.T_OUT], sup[None], w[None]))[0]
        changes = int((np.sign(w[1:]) != np.sign(w[:-1])).sum())
        # One row per step, with the weight on every maturity (0 outside the support)
        rows.append(dict(step=s, date=str(Y.index[t].date()),
                         maturities="-".join(maturity(c) for c in cols[sup]),
                         **{f"w_{c}": (w[list(sup).index(i)] if i in sup else 0.0) for i, c in enumerate(cols)},
                         nu=nu[b], phi2_oos=f2, half_life_oos=half_life_rows(np.array([f2]))[0],
                         sign_changes=changes, alternating=changes == K - 1,
                         common_prev=len(set(sup.tolist()) & set(prev.tolist())) if prev is not None else np.nan))
        prev = sup
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp16_treasury_deep_best.csv", index=False)
    # Printed summaries, then macros
    hl = q3(df.half_life_oos)
    print(f"out-of-sample half-life of the minimum-nu basket: median {hl[0]:.1f} d [{hl[1]:.1f}, {hl[2]:.1f}] "
          f"over {len(df)} steps (equities, exp04: 16.9 d)")
    print("most frequent maturity sets:")
    for m, n in df.maturities.value_counts().head(5).items():
        print(f"  {m:<22} {n:2d} steps ({100 * n / len(df):.0f}%)")
    print(f"sign changes along the curve: {df.sign_changes.value_counts().sort_index().to_dict()}; "
          f"fully alternating (+-+-+): {100 * df.alternating.mean():.0f}% of steps")
    print(f"assets shared with the previous best: median {df.common_prev.median():.0f}, mean "
          f"{df.common_prev.mean():.2f} of {K} (chance {K * K / X.shape[1]:.2f}; equities median 1)")
    (numbers.set("tsyd_half_life", hl[0], 1).set("tsyd_half_life_low_quartile", hl[1], 1)
     .set("tsyd_half_life_high_quartile", hl[2], 1)
     .set("tsyd_alternating", 100 * df.alternating.mean(), 0)
     .set("tsyd_common", df.common_prev.median(), 0).set("tsyd_common_mean", df.common_prev.mean(), 2))

    # Figure: oos half-life per step (top) and the weights as a heatmap (bottom)
    use_thesis_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.4, 4.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.3]})
    x = np.arange(len(df))
    ax1.semilogy(x, df.half_life_oos, color=ACCENT, marker="D", ms=3, lw=0.9)
    # Reference line: the equity figure of exp04 (16.9 days), typed in by hand
    ax1.axhline(16.9, color=MUTED, lw=0.8, ls="--")
    ax1.text(0.99, 16.9, "equities, best by $\\nu$ (exp04)", transform=ax1.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=7, color=MUTED)
    ax1.set_ylabel("half-life out of\nsample (days)")
    ax1.set_title("Minimum-$\\nu$ Treasury basket at each step")
    # Weights as (maturities, steps), on a colour scale symmetric around zero
    Wm = df[[f"w_{c}" for c in cols]].to_numpy().T
    lim = np.abs(Wm).max()
    im = ax2.imshow(Wm, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax2.set_yticks(range(len(cols)), [maturity(c) for c in cols], fontsize=7)
    ax2.set_ylabel("maturity")
    ticks = x[::4]
    ax2.set_xticks(ticks, [df.date[i][:4] for i in ticks], fontsize=7)
    ax2.set_xlabel("decision date")
    fig.tight_layout()
    cax = ax2.inset_axes([1.01, 0.0, 0.02, 1.0])          # outside ax2: the panels stay aligned
    fig.colorbar(im, cax=cax, label="weight (shortest\nmaturity > 0)")
    print("figure:", save_figure(fig, "treasury_best_baskets"))


# ---------------------------------------------------------------- 3
# Part 3: features of every support vs oos phi2, then exp10's models on the yields
def features_and_models(Y, numbers, rng):
    """Part 3 on the yields Y (days, maturities; percent); rng draws the null and the
    random model's scores. Writes results/exp16_treasury_deep_univariate.csv and
    results/exp16_treasury_deep_models.csv, and the tsyd_null*, tsyd_*feature*, tsyd_model_* macros."""
    X = Y.values
    subsets = np.array(list(combinations(range(X.shape[1]), K)))
    # Dataset: features at each step from past data only, label = phi2 over the next T_OUT
    frames = []
    for s, t in enumerate(steps(len(X)), 1):
        f, W = candidate_features(X[:t], subsets)
        frames.append(pd.DataFrame({"step": s, **f, "oos_phi2": phi2_rows(basket(X[t:t + cfg.T_OUT], subsets, W))}))
    D = pd.concat(frames, ignore_index=True)

    # (a) univariate, against the honest null
    recs, null = [], []
    for s, g in D.groupby("step", sort=True):
        y = g.oos_phi2.to_numpy()
        ok = np.isfinite(y)
        recs += [dict(step=s, feature=k, spearman=EXP14.rho(g[k].to_numpy(), y)) for k in FEATURES]
        # Honest null: per-series noise averaged over each support, DIAG_NULL_REPS draws
        # (F is (reps, supports): a feature that only knows which assets are in the support)
        F = rng.normal(size=(cfg.DIAG_NULL_REPS, X.shape[1]))[:, subsets].mean(axis=2)
        null.append(EXP09.rank_corr(F[:, ok], y[ok]))
    uni = pd.DataFrame(recs).dropna()
    # Null per draw: median Spearman over steps and share of steps with its sign; the bars are their 95th pct
    med, share = EXP09.summaries(np.array(null).T)
    q_med, q_share = np.percentile(np.abs(med), 95), np.percentile(share, 95)
    # Per feature: median over steps; passes if beyond both 95th percentiles of the null
    summ = []
    for k, g in uni.groupby("feature", sort=False):
        m = g.spearman.median()
        sh = np.mean(np.sign(g.spearman) == np.sign(m))
        summ.append(dict(feature=k, median=m, q25=g.spearman.quantile(0.25), q75=g.spearman.quantile(0.75),
                         same_sign=sh, steps=len(g), passes=abs(m) > q_med and sh > q_share))
    summ = pd.DataFrame(summ).sort_values("median", key=np.abs, ascending=False)
    summ.to_csv(OUT / "exp16_treasury_deep_univariate.csv", index=False)
    print(f"univariate Spearman with out-of-sample phi2, per step; null 95th pct |median| {q_med:.3f}, "
          f"same sign {q_share:.2f}")
    print(summ.head(10).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    nu_row = summ[summ.feature == "nu"].iloc[0]
    print(f"  ... nu: {nu_row['median']:+.3f}, same sign {nu_row.same_sign:.2f}")
    top = summ[summ.feature != "nu"].iloc[0]
    # Macros: null bars, nu, the strongest other feature, passing count (no half_life_is)
    # (the feature name goes into LaTeX text, so its underscores are escaped)
    (numbers.set("tsyd_null_median", q_med, 3).set("tsyd_null_share", 100 * q_share, 0)
     .set("tsyd_nu_univariate", nu_row["median"], 3)
     .set("tsyd_best_feature_name", top.feature.replace("_", r"\_"))
     .set("tsyd_best_feature_spearman", top["median"], 3)
     .set("tsyd_passing", int(summ[summ.feature != "half_life_is"].passes.sum()), 0))

    # (b) models, exp10's temporal split; one query per step
    P = EXP10.PREDICTORS
    D = D.sort_values("step", kind="stable").reset_index(drop=True)
    y_all = -D.oos_phi2.to_numpy()                       # higher = better
    Xp = D[P].to_numpy(np.float32)
    st = D.step.to_numpy()
    per_step = uni[uni.feature.isin(P)].pivot(index="step", columns="feature", values="spearman")
    rows = []
    # Expanding window: train on every step before s (rows sorted by step), test on step s
    # (the labels of step s - 1 end on the decision day of step s: nothing after it is used)
    for s in range(cfg.BASE_FIRST_TEST_STEP, st.max() + 1):
        n_tr = int(np.searchsorted(st, s))
        ok = np.isfinite(y_all[:n_tr])
        te = np.flatnonzero(st == s)
        past = -per_step.loc[:s - 1].mean()               # oriented: higher Spearman with -phi2
        # Single feature: largest mean |Spearman| over past steps, used with its sign
        best = past.abs().idxmax()
        scores = {"random": rng.random(len(te)),
                  "nu": -D.nu.to_numpy()[te],
                  "single": np.sign(past[best]) * D[best].to_numpy()[te],
                  "ridge": EXP10.fit_ridge(Xp[:n_tr][ok], y_all[:n_tr][ok])(Xp[te]),
                  "lgbm": EXP10.fit_lgbm(Xp[:n_tr][ok], y_all[:n_tr][ok], st[:n_tr][ok]).predict(Xp[te])}
        y, phi = y_all[te], D.oos_phi2.to_numpy()[te]
        # Non-finite scores rank last; Spearman with -phi2 and the phi2 of the top pick
        for model, sc in scores.items():
            sc = np.where(np.isfinite(sc), sc, -np.inf)
            rows.append(dict(step=s, model=model, single_feature=best if model == "single" else "",
                             spearman=EXP14.rho(sc, y), first_phi2=phi[np.argmax(sc)],
                             median_phi2=np.nanmedian(phi), training_rows=int(ok.sum())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "exp16_treasury_deep_models.csv", index=False)
    nu = res[res.model == "nu"].set_index("step")
    print(f"\nmodels on {res.step.nunique()} test queries (steps {cfg.BASE_FIRST_TEST_STEP}-{st.max()}), "
          f"{len(subsets)} candidates each; training rows from {res.training_rows.min()} to {res.training_rows.max()}")
    print(f"  {'model':<7} {'Spearman per query':>25}  {'>0 (sign p)':>13}  {'Wilcoxon vs nu':>14}  "
          f"{'first phi2':>10}  {'vs nu (p)':>9}")
    # Each model vs nu: Wilcoxon, paired by step, on the Spearman and on the first phi2
    for model in ("random", "nu", "single", "ridge", "lgbm"):
        m = res[res.model == model].set_index("step")
        share, sp = sign_test(m.spearman)
        w_sp = wilcoxon((m.spearman - nu.spearman).dropna()).pvalue if model != "nu" else np.nan
        w_f = wilcoxon((m.first_phi2 - nu.first_phi2).dropna()).pvalue if model != "nu" else np.nan
        print(f"  {model:<7} {fmt(q3(m.spearman)):>25}  {100 * share:5.0f}% ({sp:.3f})  {w_sp:14.3f}  "
              f"{m.first_phi2.median():10.3f}  {w_f:9.3f}")
        key = f"tsyd_model_{model}"
        numbers.set(f"{key}_spearman", m.spearman.median(), 3).set(f"{key}_first_phi", m.first_phi2.median(), 3)
        if model != "nu":
            numbers.set(f"{key}_vs_nu_p", p_value(w_sp)).set(f"{key}_vs_nu_phi_p", p_value(w_f))
    print(f"  median phi2 over all candidates (median over queries): {res.groupby('step').median_phi2.first().median():.3f}")
    print(f"  single feature chosen: {res[res.model == 'single'].single_feature.value_counts().to_dict()}")
    numbers.set("tsyd_median_phi", res.groupby("step").median_phi2.first().median(), 3)


# Run the three parts on the same yields; the macros are written once at the end
def main():
    """Load the yields (TSY_START to TSY_END) and run parts 1-3; TSY2_SEED feeds part 3 only."""
    t0 = time.perf_counter()
    Y = load_yields()
    numbers = Numbers()
    rng = np.random.default_rng(cfg.TSY2_SEED)
    for tag, fn in (("1. robustness", lambda: robustness(Y, numbers)),
                    ("2. the minimum-nu basket", lambda: best_baskets(Y, numbers)),
                    ("3. features and models", lambda: features_and_models(Y, numbers, rng))):
        t = time.perf_counter()
        print(f"\n=================== {tag}", flush=True)
        fn()
        print(f"({time.perf_counter() - t:.0f} s)", flush=True)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
