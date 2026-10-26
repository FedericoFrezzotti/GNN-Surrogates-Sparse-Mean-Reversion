"""The surrogate on the simulator, with planted structure that lasts more or
less long across windows.

Where nu fails (a true basket with a half-life of 3-10 days and T_IN = 250
days of estimation), does a surrogate trained on many universes and tested on
new ones recover the true basket? And how much does that depend on how long
the structure stays the same?

Levels of persistence SIMSUR_LEVELS (regime length in days; None = one
regime). Per level, SIMSUR_TRAIN training and SIMSUR_TEST test universes of
N_ASSETS series (src.simulate.planted_regimes), T_IN + T_OUT * SIMSUR_STEPS
days, half-life log-uniform in SIMSUR_HALF_LIFE. Steps as exp08. Candidates:
SIMSUR_RANDOM random supports, the SIMSUR_TOP best by nu, and the planted
support active at t if not already in. Features: src.features (all 27).
Label: phi2 over the T_OUT days after t.

Scores, tested from step 2 of the test universes (all models trained on every
step of the training universes):
    nu, nu375       minus nu on the T_IN days before t, and on the
                    T_IN + T_OUT days before t (the data the prev_ features see)
    prev_phi2       minus prev_oos_phi2: no learning
    single          the best single feature on the training set
    ridge, lgbm     ridge and LightGBM lambdarank on the out-of-sample phi2
    lgbm_noprev     LightGBM without prev_nu and prev_oos_phi2
    ridge_h250,     ridge and LightGBM on the phi2 over the 250 / 500 days
    lgbm_h250, ...  after t (SIMSUR_LONG_HORIZONS): a less noisy label
    ridge_truth,    same features, universes and hyperparameters, target
    lgbm_truth      is_planted (1/0): how far the features can go
    oracle          the order by realized phi2: it measures the noise of the
                    label, it is NOT an upper bound for recovering the planted
                    support (whose expected phi2 is the lowest of all)

--evaluate-only reuses results/exp17_sim_dataset.parquet; nu375 is computed
once, on test universes regenerated from their seeds, and cached in
results/exp17_nu375.parquet; the longer labels likewise, on training and test
universes, in results/exp17_labels_long.parquet. Every model is compared with
nu and with nu375 (Wilcoxon on the rank of the planted support).
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr, wilcoxon

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import FEATURES, candidate_features, support_nu, basket, phi2_rows
from src.simulate import planted_regimes
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP10 = _load("exp10_baselines")             # PREDICTORS, fit_ridge, blocks, quintiles
# exp10's predictors; NOPREV drops the two that look at the previous window
PRED = EXP10.PREDICTORS
NOPREV = [f for f in PRED if not f.startswith("prev_")]
# Scores in table order; the tags build the macro names
MODELS = ("nu", "nu375", "prev_phi2", "single", "ridge", "lgbm", "lgbm_noprev",
          "ridge_h250", "lgbm_h250", "ridge_h500", "lgbm_h500",
          "ridge_truth", "lgbm_truth", "oracle")
MODEL_TAGS = {"nu": "nu", "nu375": "nulong", "prev_phi2": "prevphi", "single": "single", "ridge": "ridge",
              "lgbm": "lgbm", "lgbm_noprev": "lgbmnoprev", "ridge_h250": "ridgeyear", "lgbm_h250": "lgbmyear",
              "ridge_h500": "ridgetwoyears", "lgbm_h500": "lgbmtwoyears", "ridge_truth": "ridgetruth",
              "lgbm_truth": "lgbmtruth", "oracle": "oracle"}
# Label horizons (days) and persistence levels, named with letters only for the macros
H_TAGS = {125: "halfyear", 250: "year", 500: "twoyears"}
LEVEL_TAGS = {"250": "short", "1000": "long", "none": "permanent"}
# Origins of the randomly drawn candidates: the Spearman and random medians use only these
DRAWN = ("random", "random+top")
# The dataset and the two caches used by --evaluate-only
DATA = cfg.RESULTS / "exp17_sim_dataset.parquet"
NU375 = cfg.RESULTS / "exp17_nu375.parquet"
LABELS_LONG = cfg.RESULTS / "exp17_labels_long.parquet"
PREV_WINDOW = cfg.T_IN + cfg.T_OUT                # the days the prev_ features see


# Label of a persistence level: the regime length as a string, "none" for one regime
def level_name(L):
    """'250', '1000' or 'none' for the regime length L in days (None = one regime)."""
    return "none" if L is None else str(L)


# Simulated dataset: every candidate of every step of every universe and level,
# streamed to DATA one step at a time
def build():
    """Write results/exp17_sim_dataset.parquet: one row per candidate, with level, split,
    universe, step, regime, assets, origin, is_planted, the FEATURES (float32) and oos_phi2."""
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    position = {tuple(r): i for i, r in enumerate(subsets.tolist())}
    length = cfg.T_IN + cfg.T_OUT * cfg.SIMSUR_STEPS
    # Decision days as exp08: t = T_IN, T_IN + T_OUT, ..., while T_OUT days still follow
    starts = list(range(cfg.T_IN, length - cfg.T_OUT + 1, cfg.T_OUT))
    writer = None
    # One SeedSequence per level, split into train, test and candidate streams
    # (regenerate() relies on this order: children 0 and 1 draw the train and test universes)
    for L, seq in zip(cfg.SIMSUR_LEVELS, np.random.SeedSequence(cfg.SIMSUR_SEED).spawn(len(cfg.SIMSUR_LEVELS))):
        rng_train, rng_test, rng_cand = (np.random.default_rng(x) for x in seq.spawn(3))
        for split, rng_u, n_u in (("train", rng_train, cfg.SIMSUR_TRAIN), ("test", rng_test, cfg.SIMSUR_TEST)):
            for u in range(1, n_u + 1):
                t_u = time.perf_counter()
                # Log-uniform half-life; the planted support changes by regime
                hl = float(np.exp(rng_u.uniform(*np.log(cfg.SIMSUR_HALF_LIFE))))
                X, regime, S_day, _ = planted_regimes(cfg.N_ASSETS, cfg.K, length, hl, L, rng_u)
                for s, t in enumerate(starts, 1):
                    S_in = X[t - cfg.T_IN:t]
                    nu, _ = support_nu(fit_var1(S_in), covariance(S_in), subsets)
                    order = np.argsort(np.where(np.isfinite(nu), nu, np.inf), kind="stable")
                    # Rank by nu, among all supports, of the support active on day t
                    p = position[tuple(S_day[t].tolist())]
                    rank_all = int(np.flatnonzero(order == p)[0]) + 1
                    # Candidates: random valid, best by nu, and the planted support
                    rand = rng_cand.choice(np.flatnonzero(np.isfinite(nu)), cfg.SIMSUR_RANDOM, replace=False)
                    top = order[:cfg.SIMSUR_TOP]
                    # Sorted union without duplicates; "planted" marks the support only when it was not drawn
                    cand = np.union1d(np.union1d(rand, top), [p])
                    in_r, in_t = np.isin(cand, rand), np.isin(cand, top)
                    origin = np.where(in_r & in_t, "random+top",
                                      np.where(in_r, "random", np.where(in_t, "top", "planted")))
                    # Features on data before t; label = phi2 over the next T_OUT days
                    f, W = candidate_features(X[:t], subsets[cand])
                    df = pd.DataFrame({
                        "level": level_name(L), "split": split, "universe": u, "half_life": hl,
                        "step": s, "regime": int(regime[t]),
                        "assets": [" ".join(map(str, r)) for r in subsets[cand]],
                        "origin": origin, "is_planted": cand == p, "planted_rank_all": rank_all,
                        **{k: f[k].astype(np.float32) for k in FEATURES},
                        "oos_phi2": phi2_rows(basket(X[t:t + cfg.T_OUT], subsets[cand], W))})
                    # Append to the parquet file; the first table fixes the schema
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(DATA, table.schema)
                    writer.write_table(table)
                print(f"  level {level_name(L):>4} {split:<5} universe {u:2d}: half-life {hl:4.1f} d, "
                      f"{time.perf_counter() - t_u:.0f} s", flush=True)
    writer.close()


# ---------------------------------------------------------------- nu on 375 days
def regenerate(split):
    """The training or test universes regenerated from their seeds, exactly as
    build() draws them: per level, the first (train) or second (test) child of
    the level's SeedSequence."""
    length = cfg.T_IN + cfg.T_OUT * cfg.SIMSUR_STEPS
    child, n = {"train": (0, cfg.SIMSUR_TRAIN), "test": (1, cfg.SIMSUR_TEST)}[split]
    # {(level, universe): (half-life, X, regime, S_day)}; the weights per day are not kept
    out = {}
    for L, seq in zip(cfg.SIMSUR_LEVELS, np.random.SeedSequence(cfg.SIMSUR_SEED).spawn(len(cfg.SIMSUR_LEVELS))):
        rng = np.random.default_rng(seq.spawn(3)[child])
        for u in range(1, n + 1):
            hl = float(np.exp(rng.uniform(*np.log(cfg.SIMSUR_HALF_LIFE))))
            out[(level_name(L), u)] = (hl,) + planted_regimes(cfg.N_ASSETS, cfg.K, length, hl, L, rng)[:3]
    return out


# Only the test universes: {(level, universe): (half-life, X, regime, S_day)}
def test_universes():
    """regenerate('test')."""
    return regenerate("test")


def long_labels_table():
    """phi2 over SIMSUR_LONG_HORIZONS days after t, same in-sample weights and
    same function as oos_phi2, for every candidate of every universe (NaN where
    the data end first). Cached; built only after checking that the function
    gives back the stored oos_phi2 at T_OUT days."""
    if LABELS_LONG.exists():
        return pd.read_parquet(LABELS_LONG)
    cols = ["level", "split", "universe", "step", "half_life", "assets", "is_planted", "oos_phi2"]
    D = pq.read_table(DATA, columns=cols).to_pandas()
    dev32 = dev64 = 0.0
    frames = []
    # Rebuild every universe, check it against the dataset, recompute its labels
    for split in ("train", "test"):
        for (lvl, u), (hl, X, regime, S_day) in regenerate(split).items():
            Du = D[(D.level == lvl) & (D.split == split) & (D.universe == u)]
            assert np.isclose(hl, Du.half_life.iloc[0], rtol=0, atol=1e-12), (split, lvl, u, "half-life")
            for s, g in Du.groupby("step", sort=True):
                # Decision day of step s; the candidates' supports parsed back from "i j k l m"
                t = cfg.T_IN + (s - 1) * cfg.T_OUT
                sup = np.array(g.assets.str.split(" ", expand=True).astype(np.int64))
                assert g.assets[g.is_planted].iloc[0] == " ".join(map(str, S_day[t])), (split, lvl, u, s)
                # Same weights; phi2 at T_OUT and each longer horizon (NaN past the end)
                S_in = X[t - cfg.T_IN:t]
                W = support_nu(fit_var1(S_in), covariance(S_in), sup)[1]
                lab = {H: (phi2_rows(basket(X[t:t + H], sup, W)) if t + H <= len(X) else np.full(len(sup), np.nan))
                       for H in (cfg.T_OUT, *cfg.SIMSUR_LONG_HORIZONS)}
                # Largest gap to the stored label at T_OUT, in float32 and in float64
                stored = g.oos_phi2.to_numpy()
                dev32 = max(dev32, float(np.nanmax(np.abs(lab[cfg.T_OUT].astype(np.float32) - stored.astype(np.float32)))))
                dev64 = max(dev64, float(np.nanmax(np.abs(lab[cfg.T_OUT] - stored))))
                frames.append(pd.DataFrame({"level": lvl, "split": split, "universe": u, "step": s,
                                            "assets": g.assets.to_numpy(),
                                            **{f"oos_phi2_{H}": lab[H] for H in cfg.SIMSUR_LONG_HORIZONS}}))
    print(f"  label check at {cfg.T_OUT} days: max |phi2 - stored oos_phi2| = {dev32:.1e} in float32, "
          f"{dev64:.1e} in float64; half-lives and planted supports identical")
    # Cache only if the stored label is reproduced exactly (at float32 precision)
    if dev32 > 0:
        print("  the regenerated label does NOT reproduce oos_phi2: longer labels skipped")
        return None
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(LABELS_LONG, index=False)
    return out


def nu375_table():
    """nu of every test candidate on the PREV_WINDOW days before t, plus the
    regime layout around t. Cached; built only after checking that the
    regenerated universes give back the stored nu (computed on T_IN days)."""
    if NU375.exists():
        return pd.read_parquet(NU375)
    cols = ["level", "universe", "step", "half_life", "assets", "is_planted", "nu"]
    D = pq.read_table(DATA, columns=cols, filters=[("split", "=", "test")]).to_pandas()
    dev32 = dev64 = 0.0
    frames = []
    for (lvl, u), (hl, X, regime, S_day) in test_universes().items():
        Du = D[(D.level == lvl) & (D.universe == u)]
        assert np.isclose(hl, Du.half_life.iloc[0], rtol=0, atol=1e-12), (lvl, u, "half-life")
        for s, g in Du.groupby("step", sort=True):
            # Decision day of step s; the candidates' supports parsed back from "i j k l m"
            t = cfg.T_IN + (s - 1) * cfg.T_OUT
            sup = np.array(g.assets.str.split(" ", expand=True).astype(np.int64))
            assert g.assets[g.is_planted].iloc[0] == " ".join(map(str, S_day[t])), (lvl, u, s, "planted")
            # Regeneration check: nu on T_IN days must give back the stored nu
            S_in = X[t - cfg.T_IN:t]
            nu250 = support_nu(fit_var1(S_in), covariance(S_in), sup)[0]
            stored = g.nu.to_numpy()
            dev32 = max(dev32, float(np.nanmax(np.abs(nu250.astype(np.float32) - stored))))
            dev64 = max(dev64, float(np.nanmax(np.abs(nu250 - stored.astype(np.float64)))))
            # nu on the PREV_WINDOW days before t; NaN where t is too early (step 1)
            if t >= PREV_WINDOW:
                S_long = X[t - PREV_WINDOW:t]
                nu375 = support_nu(fit_var1(S_long), covariance(S_long), sup)[0]
            else:
                nu375 = np.full(len(sup), np.nan)
            # Regimes in sample, days of the active regime in sample, its share after t
            window = regime[t - cfg.T_IN:t]
            frames.append(pd.DataFrame({
                "level": lvl, "universe": u, "step": s, "assets": g.assets.to_numpy(), "nu375": nu375,
                "regimes_in_sample": len(np.unique(window)),
                "planted_days_in_sample": int(np.sum(window == regime[t])),
                "planted_share_out": float(np.mean(regime[t:t + cfg.T_OUT] == regime[t]))}))
    print(f"  regeneration check: max |nu - stored nu| = {dev32:.1e} in float32 (the parquet stores float32), "
          f"{dev64:.1e} in float64; half-lives and planted supports identical")
    if dev32 > 0:
        print("  regeneration does NOT reproduce the stored nu: nu375 skipped")
        return None
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(NU375, index=False)
    return out


# ---------------------------------------------------------------- models
# exp10.fit_lgbm with explicit feature names: lambdarank on within-query quintiles of y
def fit_lgbm(X, y, keys, names):
    """LightGBM lambdarank on X (rows, features), relevance = quintile of y (higher = better)
    inside each query; keys mark the queries, rows of a query contiguous. Returns the Booster."""
    sizes = EXP10.blocks(keys)
    ds = lgb.Dataset(X, label=EXP10.quintiles(y, sizes), group=sizes, feature_name=list(names))
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def fit_lgbm_truth(X, planted, keys, objective):
    """Same parameters; target is_planted. lambdarank with relevance 1/0, or
    binary (no query groups)."""
    params = dict(cfg.LGBM_PARAMS, objective=objective)
    ds = (lgb.Dataset(X, label=planted.astype(int), group=EXP10.blocks(keys), feature_name=PRED)
          if objective == "lambdarank" else lgb.Dataset(X, label=planted.astype(int), feature_name=PRED))
    return lgb.train(params, ds, num_boost_round=cfg.LGBM_ROUNDS)


def ridge_coefficients(X, y):
    """exp10.fit_ridge, step by step, to read its standardised coefficients."""
    mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    model = Ridge(alpha=1.0).fit(np.nan_to_num((X - mu) / sd), y)
    return pd.Series(model.coef_, index=PRED), (lambda Z: model.predict(np.nan_to_num((Z - mu) / sd)))


# Spearman on the pairs where both values are finite; NaN with fewer than 10 pairs
def rho(a, b):
    """Spearman correlation of two (n,) arrays on the pairs where both are finite."""
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


# One query: rank of the planted support (ties at mid-rank), top 1 / top 10, Spearman
# with -phi2 on the drawn candidates, and the phi2 of the first pick
def query_metrics(sc, g):
    """Metrics of the scores sc (higher = better) on the candidates g of one query: a dict."""
    sc = np.where(np.isfinite(sc), sc, -np.inf)              # missing scores rank last
    phi = g.oos_phi2.to_numpy()
    pl = np.flatnonzero(g.is_planted.to_numpy())[0]
    # 1 + candidates scored strictly higher, plus half of the others tied with the planted support
    rank = 1 + np.sum(sc > sc[pl]) + 0.5 * (np.sum(sc == sc[pl]) - 1)
    d = g.origin.isin(DRAWN).to_numpy()
    return dict(rank=rank, top1=rank == 1, top10=rank <= 10, spearman=rho(sc[d], -phi[d]),
                first_phi2=phi[np.argmax(sc)], planted_phi2=phi[pl],
                random_median_phi2=np.nanmedian(phi[d]), planted_rank_all=g.planted_rank_all.iloc[0],
                candidates=len(g))


# Train every model on one level's training universes and score its test queries;
# returns per-query metrics, diagnostics, and the level's full dataset
def evaluate(lvl, extra, labels):
    """Fit and score every model of MODELS on one persistence level.

    lvl is a level_name; extra is nu375_table() and labels is long_labels_table()
    (either may be None: the models that need it then get NaN scores). Returns
    (per-query metrics DataFrame, dict of diagnostics, the level's rows of DATA).
    """
    D = pq.read_table(DATA, filters=[("level", "=", lvl)]).to_pandas()
    # Training rows in query order; test queries from step 2, plus nu375 and longer labels
    tr = D[D.split == "train"].sort_values(["universe", "step"], kind="stable").reset_index(drop=True)
    te = D[(D.split == "test") & (D.step >= 2)]
    if extra is not None:
        te = te.merge(extra[extra.level == lvl].drop(columns="level"), on=["universe", "step", "assets"],
                      how="left", validate="one_to_one")
    if labels is not None:                               # left merges keep the row order
        lab = labels[labels.level == lvl].drop(columns="level")
        on = ["universe", "step", "assets"]
        tr = tr.merge(lab[lab.split == "train"].drop(columns="split"), on=on, how="left", validate="one_to_one")
        te = te.merge(lab[lab.split == "test"].drop(columns="split"), on=on, how="left", validate="one_to_one")
    # Training target: minus phi2 (higher = better); one query = one universe and step
    y = -tr.oos_phi2.to_numpy()
    ok = np.isfinite(y)
    # Query key universe * 1000 + step (fewer than 1000 steps), constant over the contiguous rows of a query
    keys = (tr.universe * 1000 + tr.step).to_numpy()
    Xtr = tr[PRED].to_numpy(np.float32)
    # Single feature: largest mean |Spearman| with -phi2 on the drawn training rows
    drawn = tr[tr.origin.isin(DRAWN)]
    sp = pd.DataFrame([g[PRED].corrwith(-g.oos_phi2, method="spearman")
                       for _, g in drawn.groupby(["universe", "step"])])
    best = sp.mean().abs().idxmax()
    sign = np.sign(sp.mean()[best])
    # Models on the T_OUT label; ridge_copy = same ridge, refit to read its coefficients
    ridge = EXP10.fit_ridge(Xtr[ok], y[ok])
    coef, ridge_copy = ridge_coefficients(Xtr[ok], y[ok])
    lgbm = fit_lgbm(Xtr[ok], y[ok], keys[ok], PRED)
    lgbm_np = fit_lgbm(tr[NOPREV].to_numpy(np.float32)[ok], y[ok], keys[ok], NOPREV)
    # Models trained on the truth (is_planted) instead of the noisy phi2 label
    # (every training row has it, so no row is dropped)
    planted = tr.is_planted.to_numpy()
    ridge_truth = EXP10.fit_ridge(Xtr, planted.astype(float))
    truth_obj = "lambdarank"
    lgbm_truth = fit_lgbm_truth(Xtr, planted, keys, truth_obj)
    # If lambdarank on 1/0 is constant inside most test queries, refit it as binary
    groups = list(te.groupby(["universe", "step"], sort=True))
    flat = np.mean([np.ptp(lgbm_truth.predict(g[PRED].to_numpy(np.float32))) == 0 for _, g in groups])
    if flat > 0.5:                                         # degenerate: constant inside the queries
        truth_obj = "binary"
        lgbm_truth = fit_lgbm_truth(Xtr, planted, keys, truth_obj)
    long_models, lost = {}, {}                           # same models on the longer labels
    for H in cfg.SIMSUR_LONG_HORIZONS:
        col = f"oos_phi2_{H}"
        if col not in tr:
            continue
        yH = -tr[col].to_numpy()
        okH = np.isfinite(yH)
        # Training rows lost because the longer label runs past the end of the data
        lost[H] = (int(ok.sum() - okH.sum()), int(ok.sum()))
        long_models[f"ridge_h{H}"] = EXP10.fit_ridge(Xtr[okH], yH[okH])
        long_models[f"lgbm_h{H}"] = fit_lgbm(Xtr[okH], yH[okH], keys[okH], PRED).predict
    noise = {}                                           # label noise: how many beat the planted support
    # Per horizon H: (median share of the other candidates with a lower realized phi2 than the planted
    # support, median rank of the planted support in that order, queries where its label exists)
    for H, col in ((cfg.T_OUT, "oos_phi2"), *((H, f"oos_phi2_{H}") for H in cfg.SIMSUR_LONG_HORIZONS)):
        if col not in te:
            continue
        share, rank = [], []
        for _, g in groups:
            v = g[col].to_numpy()
            pl = np.flatnonzero(g.is_planted.to_numpy())[0]
            if not np.isfinite(v[pl]):
                continue
            others = np.delete(v, pl)
            others = others[np.isfinite(others)]
            share.append(np.mean(others < v[pl]))
            rank.append(1 + np.sum(others < v[pl]))
        noise[H] = (np.median(share), np.median(rank), len(share))
    # Total gain per feature of the LightGBM on the T_OUT label, normalised to shares in info
    gain = pd.Series(lgbm.feature_importance("gain"), index=PRED)
    # Score every test query with every model; a model not fitted gets NaN scores
    rows, prev_rho = [], []
    for (u, s), g in groups:
        Xg = g[PRED].to_numpy(np.float32)
        r_sc = ridge(Xg)
        assert np.allclose(r_sc, ridge_copy(Xg)), "ridge replica differs"
        # How closely the ridge score tracks prev_oos_phi2 inside the query
        prev_rho.append(rho(r_sc, g.prev_oos_phi2.to_numpy(np.float64)))
        scores = {"nu": -g.nu.to_numpy(np.float64),
                  "nu375": -g.nu375.to_numpy(np.float64) if "nu375" in g else np.full(len(g), np.nan),
                  "prev_phi2": -g.prev_oos_phi2.to_numpy(np.float64),
                  "single": sign * g[best].to_numpy(np.float64),
                  "ridge": r_sc, "lgbm": lgbm.predict(Xg),
                  "lgbm_noprev": lgbm_np.predict(g[NOPREV].to_numpy(np.float32)),
                  "ridge_truth": ridge_truth(Xg), "lgbm_truth": lgbm_truth.predict(Xg),
                  "oracle": -g.oos_phi2.to_numpy(np.float64)}     # realized phi2 order: label noise
        scores.update({m: f(Xg) for m, f in long_models.items()})
        for m in MODELS:
            if m not in scores:
                scores[m] = np.full(len(g), np.nan)
            rows.append(dict(level=lvl, model=m, universe=u, step=s,
                             single_feature=best if m == "single" else "", **query_metrics(scores[m], g)))
    # Diagnostics printed by main()
    info = dict(gain=gain / gain.sum(), coef=coef, truth_objective=truth_obj, truth_flat_share=flat,
                ridge_prev_rho=np.array(prev_rho),
                ridge_prev_rho_pooled=rho(ridge(te[PRED].to_numpy(np.float32)), te.prev_oos_phi2.to_numpy(np.float64)),
                prev_missing=int(te.prev_oos_phi2.isna().sum()), test_rows=len(te),
                nu375_missing=int(te.nu375.isna().sum()) if "nu375" in te else len(te), te=te,
                lost=lost, noise=noise)
    return pd.DataFrame(rows), info, D


# Sanity checks per level: one planted support per universe when it never changes, and
# the planted support's out-of-sample phi2 against the random median
def controls(lvl, D):
    """Print the checks for level lvl on its rows D; return the median planted phi2 and the
    median of the per-query random medians (out of sample, all splits)."""
    pl = D[D.is_planted]
    if lvl == "none":
        n_sup = pl.groupby(["split", "universe"]).assets.nunique()
        print(f"  level none: distinct planted supports per universe: {sorted(n_sup.unique())} "
              f"({'OK' if (n_sup == 1).all() else 'FAILED'})")
    q = D[D.origin.isin(DRAWN)].groupby(["split", "universe", "step"]).oos_phi2.median()
    p = pl.set_index(["split", "universe", "step"]).oos_phi2
    diff = (p - q).dropna()
    print(f"  level {lvl}: planted phi2 out of sample, median {p.median():.3f}, vs random median "
          f"{q.median():.3f}; planted lower in {100 * np.mean(diff < 0):.0f}% of {len(diff)} queries")
    return p.median(), q.median()


def main(evaluate_only=False):
    """Build (or reuse) the dataset, evaluate every level; write results/exp17_sim_surrogate.csv,
    the simsur_* macros and figures/sim_surrogate.pdf."""
    t0 = time.perf_counter()
    # Build the dataset unless --evaluate-only finds it already on disk
    if not (evaluate_only and DATA.exists()):
        build()
        print(f"dataset: {DATA.stat().st_size / 2 ** 20:.0f} MB, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t1 = time.perf_counter()
    # Cached extras: nu375 (test universes) and the longer labels (train and test)
    print("\nnu on the 375 days before t (test universes regenerated from their seeds)")
    extra = nu375_table()
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)
    t2 = time.perf_counter()
    print(f"\nlabels over {cfg.SIMSUR_LONG_HORIZONS} days after t (training and test universes regenerated)")
    labels = long_labels_table()
    print(f"  ({(time.perf_counter() - t2) / 60:.1f} min)", flush=True)
    res, infos = [], {}
    numbers = Numbers()
    # Evaluate each persistence level, printing its controls
    print("\ncontrols")
    for L in cfg.SIMSUR_LEVELS:
        lvl = level_name(L)
        r, infos[lvl], D = evaluate(lvl, extra, labels)
        controls(lvl, D)
        res.append(r)
    res = pd.concat(res, ignore_index=True)

    # Wilcoxon, paired by query, on the rank of the planted support: model vs nu, and vs nu375
    for ref, col in (("nu", "wilcoxon_rank_vs_nu_p"), ("nu375", "wilcoxon_rank_vs_nu375_p")):
        pv = {}
        for (lvl, m), g in res.groupby(["level", "model"], sort=False):
            if m == ref:
                continue
            base = res[(res.level == lvl) & (res.model == ref)].set_index(["universe", "step"])["rank"]
            d = (g.set_index(["universe", "step"])["rank"] - base).dropna()
            # All differences zero (e.g. two identical scores): no test, p = 1
            pv[(lvl, m)] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        res[col] = [pv.get((l, m), np.nan) for l, m in zip(res.level, res.model)]
    res.to_csv(cfg.RESULTS / "exp17_sim_surrogate.csv", index=False)

    # Main table and macros, per level and model
    print("\nper level and model (test universes, steps >= 2): planted support ranked first / in the "
          "top 10 among the candidates; Wilcoxon on its rank, paired by query, against nu and nu375")
    print(f"  {'level':<6}{'model':<13}{'top 1':>7}{'top 10':>8}{'median rank':>12}{'Spearman':>10}"
          f"{'first phi2':>11}{'vs nu p':>9}{'vs nu375 p':>11}")
    summ = res.groupby(["level", "model"], sort=False).agg(
        top1=("top1", "mean"), top10=("top10", "mean"), rank=("rank", "median"),
        spearman=("spearman", "median"), first=("first_phi2", "median"), queries=("rank", "size"),
        p=("wilcoxon_rank_vs_nu_p", "first"), p375=("wilcoxon_rank_vs_nu375_p", "first"))
    for (lvl, m), r in summ.iterrows():
        print(f"  {lvl:<6}{m:<13}{100 * r.top1:6.0f}%{100 * r.top10:7.0f}%{r['rank']:12.0f}"
              f"{r.spearman:+10.3f}{r['first']:11.3f}{r.p:9.4f}{r.p375:11.4f}")
        key = f"simsur_{LEVEL_TAGS[lvl]}_{MODEL_TAGS[m]}"
        (numbers.set(f"{key}_topone", 100 * r.top1, 0).set(f"{key}_topten", 100 * r.top10, 0)
         .set(f"{key}_rank", r["rank"], 0).set(f"{key}_spearman", r.spearman, 3)
         .set(f"{key}_first_phi", r["first"], 3))
        if m != "nu":
            numbers.set(f"{key}_vs_nu_p", p_value(r.p))
        if m != "nu375":
            numbers.set(f"{key}_vs_nulong_p", p_value(r.p375))
    print(f"  ({int(summ.queries.iloc[0])} test queries per level and model; 'oracle' is the order by "
          "realized phi2 out of sample: it measures the noise of the label, not an upper bound)")

    # nu's rank of the planted support among all supports, not just the candidates
    print("\nnu: rank of the planted support among all "
          f"{len(list(combinations(range(cfg.N_ASSETS), cfg.K)))} supports, median over test queries")
    for lvl, g in res[res.model == "nu"].groupby("level", sort=False):
        print(f"  level {lvl:>4}: {g.planted_rank_all.median():.0f} "
              f"(found first in {100 * np.mean(g.planted_rank_all == 1):.0f}%)")
        numbers.set(f"simsur_{LEVEL_TAGS[lvl]}_nu_rank_all", g.planted_rank_all.median(), 0)

    # Diagnostics per level: what the models lean on and how the regimes sit around t
    print("\nper level: missing values, ridge vs prev_oos_phi2, ridge coefficients, LightGBM on the truth")
    for lvl, inf in infos.items():
        top = inf["coef"].reindex(inf["coef"].abs().sort_values(ascending=False).index).head(5)
        print(f"  level {lvl:>4}: prev_oos_phi2 missing in {inf['prev_missing']} of {inf['test_rows']} test rows; "
              f"nu375 missing in {inf['nu375_missing']}")
        print(f"      Spearman(ridge score, prev_oos_phi2) on the test candidates: median over queries "
              f"{np.nanmedian(inf['ridge_prev_rho']):+.3f}, pooled {inf['ridge_prev_rho_pooled']:+.3f}")
        print("      ridge, largest standardised coefficients: " + ", ".join(f"{k} {v:+.4f}" for k, v in top.items()))
        print(f"      lgbm_truth: objective {inf['truth_objective']} (lambdarank constant inside "
              f"{100 * inf['truth_flat_share']:.0f}% of test queries)")
        te = inf["te"]
        if "regimes_in_sample" in te:
            q = te.drop_duplicates(["universe", "step"])
            print(f"      is_planted = support of the regime active on the first out-of-sample day; in-sample window "
                  f"spans 2+ regimes in {100 * np.mean(q.regimes_in_sample > 1):.0f}% of queries, planted regime "
                  f"in sample for a median {q.planted_days_in_sample.median():.0f} of {cfg.T_IN} days "
                  f"(< half in {100 * np.mean(q.planted_days_in_sample < cfg.T_IN / 2):.0f}%), "
                  f"active on {100 * q.planted_share_out.median():.0f}% of the out-of-sample days (median)")
        numbers.set(f"simsur_{LEVEL_TAGS[lvl]}_ridge_prev_spearman", np.nanmedian(inf["ridge_prev_rho"]), 3)
    # Label noise: candidates beating the planted support on realized phi2, by horizon
    print("\nlabel noise by horizon, test queries where the label exists: median share of the other "
          "candidates whose realized phi2 is lower than the planted support's, and its median rank in that order")
    for lvl, inf in infos.items():
        for H, (share, rank, n) in inf["noise"].items():
            print(f"  level {lvl:>4} H={H:3d}: {100 * share:5.1f}% lower, rank {rank:4.0f}   ({n} queries)")
            numbers.set(f"simsur_{LEVEL_TAGS[lvl]}_noise_{H_TAGS[H]}_share", 100 * share, 1)
            numbers.set(f"simsur_{LEVEL_TAGS[lvl]}_noise_{H_TAGS[H]}_rank", rank, 0)
        for H, (n_lost, n_used) in inf["lost"].items():
            print(f"  level {lvl:>4}: label at {H} days missing on {n_lost} of the {n_used} training rows "
                  f"with the {cfg.T_OUT}-day label ({100 * n_lost / n_used:.1f}%)")
    print("\nLightGBM (with prev_*) gain, top 5:")
    for lvl, inf in infos.items():
        top = inf["gain"].sort_values(ascending=False).head(5)
        print(f"  level {lvl:>4}: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in top.items()))
    print("single feature chosen: " + ", ".join(
        f"{lvl}: {g.single_feature.iloc[0]}" for lvl, g in res[res.model == "single"].groupby("level", sort=False)))
    numbers.write()

    # Figure: share of test queries with the planted support first, vs regime length
    use_thesis_style()
    levels = [level_name(L) for L in cfg.SIMSUR_LEVELS]
    xs = np.arange(len(levels))
    # Share (%) of test queries with the planted support ranked first, per level, for model m
    top1 = lambda m: [100 * summ.loc[(lvl, m), "top1"] for lvl in levels]
    shades = {cfg.T_OUT: "#9cc3ef", 250: ACCENT, 500: "#16407a"}
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.0), sharey=True)
    for ax, fam, title in zip(axes, ("ridge", "lgbm"), ("ridge", "LightGBM")):
        ax.plot(xs, top1("nu"), color=MUTED, marker="o", ms=3.5, lw=1.0, label="$\\nu$ (250 days)")
        ax.plot(xs, top1("nu375"), color=INK, marker="o", ls="--", ms=3.5, lw=1.1, label="$\\nu$ (375 days)")
        for H, m in ((cfg.T_OUT, fam), (250, f"{fam}_h250"), (500, f"{fam}_h500")):
            ax.plot(xs, top1(m), color=shades[H], marker="D", ms=3.5, lw=1.2,
                    label=f"trained on $\\varphi^2$ over {H} days")
        ax.plot(xs, top1(f"{fam}_truth"), color=INK, marker="x", ls="-.", ms=4, lw=1.1, label="trained on the truth")
        ax.set_xticks(xs, ["250", "1000", "whole"])
        ax.set_xlabel("regime length (days)")
        ax.set_title(title)
    axes[0].set_ylim(bottom=0)                           # shared axis: after both panels are drawn
    axes[0].set_ylabel("planted ranked first (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    print("\nfigure:", save_figure(fig, "sim_surrogate"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"evaluation {(time.perf_counter() - t1) / 60:.1f} min; total time {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate-only", action="store_true", help="reuse the parquet if it exists")
    main(ap.parse_args().evaluate_only)
