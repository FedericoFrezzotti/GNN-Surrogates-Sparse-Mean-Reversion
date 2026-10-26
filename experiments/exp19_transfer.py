"""Transfer from the simulator to real data, and a check on why the graph
alone does not find the planted basket (exp18).

Part A. exp17's test universes at the permanent level, the T_IN-day estimation
window of every step: mean correlation and partial correlation of daily
returns (src.graph.edges) over the pairs of planted assets against the other
pairs; share of pairs cointegrated by Engle-Granger at 5%, per ordered pair
and in either direction (the coint edge), among the planted pairs against all
pairs. In planted_regimes the increments are (I - ww')e + w dz, with dz the
increments of an AR(1) whose innovations have the std of e (SIM_VOL), so
Var(dz) = 2 SIM_VOL^2 / (1 + phi) and Cov(ds) = SIM_VOL^2 (I + kappa ww'),
kappa = (1 - phi) / (1 + phi): a planted pair has correlation of about
kappa w_i w_j.

Part B. LightGBM trained on is_planted in the simulator, with exp17's
hyperparameters and 26 features, each replaced by its percentile rank inside
the query, (rank - 1) / (n - 1) in [0, 1] (ties averaged, NaN kept), so that
log prices against yields in percent, or N = 30 against N = 11, do not matter.
    1. Check, levels TRANSFER_LEVELS separately, exp17's split: rank of the
       planted support on the test queries against exp17's lgbm_truth and
       nu375 (Wilcoxon paired by query). If much worse (TRANSFER_WORSE, or no
       longer better than nu375), the z-score inside the query is tried too.
       The same fit on the raw features must give back exp17's lgbm_truth.
    2. Transfer model: every universe (both splits) of TRANSFER_LEVELS.
    3. Applied at every step to the Treasury yields (exp16's steps, all 462
       supports) and to exp08's equity dataset (families spx and sector);
       separately on the test queries of exp16 / exp10 (steps >=
       BASE_FIRST_TEST_STEP), where their best model is read from their CSVs.
Per query, with exp16's conventions (Treasury: all candidates) and exp10's
(equities: Spearman on the candidates not drawn as "top"): Spearman of the
score with -phi2 out of sample, phi2 out of sample of the first candidate.
References: nu (T_IN days), nu375 (T_IN + T_OUT days, for every candidate;
the first step has no 375 days and is left out of that comparison), random
scores (TRANSFER_SEED). Wilcoxon paired by query on the Spearman (on the rank
of the planted support for the simulator rows).

Restricted variant (suffix _restricted). The simulator queries of exp17 hold
the SIMSUR_TOP best by nu besides the random draws, so the lowest ~23% of nu
ranks are almost always noise and the planted support sits just above them:
the model above learns to penalise the lowest nu, the opposite of what the
Treasury want, where every support is a candidate. The restricted variant
keeps only the random draws and the planted support, with the ranks recomputed
inside the restricted query. Checked on the restricted test queries (nu,
nu375 and exp17's lgbm_truth ranked on the same candidates) and on exp17's
full test queries; its transfer model and its rows on the real data sit next
to the other. Mean score per decile of the nu rank, on the simulator and on
the Treasury, for both variants: the mechanism.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import wilcoxon

import config as cfg
from src.data_io import load_yields
from src.estimation import fit_var1, covariance
from src.features import candidate_features, support_nu, basket, phi2_rows
from src.graph import edges, eg_tstats, eg_critical
from src.simulate import planted_regimes
from src.reporting import Numbers, p_value


# Load a sibling experiment script by file path, to reuse its functions and constants
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP08 = _load("exp08_dataset")               # universes
EXP10 = _load("exp10_baselines")             # query_metrics (equities)
EXP14 = _load("exp14_treasury")              # rho
EXP16 = _load("exp16_treasury_deep")         # steps
EXP17 = _load("exp17_sim_surrogate")         # PRED, fit_lgbm_truth, query_metrics, regenerate, DATA
PRED = EXP17.PRED
PREV = EXP17.PREV_WINDOW                     # 375 days
# A simulator query is one (level, split, universe, step); real-data test queries start at TEST
SIM_KEYS = ["level", "split", "universe", "step"]
TEST = cfg.BASE_FIRST_TEST_STEP
# Real datasets of B.3, and the tags that build the LaTeX macro names
DATASETS = {"tsy": "Treasury", "spx": "S&P 500 universes", "sector": "sector sheets"}
MODEL_TAGS = {"transfer": "model", "transfer_restricted": "model", "nu": "nu", "nu375": "nulong",
              "random": "random", "best": "best"}
GAIN_TAGS = ("one", "two", "three", "four", "five")
DECILE_TAGS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
SFX = {"transfer_restricted": "_restricted"}     # macro suffix of the restricted variant


def paired_p(a, b):
    """Wilcoxon on the differences of two series indexed by query."""
    # Aligned on the index; p = 1 when every difference is zero (no test possible)
    d = (a - b).dropna()
    return wilcoxon(d).pvalue if (d != 0).any() else 1.0


# ---------------------------------------------------------------- part A
def permanent_test_universes():
    """exp17's test universes at the permanent level, drawn as EXP17.regenerate
    draws them, keeping the planted weights: (universe, half-life, X, S, w)."""
    length = cfg.T_IN + cfg.T_OUT * cfg.SIMSUR_STEPS
    # Same seed tree as exp17: the permanent level's sequence, its second (test) child
    seqs = np.random.SeedSequence(cfg.SIMSUR_SEED).spawn(len(cfg.SIMSUR_LEVELS))
    rng = np.random.default_rng(seqs[cfg.SIMSUR_LEVELS.index(None)].spawn(3)[1])
    out = []
    for u in range(1, cfg.SIMSUR_TEST + 1):
        hl = float(np.exp(rng.uniform(*np.log(cfg.SIMSUR_HALF_LIFE))))
        X, _, S_day, W_day = planted_regimes(cfg.N_ASSETS, cfg.K, length, hl, None, rng)
        # One regime: the support and weights of day 0 hold on every day
        out.append((u, hl, X, S_day[0], W_day[0]))
    return out


# Part A: planted pairs vs the other pairs in every estimation window (corr, pcorr,
# Engle-Granger), with the theoretical correlation; prints, stores macros, returns rows
def part_a(numbers):
    """Part A; sets the transfer_pairs_* macros on `numbers` and returns one row per
    (universe, step) window."""
    unis = permanent_test_universes()
    ref = EXP17.regenerate("test")
    planted = pq.read_table(EXP17.DATA, columns=["universe", "step", "assets"],
                            filters=[("level", "=", "none"), ("split", "=", "test"),
                                     ("is_planted", "=", True)]).to_pandas().set_index(["universe", "step"]).assets
    n, crit = cfg.N_ASSETS, eg_critical(cfg.T_IN)
    # Unordered pairs (i < j) for corr and pcorr; ordered pairs (off-diagonal) for the EG t-stats
    iu, ju = np.triu_indices(n, k=1)
    off = ~np.eye(n, dtype=bool)
    recs, dz = [], []
    for u, hl, X, S, w in unis:
        # The universes must be exp17's own (same half-life and prices)
        assert hl == ref[("none", u)][0] and np.array_equal(X, ref[("none", u)][1]), u
        phi = 2.0 ** (-1.0 / hl)
        kappa = (1 - phi) / (1 + phi)
        inS = np.isin(np.arange(n), S)
        pl, pl_dir = inS[iu] & inS[ju], np.outer(inS, inS) & off
        wi, wj = w[iu][pl], w[ju][pl]
        # The planted correlation has the sign of w_i w_j: times sgn, it should be positive
        sgn = np.sign(wi * wj)
        # Correlation of each planted pair implied by Cov(ds) = SIM_VOL^2 (I + kappa ww')
        theory = np.abs(wi * wj) * kappa / np.sqrt((1 + wi ** 2 * kappa) * (1 + wj ** 2 * kappa))
        dz.append(dict(universe=u, half_life=hl, ratio=np.var(np.diff(X @ w), ddof=1) / cfg.SIM_VOL ** 2,
                       theory=2 / (1 + phi)))                     # w's_t = constant + z_t exactly
        # Every step's T_IN-day window: edges and EG t-stats, planted pairs vs others
        for s in range(1, cfg.SIMSUR_STEPS + 1):
            t = cfg.T_IN + (s - 1) * cfg.T_OUT
            assert planted.loc[(u, s)] == " ".join(map(str, S)), (u, s)
            win = X[t - cfg.T_IN:t]
            E, T = edges(win), eg_tstats(win)
            c, pc = E["corr"][iu, ju], E["pcorr"][iu, ju]
            rej = T < crit                                        # ordered pairs; NaN diagonal -> False
            either = (rej | rej.T)[iu, ju]                        # the coint edge of src.graph
            recs.append(dict(
                universe=u, step=s, half_life=hl, kappa=kappa,
                corr_planted=c[pl].mean(), corr_other=c[~pl].mean(),
                abs_corr_planted=np.abs(c[pl]).mean(), abs_corr_other=np.abs(c[~pl]).mean(),
                corr_aligned=(c[pl] * sgn).mean(), corr_theory=theory.mean(),
                pcorr_zero=bool(np.all(pc == 0)),
                pcorr_planted=pc[pl].mean(), pcorr_other=pc[~pl].mean(),
                abs_pcorr_planted=np.abs(pc[pl]).mean(), abs_pcorr_other=np.abs(pc[~pl]).mean(),
                pcorr_aligned=(pc[pl] * sgn).mean(),
                coint_dir_planted=rej[pl_dir].mean(), coint_dir_other=rej[off & ~pl_dir].mean(),
                coint_dir_all=rej[off].mean(),
                coint_planted=either[pl].mean(), coint_other=either[~pl].mean(), coint_all=either.mean()))
    A, dz = pd.DataFrame(recs), pd.DataFrame(dz)
    # Average per universe first, so the standard errors are across universes
    per_u = A.groupby("universe").mean(numeric_only=True)
    # Standard error of the mean of column k across the universe means
    se = lambda k: per_u[k].std(ddof=1) / np.sqrt(len(per_u))
    print(f"exp17 test universes, permanent level: {len(per_u)} universes x {cfg.SIMSUR_STEPS} steps = "
          f"{len(A)} windows of {cfg.T_IN} days; {int(pl.sum())} planted pairs and {int((~pl).sum())} others "
          f"per window; mean over the windows (standard error across universes)")
    print(f"  sampling sd of one correlation over {cfg.T_IN - 1} returns: {1 / np.sqrt(cfg.T_IN - 1):.3f}")
    for k, label in (("corr", "correlation"), ("pcorr", "partial correlation")):
        print(f"  {label:<20}: planted {A[f'{k}_planted'].mean():+.4f} ({se(f'{k}_planted'):.4f}), other "
              f"{A[f'{k}_other'].mean():+.4f} ({se(f'{k}_other'):.4f}); |.| planted "
              f"{A[f'abs_{k}_planted'].mean():.4f}, other {A[f'abs_{k}_other'].mean():.4f}; "
              f"times sign(w_i w_j) {A[f'{k}_aligned'].mean():+.4f} ({se(f'{k}_aligned'):.4f})")
    print(f"  theory, |kappa w_i w_j| / sqrt((1 + kappa w_i^2)(1 + kappa w_j^2)) over the planted pairs: "
          f"{A.corr_theory.mean():.4f} (kappa from {A.kappa.min():.3f} to {A.kappa.max():.3f})")
    print(f"  Ledoit-Wolf shrinkage total (every pcorr 0) in {100 * A.pcorr_zero.mean():.0f}% of the windows")
    print(f"  Engle-Granger at 5% (critical {crit:.2f}), ordered pairs: planted {100 * A.coint_dir_planted.mean():.1f}%, "
          f"other {100 * A.coint_dir_other.mean():.1f}%, all {100 * A.coint_dir_all.mean():.1f}%")
    print(f"  either direction (the coint edge): planted {100 * A.coint_planted.mean():.1f}%, "
          f"other {100 * A.coint_other.mean():.1f}%, all {100 * A.coint_all.mean():.1f}%")
    print("  Var(dz) / SIM_VOL^2 on the whole series (w's increments are dz exactly), measured vs 2 / (1 + phi):")
    for r in dz.itertuples():
        print(f"    universe {r.universe}: half-life {r.half_life:4.1f} d, {r.ratio:.3f} vs {r.theory:.3f}")
    # Macros: window means of every pair statistic
    for k in ("corr_planted", "corr_other", "abs_corr_planted", "abs_corr_other", "corr_aligned", "corr_theory",
              "pcorr_planted", "pcorr_other", "abs_pcorr_planted", "abs_pcorr_other", "pcorr_aligned"):
        numbers.set(f"transfer_pairs_{k}", A[k].mean(), 3)
    numbers.set("transfer_pairs_corr_aligned_se", se("corr_aligned"), 3)
    numbers.set("transfer_pairs_pcorr_zero", 100 * A.pcorr_zero.mean(), 0)
    for k in ("coint_dir_planted", "coint_dir_all", "coint_planted", "coint_all"):
        numbers.set(f"transfer_pairs_{k}", 100 * A[k].mean(), 1)
    numbers.set("transfer_pairs_kappa_min", A.kappa.min(), 3).set("transfer_pairs_kappa_max", A.kappa.max(), 3)
    return A


# ---------------------------------------------------------------- part B: features inside the query
def within_query(df, keys, how):
    """The predictors transformed inside each query: percentile rank
    (rank - 1) / (n - 1) in [0, 1], ties averaged and 0.5 when n = 1, or the
    z-score (0 when the std is 0). NaN stays NaN. (rows, 26) float32."""
    V = df[PRED].astype(np.float32)
    g = V.groupby([df[k] for k in keys], sort=False)
    # rank and count skip NaN, so n is the number of finite values of the feature in the query
    if how == "rank":
        r, cnt = g.rank(method="average"), g.transform("count")
        out = ((r - 1) / (cnt - 1).where(cnt > 1)).mask(r.notna() & (cnt == 1), 0.5)
    else:
        mu, sd = g.transform("mean"), g.transform("std")
        out = ((V - mu) / sd.where(sd > 0)).mask(V.notna() & ~(sd > 0), 0.0)
    return out.to_numpy(np.float32)


def fit_truth(X, planted, keys, check):
    """exp17's rule: lambdarank on is_planted, binary if the scores are
    constant inside more than half of the check queries.

    check is a list of feature blocks, one per test query. Returns (model,
    objective, share of the check queries where lambdarank is constant).
    """
    model = EXP17.fit_lgbm_truth(X, planted, keys, "lambdarank")
    flat = float(np.mean([np.ptp(model.predict(x)) == 0 for x in check]))
    if flat > 0.5:
        return EXP17.fit_lgbm_truth(X, planted, keys, "binary"), "binary", flat
    return model, "lambdarank", flat


# ---------------------------------------------------------------- part B.1: the simulator
# exp17's simulator rows at TRANSFER_LEVELS (both splits), sorted by query
def sim_frame():
    """exp17's dataset rows at TRANSFER_LEVELS, sorted by SIM_KEYS (rows of a query contiguous)."""
    levels = [EXP17.level_name(L) for L in cfg.TRANSFER_LEVELS]
    cols = list(dict.fromkeys(["level", "split", "universe", "step", "assets", "origin", "is_planted",
                               "planted_rank_all", "nu", "oos_phi2", *PRED]))       # nu is also a predictor
    D = pq.read_table(EXP17.DATA, columns=cols, filters=[("level", "in", levels)]).to_pandas()
    return D.sort_values(SIM_KEYS, kind="stable").reset_index(drop=True)   # stable: rows inside a query keep their order


def test_groups(D, lvl):
    """exp17's test queries at one level (steps >= 2): ((universe, step), rows)."""
    lv = (D.level == lvl).to_numpy()
    te = np.flatnonzero(lv & (D.split == "test").to_numpy() & (D.step >= 2).to_numpy())
    # Row positions in D of each query (step 1 has no prev_ features and no nu375)
    return [(k, te[i]) for k, i in D.iloc[te].groupby(["universe", "step"], sort=True).indices.items()]


def sim_metrics(D, groups, score):
    """EXP17.query_metrics on every query; score(rows) gives the scores."""
    rows = [dict(universe=u, step=s, **EXP17.query_metrics(score(i), D.iloc[i])) for (u, s), i in groups]
    return pd.DataFrame(rows).set_index(["universe", "step"])


def sim_level(D, X, lvl):
    """exp17's split at one level: train on every step of the training
    universes, metrics on the test queries from step 2.

    X holds the features of every row of D (raw or transformed inside the query).
    Returns (metrics indexed by (universe, step), objective, flat share, model).
    """
    lv = (D.level == lvl).to_numpy()
    tr = np.flatnonzero(lv & (D.split == "train").to_numpy())
    groups = test_groups(D, lvl)
    # Query id for the ranking objective: universe and step in one integer
    keys = D.universe.to_numpy()[tr] * 1000 + D.step.to_numpy()[tr]
    model, obj, flat = fit_truth(X[tr], D.is_planted.to_numpy()[tr], keys, [X[i] for _, i in groups])
    return sim_metrics(D, groups, lambda i: model.predict(X[i])), obj, flat, model


# B.1 on exp17's split: rank (and if needed z-score) features against nu, nu375 and
# lgbm_truth; returns the rows, the chosen features and objective, the raw-feature models
def sim_check(D, numbers):
    """B.1 on the rows D of sim_frame(); sets the transfer_sim_* macros.

    Returns (metric rows, feature transform used for the transfer, its objective,
    the transformed features of D, the raw-feature lgbm_truth model per level).
    """
    ex17 = pd.read_csv(cfg.RESULTS / "exp17_sim_surrogate.csv", dtype={"level": str})
    # exp17's per-query rows of model m at level lvl, indexed by (universe, step)
    ref = lambda lvl, m: ex17[(ex17.level == lvl) & (ex17.model == m)].set_index(["universe", "step"])
    Xraw = D[PRED].to_numpy(np.float32)
    rows, objectives, worse, flat, raw_models = [], {}, {}, {}, {}
    # The pipeline must first give back exp17's lgbm_truth exactly on the raw features
    print("reproduction: the same fit on the raw features against exp17's lgbm_truth")
    for L in cfg.TRANSFER_LEVELS:
        lvl = EXP17.level_name(L)
        raw, _, _, raw_models[lvl] = sim_level(D, Xraw, lvl)
        d = np.abs(raw["rank"] - ref(lvl, "lgbm_truth")["rank"]).max()
        print(f"  level {lvl:>4}: max |rank - exp17 rank| over {len(raw)} queries = {d:g}")
        assert d == 0, "the pipeline does not reproduce exp17"
    print(f"\nLightGBM on the truth, features inside the query; test queries of exp17 (steps >= 2); "
          f"Wilcoxon on the planted rank, paired by query")
    print(f"  {'level':<6}{'model':<12}{'top 1':>7}{'top 10':>8}{'median rank':>12}{'first phi2':>11}"
          f"{'vs nu p':>9}{'vs nu375 p':>11}{'vs lgbm_truth p':>16}   objective")
    for lvl in (EXP17.level_name(L) for L in cfg.TRANSFER_LEVELS):
        for m in ("nu", "nu375", "lgbm_truth"):
            r = ref(lvl, m)
            print(f"  {lvl:<6}{m:<12}{100 * r.top1.mean():6.0f}%{100 * r.top10.mean():7.0f}%"
                  f"{r['rank'].median():12.0f}{r.first_phi2.median():11.3f}   (exp17)")
    # Rank features always; z-score features only if ranks are much worse at some level
    feats = {"rank": within_query(D, SIM_KEYS, "rank")}
    for how in ("rank", "zscore"):
        if how == "zscore":
            if not any(worse.values()):
                break
            feats[how] = within_query(D, SIM_KEYS, how)
        for L in cfg.TRANSFER_LEVELS:
            lvl = EXP17.level_name(L)
            res, objectives[(how, lvl)], flat[(how, lvl)], _ = sim_level(D, feats[how], lvl)
            nu, nu375, lt = ref(lvl, "nu"), ref(lvl, "nu375"), ref(lvl, "lgbm_truth")
            p = {"nu": paired_p(res["rank"], nu["rank"]), "nu375": paired_p(res["rank"], nu375["rank"]),
                 "lgbm_truth": paired_p(res["rank"], lt["rank"])}
            med = res["rank"].median()
            # Much worse: median rank > TRANSFER_WORSE x lgbm_truth's, or not beating nu375
            worse[(how, lvl)] = bool(med > cfg.TRANSFER_WORSE * lt["rank"].median()
                                     or not (p["nu375"] < 0.05 and med < nu375["rank"].median()))
            print(f"  {lvl:<6}{'lgbm ' + how:<12}{100 * res.top1.mean():6.0f}%{100 * res.top10.mean():7.0f}%{med:12.0f}"
                  f"{res.first_phi2.median():11.3f}{p['nu']:9.4f}{p['nu375']:11.4f}{p['lgbm_truth']:16.4f}   "
                  f"{objectives[(how, lvl)]} (constant in {100 * flat[(how, lvl)]:.0f}% of queries)"
                  f"{'   MUCH WORSE' if worse[(how, lvl)] else ''}")
            key = f"transfer_sim_{EXP17.LEVEL_TAGS[lvl]}_{how}"
            (numbers.set(f"{key}_topone", 100 * res.top1.mean(), 0).set(f"{key}_topten", 100 * res.top10.mean(), 0)
             .set(f"{key}_rank", med, 0).set(f"{key}_first_phi", res.first_phi2.median(), 3)
             .set(f"{key}_vs_nu_p", p_value(p["nu"])).set(f"{key}_vs_nulong_p", p_value(p["nu375"]))
             .set(f"{key}_vs_lgbmtruth_p", p_value(p["lgbm_truth"])))
            rows.append(res.reset_index().assign(dataset=f"sim_{lvl}", sample="test", model=f"lgbm_truth_{how}",
                                                 paired_on="rank", vs_nu_p=p["nu"], vs_nu375_p=p["nu375"],
                                                 vs_lgbm_truth_p=p["lgbm_truth"]))
    # Features for the transfer: ranks, unless they fail and the z-score passes everywhere
    use = "rank"
    if any(v for (h, _), v in worse.items() if h == "rank"):
        z_ok = not any(v for (h, _), v in worse.items() if h == "zscore")
        use = "zscore" if z_ok else "rank"
        print(f"  rank features much worse at some level; z-score {'passes: used for the transfer' if z_ok else 'does not pass either: ranks kept'}")
    # lambdarank for the transfer only if it was kept at every level with the chosen features
    objective = "lambdarank" if all(objectives[k] == "lambdarank" for k in objectives if k[0] == use) else "binary"
    return pd.concat(rows, ignore_index=True), use, objective, feats[use], raw_models


def sim_restricted(D, X_full, raw_models, numbers):
    """The restricted variant on the simulator: random draws plus the planted
    support, ranks recomputed inside the restricted query. Per level, exp17's
    split; evaluated on the restricted test queries, against nu, nu375 and
    exp17's lgbm_truth (refitted, identical) ranked on the same candidates,
    and on exp17's full test queries against exp17's rows."""
    ex17 = pd.read_csv(cfg.RESULTS / "exp17_sim_surrogate.csv", dtype={"level": str})
    # exp17's per-query rows of model m at level lvl, indexed by (universe, step)
    ref = lambda lvl, m: ex17[(ex17.level == lvl) & (ex17.model == m)].set_index(["universe", "step"])
    # Keep the random draws and the planted support; attach nu375 for the test queries
    keep = (D.origin.isin(EXP17.DRAWN) | D.is_planted).to_numpy()
    Dr = D[keep].reset_index(drop=True)
    n375 = EXP17.nu375_table()[["level", "universe", "step", "assets", "nu375"]].assign(split="test")
    Dr = Dr.merge(n375, on=["level", "split", "universe", "step", "assets"], how="left", validate="one_to_one")
    Xr = within_query(Dr, SIM_KEYS, "rank")
    Xraw = Dr[PRED].to_numpy(np.float32)
    print(f"\nrestricted variant: {len(Dr)} of {len(D)} simulator rows (random draws and the planted support), "
          f"ranks recomputed inside the restricted query; planted rank among "
          f"{Dr.groupby(SIM_KEYS).size().median():.0f} candidates (median)")
    print(f"  {'level':<6}{'queries':<11}{'model':<16}{'top 1':>7}{'top 10':>8}{'median rank':>12}{'first phi2':>11}"
          f"{'vs nu p':>9}{'vs nu375 p':>11}{'vs lgbm_truth p':>16}")
    rows, objectives = [], {}
    for lvl in (EXP17.level_name(L) for L in cfg.TRANSFER_LEVELS):
        tag = EXP17.LEVEL_TAGS[lvl]
        res, objectives[lvl], flat, model = sim_level(Dr, Xr, lvl)
        groups = test_groups(Dr, lvl)
        # References ranked on the same restricted candidates (lgbm_truth: raw features)
        refs = {"nu": sim_metrics(Dr, groups, lambda i: -Dr.nu.to_numpy(np.float64)[i]),
                "nu375": sim_metrics(Dr, groups, lambda i: -Dr.nu375.to_numpy(np.float64)[i]),
                "lgbm_truth": sim_metrics(Dr, groups, lambda i: raw_models[lvl].predict(Xraw[i]))}
        assert Dr.nu375.iloc[np.concatenate([i for _, i in groups])].notna().all(), "nu375 missing"
        # The restricted model also scored on exp17's full test queries
        full = sim_metrics(D, test_groups(D, lvl), lambda i: model.predict(X_full[i]))
        # Cases: (queries, model name, macro tag, per-query metrics, references to test against)
        cases = [("restricted", "lgbm rank", "rank", res, refs)]
        cases += [("restricted", m, MODEL_TAGS.get(m, "lgbmtruth"), refs[m], refs) for m in refs]
        cases += [("exp17 full", "lgbm rank", "rankall", full,
                   {m: ref(lvl, m) for m in ("nu", "nu375", "lgbm_truth")})]
        # Each case against its own references (no p-value against itself); print and store
        for q, name, mtag, r, base in cases:
            p = {m: paired_p(r["rank"], b["rank"]) if name != m else np.nan for m, b in base.items()}
            # A p-value for the table, a dash where there is none
            pf = lambda x: "        -" if np.isnan(x) else f"{x:9.4f}"
            print(f"  {lvl:<6}{q:<11}{name:<16}{100 * r.top1.mean():6.0f}%{100 * r.top10.mean():7.0f}%"
                  f"{r['rank'].median():12.0f}{r.first_phi2.median():11.3f}{pf(p['nu'])}  {pf(p['nu375'])}"
                  f"       {pf(p['lgbm_truth'])}" + (f"   {objectives[lvl]} (constant in {100 * flat:.0f}% of queries)"
                                                      if mtag == "rank" else ""))
            key = f"transfer_sim_{tag}_{mtag}"
            (numbers.set(f"{key}_topone_restricted", 100 * r.top1.mean(), 0)
             .set(f"{key}_topten_restricted", 100 * r.top10.mean(), 0)
             .set(f"{key}_rank_restricted", r["rank"].median(), 0)
             .set(f"{key}_first_phi_restricted", r.first_phi2.median(), 3))
            for m, t in (("nu", "nu"), ("nu375", "nulong"), ("lgbm_truth", "lgbmtruth")):
                if not np.isnan(p[m]):
                    numbers.set(f"{key}_vs_{t}_p_restricted", p_value(p[m]))
            model_name = "lgbm_truth_rank_restricted" if name == "lgbm rank" else name
            rows.append(r.reset_index().assign(dataset=f"sim_{lvl}", sample="test" if q == "exp17 full" else "test_restricted",
                                               model=model_name, paired_on="rank", vs_nu_p=p["nu"],
                                               vs_nu375_p=p["nu375"], vs_lgbm_truth_p=p["lgbm_truth"]))
    objective = "lambdarank" if all(o == "lambdarank" for o in objectives.values()) else "binary"
    return pd.concat(rows, ignore_index=True), Dr, Xr, objective


def deciles(X, score, extra=None):
    """Mean score per decile of the nu rank inside the query (deciles of
    [0, 1]); extra: other columns averaged the same way."""
    v = X[:, PRED.index("nu")]
    ok = np.isfinite(v)
    # Decile 0-9 of the nu rank in [0, 1]; a rank of exactly 1 goes into the last decile
    b = np.minimum((v[ok] * 10).astype(int), 9)
    out = pd.DataFrame({"decile": b, "mean_score": score[ok], **{k: c[ok] for k, c in (extra or {}).items()}})
    return out.groupby("decile").mean().reindex(range(10))


# Print one row of decile mean scores and store each decile as a macro
def print_deciles(name, tab, numbers, key, sfx):
    """Print tab.mean_score (one value per decile) after the label name; macros
    transfer_decile_<key>_<decile>_score<sfx>."""
    print(f"  {name:<44}" + " ".join(f"{x:+6.2f}" for x in tab.mean_score))
    for d, x in zip(DECILE_TAGS, tab.mean_score):
        numbers.set(f"transfer_decile_{key}_{d}_score{sfx}", x, 2)


# ---------------------------------------------------------------- part B.3: real data
def treasury_frame():
    """exp16's steps and candidates (every support), features and label, plus
    nu on the 375 days before t."""
    X = load_yields().values
    subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
    frames = []
    for s, t in enumerate(EXP16.steps(len(X)), 1):
        # Features on the data up to t; label: phi2 over the next T_OUT days
        f, W = candidate_features(X[:t], subsets)
        # nu on the PREV days before t; NaN while fewer than PREV days precede t
        nu375 = (support_nu(fit_var1(X[t - PREV:t]), covariance(X[t - PREV:t]), subsets)[0]
                 if t >= PREV else np.full(len(subsets), np.nan))
        frames.append(pd.DataFrame({"family": "tsy", "universe": "tsy", "step": s, **f, "nu375": nu375,
                                    "oos_phi2": phi2_rows(basket(X[t:t + cfg.T_OUT], subsets, W))}))
    return pd.concat(frames, ignore_index=True), len(subsets)


def equity_frame():
    """exp08's dataset, sorted and typed as exp10 loads it, plus nu on the 375
    days before t for every candidate (after checking that the universes give
    back the stored nu)."""
    cols = list(dict.fromkeys(["family", "universe", "step", "decision_date", "assets", "origin", "nu", *PRED,
                               "oos_phi2", "oos_sharpe"]))
    D = pq.read_table(cfg.RESULTS / "exp08_dataset.parquet", columns=cols).to_pandas()
    D = D.sort_values(["family", "step", "universe"], kind="stable").reset_index(drop=True)
    nu64 = D.nu.to_numpy(np.float64)
    D[PRED] = D[PRED].astype(np.float32)                 # as exp10.load: its nu score is float32
    # exp10's convention: the ranking metrics use the candidates not drawn as "top" only
    D["drawn"] = D.origin != "top"
    prices = {name: px for _, name, px in EXP08.universes()}
    nu375, dev = np.full(len(D), np.nan), 0.0
    # Per query: check the decision date and the stored nu, then nu on the 375 days before t
    for (u, s), idx in D.groupby(["universe", "step"], sort=False).indices.items():
        px = prices[u]
        X, t = px.values, cfg.T_IN + (s - 1) * cfg.T_OUT
        assert str(px.index[t].date()) == D.decision_date.iloc[idx[0]], (u, s)
        sup = np.array(D.assets.iloc[idx].str.split(" ", expand=True).astype(np.int64))
        S_in = X[t - cfg.T_IN:t]
        dev = max(dev, float(np.nanmax(np.abs(support_nu(fit_var1(S_in), covariance(S_in), sup)[0] - nu64[idx]))))
        if t >= PREV:
            nu375[idx] = support_nu(fit_var1(X[t - PREV:t]), covariance(X[t - PREV:t]), sup)[0]
    print(f"  equities: max |nu recomputed - stored nu| = {dev:.1e} (float64); decision dates identical")
    assert dev < 1e-12, "the equity universes do not give back exp08's nu"
    D["nu375"] = nu375
    return D.drop(columns=["assets", "decision_date"])


def tsy_metrics(sc, g):
    """exp16's metrics: Spearman over every candidate, phi2 of the first."""
    sc = np.where(np.isfinite(sc), sc, -np.inf)
    phi = g.oos_phi2.to_numpy()
    return dict(spearman=EXP14.rho(sc, -phi), first_phi2=phi[np.argmax(sc)])


def equity_metrics(sc, g):
    """exp10's metrics (objective phi2): Spearman on the drawn candidates,
    phi2 of the first over all of them."""
    m = EXP10.query_metrics(sc, g, "oos_phi2", -1.0)
    return dict(spearman=m["spearman"], first_phi2=m["first_phi2"])


def evaluate_real(dataset, D, X, transfers, rng, metric):
    """Per query (one per step and universe): the transfer models, nu, nu375,
    random scores. Also, per transfer model, the Spearman of its score with
    -nu and whether it is constant inside the query.

    D holds the rows of one dataset, X their features transformed inside the
    query, transfers the fitted models by name, rng the stream of the random
    scores, metric tsy_metrics or equity_metrics. Returns (metric rows, Spearman
    with -nu per query, share of constant queries), the last two per model.
    """
    scores = {"transfer": transfers["transfer"].predict(X), "nu": -D.nu.to_numpy(np.float64),
              "nu375": -D.nu375.to_numpy(np.float64)}
    later = {m: f.predict(X) for m, f in transfers.items() if m != "transfer"}   # after random: same draws
    # Per query: every model's scores on its candidates; agreement of the transfer with nu
    rows, agree, flat = [], {m: [] for m in transfers}, {m: [] for m in transfers}
    for (u, s), idx in D.groupby(["universe", "step"], sort=False).indices.items():
        g = D.iloc[idx]
        sc = {m: v[idx] for m, v in scores.items()}
        sc["random"] = rng.random(len(idx))
        sc.update({m: v[idx] for m, v in later.items()})
        for m in transfers:
            agree[m].append(EXP14.rho(sc[m], sc["nu"]))
            flat[m].append(np.ptp(sc[m]) == 0)
        for m, v in sc.items():
            if m == "nu375" and not np.isfinite(v).any():  # no 375 days before t
                continue
            rows.append(dict(dataset=dataset, model=m, universe=u, step=int(s), **metric(v, g)))
    return (pd.DataFrame(rows), {m: np.array(a) for m, a in agree.items()},
            {m: float(np.mean(f)) for m, f in flat.items()})


def best_rows(dataset, numbers):
    """The best learned model of exp16 (Treasury) or exp10 (equities, phi2
    objective), by median Spearman over its test queries, from its CSV.

    Returns (its per-query rows as model "best", the nu rows of the same CSV for the check).
    """
    if dataset == "tsy":
        ex = pd.read_csv(cfg.RESULTS / "exp16_treasury_deep_models.csv").assign(universe="tsy")
        src = "exp16"
    else:
        ex = pd.read_csv(cfg.RESULTS / "exp10_baselines.csv")
        ex = ex[(ex.family == dataset) & (ex.objective == "phi")]
        src = "exp10"
    learned = ex[ex.model.isin(["single", "ridge", "lgbm"])]
    best = learned.groupby("model").spearman.median().idxmax()
    numbers.set(f"transfer_{dataset}_best_name", f"{src} {best}")
    keep = ["universe", "step", "spearman", "first_phi2"]
    return (ex[ex.model == best][keep].assign(dataset=dataset, model="best", best_source=f"{src}_{best}"),
            ex[ex.model == "nu"][keep])


def summarise(res, dataset, sample, numbers):
    """Table of one dataset and sample; returns the p-values per model."""
    sub = res[(res.dataset == dataset) & (res["sample"] == sample)]
    by = {m: g.set_index(["universe", "step"]) for m, g in sub.groupby("model", sort=False)}
    out = {}
    print(f"  {'model':<22}{'queries':>8}{'Spearman':>10}{'> 0':>6}{'first phi2':>11}{'vs nu p':>9}"
          f"{'vs nu375 p':>11}{'first vs nu p':>14}{'first vs nu375 p':>17}")
    for m in ("transfer", "transfer_restricted", "nu", "nu375", "best", "random"):
        if m not in by:
            continue
        g = by[m]
        sp = g.spearman.dropna()
        # Wilcoxon paired by query vs nu and nu375, on the Spearman and the first phi2
        p = dict(vs_nu_p=paired_p(g.spearman, by["nu"].spearman) if m != "nu" else np.nan,
                 vs_nu375_p=paired_p(g.spearman, by["nu375"].spearman) if m != "nu375" else np.nan,
                 first_vs_nu_p=paired_p(g.first_phi2, by["nu"].first_phi2) if m != "nu" else np.nan,
                 first_vs_nu375_p=paired_p(g.first_phi2, by["nu375"].first_phi2) if m != "nu375" else np.nan)
        if m.startswith("transfer") and "best" in by:
            p["vs_best_p"] = paired_p(g.spearman, by["best"].spearman)
        out[m] = p
        name = m if m != "best" else f"best: {g.best_source.iloc[0]}"
        # A p-value for the table, a dash where there is none
        fmt = lambda x: "      -" if np.isnan(x) else f"{x:7.4f}"
        print(f"  {name:<22}{len(sp):>8}{sp.median():+10.3f}{100 * np.mean(sp > 0):5.0f}%{g.first_phi2.median():11.3f}"
              f"  {fmt(p['vs_nu_p'])}    {fmt(p['vs_nu375_p'])}       {fmt(p['first_vs_nu_p'])}"
              f"          {fmt(p['first_vs_nu375_p'])}")
        key, sfx = f"transfer_{dataset}_{sample}_{MODEL_TAGS[m]}", SFX.get(m, "")
        (numbers.set(f"{key}_spearman{sfx}", sp.median(), 3).set(f"{key}_positive{sfx}", 100 * np.mean(sp > 0), 0)
         .set(f"{key}_first_phi{sfx}", g.first_phi2.median(), 3).set(f"{key}_queries{sfx}", len(sp), 0))
        if m != "nu":
            numbers.set(f"{key}_vs_nu_p{sfx}", p_value(p["vs_nu_p"]))
        if m != "nu375":
            numbers.set(f"{key}_vs_nulong_p{sfx}", p_value(p["vs_nu375_p"]))
        if "vs_best_p" in p:
            numbers.set(f"{key}_vs_best_p{sfx}", p_value(p["vs_best_p"]))
            print(f"  {m} vs best, Wilcoxon on the Spearman: p = {p['vs_best_p']:.4f}")
    return out


# Part A, B.1-B.2 on the simulator (both variants), B.3 on the real data; CSV and macros
def main():
    """Parts A and B; writes results/exp19_transfer.csv and the transfer_* macros."""
    t0 = time.perf_counter()
    numbers = Numbers()
    print("=================== A. pairs of planted assets in the simulator", flush=True)
    part_a(numbers)
    print(f"({time.perf_counter() - t0:.0f} s)", flush=True)

    t1 = time.perf_counter()
    print("\n=================== B.1 the simulator, features inside the query", flush=True)
    D = sim_frame()
    sim_rows, use, objective, Xs, raw_models = sim_check(D, numbers)
    assert use == "rank", "the restricted variant is defined on the rank features"
    print(f"({time.perf_counter() - t1:.0f} s)", flush=True)

    # B.2: the transfer model, fitted on every universe and both splits of TRANSFER_LEVELS
    t2 = time.perf_counter()
    # Query ids 0, 1, ... in row order (D is sorted by query, so each query is one block)
    keys = D.groupby(SIM_KEYS, sort=False).ngroup().to_numpy()
    transfer = EXP17.fit_lgbm_truth(Xs, D.is_planted.to_numpy(), keys, objective)
    # Share of the total gain per feature; the top 5 as macros
    gain = pd.Series(transfer.feature_importance("gain"), index=PRED)
    gain = (gain / gain.sum()).sort_values(ascending=False)
    print(f"\n=================== B.2 transfer model: {use} features, {objective}, {len(D)} rows, "
          f"{keys.max() + 1} queries (levels {[EXP17.level_name(L) for L in cfg.TRANSFER_LEVELS]}, both splits); "
          f"{time.perf_counter() - t2:.0f} s")
    print("  gain, top 5: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in gain.head(5).items()))
    for tag, (k, v) in zip(GAIN_TAGS, gain.head(5).items()):
        numbers.set(f"transfer_gain_{tag}_name", k.replace("_", r"\_")).set(f"transfer_gain_{tag}_share", 100 * v, 1)

    # Restricted variant: checked on the simulator, then its own transfer model and gains
    t2r = time.perf_counter()
    print("\n=================== B.1-B.2 restricted variant", flush=True)
    rows_r, Dr, Xr, objective_r = sim_restricted(D, Xs, raw_models, numbers)
    keys_r = Dr.groupby(SIM_KEYS, sort=False).ngroup().to_numpy()
    transfer_r = EXP17.fit_lgbm_truth(Xr, Dr.is_planted.to_numpy(), keys_r, objective_r)
    gain_r = pd.Series(transfer_r.feature_importance("gain"), index=PRED)
    gain_r = (gain_r / gain_r.sum()).sort_values(ascending=False)
    print(f"  restricted transfer model: {objective_r}, {len(Dr)} rows, {keys_r.max() + 1} queries; "
          f"gain, top 5: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in gain_r.head(5).items()))
    for tag, (k, v) in zip(GAIN_TAGS, gain_r.head(5).items()):
        (numbers.set(f"transfer_gain_{tag}_name_restricted", k.replace("_", r"\_"))
         .set(f"transfer_gain_{tag}_share_restricted", 100 * v, 1))
    print("\nmean score per decile of the nu rank inside the query (decile 1 = lowest nu), and where the "
          "planted support falls (share of the planted supports per decile)")
    # Mechanism: mean score per nu-rank decile, share of the planted supports per decile
    dec_rows = []
    for name, DD, XX, model, sfx in (("full", D, Xs, transfer, ""), ("restricted", Dr, Xr, transfer_r, "_restricted")):
        tab = deciles(XX, model.predict(XX))
        # nu rank of the planted supports, binned like deciles()
        v = XX[DD.is_planted.to_numpy(), PRED.index("nu")]
        share = np.bincount(np.minimum((v[np.isfinite(v)] * 10).astype(int), 9), minlength=10) / np.isfinite(v).sum()
        print_deciles(f"simulator, {name} variant, score", tab, numbers, "sim", sfx)
        print(f"  {'simulator, ' + name + ' variant, planted (%)':<44}" + " ".join(f"{100 * x:6.1f}" for x in share))
        for d, x in zip(DECILE_TAGS, share):
            numbers.set(f"transfer_decile_sim_{d}_planted{sfx}", 100 * x, 1)
        dec_rows.append(tab.assign(planted_share=share).reset_index().assign(dataset="sim", model="transfer" + sfx))
    print(f"({time.perf_counter() - t2r:.0f} s)", flush=True)
    # Free the simulator frames before the real data
    del D, Xs, Dr, Xr

    t3 = time.perf_counter()
    print("\n=================== B.3 real data", flush=True)
    # One stream for the random scores, drawn query by query over the datasets in DATASETS order
    rng = np.random.default_rng(cfg.TRANSFER_SEED)
    tsy, n_tsy = treasury_frame()
    print(f"  Treasury: {tsy.step.nunique()} steps x {n_tsy} supports ({time.perf_counter() - t3:.0f} s)", flush=True)
    eq = equity_frame()
    print(f"  equities: {len(eq)} rows ({time.perf_counter() - t3:.0f} s)", flush=True)
    transfers = {"transfer": transfer, "transfer_restricted": transfer_r}
    # Per dataset: features inside the query, both transfer models and the references
    res, checks = [], []
    for ds in DATASETS:
        D = tsy if ds == "tsy" else eq[eq.family == ds].reset_index(drop=True)
        X = within_query(D, ["universe", "step"], use)
        r, agree, flat = evaluate_real(ds, D, X, transfers, rng, tsy_metrics if ds == "tsy" else equity_metrics)
        best, nu_csv = best_rows(ds, numbers)
        # Check: nu here must reproduce the nu rows of exp16 / exp10 on their test queries
        mine = r[(r.model == "nu") & (r.step >= TEST)].set_index(["universe", "step"])
        ref = nu_csv.set_index(["universe", "step"]).reindex(mine.index)
        checks.append((ds, len(mine), float(np.abs(mine.spearman - ref.spearman).max()),
                       float(np.abs(mine.first_phi2 - ref.first_phi2).max())))
        # Two samples: every step (no 'best' rows) and the test steps (with the best model)
        r = pd.concat([r, best], ignore_index=True)
        res.append(r.assign(sample="all")[r.model != "best"])
        res.append(r[r.step >= TEST].assign(sample="test"))
        for m, sfx in (("transfer", ""), ("transfer_restricted", "_restricted")):
            numbers.set(f"transfer_{ds}_agree_nu{sfx}", np.nanmedian(agree[m]), 3)
            print(f"  {DATASETS[ds]}: Spearman of the {m} score with -nu inside the query, median "
                  f"{np.nanmedian(agree[m]):+.3f}; {m} score constant in {100 * flat[m]:.0f}% of queries", flush=True)
        # Treasury deciles of the nu rank, with the mean out-of-sample phi2 per decile
        if ds == "tsy":
            tsy_dec = {m: deciles(X, f.predict(X), {"mean_phi2": D.oos_phi2.to_numpy()}) for m, f in transfers.items()}
    res = pd.concat(res, ignore_index=True)
    print("  check against the CSVs of exp16 / exp10, nu on their test queries: " + "; ".join(
        f"{ds} {n} queries, max |dSpearman| {a:.1e}, max |dfirst phi2| {b:.1e}" for ds, n, a, b in checks))
    assert all(a < 1e-9 and b < 1e-9 for _, _, a, b in checks), "nu does not reproduce exp16 / exp10"

    print("\nTreasury: mean score per decile of the nu rank inside the query (decile 1 = lowest nu)")
    for m, sfx in (("transfer", ""), ("transfer_restricted", "_restricted")):
        print_deciles(f"Treasury, {'restricted' if sfx else 'full'} variant, score", tsy_dec[m], numbers, "tsy", sfx)
        dec_rows.append(tsy_dec[m].reset_index().assign(dataset="tsy", model=m))
    phi = tsy_dec["transfer"].mean_phi2
    print(f"  {'Treasury, mean phi2 out of sample':<44}" + " ".join(f"{x:6.3f}" for x in phi))
    for d, x in zip(DECILE_TAGS, phi):
        numbers.set(f"transfer_decile_tsy_{d}_phi", x, 3)

    # Tables per dataset and sample; their p-values written back onto the rows
    pcols = ("vs_nu_p", "vs_nu375_p", "first_vs_nu_p", "first_vs_nu375_p", "vs_best_p")
    for c in pcols:
        res[c] = np.nan
    for ds in DATASETS:
        for sample in ("all", "test"):
            steps = "every step" if sample == "all" else f"test queries of {'exp16' if ds == 'tsy' else 'exp10'} (steps >= {TEST})"
            print(f"\n{DATASETS[ds]}, {steps}: Spearman of the score with -phi2 out of sample per query "
                  f"(median, share > 0), phi2 of the first candidate (median); Wilcoxon paired by query")
            for m, p in summarise(res, ds, sample, numbers).items():
                at = (res.dataset == ds) & (res["sample"] == sample) & (res.model == m)
                for c, v in p.items():
                    res.loc[at, c] = v
    res["paired_on"] = "spearman"
    # One CSV: simulator, real-data and restricted rows, plus the decile tables
    dec = pd.concat(dec_rows, ignore_index=True).assign(sample="deciles")
    # Deciles numbered 1-10 in the CSV
    dec["decile"] += 1
    out = pd.concat([sim_rows, res, rows_r, dec], ignore_index=True)
    lead = ["dataset", "sample", "model", "universe", "step", "spearman", "first_phi2", "rank", "top1", "top10",
            "paired_on", *pcols, "vs_lgbm_truth_p", "best_source"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp19_transfer.csv", index=False)
    numbers.write()
    print(f"\n({time.perf_counter() - t3:.0f} s)")
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
