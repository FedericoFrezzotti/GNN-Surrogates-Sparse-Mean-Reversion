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

Models per level, trained on every step of the training universes and tested
from step 2 of the test universes: nu, best single feature, ridge, LightGBM
lambdarank (config parameters, query = universe x step), and LightGBM without
prev_nu and prev_oos_phi2 (how much comes from persistence).

--evaluate-only reuses results/exp17_sim_dataset.parquet.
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
from scipy.stats import spearmanr

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import FEATURES, candidate_features, support_nu, basket, phi2_rows
from src.simulate import planted_regimes
from src.reporting import Numbers, use_thesis_style, save_figure, ACCENT, CLOUD, INK, MUTED


def _load(name):
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP10 = _load("exp10_baselines")             # PREDICTORS, fit_ridge, blocks, quintiles
PRED = EXP10.PREDICTORS
NOPREV = [f for f in PRED if not f.startswith("prev_")]
MODELS = ("nu", "single", "ridge", "lgbm", "lgbm_noprev", "oracle")   # oracle: the label itself
MODEL_TAGS = {"nu": "nu", "single": "single", "ridge": "ridge", "lgbm": "lgbm", "lgbm_noprev": "lgbmnoprev",
              "oracle": "oracle"}
LEVEL_TAGS = {"250": "short", "1000": "long", "none": "permanent"}
DRAWN = ("random", "random+top")
DATA = cfg.RESULTS / "exp17_sim_dataset.parquet"


def level_name(L):
    return "none" if L is None else str(L)


def build():
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    position = {tuple(r): i for i, r in enumerate(subsets.tolist())}
    length = cfg.T_IN + cfg.T_OUT * cfg.SIMSUR_STEPS
    starts = list(range(cfg.T_IN, length - cfg.T_OUT + 1, cfg.T_OUT))
    writer = None
    for L, seq in zip(cfg.SIMSUR_LEVELS, np.random.SeedSequence(cfg.SIMSUR_SEED).spawn(len(cfg.SIMSUR_LEVELS))):
        rng_train, rng_test, rng_cand = (np.random.default_rng(x) for x in seq.spawn(3))
        for split, rng_u, n_u in (("train", rng_train, cfg.SIMSUR_TRAIN), ("test", rng_test, cfg.SIMSUR_TEST)):
            for u in range(1, n_u + 1):
                t_u = time.perf_counter()
                hl = float(np.exp(rng_u.uniform(*np.log(cfg.SIMSUR_HALF_LIFE))))
                X, regime, S_day, _ = planted_regimes(cfg.N_ASSETS, cfg.K, length, hl, L, rng_u)
                for s, t in enumerate(starts, 1):
                    S_in = X[t - cfg.T_IN:t]
                    nu, _ = support_nu(fit_var1(S_in), covariance(S_in), subsets)
                    order = np.argsort(np.where(np.isfinite(nu), nu, np.inf), kind="stable")
                    p = position[tuple(S_day[t].tolist())]
                    rank_all = int(np.flatnonzero(order == p)[0]) + 1
                    rand = rng_cand.choice(np.flatnonzero(np.isfinite(nu)), cfg.SIMSUR_RANDOM, replace=False)
                    top = order[:cfg.SIMSUR_TOP]
                    cand = np.union1d(np.union1d(rand, top), [p])
                    in_r, in_t = np.isin(cand, rand), np.isin(cand, top)
                    origin = np.where(in_r & in_t, "random+top",
                                      np.where(in_r, "random", np.where(in_t, "top", "planted")))
                    f, W = candidate_features(X[:t], subsets[cand])
                    df = pd.DataFrame({
                        "level": level_name(L), "split": split, "universe": u, "half_life": hl,
                        "step": s, "regime": int(regime[t]),
                        "assets": [" ".join(map(str, r)) for r in subsets[cand]],
                        "origin": origin, "is_planted": cand == p, "planted_rank_all": rank_all,
                        **{k: f[k].astype(np.float32) for k in FEATURES},
                        "oos_phi2": phi2_rows(basket(X[t:t + cfg.T_OUT], subsets[cand], W))})
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(DATA, table.schema)
                    writer.write_table(table)
                print(f"  level {level_name(L):>4} {split:<5} universe {u:2d}: half-life {hl:4.1f} d, "
                      f"{time.perf_counter() - t_u:.0f} s", flush=True)
    writer.close()


def fit_lgbm(X, y, keys, names):
    sizes = EXP10.blocks(keys)
    ds = lgb.Dataset(X, label=EXP10.quintiles(y, sizes), group=sizes, feature_name=list(names))
    return lgb.train(cfg.LGBM_PARAMS, ds, num_boost_round=cfg.LGBM_ROUNDS)


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


def query_metrics(sc, g):
    sc = np.where(np.isfinite(sc), sc, -np.inf)
    phi = g.oos_phi2.to_numpy()
    pl = np.flatnonzero(g.is_planted.to_numpy())[0]
    rank = 1 + np.sum(sc > sc[pl]) + 0.5 * (np.sum(sc == sc[pl]) - 1)
    d = g.origin.isin(DRAWN).to_numpy()
    return dict(rank=rank, top1=rank == 1, top10=rank <= 10, spearman=rho(sc[d], -phi[d]),
                first_phi2=phi[np.argmax(sc)], planted_phi2=phi[pl],
                random_median_phi2=np.nanmedian(phi[d]), planted_rank_all=g.planted_rank_all.iloc[0],
                candidates=len(g))


def evaluate(lvl):
    D = pq.read_table(DATA, filters=[("level", "=", lvl)]).to_pandas()
    tr = D[D.split == "train"].sort_values(["universe", "step"], kind="stable").reset_index(drop=True)
    te = D[(D.split == "test") & (D.step >= 2)]
    y = -tr.oos_phi2.to_numpy()
    ok = np.isfinite(y)
    keys = (tr.universe * 1000 + tr.step).to_numpy()
    drawn = tr[tr.origin.isin(DRAWN)]
    sp = pd.DataFrame([g[PRED].corrwith(-g.oos_phi2, method="spearman")
                       for _, g in drawn.groupby(["universe", "step"])])
    best = sp.mean().abs().idxmax()
    sign = np.sign(sp.mean()[best])
    ridge = EXP10.fit_ridge(tr[PRED].to_numpy(np.float32)[ok], y[ok])
    lgbm = fit_lgbm(tr[PRED].to_numpy(np.float32)[ok], y[ok], keys[ok], PRED)
    lgbm_np = fit_lgbm(tr[NOPREV].to_numpy(np.float32)[ok], y[ok], keys[ok], NOPREV)
    gain = pd.Series(lgbm.feature_importance("gain"), index=PRED)
    rows = []
    for (u, s), g in te.groupby(["universe", "step"], sort=True):
        Xg = g[PRED].to_numpy(np.float32)
        scores = {"nu": -g.nu.to_numpy(np.float64), "single": sign * g[best].to_numpy(np.float64),
                  "ridge": ridge(Xg), "lgbm": lgbm.predict(Xg),
                  "lgbm_noprev": lgbm_np.predict(g[NOPREV].to_numpy(np.float32)),
                  "oracle": -g.oos_phi2.to_numpy(np.float64)}     # ceiling: ranks by the true label
        for m, sc in scores.items():
            rows.append(dict(level=lvl, model=m, universe=u, step=s,
                             single_feature=best if m == "single" else "", **query_metrics(sc, g)))
    return pd.DataFrame(rows), gain / gain.sum(), D


def controls(lvl, D):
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
    t0 = time.perf_counter()
    if not (evaluate_only and DATA.exists()):
        build()
        print(f"dataset: {DATA.stat().st_size / 2 ** 20:.0f} MB, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    t1 = time.perf_counter()
    res, gains = [], {}
    numbers = Numbers()
    print("\ncontrols")
    for L in cfg.SIMSUR_LEVELS:
        lvl = level_name(L)
        r, gains[lvl], D = evaluate(lvl)
        controls(lvl, D)
        res.append(r)
    res = pd.concat(res, ignore_index=True)
    res.to_csv(cfg.RESULTS / "exp17_sim_surrogate.csv", index=False)

    print("\nper level and model (test universes, steps >= 2): share of queries with the planted "
          "support ranked first / in the top 10 among the candidates")
    print(f"  {'level':<6}{'model':<12}{'top 1':>7}{'top 10':>8}{'median rank':>12}{'Spearman':>10}{'first phi2':>11}")
    summ = res.groupby(["level", "model"], sort=False).agg(
        top1=("top1", "mean"), top10=("top10", "mean"), rank=("rank", "median"),
        spearman=("spearman", "median"), first=("first_phi2", "median"), queries=("rank", "size"))
    for (lvl, m), r in summ.iterrows():
        print(f"  {lvl:<6}{m:<12}{100 * r.top1:6.0f}%{100 * r.top10:7.0f}%{r['rank']:12.0f}"
              f"{r.spearman:+10.3f}{r['first']:11.3f}")
        key = f"simsur_{LEVEL_TAGS[lvl]}_{MODEL_TAGS[m]}"
        (numbers.set(f"{key}_topone", 100 * r.top1, 0).set(f"{key}_topten", 100 * r.top10, 0)
         .set(f"{key}_rank", r["rank"], 0).set(f"{key}_spearman", r.spearman, 3)
         .set(f"{key}_first_phi", r["first"], 3))
    print(f"  ({int(summ.queries.iloc[0])} test queries per level and model)")
    print("\nnu: rank of the planted support among all "
          f"{len(list(combinations(range(cfg.N_ASSETS), cfg.K)))} supports, median over test queries")
    for lvl, g in res[res.model == "nu"].groupby("level", sort=False):
        print(f"  level {lvl:>4}: {g.planted_rank_all.median():.0f} "
              f"(found first in {100 * np.mean(g.planted_rank_all == 1):.0f}%)")
        numbers.set(f"simsur_{LEVEL_TAGS[lvl]}_nu_rank_all", g.planted_rank_all.median(), 0)
    print("\nLightGBM (with prev_*) gain, top 5:")
    for lvl, gn in gains.items():
        top = gn.sort_values(ascending=False).head(5)
        print(f"  level {lvl:>4}: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in top.items()))
    print("single feature chosen: " + ", ".join(
        f"{lvl}: {g.single_feature.iloc[0]}" for lvl, g in res[res.model == "single"].groupby("level", sort=False)))
    numbers.write()

    use_thesis_style()
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    levels = [level_name(L) for L in cfg.SIMSUR_LEVELS]
    xs = np.arange(len(levels))
    style = {"nu": (INK, "o", "-"), "single": (MUTED, "s", "-"), "ridge": (MUTED, "^", "--"),
             "lgbm": (ACCENT, "D", "-"), "lgbm_noprev": (ACCENT, "D", "--"), "oracle": (INK, "x", ":")}
    names = {"lgbm_noprev": "LightGBM without prev_*", "lgbm": "LightGBM",
             "oracle": "oracle: true $\\varphi^2$ out of sample"}
    for m in MODELS:
        c, mk, ls = style[m]
        ax.plot(xs, [100 * summ.loc[(lvl, m), "top1"] for lvl in levels], color=c, marker=mk, ls=ls,
                ms=4, lw=1.1, label=names.get(m, m))
    ax.set_xticks(xs, ["250 days", "1000 days", "whole sample"])
    ax.set_xlabel("how long the planted basket lasts (regime length)")
    ax.set_ylabel("planted ranked first (%)")
    ax.set_ylim(bottom=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    print("\nfigure:", save_figure(fig, "sim_surrogate"))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"evaluation {(time.perf_counter() - t1) / 60:.1f} min; total time {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluate-only", action="store_true", help="reuse the parquet if it exists")
    main(ap.parse_args().evaluate_only)
