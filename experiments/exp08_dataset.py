"""Dataset for the surrogate (M3), and a univariate check. No model yet.

One row per universe x step x candidate support. Universes: the S&P 500
universes of exp04 (same WF_SEED draws) and the Euro Stoxx sector sheets of
exp07 (not the Euro Stoxx 50). Steps as in exp04: T_IN days in sample, forward
by T_OUT. Candidates: every support when a universe has at most
DATASET_MAX_ALL, otherwise DATASET_RANDOM random supports plus the DATASET_TOP
best by in-sample nu, without duplicates; the column `origin` says which.
Features (src/features.py) use only the prices before the decision date t, the
first out-of-sample day. Labels, over the T_OUT days from t with the in-sample
weights: phi2 and half-life, and the net return and Sharpe of the frozen
trading rule (backtest.run, no override).

Univariate check: per feature, the Spearman with phi2 and with Sharpe out of
sample, step by step, on the randomly drawn candidates only (the best by nu
would bias the sample), against a column of pure Gaussian noise.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr

import config as cfg
from src.data_io import load_prices
from src.estimation import fit_var1, covariance, test_convention
from src.features import (FEATURES, candidate_features, support_nu, basket, phi2_rows,
                          half_life_rows, no_leakage)
from src.backtest import run, self_test
from src.reporting import Numbers

DAYS_PER_YEAR = 252
LABELS = ("oos_phi2", "oos_half_life", "oos_sharpe", "oos_net_return")
# Origins of the candidates not chosen by nu: every support, or the random draw (also when in the top)
RANDOM_ORIGINS = ("all", "random", "random+top")


def sharpe(daily):
    """Annualised Sharpe of a daily net P&L, flat days included (as exp04)."""
    sd = np.std(daily, ddof=1)
    return float(np.mean(daily) / sd * np.sqrt(DAYS_PER_YEAR)) if sd > 0 else np.nan


def universes():
    """(family, name, log prices): the S&P 500 universes of exp04, then the sectors."""
    spx = load_prices()
    rng = np.random.default_rng(cfg.WF_SEED)         # exp04's first draws are its universes
    out = [("spx", f"spx{u}", spx[rng.choice(spx.columns, cfg.N_ASSETS, replace=False)])
           for u in range(1, cfg.WF_UNIVERSES + 1)]
    out += [("sector", sheet, load_prices(universe=sheet))
            for sheet, key in cfg.SECTOR_SHEETS.items() if key != "eurostoxx"]
    return out


def candidates(nu_all, rng):
    """Indices into the support list and the origin of each candidate."""
    valid = np.flatnonzero(np.isfinite(nu_all))
    # Small universes (C(n, K) <= DATASET_MAX_ALL): every valid support, no draw from rng
    if len(nu_all) <= cfg.DATASET_MAX_ALL:
        return valid, np.full(len(valid), "all")
    # Large universes: random supports plus the best by nu, merged without duplicates
    rand = rng.choice(valid, cfg.DATASET_RANDOM, replace=False)
    top = valid[np.argsort(nu_all[valid], kind="stable")[:cfg.DATASET_TOP]]
    cand = np.union1d(rand, top)
    in_r, in_t = np.isin(cand, rand), np.isin(cand, top)
    return cand, np.where(in_r & in_t, "random+top", np.where(in_r, "random", "top"))


def step_frame(X, t, subsets, rng):
    """Candidates, features and labels at the step with decision date t."""
    # In sample: the T_IN rows before t; out of sample: the T_OUT rows from t
    S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
    nu_all, _ = support_nu(fit_var1(S_in), covariance(S_in), subsets)
    cand, origin = candidates(nu_all, rng)
    sup = subsets[cand]
    # Features from the prices before t only; W = in-sample weights, reused for the labels
    f, W = candidate_features(X[:t], sup)
    lab = {"oos_phi2": phi2_rows(basket(S_out, sup, W))}
    lab["oos_half_life"] = half_life_rows(lab["oos_phi2"])
    lab["oos_sharpe"], lab["oos_net_return"] = np.empty(len(sup)), np.empty(len(sup))
    # Trading labels: the frozen z-score rule on the out-of-sample days
    for i in range(len(sup)):
        r = run(S_in, S_out, sup[i], W[i])
        lab["oos_sharpe"][i], lab["oos_net_return"][i] = sharpe(r["daily_net_pnl"]), r["net_return"]
    return pd.DataFrame({"origin": origin, **f, **lab}), sup, nu_all


def univariate(path, rng):
    """Per family, label and feature: the Spearman of every step, on the
    randomly drawn candidates, plus a Gaussian-noise column as reference."""
    names = pq.read_table(path, columns=["universe"]).column("universe").unique().to_pylist()
    # One universe at a time, random candidates only (the top by nu would bias the sample)
    recs = []
    for name in names:
        tab = pq.read_table(path, columns=["family", "universe", "step", "origin", *FEATURES, *LABELS],
                            filters=[("universe", "=", name), ("origin", "in", list(RANDOM_ORIGINS))])
        df = tab.to_pandas()
        for step, g in df.groupby("step", sort=True):
            # Spearman per step of each feature, and of pure noise, with the label
            cols = {**{k: g[k].to_numpy() for k in FEATURES}, "noise": rng.normal(size=len(g))}
            for label in ("oos_phi2", "oos_sharpe"):
                y = g[label].to_numpy()
                for k, x in cols.items():
                    ok = np.isfinite(x) & np.isfinite(y)
                    rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() >= 10 else np.nan
                    recs.append(dict(family=g.family.iloc[0], universe=name, step=step,
                                     label=label, feature=k, spearman=rho))
    per_step = pd.DataFrame(recs).dropna(subset=["spearman"])

    # Median and IQR over steps, and the share of steps with the median's sign
    def summary(x):
        """Median, quartiles, share of steps with the median's sign and number of steps of x."""
        med = x.median()
        return pd.Series({"median": med, "q25": x.quantile(0.25), "q75": x.quantile(0.75),
                          "same_sign": np.mean(np.sign(x) == np.sign(med)), "steps": len(x)})
    return per_step.groupby(["family", "label", "feature"]).spearman.apply(summary).unstack().reset_index()


def main():
    """Build results/exp08_dataset.parquet, step by step, then run the univariate check.

    Needs results/exp04_walkforward.csv (the S&P 500 best baskets must be reproduced). Writes
    the parquet file (one row per universe, step and candidate: identifiers, features, labels),
    results/exp08_univariate.csv and the dataset_* macros.
    """
    t_start = time.perf_counter()
    # Sanity checks: VAR convention and the trading layer's self-test
    assert test_convention(), "VAR convention check failed"
    st = self_test(cfg.SEED)
    assert all(v for k, v in st.items() if k.endswith("_ok")), st

    # Candidates and the leakage test use separate streams; exp04 is read for a check
    # rng: the random candidates in universe and step order, then the noise column of univariate()
    rng = np.random.default_rng(cfg.DATASET_SEED)
    check_rng = np.random.default_rng([cfg.DATASET_SEED, 1])   # leakage test: its own stream
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    wf_best = wf[wf.basket == "best"].set_index(["universe", "step"])
    path = cfg.RESULTS / "exp08_dataset.parquet"
    unis = universes()
    # One universe and one step, drawn at random, get the no-leakage test
    leak_u = int(check_rng.integers(len(unis)))
    writer, sizes, diffs, leak = None, {}, [], None

    # Each universe and step: candidates, features, labels, appended to one parquet file
    for ui, (family, name, px) in enumerate(unis):
        X, cols = px.values, np.array(px.columns)
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))
        leak_s = int(check_rng.integers(1, len(starts) + 1)) if ui == leak_u else None
        t_u = time.perf_counter()
        for s, t in enumerate(starts, 1):
            df, sup, nu_all = step_frame(X, t, subsets, rng)
            date = str(px.index[t].date())
            # S&P 500: the best by nu must reproduce exp04's basket, nu and trade labels
            if family == "spx":
                # exp04's universe number from the name "spx<u>"
                b = wf_best.loc[(int(name[3:]), s)]
                best = int(np.nanargmin(nu_all))
                assert b.oos_start == date, (name, s)
                assert " ".join(map(str, subsets[best])) == b.assets, (name, s)
                assert np.isclose(nu_all[best], b.nu, rtol=1e-9), (name, s)
                row = df.iloc[np.flatnonzero((sup == subsets[best]).all(axis=1))[0]]
                diffs.append((abs(row.oos_sharpe - b.oos_sharpe), abs(row.oos_net_return - b.oos_net_return)))
            # Leakage test on up to 500 candidates of the chosen step
            if s == leak_s:
                pick = check_rng.choice(len(sup), min(500, len(sup)), replace=False)
                leak = (name, s, date, no_leakage(X, t, sup[pick], check_rng))
                assert leak[-1], f"features at {name} step {s} change with the future"
            # Identifier columns first, then this step's rows go to the parquet file
            df.insert(0, "names", [" | ".join(r) for r in cols[sup]])
            df.insert(0, "assets", [" ".join(map(str, r)) for r in sup])
            df.insert(0, "decision_date", date)
            df.insert(0, "step", s)
            df.insert(0, "universe", name)
            df.insert(0, "family", family)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
            sizes[family] = sizes.get(family, 0) + len(df)
        print(f"  {name:<10} {X.shape[1]:2d} assets, {len(subsets):6d} supports, {len(starts)} steps, "
              f"{len(df)} candidates at the last step, {time.perf_counter() - t_u:.0f} s", flush=True)
    writer.close()

    # Report the exp04 reproduction (must agree to 1e-8) and the leakage test
    d = np.array(diffs)
    print(f"\nrows: {sizes}; parquet {path.stat().st_size / 2**20:.1f} MB")
    print(f"exp04 check over {len(d)} steps: max |Sharpe diff| {d[:, 0].max():.2e}, "
          f"max |net return diff| {d[:, 1].max():.2e}")
    assert d.max() < 1e-8, "best by nu does not reproduce exp04"
    print(f"no-leakage test at {leak[0]} step {leak[1]} ({leak[2]}): passed")

    # Univariate check: Spearman of each feature with phi2 and Sharpe out of sample
    uni = univariate(path, rng)
    uni.to_csv(cfg.RESULTS / "exp08_univariate.csv", index=False)
    pd.set_option("display.width", 160)
    for label in ("oos_phi2", "oos_sharpe"):
        for fam in ("spx", "sector"):
            t = uni[(uni.label == label) & (uni.family == fam)].copy()
            t = t.reindex(t["median"].abs().sort_values(ascending=False).index)
            print(f"\n{label}, {fam}: Spearman per step, median [25%, 75%], share of steps with the median's sign")
            print(t[["feature", "median", "q25", "q75", "same_sign", "steps"]].to_string(
                index=False, float_format=lambda x: f"{x:+.3f}"))

    # LaTeX macros: nu's median Spearman and the strongest feature, per label and family
    numbers = Numbers()
    for label, tag in (("oos_phi2", "phi"), ("oos_sharpe", "sharpe")):
        for fam in ("spx", "sector"):
            t = uni[(uni.label == label) & (uni.family == fam)]
            numbers.set(f"dataset_nu_{tag}_{fam}", t.set_index("feature").loc["nu", "median"], 3)
            feats = t[t.feature != "noise"]
            top = feats.loc[feats["median"].abs().idxmax()]
            numbers.set(f"dataset_best_{tag}_{fam}_name", top.feature.replace("_", r"\_"))
            numbers.set(f"dataset_best_{tag}_{fam}_spearman", top["median"], 3)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
