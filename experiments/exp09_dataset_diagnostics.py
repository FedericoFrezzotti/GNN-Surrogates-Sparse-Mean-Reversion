"""Diagnostics of the surrogate dataset (exp08), and a pure-noise family.

(a) An honest null for the univariate check. exp08's Gaussian column was
    independent per candidate, but candidates of a step share assets, so the
    effective sample is far smaller. Here the noise is drawn per asset and
    averaged over the K assets of each support, DIAG_NULL_REPS times; the null
    distribution of the two summaries (median over steps of the per-step
    Spearman, share of steps with the median's sign) gives the bar a feature
    must clear.
(b) Reliability of the labels: DIAG_RELIABILITY_N random candidates per step,
    out-of-sample window split in two halves, phi2 and Sharpe of the frozen
    rule on each half (the second half warms up on the end of the first);
    Spearman between halves, full-length reliability by Spearman-Brown, and
    the ceiling sqrt(r_full) on what any predictor can reach.
(c) The noise family: exp08's machinery (its universes, candidates, features
    and labels) on DIAG_NOISE_UNIVERSES universes of N_ASSETS independent
    random walks, same length and same steps as the data. Written to a
    separate parquet; exp08's is not touched.

Only non-"top" candidates enter (a) and (b), as in exp08's univariate check.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

import config as cfg
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows
from src.simulate import random_walks
from src.backtest import run
from src.reporting import Numbers


def _exp08():
    """exp08's machinery (universes, step_frame, sharpe), loaded from its file."""
    path = pathlib.Path(__file__).with_name("exp08_dataset.py")
    spec = importlib.util.spec_from_file_location("exp08_dataset", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP08 = _exp08()
LABELS = ("oos_phi2", "oos_sharpe")
TAG = {"oos_phi2": "phi", "oos_sharpe": "sharpe"}
# Split of the T_OUT out-of-sample days: half 1 = the first HALF days, half 2 = the rest
HALF = cfg.T_OUT // 2
DATA = cfg.RESULTS / "exp08_dataset.parquet"


# exp08 rows of one family without the "top" candidates: (frame, supports array)
def read_rows(family):
    """exp08's rows of `family` ("spx" or "sector") without the "top" candidates, and their (m, K) supports."""
    cols = ["universe", "step", "decision_date", "assets", "origin", "nu", *LABELS]
    df = pq.read_table(DATA, columns=cols, filters=[("family", "=", family)]).to_pandas()
    df = df[df.origin != "top"].reset_index(drop=True)
    sup = np.array(df.assets.str.split(" ", expand=True).astype(np.int64))
    return df, sup


def rank_corr(F, y):
    """Spearman of every row of F (reps, m) with y (m,)."""
    rF = rankdata(F, axis=1)
    ry = rankdata(y)
    rF -= rF.mean(axis=1, keepdims=True)
    ry -= ry.mean()
    return (rF @ ry) / (np.linalg.norm(rF, axis=1) * np.linalg.norm(ry))


def null_draws(df, sup, n_assets, rng):
    """Per label, the per-step Spearman of the asset-level noise feature:
    array (reps, steps)."""
    out = {l: [] for l in LABELS}
    for (u, s), idx in df.groupby(["universe", "step"], sort=True).indices.items():
        # Noise drawn per asset and averaged over each support: shared assets share noise
        Z = rng.normal(size=(cfg.DIAG_NULL_REPS, n_assets[u]))
        F = Z[:, sup[idx]].mean(axis=2)
        for l in LABELS:
            y = df[l].to_numpy()[idx]
            ok = np.isfinite(y)
            out[l].append(rank_corr(F[:, ok], y[ok]))
    return {l: np.array(v).T for l, v in out.items()}


def summaries(rho):
    """Median over steps and share of steps with the median's sign, per row."""
    med = np.median(rho, axis=1)
    return med, (np.sign(rho) == np.sign(med)[:, None]).mean(axis=1)


def reliability(df, sup, unis, rng):
    """Split-half Spearman of phi2 and Sharpe, one record per step."""
    recs = []
    for (u, s), idx in df.groupby(["universe", "step"], sort=True).indices.items():
        px = unis[u]
        # Decision day of step s, as in exp04 and exp08: t = T_IN + (s - 1) T_OUT
        X, t = px.values, cfg.T_IN + (s - 1) * cfg.T_OUT
        assert str(px.index[t].date()) == df.decision_date.iloc[idx[0]], (u, s)
        # Random subsample of the step's candidates; nu recomputed, checked against exp08
        pick = idx[rng.choice(len(idx), min(cfg.DIAG_RELIABILITY_N, len(idx)), replace=False)]
        S_in, O = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
        nu, W = support_nu(fit_var1(S_in), covariance(S_in), sup[pick])
        assert np.allclose(nu, df.nu.to_numpy()[pick], rtol=1e-10), (u, s)
        # phi2 and Sharpe per half, in-sample weights; half 2's z warms up on half 1
        # (run() takes the last Z_LOOKBACK rows of its first argument as warm-up)
        p1, p2 = phi2_rows(basket(O[:HALF], sup[pick], W)), phi2_rows(basket(O[HALF:], sup[pick], W))
        sh = np.array([(EXP08.sharpe(run(S_in, O[:HALF], c, w)["daily_net_pnl"]),
                        EXP08.sharpe(run(O[:HALF], O[HALF:], c, w)["daily_net_pnl"]))
                       for c, w in zip(sup[pick], W)])
        rec = dict(universe=u, step=s)
        for name, a, b in (("phi", p1, p2), ("sharpe", sh[:, 0], sh[:, 1])):
            ok = np.isfinite(a) & np.isfinite(b)
            rec[f"r_{name}"] = spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan
            rec[f"n_{name}"] = int(ok.sum())
        recs.append(rec)
    return pd.DataFrame(recs)


def noise_family(path, dates, rng_walks, rng_cands):
    """exp08's dataset on universes of independent random walks."""
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    names = np.array([f"rw{i}" for i in range(cfg.N_ASSETS)])
    starts = list(range(cfg.T_IN, len(dates) - cfg.T_OUT + 1, cfg.T_OUT))
    writer, rows = None, 0
    for u in range(1, cfg.DIAG_NOISE_UNIVERSES + 1):
        # A fresh random-walk universe through exp08's step_frame, same steps as the data
        X = random_walks(len(dates), cfg.N_ASSETS, rng_walks)
        for s, t in enumerate(starts, 1):
            df, sup, _ = EXP08.step_frame(X, t, subsets, rng_cands)
            # Same columns as exp08's parquet
            df.insert(0, "names", [" | ".join(r) for r in names[sup]])
            df.insert(0, "assets", [" ".join(map(str, r)) for r in sup])
            df.insert(0, "decision_date", str(dates[t].date()))
            df.insert(0, "step", s)
            df.insert(0, "universe", f"noise{u}")
            df.insert(0, "family", "noise")
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema)
            writer.write_table(table)
            rows += len(df)
        print(f"  noise{u}: {len(starts)} steps", flush=True)
    writer.close()
    return rows


def main():
    """Parts (a), (b) and (c) of the module docstring, for the spx and sector families of exp08.

    Needs results/exp08_dataset.parquet and results/exp08_univariate.csv. Writes
    results/exp09_univariate_null.csv (exp08's univariate table with the null's 95th percentiles and
    a pass flag), results/exp09_reliability.csv (one row per family, universe and step),
    results/exp09_noise_dataset.parquet and the diag_* macros.
    """
    t_start = time.perf_counter()
    # Four independent streams: null draws, reliability sample, walks, noise candidates
    seeds = np.random.SeedSequence(cfg.DIAG_SEED).spawn(4)
    rng_null, rng_rel, rng_walks, rng_cands = (np.random.default_rng(s) for s in seeds)
    # exp08's universes, and its univariate results to be judged against the null
    unis = {name: px for _, name, px in EXP08.universes()}
    n_assets = {name: px.shape[1] for name, px in unis.items()}
    uni = pd.read_csv(cfg.RESULTS / "exp08_univariate.csv")
    numbers = Numbers()
    tables, rel_all = [], []

    for family in ("spx", "sector"):
        t_f = time.perf_counter()
        df, sup = read_rows(family)
        # (a) Pass if |median| and same-sign share both beat the null's 95th percentiles
        rho = null_draws(df, sup, n_assets, rng_null)
        for l in LABELS:
            med, share = summaries(rho[l])
            q_med, q_share = np.percentile(np.abs(med), 95), np.percentile(share, 95)
            t = uni[(uni.family == family) & (uni.label == l)].copy()
            t["null_p95_abs_median"], t["null_p95_same_sign"] = q_med, q_share
            t["passes"] = (t["median"].abs() > q_med) & (t.same_sign > q_share)
            tables.append(t)
            numbers.set(f"diag_null_median_{family}_{TAG[l]}", q_med, 3)
            numbers.set(f"diag_null_share_{family}_{TAG[l]}", 100 * q_share, 0)
            numbers.set(f"diag_passing_{family}_{TAG[l]}", int(t[t.feature != "noise"].passes.sum()), 0)
        print(f"  {family}: null done ({time.perf_counter() - t_f:.0f} s)", flush=True)
        t_f = time.perf_counter()
        # (b) Split-half reliability, Spearman-Brown to full length, ceiling sqrt(r_full)
        rel = reliability(df, sup, unis, rng_rel)
        rel.insert(0, "family", family)
        rel_all.append(rel)
        for name in ("phi", "sharpe"):
            r = rel[f"r_{name}"].median()
            r_full = 2 * r / (1 + r)
            numbers.set(f"diag_half_{family}_{name}", r, 3)
            numbers.set(f"diag_full_{family}_{name}", r_full, 3)
            numbers.set(f"diag_ceiling_{family}_{name}", np.sqrt(r_full) if r_full > 0 else 0.0, 3)
        print(f"  {family}: reliability done ({time.perf_counter() - t_f:.0f} s)", flush=True)

    # Save both diagnostics, then print them
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(cfg.RESULTS / "exp09_univariate_null.csv", index=False)
    rel = pd.concat(rel_all, ignore_index=True)
    rel.to_csv(cfg.RESULTS / "exp09_reliability.csv", index=False)

    for (family, l), t in table.groupby(["family", "label"], sort=False):
        t = t.reindex(t["median"].abs().sort_values(ascending=False).index)
        print(f"\n{l}, {family}: null 95th pct |median| {t.null_p95_abs_median.iloc[0]:.3f}, "
              f"same sign {t.null_p95_same_sign.iloc[0]:.3f}")
        print(t[["feature", "median", "q25", "q75", "same_sign", "passes"]].to_string(
            index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\nsplit-half reliability (median over steps), full length by Spearman-Brown, ceiling")
    for family, g in rel.groupby("family", sort=False):
        for name in ("phi", "sharpe"):
            r = g[f"r_{name}"].median()
            r_full = 2 * r / (1 + r)
            print(f"  {family:<6} {name:<6} half {r:+.3f} [{g[f'r_{name}'].quantile(.25):+.3f}, "
                  f"{g[f'r_{name}'].quantile(.75):+.3f}]  full {r_full:+.3f}  "
                  f"ceiling {np.sqrt(r_full) if r_full > 0 else 0:.3f}  "
                  f"(valid pairs per step: median {g[f'n_{name}'].median():.0f})")

    # (c) Noise family: exp08's dataset on random walks with the data's dates
    t_n = time.perf_counter()
    # The dates of exp08's first universe, spx1: the whole S&P 500 panel
    dates = next(iter(unis.values())).index
    rows = noise_family(cfg.RESULTS / "exp09_noise_dataset.parquet", dates, rng_walks, rng_cands)
    print(f"\nnoise family: {rows} rows, {time.perf_counter() - t_n:.0f} s")
    numbers.write()
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
