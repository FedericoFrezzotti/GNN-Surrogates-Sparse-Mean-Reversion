# Lancio: python cv_lightgbm.py [--quick] [--data FILE.parquet | CARTELLA di build_XY.py --all] [--out CARTELLA]; senza --quick spx e sector, phi e sharpe, passi di prova 11-41; con --quick spx, phi, passi 11-13.
# Richiede numpy, pandas, scipy, lightgbm, pyarrow; legge data/exp08_dataset.parquet (o ../results/), verifica con ../results/exp10_baselines.csv se presente.
import argparse
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, spearmanr

# parametri (config.py)
HERE = Path(__file__).resolve().parent
PARQUET_NAME = "exp08_dataset.parquet"
DATA = HERE / "data" / PARQUET_NAME if (HERE / "data" / PARQUET_NAME).exists() else HERE.parent / "results" / PARQUET_NAME
EXP10 = HERE.parent / "results" / "exp10_baselines.csv"
SEED = 73
DIAG_SEED = SEED + 9
BASE_FIRST_TEST_STEP = 11
LGBM_PARAMS = dict(
    objective="lambdarank", num_leaves=31, learning_rate=0.05, min_child_samples=500,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=DIAG_SEED,
    deterministic=True, force_col_wise=True, verbose=-1,
)
LGBM_ROUNDS = 300
FEATURES = (
    "nu", "phi2_is", "half_life_is", "df_t", "vr5", "vr20", "basket_vol",
    "w_conc", "net_exposure", "cond_gamma",
    "corr_mean", "corr_min", "corr_max", "pcorr_mean", "pcorr_min", "pcorr_max",
    "coint_mean", "coint_min", "coint_max",
    "node_vol_mean", "node_vol_std", "node_beta_mean", "node_beta_std",
    "node_avg_corr_mean", "node_avg_corr_std",
    "prev_nu", "prev_oos_phi2",
)
PREDICTORS = [f for f in FEATURES if f != "half_life_is"]
OBJECTIVES = {"phi": ("oos_phi2", -1.0), "sharpe": ("oos_sharpe", 1.0)}
FAMILIES = ("spx", "sector")
MODELS = ("lgbm", "nu", "random")


# a. lettura di X e y (parquet di exp08 o uscita di build_XY.py --all)
def read_dataset(path, families):
    labels = [label for label, _ in OBJECTIVES.values()]
    if path.is_dir():
        ext = "csv.gz" if (path / "X.csv.gz").exists() else "csv"
        rd = dict(float_precision="round_trip", keep_default_na=False, na_values=[""])
        X = pd.read_csv(path / f"X.{ext}", usecols=["family", "universe", "step", "origin", *PREDICTORS], **rd)
        y = pd.read_csv(path / f"y.{ext}", usecols=labels, **rd)
        both = pd.concat([X, y], axis=1)
        return {fam: both[both.family == fam].drop(columns="family").reset_index(drop=True) for fam in families}
    cols = ["universe", "step", "origin", *PREDICTORS, *labels]
    return {fam: pq.read_table(path, columns=cols, filters=[("family", "=", fam)]).to_pandas() for fam in families}


def prepare(df):
    df = df.sort_values(["step", "universe"], kind="stable").reset_index(drop=True)
    df[PREDICTORS] = df[PREDICTORS].astype(np.float32)
    df["drawn"] = df.origin != "top"
    return df


# b. rilevanza: quintile dell'etichetta dentro la query
def blocks(keys):
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return np.diff(np.concatenate([[0], change, [len(keys)]]))


def quintiles(y, sizes):
    out, start = np.empty(len(y), np.int32), 0
    for n in sizes:
        r = rankdata(y[start:start + n])
        out[start:start + n] = np.minimum(((r - 1) * 5 / n).astype(np.int32), 4)
        start += n
    return out


# d. LightGBM LambdaRank con gli iperparametri fissi
def fit_lgbm(X, y, keys):
    sizes = blocks(keys)
    ds = lgb.Dataset(X, label=quintiles(y, sizes), group=sizes, feature_name=PREDICTORS)
    return lgb.train(LGBM_PARAMS, ds, num_boost_round=LGBM_ROUNDS)


# e. Spearman entro la query fra punteggio e etichetta realizzata, sui candidati estratti
def query_spearman(score, g, label, sign):
    score = np.where(np.isfinite(score), score, -np.inf)
    d = g.drawn.to_numpy()
    y, s = sign * g[label].to_numpy()[d], score[d]
    ok = np.isfinite(y)
    return int(ok.sum()), spearmanr(s[ok], y[ok]).statistic


# c. walk-forward a finestra crescente, f. per famiglia e bersaglio
def run_family(df, family, rng, test_steps, targets):
    steps, keys = df.step.to_numpy(), (df.step.astype(str) + "|" + df.universe).to_numpy()
    X = df[PREDICTORS].to_numpy()
    rows = []
    for s in test_steps:
        t_s = time.perf_counter()
        n_tr = int(np.searchsorted(steps, s))
        te = np.flatnonzero(steps == s)
        test = df.iloc[te]
        for obj, (label, sign) in OBJECTIVES.items():
            random_scores = rng.random(len(te))
            if obj not in targets:
                continue
            y = sign * df[label].to_numpy()[:n_tr]
            ok = np.isfinite(y)
            booster = fit_lgbm(X[:n_tr][ok], y[ok], keys[:n_tr][ok])
            scores = {"lgbm": booster.predict(X[te]), "nu": -test.nu.to_numpy(np.float64), "random": random_scores}
            for u, idx in test.groupby("universe", sort=True).indices.items():
                g = test.iloc[idx]
                rec = dict(family=family, target=obj, universe=u, step=s)
                for model, sc in scores.items():
                    rec["n"], rec[f"spearman_{model}"] = query_spearman(sc[idx], g, label, sign)
                rows.append(rec)
        print(f"  {family} passo {s}: {n_tr} righe di addestramento, {len(te)} di prova, "
              f"{time.perf_counter() - t_s:.0f} s", flush=True)
    return rows


def summary(res):
    out = res.groupby(["family", "target"], sort=False).agg(
        queries=("step", "size"), **{f"median_{m}": (f"spearman_{m}", "median") for m in MODELS})
    return out.reset_index()


# verifica con le Spearman per query di exp10
def verify(res):
    ref = pd.read_csv(EXP10, float_precision="round_trip")
    ref = ref[ref.model.isin(MODELS)].pivot_table(index=["family", "objective", "universe", "step"],
                                                  columns="model", values="spearman", dropna=False)
    mine = res.set_index(["family", "target", "universe", "step"])
    ref = ref.reindex(mine.index)
    ok_all, worst = True, 0.0
    for m in MODELS:
        a, b = mine[f"spearman_{m}"].to_numpy(float), ref[m].to_numpy(float)
        nan_same = bool((np.isnan(a) == np.isnan(b)).all())
        diff = float(np.nanmax(np.abs(a - b))) if nan_same else np.inf
        worst = max(worst, diff)
        ok_all &= nan_same and diff <= 1e-10
        print(f"  {m:<6}: {len(a)} query, max |diff| con exp10 {diff:.1e}, NaN uguali {nan_same}")
    return ok_all, worst


# esecuzione
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args()
    t0 = time.perf_counter()
    families = FAMILIES[:1] if args.quick else FAMILIES
    targets = ("phi",) if args.quick else tuple(OBJECTIVES)
    data = read_dataset(args.data, families)
    print(f"dati letti: {args.data} ({sum(len(d) for d in data.values())} righe, "
          f"{time.perf_counter() - t0:.0f} s)", flush=True)
    rng = np.random.default_rng([DIAG_SEED, 10])
    rows = []
    for family in families:
        df = prepare(data[family])
        last = 13 if args.quick else int(df.step.max())
        rows += run_family(df, family, rng, range(BASE_FIRST_TEST_STEP, last + 1), targets)
    res = pd.DataFrame(rows)[["family", "target", "universe", "step", "n",
                              *(f"spearman_{m}" for m in MODELS)]]
    summ = summary(res)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "_quick" if args.quick else ""
    res.to_csv(args.out / f"cv_results{tag}.csv", index=False)
    summ.to_csv(args.out / f"cv_summary{tag}.csv", index=False)
    print(f"\nmediane della Spearman per query ({args.out / f'cv_summary{tag}.csv'}):")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    if EXP10.exists():
        print(f"\nverifica con {EXP10.name}:")
        ok, worst = verify(res)
        print(f"ESITO VERIFICA: {'OK' if ok else 'NON COINCIDE'}, max |diff| {worst:.1e}")
    else:
        print(f"\nverifica saltata: {EXP10} non trovato")
    print(f"tempo totale: {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
