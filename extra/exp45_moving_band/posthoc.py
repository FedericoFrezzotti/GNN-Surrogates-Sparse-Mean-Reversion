"""exp45 (extra, post-thesis): two POST-HOC DESCRIPTIVE checks, NOT PREREGISTERED (written 2026-11-19, after the
preregistered run of exp45_moving_band.py, commit ec703ad). They use files already written; no basket is searched,
exp45_moving_band.py and the results of the run are only read.

1. results/posthoc_diff.csv, from results/book_daily.parquet: for each of the 10 variants and three periods (all,
   2007-2016, 2017-2025), the mean daily return of the found book minus that of the overall random book, with the
   Newey-West standard error, t and p at 21 lags (newey_west of the main test, loaded from exp45_moving_band.py),
   and the daily correlation between the two books.
2. results/posthoc_vr_reference.csv: reference values of VR(5), VR(10), VR(20) from src.features.variance_ratio,
   called as in evaluate (a path of 125 values, days 0-124), on 100,000 random walks: Gaussian in arithmetic levels,
   and geometric with daily volatility 1.5% starting at 100 (zero drift of the log price), with the same
   innovations. Seed: SeedSequence(45).spawn(1)[0], i.e. the first child of default_rng(45) (= default_rng(45).spawn(1)
   [0]), never used by the run (the run uses numbers drawn from that stream and children of the simulation seed).

    python -I -B extra/exp45_moving_band/posthoc.py
"""
import sys
sys.dont_write_bytecode = True                         # no __pycache__ in experiments/, src/ or the root

import pathlib, hashlib, importlib.util, statistics, datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.features import variance_ratio

_spec = importlib.util.spec_from_file_location("exp45_moving_band", HERE / "exp45_moving_band.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)                            # constants and functions only: main() is not called
assert E.variance_ratio is variance_ratio

RES = HERE / "results"
NOTE = "post hoc, descriptive, NOT preregistered (posthoc.py, 2026-11-19)"
BOOK_MD5 = "782fed6ff8245e07e2de8c32f33474e2"           # results/book_daily.parquet as logged by the run
N_PATHS, VOL, START = 100_000, 0.015, 100.0
N_LITERAL = 1_000                                      # paths on which the thesis function is checked literally
FEDE = {5: 0.95, 10: 0.89, 20: 0.75}                   # Fede's medians, standard formula (approximate)


def md5(path):
    """md5 of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def diff_table():
    """Found minus random book, every variant and period; the main row must reproduce tests.csv."""
    src = RES / "book_daily.parquet"
    h = md5(src)
    assert h == BOOK_MD5, f"book_daily.parquet changed: {h}"
    bd = pd.read_parquet(src)
    years = bd.index.year
    periods = {"all": np.ones(len(bd), bool), "2007-2016": years < E.SPLIT_YEAR, "2017-2025": years >= E.SPLIT_YEAR}
    rows = []
    for tag, tim, bp, fee in E.VARIANTS:
        f, r = bd[f"{tag}|found"].to_numpy(), bd[f"{tag}|random"].to_numpy()
        assert np.isfinite(f).all() and np.isfinite(r).all(), tag
        for per, m in periods.items():
            mean, se, t, p = E.newey_west(f[m] - r[m])
            rows.append(dict(note=NOTE, variant=tag, main=tag == E.MAIN, timing=tim, cost_bp=bp, borrow_fee=fee,
                             period=per, first_day=str(bd.index[m][0].date()), last_day=str(bd.index[m][-1].date()),
                             days=int(m.sum()), mean_found=float(f[m].mean()), mean_random=float(r[m].mean()),
                             mean_diff=mean, se=se, t=t, p=p, nw_lags=E.NW_LAGS,
                             corr_found_random=float(np.corrcoef(f[m], r[m])[0, 1]),
                             source=f"results/book_daily.parquet md5 {h}"))
    out = pd.DataFrame(rows)
    main = out[out.main & (out.period == "all")].iloc[0]
    ref = pd.read_csv(RES / "tests.csv").iloc[0]
    for a, b in (("mean_diff", "mean_diff"), ("se", "se"), ("t", "t"), ("p", "value"), ("days", "days")):
        assert np.isclose(main[a], ref[b], rtol=1e-9, atol=0), (a, main[a], ref[b])
    print(f"main row reproduces tests.csv: mean {main.mean_diff:.4g}, se {main.se:.4g}, t {main.t:.4g}, "
          f"p {main.p:.4g}, days {main.days}")
    out.to_csv(RES / "posthoc_diff.csv", index=False)
    return out


def vr_literal(x, q):
    """The standard formula written out: variance of the overlapping q-day changes over q times the variance of the
    daily changes (sample variances, n - 1)."""
    dq = [x[t] - x[t - q] for t in range(q, len(x))]
    d1 = [x[t] - x[t - 1] for t in range(1, len(x))]
    return statistics.variance(dq) / (q * statistics.variance(d1))


def vr_reference():
    """Median and 5th-95th percentiles of VR(q) on 100,000 random walks of 125 values, two cases."""
    ss = np.random.SeedSequence(E.SEED).spawn(1)[0]
    assert ss.entropy == E.SEED and ss.spawn_key == (0,)
    seed = f"SeedSequence({E.SEED}).spawn(1)[0] (entropy {E.SEED}, spawn_key (0,)): first child of default_rng(45)"
    eps = np.random.default_rng(ss).standard_normal((N_PATHS, E.PERSIST_DAYS - 1))
    zero = np.zeros((N_PATHS, 1))
    cases = {"Gaussian, arithmetic levels (N(0,1) increments)": np.hstack([zero, np.cumsum(eps, axis=1)]),
             f"geometric, daily volatility {VOL:.1%}, start {START:g}, zero log drift":
                 START * np.exp(np.hstack([zero, np.cumsum(VOL * eps, axis=1)]))}
    summ = pd.read_csv(RES / "summary.csv")
    rows = []
    for case, B in cases.items():
        assert B.shape == (N_PATHS, E.PERSIST_DAYS)
        for q in (5, 10, 20):
            vr = variance_ratio(B, q)
            as_eval = np.array([variance_ratio(B[i][None, :], q)[0] for i in range(N_LITERAL)])
            literal = np.array([vr_literal(B[i].tolist(), q) for i in range(N_LITERAL)])
            obs = {b: float(summ[(summ.block == "persistence") & (summ.config == b) &
                                 (summ.measure == f"median oos_vr{q} (days 0-124)")].value.iloc[0])
                   for b in ("found", "random")}
            rows.append(dict(note=NOTE, case=case, q=q, paths=N_PATHS, values_per_path=E.PERSIST_DAYS, seed=seed,
                             median=float(np.median(vr)), p05=float(np.quantile(vr, 0.05)),
                             p95=float(np.quantile(vr, 0.95)), mean=float(vr.mean()),
                             fede_median_standard_formula=FEDE[q], median_minus_fede=float(np.median(vr)) - FEDE[q],
                             max_abs_batch_vs_evaluate_call=float(np.abs(vr[:N_LITERAL] - as_eval).max()),
                             max_abs_vs_literal_formula=float(np.abs(vr[:N_LITERAL] - literal).max()),
                             paths_checked_literally=N_LITERAL,
                             exp45_found_median_oos=obs["found"], exp45_random_median_oos=obs["random"]))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "posthoc_vr_reference.csv", index=False)
    return out


def main():
    print(f"exp45 posthoc.py  {datetime.datetime.now().isoformat(timespec='seconds')}  ({NOTE})")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    d = diff_table()
    print(d.drop(columns=["note", "source", "first_day", "last_day", "nw_lags"]).to_string(
        index=False, float_format=lambda x: f"{x:.4g}"))
    v = vr_reference()
    print(v.drop(columns=["note", "seed"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for f in ("posthoc_diff.csv", "posthoc_vr_reference.csv"):
        print(f"md5 results/{f}: {md5(RES / f)}")


if __name__ == "__main__":
    main()
