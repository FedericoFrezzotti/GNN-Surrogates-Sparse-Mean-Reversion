"""The non-anticipation check of exp08's features, at the level of the pipeline, with a positive control.

Added on 2026-10-26. features.no_leakage, run inside exp08, compares candidate_features on X[:t] and on a copy whose
rows from t on are replaced: the two inputs are identical, so it checks only that the computation is deterministic.
This script checks what matters, without running exp08 again or writing its dataset:

    for 9 steps (two of exp04's S&P 500 universes and the first Euro Stoxx sector sheet; the second, the middle and the
    last decision date of each), exp08's step_frame on the true prices and on prices whose rows t, t+1, ... are
    replaced by an unrelated random walk from the last past price, with the same rng:
      - the same candidates, and all the features identical (exact equality, NaN equal to NaN);
      - the labels different (they are computed on the days from t on, so they must change);
    positive control: the same comparison with a deliberate one-day leak, candidate_features(X[:t + 1]), must find a
    difference.

Outputs: results/check_leakage_exp08_log.txt; macros with the prefix Leakcheck (letters only).
"""
import sys, pathlib, importlib.util
from itertools import combinations
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

import config as cfg
from src.features import candidate_features, FEATURES, no_leakage
from src.reporting import Numbers


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP08 = _load("exp08_dataset")               # universes, step_frame
SEED_FUTURE, SEED_STEP, SEED_NOLEAK = 1, 7, 3     # the replaced future, step_frame's draws (the same in both runs), no_leakage
N_LEAK = 500                                  # candidates of the positive control (as exp08's no_leakage call)

_LOG = []


def log(*a):
    """Print and keep a line for the log file."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _LOG.append(s)


def check_step(X, t, subsets):
    """One decision date t of a universe X (log prices, days x assets): the pipeline on the true prices and on prices
    with the future replaced, and the deliberate one-day leak. Returns a dict of booleans."""
    X2 = np.array(X, float)
    r = np.random.default_rng(SEED_FUTURE)
    # the future (rows t onward) replaced by an unrelated random walk from the last past price
    X2[t:] = X2[t - 1] + np.cumsum(r.normal(0, 0.05, X2[t:].shape), axis=0)
    d1, s1, _ = EXP08.step_frame(X, t, subsets, np.random.default_rng(SEED_STEP))
    d2, s2, _ = EXP08.step_frame(X2, t, subsets, np.random.default_rng(SEED_STEP))
    same_cand = bool(np.array_equal(s1, s2))
    same_feat = bool(same_cand and all(np.array_equal(d1[k].to_numpy(), d2[k].to_numpy(), equal_nan=True) for k in FEATURES))
    labels_differ = not np.array_equal(d1.oos_phi2.to_numpy(), d2.oos_phi2.to_numpy(), equal_nan=True)
    # positive control: one day of the future given to the features must show up
    f1, _ = candidate_features(X[:t + 1], s1[:N_LEAK])
    f2, _ = candidate_features(X2[:t + 1], s1[:N_LEAK])
    leak_found = not all(np.array_equal(f1[k], f2[k], equal_nan=True) for k in FEATURES)
    return dict(same_candidates=same_cand, features_identical=same_feat, labels_differ=bool(labels_differ),
                leak_found=bool(leak_found), no_leakage=no_leakage(X, t, s1[:N_LEAK], np.random.default_rng(SEED_NOLEAK)))


def main():
    """The 9 steps, the log and the macros."""
    unis = EXP08.universes()
    rows = []
    log(f"exp08's features against a replaced future: {len(FEATURES)} features, exact equality")
    for family, name, px in [unis[0], unis[3], unis[cfg.WF_UNIVERSES]]:     # spx1, spx4, the first sector sheet
        X = px.values
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        starts = list(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT))     # exp08's decision dates
        for t in (starts[1], starts[len(starts) // 2], starts[-1]):
            r = check_step(X, t, subsets)
            rows.append(r)
            log(f"{name:<12} t={t:5d} ({px.index[t].date()}): candidates same {r['same_candidates']}, {len(FEATURES)} features "
                f"identical {r['features_identical']}, labels differ {r['labels_differ']}; one-day leak found {r['leak_found']}; "
                f"features.no_leakage {r['no_leakage']}")
    n = len(rows)
    count = lambda k: sum(r[k] for r in rows)
    ok = all(r["same_candidates"] and r["features_identical"] and r["labels_differ"] and r["leak_found"] for r in rows)
    log(f"steps checked {n}: candidates the same in {count('same_candidates')}, features identical in "
        f"{count('features_identical')}, labels different in {count('labels_differ')}, deliberate leak found in "
        f"{count('leak_found')} -> {'passed' if ok else 'FAILED'}")
    (cfg.RESULTS / "check_leakage_exp08_log.txt").write_text("\n".join(_LOG) + "\n", encoding="utf-8")
    (Numbers()
     .set("leakcheck_steps", n, 0)
     .set("leakcheck_features", len(FEATURES), 0)
     .set("leakcheck_candidates_same", count("same_candidates"), 0)
     .set("leakcheck_features_identical", count("features_identical"), 0)
     .set("leakcheck_labels_differ", count("labels_differ"), 0)
     .set("leakcheck_leaks_found", count("leak_found"), 0)
     .set("leakcheck_passed", "yes" if ok else "no")
     .write())
    assert ok, "exp08's features change with the future, or the deliberate leak was not found"


if __name__ == "__main__":
    main()
