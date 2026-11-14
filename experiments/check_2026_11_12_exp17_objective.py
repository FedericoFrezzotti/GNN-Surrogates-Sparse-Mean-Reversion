"""Read-only check of 2026-11-12: which objective did exp17's LightGBM on the truth use?

exp17 fits lgbm_truth with objective "lambdarank" (relevance 1 for the planted
support, 0 otherwise) and refits it as "binary" only if the lambdarank scores
are constant inside more than half of the test queries. The choice is printed,
not saved, so it is reconstructed here: on each persistence level, with exp17's
own data (results/exp17_sim_dataset.parquet) and functions, both objectives are
fitted, the flat share is recomputed, and the per-query rank of the planted
support under each objective is compared with the rank saved for lgbm_truth in
results/exp17_sim_surrogate.csv (the reported run). The objective whose ranks
reproduce the saved ones is the one of the reported run.

Nothing is changed: exp17 is imported as a module (its main does not run), no
macro and no figure is written. The only output is
results/check_2026-11-12_exp17_objective.csv.
"""
import sys, pathlib, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config as cfg

OUT = cfg.RESULTS / "check_2026-11-12_exp17_objective.csv"


def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP17 = _load("exp17_sim_surrogate")


def main():
    assert not OUT.exists(), f"{OUT} exists: this check writes only new files"
    saved = pd.read_csv(cfg.RESULTS / "exp17_sim_surrogate.csv", dtype={"level": str})
    saved = saved[saved.model == "lgbm_truth"].set_index(["level", "universe", "step"])["rank"]
    rows = []
    for L in cfg.SIMSUR_LEVELS:
        lvl = EXP17.level_name(L)
        # Same rows, order and test filter as exp17.evaluate
        D = pq.read_table(EXP17.DATA, filters=[("level", "=", lvl)]).to_pandas()
        tr = D[D.split == "train"].sort_values(["universe", "step"], kind="stable").reset_index(drop=True)
        te = D[(D.split == "test") & (D.step >= 2)]
        keys = (tr.universe * 1000 + tr.step).to_numpy()
        Xtr = tr[EXP17.PRED].to_numpy(np.float32)
        planted = tr.is_planted.to_numpy()
        groups = list(te.groupby(["universe", "step"], sort=True))
        out = dict(level=lvl, test_queries=len(groups))
        for obj in ("lambdarank", "binary"):
            m = EXP17.fit_lgbm_truth(Xtr, planted, keys, obj)
            sc = [m.predict(g[EXP17.PRED].to_numpy(np.float32)) for _, g in groups]
            ranks = pd.Series([EXP17.query_metrics(s, g)["rank"] for s, (_, g) in zip(sc, groups)],
                              index=pd.MultiIndex.from_tuples([(lvl, u, s) for (u, s), _ in groups]))
            ref = saved.reindex(ranks.index)
            out[f"{obj}_flat_share"] = float(np.mean([np.ptp(s) == 0 for s in sc]))
            out[f"{obj}_median_rank"] = ranks.median()
            out[f"{obj}_top1_share"] = float(np.mean(ranks == 1))
            out[f"{obj}_ranks_equal_saved"] = int((ranks.to_numpy() == ref.to_numpy()).sum())
            out[f"{obj}_max_abs_rank_diff"] = float(np.nanmax(np.abs(ranks.to_numpy() - ref.to_numpy())))
            print(f"level {lvl:>4}, {obj:<10}: flat in {100 * out[f'{obj}_flat_share']:.0f}% of the test queries, "
                  f"median rank {out[f'{obj}_median_rank']:.1f}, ranks equal to the saved ones in "
                  f"{out[f'{obj}_ranks_equal_saved']} of {len(groups)} queries", flush=True)
        out["saved_median_rank"] = saved.loc[lvl].median()
        out["exp17_rule_picks"] = "binary" if out["lambdarank_flat_share"] > 0.5 else "lambdarank"
        rows.append(out)
    R = pd.DataFrame(rows)
    R.to_csv(OUT, index=False)
    print(R.to_string(index=False))
    print(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
