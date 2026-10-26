"""Post hoc analyses of 2026-10-26: not preregistered, they change no preregistered outcome.

Plan in results/posthoc_2026-10-26.md, committed alone before this script was run. Nothing is trained or re-run: the
inputs are the series already saved by exp33, exp34 and exp40.

    A1  the CNN+Transformer against the OU rule, exp32's Ledoit-Wolf HAC test on the difference of the Sharpe ratios,
        per seed and on the mean of the 3 seeds' daily returns:
          exp34, 2017-2025: the network with costs (lambda = 0.2) against OU with its band (k = 20), timings (a) and (b),
                            net at 2 bp per side and gross (16 comparisons)
          exp33, 2010-2016: the network against OU, timing (b), gross (4); timing (a), exp33's R1, as a reference only
        Holm on the 20.
    A2  exp40's learned pre-selections L1 and L2 against C1-C4, for K = 10, 20 and the budgets 0.1-3 s: per window the
        mean regret over the seeds, paired Wilcoxon on the 20 test windows, Holm on the 64.

Outputs: results/posthoc_2026-10-26_a1.csv, _a2.csv, _log.txt; macros with the prefix Posthoc.
"""
import sys, pathlib, math, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
# As in exp38-40: on this machine torch fails to load once numpy's MKL has run, so it is imported first
import torch  # noqa: E402,F401

import numpy as np
import pandas as pd

import config as cfg
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module and return it."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP40 = _load("exp40_sparse_gmv")            # load (the cache), with_regret, the method and budget tags
EXP38 = EXP40.EXP38                          # holm, wilcox
EXP34 = _load("exp34_cost_aware")            # net, the configuration tags
EXP33 = EXP34.EXP33                          # perf, YEAR, SEED_TAGS
EXP32 = EXP33.EXP32                          # lw_sharpe_test

TAG = "posthoc_2026-10-26"
ALPHA = 0.05
YEAR = EXP33.YEAR
SEED_TAGS = (*EXP33.SEED_TAGS, "mean")
LEVELS = {"net": cfg.COST_RULE_BP, "gross": 0.0}  # bp per side: exp34's preregistered cost, and none
CLASSICAL = ("C1", "C2", "C3", "C4")

# every line logged, written to results/posthoc_2026-10-26_log.txt at the end of main()
_LOG = []


def log(*a):
    """Print the arguments as one line and keep it for the log file."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _LOG.append(s)


def lw(r_net, r_ou):
    """exp32's test, the difference annualised as in exp33 and exp34 (network minus OU)."""
    t = EXP32.lw_sharpe_test(r_net, r_ou)
    return dict(diff=t["diff"] * math.sqrt(YEAR), se=t["se"] * math.sqrt(YEAR), p=float(t["p"]))


# ---------------------------------------------------------------- A1
def a1():
    """A1: the CNN+Transformer against the OU rule, exp32's Ledoit-Wolf test on the difference of the annualised Sharpe
    ratios, per seed and on the mean of the 3 seeds' daily returns. Returns the table (the Holm family of 20 and the
    reference rows of exp33's timing (a)) and the values of the checks."""
    rows, ref_rows = [], []
    # exp34: the network with costs and OU with its band, as saved by exp34 (the chosen lambda and k)
    d34 = pd.read_parquet(cfg.RESULTS / "exp34_daily.parquet")
    lam = float(np.load(cfg.RESULTS / "exp34_weights.npz")["cnncost_lambda"])
    bands = pd.read_csv(cfg.RESULTS / "exp34_bands.csv")
    # OU's band k: the highest sharpe_net_two of exp34's bands (ties: the smaller k), as exp34 chose it on 2010-2016
    ou_k = bands[bands.rule == "ou"].sort_values(["sharpe_net_two", "k"], ascending=[False, True]).k.iloc[0]
    log(f"exp34: lambda of the network with costs {lam}, band of OU k = {ou_k:.0f} (both chosen on 2010-2016)")
    for tm in EXP33.TIMINGS:
        ou = d34[(d34.config == "ou") & (d34.timing == tm)].sort_values("date")
        assert len(ou) == 2235 and not ou.turnover.isna().any()
        # net: gross minus c bp per side times the turnover (exp34's net, no short cost); gross: c = 0
        for lev, c in LEVELS.items():
            r_ou = EXP34.net(ou, c)
            seeds = []
            for s in ("1", "2", "3"):
                g = d34[(d34.config == "cnncost") & (d34.timing == tm) & (d34.seed == s)].sort_values("date")
                assert np.array_equal(g.date.values, ou.date.values) and not g.turnover.isna().any()
                seeds.append(EXP34.net(g, c).to_numpy())
            for tag, r in zip(SEED_TAGS, [*seeds, np.mean(seeds, axis=0)]):
                rows.append(dict(study="exp34", period="2017-2025", timing=tm, level=lev, seed=tag,
                                 sharpe_net=EXP33.perf(r)["sharpe"], sharpe_ou=EXP33.perf(r_ou)["sharpe"],
                                 days=len(r), **lw(r, r_ou.to_numpy())))
    # exp33: timing (b) in the family, timing (a) (its R1) as a reference
    d33 = pd.read_parquet(cfg.RESULTS / "exp33_daily.parquet")
    for tm in EXP33.TIMINGS:
        r_ou = d33[(d33.model == "ou") & (d33.timing == tm)].sort_values("date")
        seeds = []
        for s in (1, 2, 3):
            g = d33[(d33.model == "cnn") & (d33.timing == tm) & (d33.seed == s)].sort_values("date")
            assert np.array_equal(g.date.values, r_ou.date.values)
            seeds.append(g.ret.to_numpy())
        for tag, r in zip(SEED_TAGS, [*seeds, np.mean(seeds, axis=0)]):
            row = dict(study="exp33", period="2010-2016", timing=tm, level="gross", seed=tag,
                       sharpe_net=EXP33.perf(r)["sharpe"], sharpe_ou=EXP33.perf(r_ou.ret)["sharpe"],
                       days=len(r), **lw(r, r_ou.ret.to_numpy()))
            (rows if tm == "delay" else ref_rows).append(row)
    # Holm on the 20 of the family; an outcome only at Holm p <= ALPHA, its side by the sign of the difference
    A = pd.DataFrame(rows)
    A["p_holm"] = EXP38.holm(A.p.to_numpy())
    A["family"] = "A1"
    A["outcome"] = np.where(A.p_holm > ALPHA, "not significant", np.where(A["diff"] > 0, "network beats OU", "OU beats network"))
    R = pd.DataFrame(ref_rows).assign(p_holm=np.nan, family="reference (exp33 R1, timing a)", outcome="")
    out = pd.concat([A, R], ignore_index=True)

    # checks: this code gives back exp33's Ledoit-Wolf values (timing a) and exp34's against the 20-day reversal
    r33 = pd.read_csv(cfg.RESULTS / "exp33_rules.csv")
    gap33 = max(abs(R[R.seed == t].iloc[0]["diff"] - r33[r33.item == f"cnn_seed{i + 1}_vs_ou"]["diff"].iloc[0])
                + abs(R[R.seed == t].iloc[0]["p"] - r33[r33.item == f"cnn_seed{i + 1}_vs_ou"]["p"].iloc[0])
                for i, t in enumerate(EXP33.SEED_TAGS))
    r34 = pd.read_csv(cfg.RESULTS / "exp34_rules.csv")
    rev = d34[(d34.config == "rev20") & (d34.timing == "paper")].sort_values("date")
    seeds = [EXP34.net(d34[(d34.config == "cnncost") & (d34.timing == "paper") & (d34.seed == s)].sort_values("date"),
                       cfg.COST_RULE_BP).to_numpy() for s in ("1", "2", "3")]
    gap34 = 0.0
    for tag, r in zip(SEED_TAGS, [*seeds, np.mean(seeds, axis=0)]):
        t = lw(r, EXP34.net(rev, cfg.COST_RULE_BP).to_numpy())
        x = r34[r34.item == f"cnncost_{tag}_vs_rev20"].iloc[0]
        gap34 = max(gap34, abs(t["diff"] - x.value) + abs(t["p"] - x.p))
    s34 = pd.read_csv(cfg.RESULTS / "exp34_summary.csv")
    ou_sh = s34[(s34.config == "ou") & (s34.timing == "paper") & (s34.cost_bp == "2.0")].sharpe.iloc[0]
    gap_sh = abs(ou_sh - A[(A.study == "exp34") & (A.timing == "paper") & (A.level == "net")].sharpe_ou.iloc[0])
    log(f"checks: exp33's Ledoit-Wolf (a) given back to {gap33:.1e}; exp34's against rev20 to {gap34:.1e}; "
        f"OU's net Sharpe (a) against exp34_summary {gap_sh:.1e}")
    assert gap33 < 1e-10 and gap34 < 1e-10 and gap_sh < 1e-10
    return out, dict(lam=lam, ou_k=ou_k, gap33=gap33, gap34=gap34)


# ---------------------------------------------------------------- A2
def a2():
    """A2: exp40's learned pre-selections L1, L2 against each of C1-C4, per K and budget: the per-window regret (mean
    over the seeds), paired Wilcoxon on the 20 test windows, Holm on the 64. Returns the table and the check."""
    te, ref = EXP40.load("main", "test"), EXP40.load("main", "references")
    # exp40's regret (f - f*) / (f_med - f*), f* lowered by every run, the fixed-evaluation runs included
    D, _ = EXP40.with_regret(te["D"], ref, (te["E"],) if te["E"] is not None else ())
    W = D.groupby(["method", "K", "budget", "step"]).regret.mean()
    # check: the medians over the windows are exp40's summary
    S = pd.read_csv(cfg.RESULTS / "exp40_sparse_gmv.csv")
    S = S[S.part == "summary"]
    gap = max(abs(W.loc[(x.method, int(x.K), x.budget)].median() - x.regret) for x in S.itertuples())
    log(f"check: the per-window regrets give back exp40's summary to {gap:.1e}")
    assert gap < 1e-12
    rows = []
    for K in EXP40.KS:
        for b in EXP40.BUDGETS:
            for m in EXP40.LEARNED:
                for c in CLASSICAL:
                    # learned minus classical, per window; d < 0: the learned method has the lower regret
                    d = W.loc[(m, K, b)] - W.loc[(c, K, b)]
                    assert len(d) == 20 and not d.isna().any()
                    rows.append(dict(K=K, budget=b, learned=m, classical=c, regret_learned=W.loc[(m, K, b)].median(),
                                     regret_classical=W.loc[(c, K, b)].median(), median_diff=d.median(),
                                     learned_better=int((d < 0).sum()), classical_better=int((d > 0).sum()),
                                     p=EXP38.wilcox(d.to_numpy())))
    T = pd.DataFrame(rows)
    T["p_holm"] = EXP38.holm(T.p.to_numpy())
    T["outcome"] = np.where(T.p_holm > ALPHA, "not significant",
                            np.where(T.median_diff < 0, "learned beats classical", "classical beats learned"))
    return T, dict(gap=gap)


# ---------------------------------------------------------------- report
def main():
    """Run A1 and A2, log the tables and the counts of the outcomes, write the two CSVs, the macros (prefix Posthoc)
    and the log."""
    pd.set_option("display.width", 220)
    log("Post hoc analyses of 2026-10-26: post hoc, not preregistered; does not change any preregistered outcome.")
    A, a1c = a1()
    log("\n=================== A1: network minus OU, Sharpe ratio (annualised), exp32's Ledoit-Wolf HAC test; Holm on the 20")
    log(A.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    T, a2c = a2()
    log("\n=================== A2: learned minus classical, regret per window (mean over seeds), Wilcoxon; Holm on the 64")
    log(T.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    fam = A[A.family == "A1"]
    log(f"\nA1: {int((fam.outcome == 'network beats OU').sum())} of {len(fam)} comparisons with the network ahead at Holm "
        f"p <= {ALPHA}, {int((fam.outcome == 'OU beats network').sum())} with OU ahead")
    log(f"A2: {int((T.outcome == 'learned beats classical').sum())} of {len(T)} with the learned method ahead, "
        f"{int((T.outcome == 'classical beats learned').sum())} with the classical one ahead")
    for c in CLASSICAL:
        x = T[T.classical == c]
        log(f"  against {c}: learned ahead in {int((x.outcome == 'learned beats classical').sum())} of {len(x)}, "
            f"behind in {int((x.outcome == 'classical beats learned').sum())}; median differences "
            f"{x.median_diff.min():+.4f} .. {x.median_diff.max():+.4f}")
    A.to_csv(cfg.RESULTS / f"{TAG}_a1.csv", index=False)
    T.to_csv(cfg.RESULTS / f"{TAG}_a2.csv", index=False)

    # macros: posthoc_aone_<study>_<timing>_<level>_<seed>_* and posthoc_atwo_<K>_<budget>_<learned>_<classical>_*
    n = Numbers()
    lev_tag = {"net": "net", "gross": "gross"}
    study_tag = {"exp34": "cost", "exp33": "repl"}
    for x in A.itertuples():
        k = f"posthoc_aone_{study_tag[x.study]}_{x.timing}_{lev_tag[x.level]}_{x.seed}"
        n.set(f"{k}_diff", x.diff, 2).set(f"{k}_p", p_value(x.p)).set(f"{k}_sharpe", x.sharpe_net, 2)
        n.set(f"{k}_ou", x.sharpe_ou, 2)
        if x.family == "A1":
            n.set(f"{k}_pholm", p_value(x.p_holm))
    n.set("posthoc_aone_comparisons", len(fam), 0)
    n.set("posthoc_aone_network_ahead", int((fam.outcome == "network beats OU").sum()), 0)
    n.set("posthoc_aone_ou_ahead", int((fam.outcome == "OU beats network").sum()), 0)
    for x in T.itertuples():
        k = f"posthoc_atwo_{EXP40.KTAG[x.K]}_{EXP40.BTAG[x.budget]}_{EXP40.TAGS[x.learned]}_{EXP40.TAGS[x.classical]}"
        # round first, so that a difference of float noise (-5e-17) prints as 0.000, not -0.000
        n.set(f"{k}_diff", round(x.median_diff, 3) + 0.0, 3).set(f"{k}_p", p_value(x.p)).set(f"{k}_pholm", p_value(x.p_holm))
        n.set(f"{k}_wins", x.learned_better, 0).set(f"{k}_losses", x.classical_better, 0)
    n.set("posthoc_atwo_comparisons", len(T), 0)
    n.set("posthoc_atwo_learned_ahead", int((T.outcome == "learned beats classical").sum()), 0)
    n.set("posthoc_atwo_classical_ahead", int((T.outcome == "classical beats learned").sum()), 0)
    for c in CLASSICAL:
        x = T[T.classical == c]
        k = f"posthoc_atwo_{EXP40.TAGS[c]}"
        n.set(f"{k}_learned_ahead", int((x.outcome == "learned beats classical").sum()), 0)
        n.set(f"{k}_classical_ahead", int((x.outcome == "classical beats learned").sum()), 0)
        n.set(f"{k}_diff_min", round(x.median_diff.min(), 3) + 0.0, 3).set(f"{k}_diff_max", round(x.median_diff.max(), 3) + 0.0, 3)
        n.set(f"{k}_pholm_max", p_value(x.p_holm.max()))
    n.write()
    (cfg.RESULTS / f"{TAG}_log.txt").write_text("\n".join(_LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
