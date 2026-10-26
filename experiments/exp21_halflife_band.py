"""Selection by in-sample half-life band. The minimum-nu basket reverts in
sample in a day or two, and that speed is mostly noise: do baskets with a
"reasonable" in-sample half-life hold better out of sample than chance?

Read only: exp08's dataset (families spx and sector, every step) and exp09's
noise dataset (same columns, independent random walks). Half-life in sample
half_life_is (from phi2_is); labels oos_half_life, oos_phi2, oos_net_return,
oos_sharpe (frozen trading rule of src.backtest, unchanged).

1. Bands BAND_EDGES of half_life_is, on the randomly drawn candidates only
   (origin random, all, random+top, as exp08's univariate check), per family:
   share of the candidates in the band; median oos_half_life and oos_phi2;
   share with oos_half_life within a factor BAND_FACTOR of half_life_is;
   median oos_net_return and oos_sharpe; Spearman of half_life_is with
   oos_half_life inside the band, query by query (median, share > 0, sign test).
2. Rule, query by query (universe x step): among every candidate of the query
   ("top" included) with half_life_is in the band, the one with the lowest nu.
   Against: the minimum nu without constraint (exp04's basket for spx), a random
   drawn candidate in the same band, a random drawn candidate. Bands
   BAND_RULES. Wilcoxon paired by query. Random draws from BAND_SEED.
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr, wilcoxon

import config as cfg
from src.diagnostics import sign_test
from src.reporting import Numbers, p_value

# Family -> dataset file; spx and sector share exp08's file and are told apart by its family column
SOURCES = {"spx": cfg.RESULTS / "exp08_dataset.parquet", "sector": cfg.RESULTS / "exp08_dataset.parquet",
           "noise": cfg.RESULTS / "exp09_noise_dataset.parquet"}
# Origins of the randomly drawn candidates; "top" (the best by in-sample nu) is left out of part 1
DRAWN = ("random", "all", "random+top")
LABELS = ("oos_half_life", "oos_phi2", "oos_net_return", "oos_sharpe")
# Letters-only tags of labels, selectors and band edges, for the LaTeX macro names
L_TAGS = {"oos_half_life": "hl", "oos_phi2": "phi", "oos_net_return": "net", "oos_sharpe": "sharpe"}
SELECTORS = ("rule", "min_nu", "random_band", "random_any")
S_TAGS = {"rule": "rule", "min_nu": "minnu", "random_band": "randband", "random_any": "randany"}
NUM = {0: "zero", 1: "one", 2: "two", 5: "five", 10: "ten", 20: "twenty", 30: "thirty", 50: "fifty"}
# Half-life bands [lo, hi) from BAND_EDGES, the last one open-ended
EDGES = list(cfg.BAND_EDGES) + [np.inf]
BANDS = list(zip(EDGES[:-1], EDGES[1:]))


# Printed band label: "< hi", "lo-hi" or "> lo" (days)
def band_name(lo, hi):
    """Label of the band [lo, hi) of half-life in days, as printed in the tables."""
    return f"> {lo}" if np.isinf(hi) else (f"< {hi}" if lo == 0 else f"{lo}-{hi}")


# The same band in letters only, for the LaTeX macro names
def band_tag(lo, hi):
    """Letters-only tag of the band [lo, hi), e.g. "fiveten" or "overfifty"."""
    return f"over{NUM[lo]}" if np.isinf(hi) else (f"under{NUM[hi]}" if lo == 0 else f"{NUM[lo]}{NUM[hi]}")


# One family's candidates from exp08 (spx, sector) or exp09 (noise), sorted by query
def load(family):
    """Candidates of one family (spx, sector, noise): one row per candidate basket, with its query
    (universe, step), assets, origin, in-sample nu and half-life (days) and the out-of-sample labels.
    Sorted stably by (universe, step), so the order inside a query is the file's."""
    cols = ["family", "universe", "step", "assets", "origin", "nu", "half_life_is", *LABELS]
    D = pq.read_table(SOURCES[family], columns=cols, filters=[("family", "=", family)]).to_pandas()
    return D.sort_values(["universe", "step"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- 1
# Part 1: one row per band of half_life_is, on the drawn candidates with a finite one
def bands(D, family):
    """Part 1 for one family: a dict per band of BANDS with the count and share of the drawn candidates
    in it, the median of each label, the share with oos_half_life within a factor BAND_FACTOR of
    half_life_is, and the per-query Spearman of the two half-lives (median, share > 0, sign test p)."""
    d = D[D.origin.isin(DRAWN) & np.isfinite(D.half_life_is)]
    rows = []
    for lo, hi in BANDS:
        g = d[(d.half_life_is >= lo) & (d.half_life_is < hi)]
        # Out-of-sample / in-sample half-life (for the within-factor share), and the
        # per-query Spearman between them, on queries with at least 10 out-of-sample values
        ratio = (g.oos_half_life / g.half_life_is).dropna()
        rho = [spearmanr(q.half_life_is, q.oos_half_life, nan_policy="omit").statistic
               for _, q in g.groupby(["universe", "step"]) if q.oos_half_life.notna().sum() >= 10]
        rho = np.array([r for r in rho if np.isfinite(r)])
        share, p = sign_test(rho) if len(rho) else (np.nan, np.nan)
        rows.append(dict(part="bands", family=family, band_lo=lo, band_hi=hi, band=band_name(lo, hi),
                         candidates=len(g), share=len(g) / len(d),
                         **{f"median_{k}": g[k].median() for k in LABELS},
                         within_factor=float(np.mean((ratio >= 1 / cfg.BAND_FACTOR) & (ratio <= cfg.BAND_FACTOR)))
                         if len(ratio) else np.nan,
                         spearman=np.median(rho) if len(rho) else np.nan, spearman_positive=share,
                         spearman_sign_p=p, spearman_queries=len(rho)))
    return rows


# ---------------------------------------------------------------- 2
def picks(D, family, rngs):
    """Per query: the candidate chosen by every selector, for every rule band."""
    rows = []
    # A query is one (universe, step); idx are the positions of its candidates in D
    for (u, s), idx in D.groupby(["universe", "step"], sort=True).indices.items():
        q = D.iloc[idx]
        nu, hl = q.nu.to_numpy(), q.half_life_is.to_numpy()
        drawn = q.origin.isin(DRAWN).to_numpy()
        valid = np.isfinite(nu)
        # Selectors that ignore the band: minimum nu overall, a random drawn candidate
        common = {"min_nu": int(np.argmin(np.where(valid, nu, np.inf))),
                  "random_any": int(rngs["any"].choice(np.flatnonzero(drawn & valid)))}
        # Per rule band: lowest nu in the band, a random drawn one in it; one row each
        for lo, hi in cfg.BAND_RULES:
            inb = (hl >= lo) & (hl < hi) & valid
            # A selector with no candidate in the band is left out of this query (no row)
            chosen = dict(common)
            if inb.any():
                chosen["rule"] = int(np.flatnonzero(inb)[np.argmin(nu[inb])])
            if (inb & drawn).any():
                chosen["random_band"] = int(rngs[(lo, hi)].choice(np.flatnonzero(inb & drawn)))
            for sel, i in chosen.items():
                rows.append(dict(part="rule", family=family, band_lo=lo, band_hi=hi, band=band_name(lo, hi),
                                 selector=sel, universe=u, step=s, assets=q.assets.iloc[i], nu=nu[i],
                                 half_life_is=hl[i], in_band=int(inb.sum()), in_band_drawn=int((inb & drawn).sum()),
                                 **{k: q[k].iloc[i] for k in LABELS}))
    return rows


# Parts 1 and 2 on spx, sector and noise; check against exp04; tables, CSV, macros
def main():
    """Run parts 1 and 2 on every family, check the minimum nu against exp04, print the tables and
    write results/exp21_halflife_band.csv and the macros of numbers.tex."""
    t0 = time.perf_counter()
    # Random streams: one for random_any, one per rule band, restarted for every family
    seqs = np.random.SeedSequence(cfg.BAND_SEED).spawn(1 + len(cfg.BAND_RULES))
    rows1, rows2 = [], []
    for family in SOURCES:
        D = load(family)
        rngs = {"any": np.random.default_rng(seqs[0]),
                **{b: np.random.default_rng(x) for b, x in zip(cfg.BAND_RULES, seqs[1:])}}
        rows1 += bands(D, family)
        rows2 += picks(D, family, rngs)
        print(f"  {family}: {len(D)} rows, {D.groupby(['universe', 'step']).ngroups} queries "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
    B, R = pd.DataFrame(rows1), pd.DataFrame(rows2)

    # Check: on spx the unconstrained minimum nu must be exp04's best basket at every query
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    # exp04 numbers its universes, exp08 names them "spx<n>"; min_nu is the same in every rule band, so one is enough
    best = wf[wf.basket == "best"].assign(universe=lambda d: "spx" + d.universe.astype(str)).set_index(["universe", "step"])
    mn = R[(R.family == "spx") & (R.selector == "min_nu") & (R.band_lo == cfg.BAND_RULES[0][0])].set_index(["universe", "step"])
    same = (mn.assets == best.assets.reindex(mn.index)).mean()
    print(f"check: the minimum nu among exp08's candidates is exp04's best basket in {100 * same:.0f}% of the "
          f"{len(mn)} spx queries")
    assert same == 1, "minimum nu differs from exp04"

    # Part 1 table and macros
    numbers = Numbers()
    print(f"\n1. bands of in-sample half-life (days), drawn candidates only; within x{cfg.BAND_FACTOR:g} = share with "
          f"oos_half_life between half_life_is / {cfg.BAND_FACTOR:g} and x {cfg.BAND_FACTOR:g}; Spearman of half_life_is "
          f"with oos_half_life inside the band, per query (median, share > 0, sign test p)")
    print(f"  {'family':<7}{'band':>7}{'candidates':>11}{'share':>7}{'oos hl':>8}{'oos phi2':>9}{'within':>8}"
          f"{'net ret':>9}{'Sharpe':>8}{'Spearman':>10}{'> 0':>6}{'sign p':>8}{'queries':>8}")
    for r in B.itertuples():
        print(f"  {r.family:<7}{r.band:>7}{r.candidates:>11,}{100 * r.share:6.1f}%{r.median_oos_half_life:8.2f}"
              f"{r.median_oos_phi2:9.3f}{100 * r.within_factor:7.1f}%{r.median_oos_net_return:+9.4f}"
              f"{r.median_oos_sharpe:+8.2f}{r.spearman:+10.3f}{100 * r.spearman_positive:5.0f}%"
              f"{r.spearman_sign_p:8.4f}{r.spearman_queries:8d}")
        key = f"band_{r.family}_{band_tag(r.band_lo, r.band_hi)}"
        numbers.set(f"{key}_candidates", r.candidates, 0).set(f"{key}_share", 100 * r.share, 1)
        if r.candidates:                                  # empty bands get no macro but the count
            (numbers.set(f"{key}_oos_hl", r.median_oos_half_life, 2).set(f"{key}_oos_phi", r.median_oos_phi2, 3)
             .set(f"{key}_within", 100 * r.within_factor, 1).set(f"{key}_net_return", r.median_oos_net_return, 4)
             .set(f"{key}_sharpe", r.median_oos_sharpe, 2))
        if np.isfinite(r.spearman):
            (numbers.set(f"{key}_spearman", r.spearman, 3).set(f"{key}_spearman_positive", 100 * r.spearman_positive, 0)
             .set(f"{key}_spearman_sign_p", p_value(r.spearman_sign_p)))

    print(f"\n2. rule: lowest nu among the candidates with half_life_is in the band ('top' included); against the "
          f"minimum nu, a random drawn candidate in the band, a random drawn candidate. Medians over queries; "
          f"Wilcoxon of the rule against each, paired by query")
    for k in LABELS:
        R[f"p_{k}_vs_rule"] = np.nan                     # on the comparators' rows
    # Part 2: per rule band and family, medians per selector, Wilcoxon of rule vs each
    for (lo, hi), gb in R.groupby(["band_lo", "band_hi"], sort=False):
        print(f"\n  band {band_name(lo, hi)} days")
        print(f"  {'family':<7}{'selector':<13}{'queries':>8}{'hl in':>7}{'oos hl':>8}{'oos phi2':>9}{'net ret':>9}"
              f"{'Sharpe':>8}   p vs rule: hl, phi2, net, Sharpe")
        for family, gf in gb.groupby("family", sort=False):
            by = {s: g.set_index(["universe", "step"]) for s, g in gf.groupby("selector")}
            # min_nu has a row at every query, so its count is the number of queries
            n_q = gf[gf.selector == "min_nu"].shape[0]
            for s in SELECTORS:
                g = by.get(s)
                if g is None:
                    continue
                # Paired by query: rule minus this selector, per label
                ps = {}
                if s != "rule":
                    for k in LABELS:
                        d = (by["rule"][k] - g[k]).dropna()
                        ps[k] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                pv = "   " + ", ".join(f"{ps[k]:.4f}" for k in LABELS) if ps else ""
                print(f"  {family:<7}{s:<13}{len(g):>8}{g.half_life_is.median():7.2f}{g.oos_half_life.median():8.2f}"
                      f"{g.oos_phi2.median():9.3f}{g.oos_net_return.median():+9.4f}{g.oos_sharpe.median():+8.2f}{pv}")
                key = f"band_rule_{band_tag(lo, hi)}_{family}_{S_TAGS[s]}"
                numbers.set(f"{key}_queries", len(g), 0).set(f"{key}_hl_in", g.half_life_is.median(), 2)
                for k in LABELS:
                    numbers.set(f"{key}_{L_TAGS[k]}", g[k].median(), 4 if k == "oos_net_return" else
                                (3 if k == "oos_phi2" else 2))
                    if ps:
                        numbers.set(f"{key}_{L_TAGS[k]}_vs_rule_p", p_value(ps[k]))
                        R.loc[(R.family == family) & (R.band_lo == lo) & (R.band_hi == hi) & (R.selector == s),
                              f"p_{k}_vs_rule"] = ps[k]
            if n_q > len(by.get("rule", [])):
                print(f"  {family:<7}(no candidate in the band in {n_q - len(by.get('rule', []))} of {n_q} queries)")
    # One CSV: the band rows of part 1 and the per-query picks of part 2
    out = pd.concat([B, R], ignore_index=True)
    out.to_csv(cfg.RESULTS / "exp21_halflife_band.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
