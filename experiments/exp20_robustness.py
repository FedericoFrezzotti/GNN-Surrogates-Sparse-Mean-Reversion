"""Robustness of the premise and of the label reliability to the cardinality K
and to the choice of the universe: "why 5 assets?", "why 30 at random?".

a. Cardinality. K in CARD_KS on exp01's N_WINDOWS windows, same universes and
   dates: exp01's generator is replayed, including the draw it makes after each
   window (its 100 random supports), so K = 5 must give back exp01's Spearman
   window by window. Per K: exp01's premise (Spearman between in-sample nu and
   out-of-sample phi2 over every support; median over the windows, sign test)
   and exp11's split-half reliability at H = T_OUT (phi2 on the two halves of
   the T_OUT days after t, REL_N random supports per window, in-sample weights;
   Spearman-Brown to full length, ceiling sqrt(r_full)). The reliability
   function must give back exp11's phi2 at H = T_OUT on exp11's own universes
   and seed. Null: one panel of N_ASSETS independent random walks per window,
   T_IN + T_OUT days, same measures. Supports in blocks of CARD_BLOCK (K = 6
   has 593,775).
b. Correlated universes. For every exp01 window (same dates), a seed asset at
   random among the series of the panel plus the N_ASSETS - 1 most correlated
   with it over the daily returns of the estimation window (data up to t - 1).
   K = 5, the same measures, plus the share of pairs cointegrated by
   Engle-Granger at 5% (exp06's definition) and the mean pairwise correlation,
   against exp01's random universes and the noise panels on the same windows,
   and against exp06 (random universes, noise).

--trial times CARD_TRIAL_WINDOWS windows and writes nothing; --short-k6 uses
only the first CARD_K6_WINDOWS windows for K = 6.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import config as cfg
from src.data_io import load_prices, draw_window
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows
from src.graph import returns, upper, eg_critical
from src.simulate import random_walks
from src.diagnostics import sign_test
from src.reporting import Numbers, p_value


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module; its __main__ block does not run."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP01 = _load("exp01_premise")              # N_TOP: the draw replayed after every window
EXP06 = _load("exp06_graph_stability")      # window: share of cointegrated pairs
EXP08 = _load("exp08_dataset")              # universes (exp11's check)
EXP11 = _load("exp11_target_reliability")   # full_length
# K in the macro names (letters only); the reliability horizon is the whole out-of-sample window
K_TAGS = {3: "three", 4: "four", 5: "five", 6: "six"}
H = cfg.T_OUT
HALF = H // 2                               # exp11: halves [t, t + H/2) and [t + H/2, t + H)


# ---------------------------------------------------------------- measures
def enumerate_nu(S_in, subsets):
    """nu and weights of every support, in blocks of CARD_BLOCK."""
    # One VAR(1) and Gamma_0 on the whole window; the blocks only bound the memory of support_nu
    A, G = fit_var1(S_in), covariance(S_in)
    nu, W = np.empty(len(subsets)), np.empty(subsets.shape)
    for a in range(0, len(subsets), cfg.CARD_BLOCK):
        nu[a:a + cfg.CARD_BLOCK], W[a:a + cfg.CARD_BLOCK] = support_nu(A, G, subsets[a:a + cfg.CARD_BLOCK])
    return nu, W


# phi2 on block O of every support with its weights, in blocks of CARD_BLOCK
def phi2_all(O, subsets, W):
    """(m,) phi2 over the (T, N) block O of the m supports (m, K) with weights W (m, K)."""
    out = np.empty(len(subsets))
    for a in range(0, len(subsets), cfg.CARD_BLOCK):
        b = a + cfg.CARD_BLOCK
        out[a:b] = phi2_rows(basket(O, subsets[a:b], W[a:b]))
    return out


def premise(S_in, S_out, subsets):
    """exp01: Spearman(in-sample nu, out-of-sample phi2) over every support.

    Returns (Spearman, nu, weights, mask of the supports with finite nu and phi2).
    """
    nu, W = enumerate_nu(S_in, subsets)
    f2 = phi2_all(S_out, subsets, W)
    ok = np.isfinite(nu) & np.isfinite(f2)
    return spearmanr(nu[ok], f2[ok]).statistic, nu, W, ok


def split_half(O1, O2, sup, W):
    """exp11's within-query reliability of phi2: Spearman between the halves.

    O1, O2 are the two half blocks of log prices, sup (m, K) the supports, W (m, K)
    their in-sample weights; NaN with fewer than 10 finite pairs.
    """
    a, b = phi2_rows(basket(O1, sup, W)), phi2_rows(basket(O2, sup, W))
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).statistic if ok.sum() >= 10 else np.nan


# exp11's split-half phi2 reliability at H = T_OUT on REL_N random supports (valid nu)
def reliability(S_out, subsets, nu, W, rng):
    """Split-half Spearman of phi2 on S_out (the T_OUT days after t) for REL_N supports drawn with rng."""
    # The draw is over every support; the ones with non-finite nu are then dropped
    pick = rng.choice(len(subsets), min(cfg.REL_N, len(subsets)), replace=False)
    ok = np.isfinite(nu[pick])
    return split_half(S_out[:HALF], S_out[HALF:H], subsets[pick][ok], W[pick][ok])


# Spearman-Brown full length of r and the ceiling sqrt(r_full) (0 if r_full <= 0)
def ceiling(r):
    """(2 r / (1 + r), its square root or 0) for a split-half reliability r."""
    full = EXP11.full_length(r)
    return full, (np.sqrt(full) if full > 0 else 0.0)


def structure(S_in, crit):
    """exp06's share of pairs cointegrated at 5%, and the mean pairwise
    correlation of daily returns, on the estimation window."""
    return EXP06.window(S_in, crit)[2], float(upper(np.corrcoef(returns(S_in).T)).mean())


def correlated_universe(px, start, rng):
    """A seed asset at random plus the N_ASSETS - 1 most correlated with it
    over the returns of the estimation window [start, start + T_IN).

    px is the whole log-price panel, start the row of the window's first day.
    Returns (column indices, seed first, then by decreasing correlation; the seed).
    """
    # In-sample days only: the universe uses no data after t - 1
    R = returns(px.values[start:start + cfg.T_IN])
    seed = int(rng.integers(px.shape[1]))
    # Correlation of every asset with the seed; the seed itself is excluded
    Z = (R - R.mean(axis=0)) / R.std(axis=0)
    c = Z.T @ Z[:, seed] / len(Z)
    c[seed] = -np.inf
    return [seed] + list(np.argsort(-c, kind="stable")[:cfg.N_ASSETS - 1]), seed


# ---------------------------------------------------------------- checks
def exp11_check():
    """split_half on exp11's universes, steps and random supports (its seed):
    must give back exp11's phi2 at H = T_OUT, query by query.

    Returns (largest |r - exp11's r_within|, number of queries).
    """
    # exp11's stream, replayed in its order (universes, then steps)
    rng = np.random.default_rng(cfg.REL_SEED)
    ref = pd.read_csv(cfg.RESULTS / "exp11_target_reliability.csv")
    ref = ref[(ref.measure == "phi2") & (ref.horizon == H)].set_index(["universe", "step"]).r_within
    dev, n = 0.0, 0
    for _, name, px in EXP08.universes():
        X = px.values
        subsets = np.array(list(combinations(range(X.shape[1]), cfg.K)))
        for s, t in enumerate(range(cfg.T_IN, len(X) - cfg.T_OUT + 1, cfg.T_OUT), 1):
            pick = rng.choice(len(subsets), min(cfg.REL_N, len(subsets)), replace=False)
            S_in = X[t - cfg.T_IN:t]
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), subsets[pick])
            ok = np.isfinite(nu)
            # phi2 halves at H = T_OUT; keep the largest gap to exp11's r_within
            r = split_half(X[t:t + HALF], X[t + HALF:t + H], subsets[pick][ok], W[ok])
            dev, n = max(dev, abs(r - ref.loc[(name, s)])), n + 1
    return dev, n


# ---------------------------------------------------------------- run
# Every exp01 window: premise and reliability per K on real and noise panels, then the
# correlated universe on the same dates. Returns (records, max gap to exp01, times)
def run(n_windows, k6_windows, log=print):
    """Parts (a) and (b) on the first n_windows exp01 windows, K = 6 only on the first k6_windows.

    Returns (one record per window, part, source and K; largest |Spearman - exp01| at
    K = cfg.K; seconds spent per K and on the correlated universes).
    """
    prices = load_prices()
    subsets = {K: np.array(list(combinations(range(cfg.N_ASSETS), K))) for K in cfg.CARD_KS}
    rng01 = np.random.default_rng(cfg.SEED)                      # exp01's generator, replayed
    # Own streams: reliability per (source, K), noise, seed assets, part (b) reliability
    s_rel, s_noise, s_seed, s_clust = np.random.SeedSequence(cfg.CARD_SEED).spawn(4)
    rel = {(src, K): np.random.default_rng(c) for (src, K), c in
           zip([(src, K) for src in ("real", "noise") for K in cfg.CARD_KS], s_rel.spawn(2 * len(cfg.CARD_KS)))}
    noise_rng, seed_rng, clust_rng = (np.random.default_rng(x) for x in (s_noise, s_seed, s_clust))
    # exp01's results, to check dates and Spearman; Engle-Granger 5% critical value
    ex01 = pd.read_csv(cfg.RESULTS / "exp01_premise.csv")
    crit = eg_critical(cfg.T_IN)
    rows, dev01, times = [], 0.0, {}
    for w in range(n_windows):
        t_w = time.perf_counter()
        S_in, S_out, cols, start_date = draw_window(prices, rng01)
        # Row of the first in-sample day: T_IN days in sample, then T_OUT out of sample
        start = int(prices.index.get_loc(start_date))
        assert str(start_date.date()) == ex01.start.iloc[w], (w, "exp01 window dates")
        # Null: a panel of independent random walks with the window's shape
        # (config's SIM_VOL, SIM_DRIFT and starting level)
        Z = random_walks(cfg.T_IN + cfg.T_OUT, cfg.N_ASSETS, noise_rng)
        panels = {"real": (S_in, S_out), "noise": (Z[:cfg.T_IN], Z[cfg.T_IN:])}
        base = dict(window=w + 1, start=str(start_date.date()))
        # (a) Cardinality; with --short-k6, K = 6 only on the first k6_windows windows
        for K in cfg.CARD_KS:
            if K == 6 and w >= k6_windows:
                continue
            t_k = time.perf_counter()
            for src, (A_in, A_out) in panels.items():
                sp, nu, W, ok = premise(A_in, A_out, subsets[K])
                # Replay exp01's extra draw so the next window matches; compare Spearman
                if src == "real" and K == cfg.K:
                    rng01.choice(np.flatnonzero(ok), EXP01.N_TOP, replace=False)   # exp01's pct_random draw
                    dev01 = max(dev01, abs(sp - ex01.spearman.iloc[w]))
                r = reliability(A_out, subsets[K], nu, W, rel[(src, K)])
                # Panel structure depends only on the panel: computed once, at K = cfg.K
                coint, mcorr = structure(A_in, crit) if K == cfg.K else (np.nan, np.nan)
                rows.append(dict(part="card", source=src, K=K, **base, supports=len(subsets[K]),
                                 valid=int(ok.sum()), spearman=sp, r_within=r, coint_share=coint, mean_corr=mcorr))
            times[K] = times.get(K, 0.0) + time.perf_counter() - t_k
        # (b) Correlated universe on the same dates: a seed asset plus its most correlated
        t_c = time.perf_counter()
        cc, seed = correlated_universe(prices, start, seed_rng)
        # Same dates as exp01's window: T_IN days in sample, the T_OUT after out of sample
        X = prices.values[start:start + cfg.T_IN + cfg.T_OUT][:, cc]
        C_in, C_out = X[:cfg.T_IN], X[cfg.T_IN:]
        sp, nu, W, ok = premise(C_in, C_out, subsets[cfg.K])
        coint, mcorr = structure(C_in, crit)
        rows.append(dict(part="clust", source="correlated", K=cfg.K, **base, supports=len(subsets[cfg.K]),
                         valid=int(ok.sum()), spearman=sp, r_within=reliability(C_out, subsets[cfg.K], nu, W, clust_rng),
                         coint_share=coint, mean_corr=mcorr, seed_asset=prices.columns[seed]))
        times["clust"] = times.get("clust", 0.0) + time.perf_counter() - t_c
        log(f"  window {w + 1:2d}/{n_windows} {start_date.date()}: {time.perf_counter() - t_w:.0f} s", flush=True)
    return pd.DataFrame(rows), dev01, times


# A group of windows: premise median, quartiles, sign test; reliability, full, ceiling
def summary(g):
    """Dict of the summaries of the window records g (one K and source, or one part (b) group)."""
    share, p = sign_test(g.spearman)
    r = g.r_within.median()
    full, ceil = ceiling(r)
    return dict(windows=len(g), supports=int(g.supports.iloc[0]), valid=int(g.valid.min()),
                premise=g.spearman.median(), q25=g.spearman.quantile(0.25), q75=g.spearman.quantile(0.75),
                positive=share, sign_p=p, within=r, full=full, ceiling=ceil,
                coint=g.coint_share.median(), mean_corr=g.mean_corr.median())


def main(trial=False, short_k6=False):
    """Checks, then parts (a) and (b); writes results/exp20_robustness.csv and the card_* and
    clust_* macros. trial=True only times CARD_TRIAL_WINDOWS windows."""
    t0 = time.perf_counter()
    # --trial: time a few windows, extrapolate to N_WINDOWS, write nothing
    if trial:
        n = cfg.CARD_TRIAL_WINDOWS
        df, dev01, times = run(n, n)
        per = {k: v / n for k, v in times.items()}
        print("trial, seconds per window: " + ", ".join(f"{k}: {v:.1f}" for k, v in per.items()))
        full = sum(per.values()) * cfg.N_WINDOWS / 60
        print(f"estimate for {cfg.N_WINDOWS} windows: {full:.0f} min (K = 6 alone {per[6] * cfg.N_WINDOWS / 60:.0f} min); "
              f"exp01 check on {n} windows: max |dSpearman| {dev01:.1e}")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        return
    # Checks: split_half must give back exp11, and K = 5 must give back exp01
    t_chk = time.perf_counter()
    dev11, n11 = exp11_check()
    print(f"exp11 check: split_half on exp11's {n11} queries, phi2 at H = {H}: max |dr| = {dev11:.1e} "
          f"({time.perf_counter() - t_chk:.0f} s)", flush=True)
    assert dev11 < 1e-12, "the reliability function does not give back exp11"
    # Windows on which K = 6 runs: all of them, or the first CARD_K6_WINDOWS with --short-k6
    k6 = cfg.CARD_K6_WINDOWS if short_k6 else cfg.N_WINDOWS
    df, dev01, times = run(cfg.N_WINDOWS, k6, log=print)
    print(f"exp01 check: K = {cfg.K}, max |Spearman - exp01| over {cfg.N_WINDOWS} windows = {dev01:.1e}; "
          f"window dates identical")
    assert dev01 < 1e-9, "K = 5 does not give back exp01"
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp20_robustness.csv", index=False)
    numbers = Numbers()

    # (a) Table and macros per K and source (real or noise)
    print(f"\n(a) cardinality, exp01's windows; premise = Spearman(nu in sample, phi2 out of sample) over every "
          f"support (median [25%, 75%] over windows, share > 0, sign test); reliability = Spearman of phi2 "
          f"between the halves of the {H} days out of sample, {cfg.REL_N} random supports (median over windows), "
          f"full length and ceiling sqrt(r_full)")
    print(f"  {'K':>2} {'source':<7}{'windows':>8}{'supports':>10}  {'premise':>25}{'> 0':>6}{'sign p':>8}"
          f"{'r half':>8}{'r full':>8}{'ceiling':>8}")
    card = df[df.part == "card"]
    for (K, src), g in card.groupby(["K", "source"], sort=True):
        s = summary(g)
        print(f"  {K:>2} {src:<7}{s['windows']:>8}{s['supports']:>10,}  {s['premise']:+.3f} [{s['q25']:+.3f}, "
              f"{s['q75']:+.3f}]{100 * s['positive']:5.0f}%{s['sign_p']:8.4f}{s['within']:+8.3f}{s['full']:+8.3f}"
              f"{s['ceiling']:8.3f}")
        # Macros: card_<K>_* for the real windows, card_<K>_noise_* for the noise panels
        key = f"card_{K_TAGS[K]}" + ("" if src == "real" else "_noise")
        (numbers.set(f"{key}_premise", s["premise"], 3).set(f"{key}_premise_positive", 100 * s["positive"], 0)
         .set(f"{key}_premise_sign_p", p_value(s["sign_p"])).set(f"{key}_within", s["within"], 3)
         .set(f"{key}_full", s["full"], 3).set(f"{key}_ceiling", s["ceiling"], 3))
        if src == "real":
            numbers.set(f"card_{K_TAGS[K]}_supports", s["supports"], 0).set(f"card_{K_TAGS[K]}_windows", s["windows"], 0)
    if k6 < cfg.N_WINDOWS:
        print(f"  K = 6 on the first {k6} windows only (--short-k6)")

    # (b) Correlated universes vs exp01's random universes vs noise, same windows
    print(f"\n(b) correlated universes (a seed asset at random plus the {cfg.N_ASSETS - 1} most correlated with it "
          f"over the estimation window), K = {cfg.K}, against exp01's random universes and the noise panels on "
          f"the same windows; cointegrated = share of pairs with Engle-Granger at 5% (exp06), median over windows")
    print(f"  {'universes':<12}{'premise':>25}{'> 0':>6}{'sign p':>8}{'r half':>8}{'r full':>8}{'ceiling':>8}"
          f"{'coint':>8}{'mean corr':>10}")
    groups = {"correlated": df[df.part == "clust"], "random": card[(card.source == "real") & (card.K == cfg.K)],
              "noise": card[(card.source == "noise") & (card.K == cfg.K)]}
    summ = {k: summary(g) for k, g in groups.items()}
    for k, s in summ.items():
        print(f"  {k:<12}{s['premise']:+.3f} [{s['q25']:+.3f}, {s['q75']:+.3f}]{100 * s['positive']:5.0f}%"
              f"{s['sign_p']:8.4f}{s['within']:+8.3f}{s['full']:+8.3f}{s['ceiling']:8.3f}"
              f"{100 * s['coint']:7.1f}%{s['mean_corr']:10.3f}")
    # Wilcoxon paired by window: correlated vs random universes
    a = groups["correlated"].set_index("window")
    b = groups["random"].set_index("window")
    p_prem, p_rel = wilcoxon(a.spearman - b.spearman).pvalue, wilcoxon((a.r_within - b.r_within).dropna()).pvalue
    p_coint = wilcoxon(a.coint_share - b.coint_share).pvalue
    # exp06's cointegrated shares, read back from the stored macro values
    ref = Numbers().values
    print(f"  correlated vs random, Wilcoxon paired by window: premise p = {p_prem:.4f}, reliability p = {p_rel:.4f}, "
          f"cointegrated share p = {p_coint:.4f}")
    print(f"  exp06 (exp04's universes, every step): cointegrated {ref['GraphCointShareReal']}% real, "
          f"{ref['GraphCointShareNoise']}% noise")
    print(f"  distinct seed assets: {a.seed_asset.nunique()} of {len(a)}")
    # Macros for part (b)
    s = summ["correlated"]
    (numbers.set("clust_premise", s["premise"], 3).set("clust_premise_positive", 100 * s["positive"], 0)
     .set("clust_premise_sign_p", p_value(s["sign_p"])).set("clust_within", s["within"], 3)
     .set("clust_full", s["full"], 3).set("clust_ceiling", s["ceiling"], 3)
     .set("clust_coint_share", 100 * s["coint"], 1).set("clust_mean_corr", s["mean_corr"], 3)
     .set("clust_random_coint_share", 100 * summ["random"]["coint"], 1)
     .set("clust_random_mean_corr", summ["random"]["mean_corr"], 3)
     .set("clust_noise_coint_share", 100 * summ["noise"]["coint"], 1)
     .set("clust_noise_mean_corr", summ["noise"]["mean_corr"], 3)
     .set("clust_vs_random_premise_p", p_value(p_prem)).set("clust_vs_random_within_p", p_value(p_rel))
     .set("clust_vs_random_coint_p", p_value(p_coint)).set("clust_windows", len(a), 0))
    numbers.write()
    print("\ntime per part: " + ", ".join(f"{'K = ' + str(k) if k != 'clust' else 'correlated'} "
                                          f"{v / 60:.1f} min" for k, v in times.items()))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


# Command line: --trial and --short-k6, see the module docstring
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time a few windows, write nothing")
    ap.add_argument("--short-k6", action="store_true", help="K = 6 on the first CARD_K6_WINDOWS windows")
    a = ap.parse_args()
    main(a.trial, a.short_k6)
