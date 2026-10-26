"""Denoising, variance floor and overfitting measures.

exp24 (d): the minimum-nu basket has about a third of the median in-sample
variance. Two remedies without learning: a variance floor (Cuturi and
d'Aspremont 2016) and a denoised covariance (Lopez de Prado, Machine Learning
for Asset Managers, ch. 2). Hypothesis: both also remove the true low-variance
directions, the real mean-reverting baskets, which one window cannot tell apart
from the lucky ones.

A. New selectors on exp24's layer (its functions, steps, labels and random
   series; S&P 500 universes and sector sheets, test steps from
   BASE_FIRST_TEST_STEP). Every support enumerated at every step, then:
     nu_floor_q   drop the supports whose in-sample variance (unit-norm
                  weights) is below the q quantile (DENOISE_FLOOR_QS) over all
                  supports of the step, then minimum nu
     nu_lw        Gamma_0 -> (1 - d) Gamma_0 + d tr(Gamma_0)/N I, d the
                  Ledoit-Wolf shrinkage (sklearn) on the window's log prices
     nu_mp        Gamma_0 -> correlation; eigenvalues below the
                  Marchenko-Pastur edge (1 + sqrt(N / T_IN))^2 replaced by their
                  mean (constant residual eigenvalue, trace kept), unit diagonal
                  restored, back to covariance with the original variances
   The cleaned matrix enters both numerator (A G A') and denominator. As in
   exp24, the support is the selector's; the traded weights are always the
   minimum-nu eigenvector of the support with the plain Gamma_0.
B. The simulator: exp05's planted universes (its draws, the half-lives
   DENOISE_PLANTED_HALF_LIVES): rank of the planted support among all supports
   with nu, the floor at DENOISE_PLANTED_FLOOR_Q, nu_lw and nu_mp, and its
   in-sample variance over the median of all supports. nu must give back exp05.
C. Overfitting on exp04 (5 S&P 500 universes x 41 steps): the deflated Sharpe
   ratio (Bailey and Lopez de Prado 2014) of the in-sample Sharpe of the
   minimum-nu basket, and the probability of backtest overfitting in its
   walk-forward version (not the full CSCV).

--trial times one step of A and one case of B, writes nothing.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis, rankdata, wilcoxon
from sklearn.covariance import LedoitWolf

import config as cfg
from src import backtest
from src.data_io import load_prices
from src.estimation import fit_var1, covariance
from src.selection import nu_weights
from src.features import candidate_features, support_nu
from src.simulate import planted_universe
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """Import experiments/<name>.py as a module (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reused: exp24's common layer, exp08's universes and Sharpe, exp04's Sharpe and constants
EXP24 = _load("exp24_final_comparison")      # load_family, contexts, trade, drawn_reference, FAMILIES
EXP08, EXP04 = EXP24.EXP08, _load("exp04_walkforward")
TEST = cfg.BASE_FIRST_TEST_STEP
LABELS = EXP24.LABELS
# Selector names: one variance floor per quantile of DENOISE_FLOOR_QS, then LW and MP
FLOORS = {q: f"nu_floor_{int(round(100 * q))}" for q in cfg.DENOISE_FLOOR_QS}
SELECTORS = ("nu_min", "random", *FLOORS.values(), "nu_lw", "nu_mp")
# The selectors new in this experiment (nu_min and random are exp24's)
NEW = (*FLOORS.values(), "nu_lw", "nu_mp")
# Letters-only tags of the selectors and the planted half-lives, for the macro names
TAGS = {"nu_min": "numin", "random": "random", "nu_floor_25": "floorlow", "nu_floor_50": "floormid",
        "nu_floor_75": "floorhigh", "nu_lw": "lw", "nu_mp": "mp"}
HL_TAGS = {1: "one", 1.5: "onehalf", 2: "two", 3: "three", 5: "five"}
# The scores that rank the planted support in part B
METHODS = ("nu", "nu_floor", "nu_lw", "nu_mp")
# Euler-Mascheroni constant: expected maximum Sharpe in the deflated Sharpe ratio
EULER = 0.5772156649015329
# Caveat on nu_mp, printed with the results
MP_WARNING = ("Marchenko-Pastur assumes independent observations; here they are price levels, strongly "
              "autocorrelated, so the edge (1 + sqrt(N/T))^2 is not the noise edge of these spectra.")


# ---------------------------------------------------------------- cleaned covariances
def lw_clean(S_in, G):
    """(1 - d) G + d tr(G)/N I, d = sklearn's Ledoit-Wolf shrinkage on the window."""
    # Only the intensity d is taken from sklearn, estimated on the (T_IN, N) log prices; the target is applied to G
    d = float(LedoitWolf().fit(S_in).shrinkage_)
    n = G.shape[0]
    return (1 - d) * G + d * np.trace(G) / n * np.eye(n), d


def mp_clean(G, t_obs):
    """Constant residual eigenvalue on the correlation matrix: eigenvalues below
    (1 + sqrt(N / t_obs))^2 replaced by their mean (trace kept), unit diagonal
    restored, original variances put back. Returns the matrix and how many
    eigenvalues were replaced."""
    n = G.shape[0]
    # Work on the correlation matrix (symmetrised before the eigendecomposition)
    s = np.sqrt(np.diag(G))
    C = G / np.outer(s, s)
    vals, vecs = np.linalg.eigh((C + C.T) / 2)
    # Eigenvalues below the Marchenko-Pastur upper edge are treated as noise
    low = vals < (1 + np.sqrt(n / t_obs)) ** 2
    # With at most one eigenvalue below the edge there is nothing to average: the spectrum is kept
    if low.sum() > 1:
        vals = vals.copy()
        vals[low] = vals[low].mean()
    # Rebuild, rescale to a unit diagonal, then put the original variances back
    C1 = (vecs * vals) @ vecs.T
    d = np.sqrt(np.diag(C1))
    C1 = C1 / np.outer(d, d)
    return C1 * np.outer(s, s), int(low.sum())


def enumerate_all(A, G, subsets):
    """nu and weights of every support (blocks of CARD_BLOCK), and the
    in-sample variance w' G_SS w with unit-norm weights."""
    nu, W, var = np.empty(len(subsets)), np.empty(subsets.shape), np.empty(len(subsets))
    # Blocks of CARD_BLOCK supports at a time, to bound memory
    for a in range(0, len(subsets), cfg.CARD_BLOCK):
        sl = slice(a, a + cfg.CARD_BLOCK)
        sup = subsets[sl]
        nu[sl], W[sl] = support_nu(A, G, sup)
        # Variance of each basket: w' Gamma_0[S,S] w with its unit-norm minimum-nu weights
        # (Gb: the (m, K, K) blocks of G on the m supports of the block)
        Gb = G[sup[:, :, None], sup[:, None, :]]
        var[sl] = np.einsum("mi,mij,mj->m", W[sl], Gb, W[sl])
    return nu, W, var


def picks_of(c, subsets, lw_mp=True):
    """Every selector's support at one step, plus the shrinkage and the
    eigenvalues replaced."""
    # c: one query of EXP24.contexts (in-sample window, VAR matrix A, Gamma_0 G); supports as indices into subsets
    A, G = c["A"], c["G"]
    nu, W, var = enumerate_all(A, G, subsets)
    ok = np.isfinite(nu) & np.isfinite(var)
    # Index of the lowest score among the supports allowed by keep
    best = lambda score, keep: int(np.argmin(np.where(keep, score, np.inf)))
    out = {"nu_min": best(nu, ok)}
    # Variance floor: drop the supports below the q quantile of the step's variances
    for q, name in FLOORS.items():
        out[name] = best(nu, ok & (var >= np.quantile(var[ok], q)))
    # Cleaned Gamma_0 in both numerator and denominator of nu; the VAR matrix A unchanged
    G_lw, delta = lw_clean(c["S_in"], G)
    G_mp, n_low = mp_clean(G, len(c["S_in"]))
    # One call when the supports fit in one block, else block by block
    nu_lw = support_nu(A, G_lw, subsets)[0] if len(subsets) <= cfg.CARD_BLOCK else enumerate_all(A, G_lw, subsets)[0]
    nu_mp = support_nu(A, G_mp, subsets)[0] if len(subsets) <= cfg.CARD_BLOCK else enumerate_all(A, G_mp, subsets)[0]
    out["nu_lw"] = best(nu_lw, np.isfinite(nu_lw))
    out["nu_mp"] = best(nu_mp, np.isfinite(nu_mp))
    return out, dict(delta=delta, mp_replaced=n_low, nu=nu, var=var, nu_lw=nu_lw, nu_mp=nu_mp, G_lw=G_lw, G_mp=G_mp)


def check_cleaned(ctx_items, subsets_by_n, rng, n):
    """The vectorised cleaned nu against scipy's generalised eigenproblem
    (selection.nu_weights with the cleaned matrix), on n random supports."""
    dev = 0.0
    # Random queries, one random support each, checked with both cleaned matrices
    for j in rng.choice(len(ctx_items), n, replace=False):
        (u, s), c = ctx_items[j]
        sub = subsets_by_n[c["n"]]
        i = int(rng.integers(len(sub)))
        for G in (lw_clean(c["S_in"], c["G"])[0], mp_clean(c["G"], len(c["S_in"]))[0]):
            v = support_nu(c["A"], G, sub[i:i + 1])[0][0]
            dev = max(dev, abs(v - nu_weights(c["A"], G, list(sub[i]))[0]))
    return dev


# ---------------------------------------------------------------- A
# Part A: the new selectors traded on exp24's layer; returns rows, daily P&L and checks
def part_a(numbers, n_steps=None, log=print):
    """Part A: at every test query of both families, every selector's support traded with exp24's
    common layer; n_steps limits the queries per family (trial). Returns the per-query rows T, the
    cleaning statistics I, the daily net P&L (dollars) per (family, selector, universe) and of the
    random series per family and universe, and the largest gaps of the checks against exp24, against
    exp08's stored labels and of the cleaned nu against scipy."""
    prices = {name: px for _, name, px in EXP08.universes()}
    rng_r = np.random.default_rng(np.random.SeedSequence(cfg.FINAL_SEED).spawn(5)[0])   # exp24's random series
    # exp24's rows: nu_min and random must come back identical
    ex24 = pd.read_csv(cfg.RESULTS / "exp24_final_comparison.csv", low_memory=False)
    ex24 = ex24[ex24.part == "selection"].astype({"step": int, "universe": str})
    ex24 = ex24.set_index(["family", "selector", "universe", "step"])
    rows, daily, rnd_daily, info, dev24, dev_lab = [], {}, {}, [], 0.0, 0.0
    subsets_by_n, ctx_all = {}, []
    for fam in EXP24.FAMILIES:
        D = EXP24.load_family(fam)
        ctx = EXP24.contexts(D, prices)
        done = 0
        for (u, s), c in ctx.items():
            # Test steps only; in trial mode only the first n_steps of each family
            if s < TEST:
                continue
            if n_steps is not None and done >= n_steps:
                break
            done += 1
            t_q = time.perf_counter()
            ctx_all.append(((u, s), c))
            # Every K-subset of the universe's N assets, built once per N
            sub = subsets_by_n.setdefault(c["n"], np.array(list(combinations(range(c["n"]), cfg.K))))
            # Random reference as in exp24 (same stream, same order of queries)
            ref, rd = EXP24.drawn_reference(D, c, rng_r)
            rnd_daily.setdefault(fam, {}).setdefault(u, []).append(rd)
            rows.append(dict(family=fam, selector="random", universe=u, step=s, assets="", in_candidates=True,
                             var_is_rel=1.0, var_oos_rel=1.0, **ref))
            # Every selector's support, each then traded with exp24's layer
            pk, inf = picks_of(c, sub)
            info.append(dict(family=fam, universe=u, step=s, delta=inf["delta"], mp_replaced=inf["mp_replaced"],
                             n=c["n"], supports=len(sub)))
            # A support among exp08's candidates takes its stored labels (after the check)
            pos = {a: i for i, a in zip(c["rows"], D.assets.iloc[c["rows"]])}
            for sel, i in pk.items():
                sup = sub[i]
                a = " ".join(map(str, sup))
                m, d = EXP24.trade(c, sup)
                row = pos.get(a)
                if row is not None:
                    dev_lab = max(dev_lab, *(abs(m[k] - D[k].iloc[row]) for k in LABELS))
                    m.update({k: D[k].iloc[row] for k in LABELS}, half_life_is=D.half_life_is.iloc[row], nu=D.nu64.iloc[row])
                else:
                    f, _ = candidate_features(c["X"][:c["t"]], sup[None])
                    m.update(half_life_is=f["half_life_is"][0], nu=f["nu"][0])
                rows.append(dict(family=fam, selector=sel, universe=u, step=s, assets=a, in_candidates=row is not None,
                                 changed=a != " ".join(map(str, sub[pk["nu_min"]])),
                                 var_is_rel=m["var_is"] / ref["var_is"], var_oos_rel=m["var_oos"] / ref["var_oos"],
                                 nu_lw=inf["nu_lw"][i], nu_mp=inf["nu_mp"][i], **m))
                daily.setdefault((fam, sel, u), []).append(d)
            for sel in ("nu_min", "random"):                        # exp24's rows must come back
                r24 = ex24.loc[(fam, sel, u, s)]
                # This query's rows: random first, then the selectors of pk (nu_min first)
                mine = rows[-len(pk) - 1] if sel == "random" else rows[-len(pk)]
                dev24 = max(dev24, *(abs(mine[k] - r24[k]) for k in ("oos_net_return", "oos_sharpe", "var_is_rel",
                                                                     "half_life_is", "oos_phi2")))
            if n_steps is not None:
                log(f"  {fam} {u} step {s}: {len(sub)} supports, {time.perf_counter() - t_q:.1f} s", flush=True)
        log(f"  {fam}: {done} queries", flush=True)
    T = pd.DataFrame(rows)
    # Costs over the absolute gross P&L of the query, as in exp24
    T["cost_share"] = T.costs / T.gross_pnl.abs()
    I = pd.DataFrame(info)
    # Daily P&L of the test steps joined into one walk-forward series
    daily = {k: np.concatenate(v) for k, v in daily.items()}
    rnd_daily = {f: {u: np.concatenate(v, axis=1) for u, v in d.items()} for f, d in rnd_daily.items()}
    # Vectorised cleaned nu against scipy on DENOISE_CHECK_N random supports
    dev_cl = check_cleaned(ctx_all, subsets_by_n, np.random.default_rng(cfg.DENOISE_SEED),
                           min(cfg.DENOISE_CHECK_N, len(ctx_all)))
    return T, I, daily, rnd_daily, dev24, dev_lab, dev_cl


def summary(T, daily, rnd_daily):
    """exp24's table (a) for the selectors of this experiment."""
    # Per-query net returns of nu_min and random: the references of the paired tests
    nu = T[T.selector == "nu_min"].set_index(["universe", "step"]).oos_net_return
    rd = T[T.selector == "random"].set_index(["universe", "step"]).oos_net_return
    out = []
    for sel in SELECTORS:
        g = T[T.selector == sel].set_index(["universe", "step"])
        unis = g.index.unique(0)
        # Random: median over its series per universe; the others: their one series
        if sel == "random":
            tot = np.mean([np.median(rnd_daily[u].sum(axis=1)) / cfg.CAPITAL for u in unis])
            sh = np.median([np.median([EXP08.sharpe(x) for x in rnd_daily[u]]) for u in unis])
        else:
            tot = np.mean([daily[(sel, u)].sum() / cfg.CAPITAL for u in unis])
            sh = np.median([EXP08.sharpe(daily[(sel, u)]) for u in unis])
        # Paired Wilcoxon on the per-query net return (p = 1 when every difference is 0)
        p = lambda ref: (lambda d: wilcoxon(d).pvalue if (d != 0).any() else 1.0)((g.oos_net_return - ref).dropna())
        out.append(dict(selector=sel, hl_is=g.half_life_is.median(), var_is_rel=g.var_is_rel.median(),
                        phi2_oos=g.oos_phi2.median(), hl_oos=g.oos_half_life.median(), var_oos_rel=g.var_oos_rel.median(),
                        net_total=100 * tot, gross_total=100 * g.groupby(level=0).gross_pnl.sum().mean() / cfg.CAPITAL,
                        costs_total=100 * g.groupby(level=0).costs.sum().mean() / cfg.CAPITAL, sharpe=sh,
                        profit_share=float((g.oos_net_return > 0).mean()),
                        changed=float(g.changed.mean()) if "changed" in g and sel not in ("nu_min", "random") else np.nan,
                        vs_numin_p=p(nu) if sel != "nu_min" else np.nan, vs_random_p=p(rd) if sel != "random" else np.nan))
    return pd.DataFrame(out)


# Prints exp24's tables (a) and (c) for these selectors and the cleaning statistics;
# sets the macros and returns the summary table
def report_a(T, I, daily, rnd_daily, numbers):
    """Print tables (a) and (c) and the cleaning statistics per family from part A's outputs, set the
    macros, return the summary rows of both families."""
    summ = []
    for fam in EXP24.FAMILIES:
        Tf = T[T.family == fam]
        unis = sorted(Tf.universe.unique())
        dl = {(sel, u): daily[(fam, sel, u)] for sel in SELECTORS if sel != "random" for u in unis}
        S = summary(Tf, dl, rnd_daily[fam]).assign(family=fam)
        summ.append(S)
        If = I[I.family == fam]
        print(f"\n(a) {EXP24.FAM_NAMES[fam]}, test steps {TEST}-{Tf.step.max()} ({Tf.step.nunique()} steps x {len(unis)} "
              f"universes); medians over the queries; net, gross, costs = totals over the contiguous walk-forward, mean "
              f"over the universes, % of capital; Sharpe = whole period, median over the universes; changed = share of "
              f"the queries where the support differs from the minimum-nu one; p = Wilcoxon per query on the net return")
        print(f"  {'selector':<12}{'hl in':>7}{'var in':>8}{'phi2 out':>9}{'hl out':>8}{'net %':>8}{'gross %':>8}"
              f"{'costs %':>8}{'Sharpe':>8}{'> 0':>6}{'changed':>8}{'p vs nu min':>12}{'p vs random':>12}")
        for r in S.itertuples():
            # A p-value (and the changed share) in fixed width, a dash where it does not apply
            fmt = lambda x: "           -" if np.isnan(x) else f"{x:12.4f}"
            ch = "       -" if np.isnan(r.changed) else f"{100 * r.changed:7.0f}%"
            print(f"  {r.selector:<12}{r.hl_is:7.2f}{r.var_is_rel:8.2f}{r.phi2_oos:9.3f}{r.hl_oos:8.1f}{r.net_total:+8.1f}"
                  f"{r.gross_total:+8.1f}{r.costs_total:8.1f}{r.sharpe:+8.2f}{100 * r.profit_share:5.0f}%{ch}"
                  f"{fmt(r.vs_numin_p)}{fmt(r.vs_random_p)}")
            # LaTeX macros for this selector's row
            key = f"denoise_{fam}_{TAGS[r.selector]}"
            (numbers.set(f"{key}_hl_is", r.hl_is, 2).set(f"{key}_var_rel", r.var_is_rel, 2)
             .set(f"{key}_phi_oos", r.phi2_oos, 3).set(f"{key}_hl_oos", r.hl_oos, 1)
             .set(f"{key}_var_oos_rel", r.var_oos_rel, 2).set(f"{key}_net", r.net_total, 1)
             .set(f"{key}_gross", r.gross_total, 1).set(f"{key}_costs", r.costs_total, 1)
             .set(f"{key}_sharpe", r.sharpe, 2).set(f"{key}_profit", 100 * r.profit_share, 0))
            if np.isfinite(r.changed):
                numbers.set(f"{key}_changed", 100 * r.changed, 0)
            for k in ("vs_numin_p", "vs_random_p"):
                if np.isfinite(getattr(r, k)):
                    numbers.set(f"{key}_{k}", p_value(getattr(r, k)))
        print(f"\n(c) {EXP24.FAM_NAMES[fam]}, the noise filter: in sample -> out of sample (medians over the queries); "
              f"variance over the median of the random candidates of the query")
        print(f"  {'selector':<12}{'half-life':>18}{'out/in':>8}{'variance (rel.)':>20}")
        for sel in ("nu_min", *NEW):
            g = Tf[Tf.selector == sel]
            print(f"  {sel:<12}{g.half_life_is.median():7.2f} -> {g.oos_half_life.median():6.1f}"
                  f"{(g.oos_half_life / g.half_life_is).median():8.1f}{g.var_is_rel.median():9.2f} -> {g.var_oos_rel.median():6.2f}")
        # How strong the cleaning was: LW shrinkage and MP eigenvalues replaced
        q = np.percentile(If.delta, [0, 25, 50, 75, 100])
        print(f"\n  Ledoit-Wolf shrinkage delta over the {len(If)} queries: min {q[0]:.3f}, quartiles {q[1]:.3f} / "
              f"{q[2]:.3f} / {q[3]:.3f}, max {q[4]:.3f}")
        print(f"  Marchenko-Pastur: eigenvalues of the correlation below the edge, replaced: median {If.mp_replaced.median():.0f} "
              f"of N (N = {sorted(If.n.unique())}), from {If.mp_replaced.min()} to {If.mp_replaced.max()}")
        (numbers.set(f"denoise_{fam}_delta_median", q[2], 3).set(f"denoise_{fam}_delta_low", q[1], 3)
         .set(f"denoise_{fam}_delta_high", q[3], 3).set(f"denoise_{fam}_delta_min", q[0], 3)
         .set(f"denoise_{fam}_delta_max", q[4], 3).set(f"denoise_{fam}_mp_replaced", If.mp_replaced.median(), 0))
    return pd.concat(summ, ignore_index=True)


# ---------------------------------------------------------------- B
def part_b(numbers, n_cases=None, log=print):
    """exp05's draws replayed; the half-lives of DENOISE_PLANTED_HALF_LIVES."""
    # exp05's seed; every case below is drawn, even the skipped ones, so the draws match
    rng = np.random.default_rng(cfg.PLANTED_SEED)
    subsets = np.array(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    position = {tuple(s): i for i, s in enumerate(subsets.tolist())}
    ex05 = pd.read_csv(cfg.RESULTS / "exp05_planted.csv").set_index(["half_life", "rep"])
    rows, done = [], 0
    for h in cfg.PLANTED_HALF_LIVES:
        for rep in range(1, cfg.PLANTED_REPS + 1):
            # X: (T_IN + T_OUT, N_ASSETS) log prices, S the planted support, w its weights; only the T_IN days are used
            X, S, w = planted_universe(cfg.N_ASSETS, cfg.K, cfg.T_IN + cfg.T_OUT, h, rng)
            if h not in cfg.DENOISE_PLANTED_HALF_LIVES or (n_cases is not None and done >= n_cases):
                continue
            done += 1
            t_c = time.perf_counter()
            S_in = X[:cfg.T_IN]
            A, G = fit_var1(S_in), covariance(S_in)
            # Index of the planted support among all supports
            p = position[tuple(S.tolist())]
            nu, W, var = enumerate_all(A, G, subsets)
            ok = np.isfinite(nu) & np.isfinite(var)
            G_lw, delta = lw_clean(S_in, G)
            G_mp, n_low = mp_clean(G, cfg.T_IN)
            # Score per method, +inf where undefined; the floor also sets low variance to +inf
            scores = {"nu": np.where(ok, nu, np.inf)}
            keep = ok & (var >= np.quantile(var[ok], cfg.DENOISE_PLANTED_FLOOR_Q))
            scores["nu_floor"] = np.where(keep, nu, np.inf)
            for name, Gc in (("nu_lw", G_lw), ("nu_mp", G_mp)):
                v = enumerate_all(A, Gc, subsets)[0]
                scores[name] = np.where(np.isfinite(v), v, np.inf)
            rec = dict(part="planted", half_life=h, rep=rep, delta=delta, mp_replaced=n_low,
                       var_rel=var[p] / np.median(var[ok]), excluded_by_floor=not keep[p])
            # Rank of the planted support per method (NaN where its score is not finite)
            for m, sc in scores.items():
                if not np.isfinite(sc[p]):
                    rec[f"rank_{m}"] = np.nan
                    continue
                order = np.argsort(sc)                      # as exp05: default sort, inf last
                rank = np.empty(len(sc), int)
                rank[order] = np.arange(1, len(sc) + 1)
                rec[f"rank_{m}"] = rank[p]
            # exp05's rank, to check that plain nu gives it back
            rec["exp05_rank"] = ex05.loc[(h, rep), "planted_rank"]
            rows.append(rec)
            if n_cases is not None:
                log(f"  half-life {h} rep {rep}: {time.perf_counter() - t_c:.1f} s", flush=True)
        if h in cfg.DENOISE_PLANTED_HALF_LIVES:
            log(f"  half-life {h:g}: {cfg.PLANTED_REPS} cases", flush=True)
    B = pd.DataFrame(rows)
    return B


# Prints the planted-support ranks per half-life and method, sets the macros;
# returns how many cases match exp05's rank
def report_b(B, numbers):
    """Print the ranks of the planted support from part B's rows B, set the macros, return the number
    of cases whose rank with nu equals exp05's."""
    same = int((B.rank_nu == B.exp05_rank).sum())
    print(f"\nexp05 check: rank of the planted support with nu equal to exp05's in {same} of {len(B)} cases")
    print(f"rank of the planted support among the {len(list(combinations(range(cfg.N_ASSETS), cfg.K))):,} supports "
          f"(median; share ranked first); floor = q {cfg.DENOISE_PLANTED_FLOOR_Q:g}, excluded = the planted support "
          f"is below the floor; variance = in-sample variance of the planted basket over the median of all supports")
    print(f"  {'half-life':>9}" + "".join(f"{m:>18}" for m in METHODS) + f"{'excluded':>10}{'variance':>10}{'delta':>8}")
    # One row per half-life: median rank and share ranked first, per method
    for h, g in B.groupby("half_life"):
        line = f"  {h:>9g}"
        for m in METHODS:
            r = g[f"rank_{m}"]
            first = float((r == 1).mean())
            line += f"{r.median():>10.0f} ({100 * first:3.0f}%)"
            key = f"denoise_planted_{HL_TAGS[h]}_{m.replace('_', '')}"
            numbers.set(f"{key}_first", 100 * first, 0)
            if r.notna().any():
                numbers.set(f"{key}_rank", r.median(), 0)
        line += f"{100 * g.excluded_by_floor.mean():9.0f}%{g.var_rel.median():10.2f}{g.delta.median():8.3f}"
        numbers.set(f"denoise_planted_{HL_TAGS[h]}_excluded", 100 * g.excluded_by_floor.mean(), 0)
        numbers.set(f"denoise_planted_{HL_TAGS[h]}_var_rel", g.var_rel.median(), 2)
        print(line)
    print("  (median rank over the cases where the planted support is not excluded; NaN when it always is)")
    numbers.set("denoise_planted_exp_five_same", same, 0)
    return same


# ---------------------------------------------------------------- C
def part_c(numbers, log=print):
    """Deflated Sharpe ratio of the in-sample Sharpe of exp04's minimum-nu basket,
    and the walk-forward PBO."""
    prices = load_prices()
    wf = pd.read_csv(cfg.RESULTS / "exp04_walkforward.csv")
    # exp04's universes: same seed and draw order
    rng4 = np.random.default_rng(cfg.WF_SEED)
    unis = [rng4.choice(prices.columns, cfg.N_ASSETS, replace=False) for _ in range(cfg.WF_UNIVERSES)]
    # Trials = every K-subset; z = expected maximum of n_trials standard normals
    n_trials = len(list(combinations(range(cfg.N_ASSETS), cfg.K)))
    z = (1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e))
    rows, dev = [], 0.0
    L = cfg.Z_LOOKBACK
    for u, cols in enumerate(unis, 1):
        X = prices[cols].values
        for s, g in wf[wf.universe == u].groupby("step"):
            t = EXP24.tstep(s)
            S_in = X[t - cfg.T_IN:t]
            b = g[g.basket == "best"].iloc[0]
            sup = EXP24.parse(b.assets)
            W = support_nu(fit_var1(S_in), covariance(S_in), sup[None])[1]
            # In-sample trading as in exp04: first Z_LOOKBACK days as history, the rest traded
            r = backtest.run(S_in[:L], S_in[L:], sup, W[0])
            d = r["daily_net_pnl"]
            dev = max(dev, abs(EXP04.sharpe(d) - b.is_sharpe))
            sr = d.mean() / d.std(ddof=1)                       # per day, as the deflated Sharpe wants it
            # Skewness and Pearson kurtosis (3 for a normal), as they enter the deflated Sharpe ratio
            g3, g4 = skew(d), kurtosis(d, fisher=False)
            # Benchmark SR0: sd of the random supports' daily Sharpes times z
            rnd = g[g.basket != "best"]
            # exp04's in-sample Sharpes are annualised: back to daily before the variance
            v = np.nanvar(rnd.is_sharpe / np.sqrt(EXP04.DAYS_PER_YEAR), ddof=1)
            sr0 = np.sqrt(v) * z
            # Deflated Sharpe: P(true SR > SR0) given skewness, kurtosis and sample length
            dsr = norm.cdf((sr - sr0) * np.sqrt(len(d) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
            # Walk-forward PBO: relative rank omega of the best basket's OOS Sharpe in the step
            oos = np.concatenate([[b.oos_sharpe], rnd.oos_sharpe.to_numpy()])
            oos = np.where(np.isfinite(oos), oos, 0.0)          # a basket that never trades: Sharpe 0
            # omega = rank / (n + 1) in (0, 1); logit(omega) <= 0 when the best basket is not above the middle
            omega = rankdata(oos)[0] / (len(oos) + 1)
            rows.append(dict(part="overfit", universe=u, step=s, sr_is=sr * np.sqrt(EXP04.DAYS_PER_YEAR),
                             sr0=sr0 * np.sqrt(EXP04.DAYS_PER_YEAR), pnl_skew=g3, pnl_kurtosis=g4, days=len(d),
                             random_sr_sd=np.sqrt(v) * np.sqrt(EXP04.DAYS_PER_YEAR), dsr=dsr, omega=omega,
                             logit=np.log(omega / (1 - omega))))
    C = pd.DataFrame(rows)
    print(f"\nexp04 check: in-sample Sharpe of the minimum-nu basket recomputed, max |diff| {dev:.1e} ({len(C)} steps)")
    print(f"deflated Sharpe ratio (Bailey and Lopez de Prado 2014): {n_trials:,} trials; variance of the Sharpe across "
          f"trials from the {cfg.WF_RANDOM} random supports of the step (in sample); skewness and kurtosis of the daily "
          f"net P&L of the traded basket in sample ({int(C.days.median())} days, flat days included)")
    print(f"  in-sample Sharpe (annualised), median {C.sr_is.median():+.2f}; Sharpe expected from the best of "
          f"{n_trials:,} trials by chance, median {C.sr0.median():+.2f} (sd of the random Sharpes {C.random_sr_sd.median():.2f})")
    print(f"  DSR median {C.dsr.median():.3f}; share of steps with DSR > 0.95: {100 * (C.dsr > 0.95).mean():.0f}%; "
          f"skewness median {C.pnl_skew.median():+.2f}, kurtosis median {C.pnl_kurtosis.median():.1f}")
    print(f"probability of backtest overfitting, walk-forward version (NOT the full CSCV over subsets of periods): at "
          f"every step the relative rank omega of the minimum-nu basket among the {cfg.WF_RANDOM + 1} baskets of the "
          f"step (itself and the random ones) by out-of-sample Sharpe, lambda = log(omega / (1 - omega))")
    print(f"  PBO = share of steps with lambda <= 0: {100 * (C.logit <= 0).mean():.0f}%; omega median {C.omega.median():.2f}")
    (numbers.set("denoise_dsr_median", C.dsr.median(), 3).set("denoise_dsr_share", 100 * (C.dsr > 0.95).mean(), 0)
     .set("denoise_sr_is", C.sr_is.median(), 2).set("denoise_sr_chance", C.sr0.median(), 2)
     .set("denoise_sr_random_sd", C.random_sr_sd.median(), 2).set("denoise_pbo", 100 * (C.logit <= 0).mean(), 0)
     .set("denoise_omega_median", C.omega.median(), 2).set("denoise_trials", n_trials, 0))
    return C, dev


def main(trial=False):
    """Run parts A, B and C with their checks, print the tables and write results/exp25_denoising.csv and
    the macros. With trial=True, time a few queries of A and two cases of B, print an estimate, write nothing."""
    t0 = time.perf_counter()
    numbers = Numbers()
    print("=================== A. new selectors on exp24's layer", flush=True)
    print(f"warning: {MP_WARNING}")
    # Trial: one query per family for A, two cases of B, then estimates; writes nothing
    if trial:
        t1 = time.perf_counter()
        part_a(numbers, n_steps=1)
        ta = time.perf_counter() - t1
        t1 = time.perf_counter()
        part_b(numbers, n_cases=2)
        tb = (time.perf_counter() - t1) / 2
        # an S&P 500 query enumerates 142,506 supports; the 5 sector sheets of a step 90,385 in all
        # 155 = 31 test steps x 5 universes: the pairs (one S&P 500 query, one sector query) that ta times once
        print(f"\ntrial: part A {ta:.0f} s for the first S&P 500 and the first sector query; part B {tb:.1f} s per case; "
              f"estimate: A at most {155 * ta * 1.13 / 60:.0f} min (every query as an S&P 500 one), B "
              f"{len(cfg.DENOISE_PLANTED_HALF_LIVES) * cfg.PLANTED_REPS * tb / 60:.0f} min, C about 1 min")
        return
    # A: the checks against exp24, exp08 and scipy must pass before the tables
    T, I, daily, rnd_daily, dev24, dev_lab, dev_cl = part_a(numbers)
    print(f"\nchecks: nu_min and random rows equal to exp24's (net return, Sharpe, variance, half-life, phi2), max |diff| "
          f"{dev24:.1e}; selected exp08 candidates, labels recomputed, max |diff| {dev_lab:.1e}; cleaned nu vectorised vs "
          f"scipy on {cfg.DENOISE_CHECK_N} supports, max |diff| {dev_cl:.1e}")
    # Share of each new selector's supports that are not exp08 candidates
    out_share = T[T.selector.isin(NEW)].groupby("selector").in_candidates.apply(lambda x: 1 - x.mean())
    print("supports outside exp08's candidates: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in out_share.items()))
    assert dev24 < 1e-9 and dev_lab < 1e-9 and dev_cl < 1e-9
    S = report_a(T, I, daily, rnd_daily, numbers)
    print(f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    t1 = time.perf_counter()
    print("\n=================== B. the simulator (exp05's planted universes)", flush=True)
    B = part_b(numbers)
    same = report_b(B, numbers)
    assert same == len(B), "nu does not give back exp05"
    print(f"({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    t1 = time.perf_counter()
    print("\n=================== C. overfitting on exp04", flush=True)
    C, dev = part_c(numbers)
    assert dev < 1e-9
    print(f"({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # One CSV with every part, then the LaTeX macros
    out = pd.concat([T.assign(part="selection"), S.assign(part="summary"), I.assign(part="cleaning"), B, C],
                    ignore_index=True)
    lead = ["part", "family", "selector", "universe", "step"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp25_denoising.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time one step of A and two cases of B, write nothing")
    main(ap.parse_args().trial)
