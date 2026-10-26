"""The deflated nu: White's (2000) reality check applied to the minimum of nu.

The minimum of nu over all supports is low even without any structure (the
lottery effect). The test asks whether the observed minimum is lower than what
the same data give without any dependence in time. At every step and universe:
the daily changes of the series nu is computed on (log prices; yields for the
Treasury) in the in-sample window are resampled B times with replacement, whole
days at a time (every series of a day together: volatilities, tails and
same-day correlations stay, every dependence in time goes); the levels are
rebuilt from the first true day, VAR(1) and Gamma_0 estimated as always, every
support enumerated and the minimum nu kept. p = (1 + replicas with a minimum
<= the true one) / (B + 1); the basket beats chance if p <= DEFL_ALPHA.
B = DEFL_B_LARGE where the supports are more than DEFL_B_CUTOFF (then p <= 0.05
means below every replica), DEFL_B_SMALL elsewhere.

(a) The simulator, power and level: exp05's planted universes (its draws, as
    exp25 part B) at DEFL_HALF_LIVES, and DEFL_NOISE_UNIVERSES universes of pure
    random walks (DEFL_SEED).
(b) Real data: exp24's layer (S&P 500 universes and sector sheets, test steps
    from BASE_FIRST_TEST_STEP), the Treasury yields (exp14's steps), the
    exchange rates (exp26's U1, U2, U3), the corrected energy futures (exp23).
(c) Trading with the frozen rule on the same steps: the minimum-nu basket
    always; only at the steps where it beats chance (otherwise no position);
    the random supports of the source experiment (its draws, replayed). Costs
    as the source experiment of each dataset.

--trial times one step of every dataset; --reuse loads the cached resamplings
(results/exp27_cache).
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

import config as cfg
from src import rates
from src.data_io import load_yields, load_ecb_fx, load_futures
from src.estimation import fit_var1, covariance, predictability_matrix
from src.features import support_nu, basket, phi2_rows, half_life_rows
from src.simulate import planted_universe, random_walks
from src.reporting import Numbers, p_value


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """The module experiments/<name>.py, executed once (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Source experiments: their data, steps, trading layers and random draws are reused
EXP24 = _load("exp24_final_comparison")      # load_family, contexts, trade, drawn_reference
EXP23 = _load("exp23_energy_futures")        # steps, trade_one, BASE, commodity
EXP26 = _load("exp26_fx")                    # steps, trade
EXP04, EXP08, EXP16 = _load("exp04_walkforward"), EXP24.EXP08, _load("exp16_treasury_deep")
# Resamplings cached per dataset (--reuse); the *_TAGS are the names used in macro keys
CACHE = cfg.RESULTS / "exp27_cache"
R = cfg.WF_RANDOM
TEST = cfg.BASE_FIRST_TEST_STEP
DATASETS = ("spx", "sector", "tsy", "fx_U1", "fx_U2", "fx_U3", "energy")
D_TAGS = {"spx": "spx", "sector": "sector", "tsy": "tsy", "fx_U1": "fxuone", "fx_U2": "fxutwo",
          "fx_U3": "fxuthree", "energy": "energy"}
UNITS = {"tsy": "bp of basket"}
STRATEGIES = ("always", "only_if", "only_if_signs", "random")
SIM_TAGS = {"1": "one", "2": "two", "3": "three", "5": "five", "noise": "noise"}
SUBSETS = {}


# All K-subsets of n assets, built once per n and cached in SUBSETS
def subsets(n):
    """Every K-subset of range(n) as a (C(n, K), K) integer array, in lexicographic order."""
    if n not in SUBSETS:
        SUBSETS[n] = np.array(list(combinations(range(n), cfg.K)))
    return SUBSETS[n]


# ---------------------------------------------------------------- the test
def min_nu(A, G, sub, block=50_000):
    """Minimum nu over the supports and where it is: support_nu's computation
    (same numerator, same positive-definiteness rule) without the weights.

    A is the (N, N) VAR(1) matrix, G = Gamma_0 (N, N), sub the (m, K) supports.
    Returns (minimum nu, row of sub where it is reached); (inf, -1) if no
    support has a positive-definite Gamma_0 block."""
    M = predictability_matrix(A, G)
    best, arg = np.inf, -1
    # In blocks to bound memory: nu = min eigenvalue of L^-1 M L^-T, L = chol(Gamma_0)
    for a in range(0, len(sub), block):
        S = sub[a:a + block]
        # The (K, K) blocks of M = A Gamma_0 A' and of Gamma_0 on each support of the block
        Mss = M[S[:, :, None], S[:, None, :]]
        Gss = G[S[:, :, None], S[:, None, :]]
        Gss = (Gss + Gss.transpose(0, 2, 1)) / 2
        ev = np.linalg.eigvalsh(Gss)
        # Near-singular Gamma_0: set to I so Cholesky runs, then excluded with nu = inf
        ok = ev[:, 0] > 1e-14 * np.abs(ev[:, -1])
        Gss[~ok] = np.eye(Gss.shape[1])
        Li = np.linalg.inv(np.linalg.cholesky(Gss))
        C = Li @ Mss @ Li.transpose(0, 2, 1)
        nu = np.linalg.eigvalsh((C + C.transpose(0, 2, 1)) / 2)[:, 0]
        nu[~ok] = np.inf
        i = int(np.argmin(nu))
        if nu[i] < best:
            best, arg = float(nu[i]), a + i
    return best, arg


# Number of replicas B for a universe with m supports (fewer where the supports are many)
def n_boot(m):
    """DEFL_B_LARGE replicas if m > DEFL_B_CUTOFF supports, DEFL_B_SMALL otherwise."""
    return cfg.DEFL_B_LARGE if m > cfg.DEFL_B_CUTOFF else cfg.DEFL_B_SMALL


def deflate(S_in, rng, null="bootstrap"):
    """The reality check on one in-sample window (T_IN x N levels). Replicas:
    "bootstrap" resamples whole days with replacement; "signs" multiplies the
    whole vector of each day by an independent +-1 (covariance, tails and
    volatility clustering kept, linear serial dependence gone).

    rng is the generator of the replicas. Returns one row: number of supports,
    B, the true minimum nu and its support (row index and asset columns), p,
    whether p <= DEFL_ALPHA, median and minimum of the replicas' minima."""
    sub = subsets(S_in.shape[1])
    nu0, i0 = min_nu(fit_var1(S_in), covariance(S_in), sub)
    B = n_boot(len(sub))
    # Each replica: transform daily changes, rebuild levels from day one, refit, min nu
    dX = np.diff(S_in, axis=0)
    reps = np.empty(B)
    for b in range(B):
        # Days drawn with replacement (whole rows of dX), or each row times one sign
        if null == "bootstrap":
            moves = dX[rng.integers(0, len(dX), len(dX))]
        else:
            moves = dX * rng.choice([-1.0, 1.0], size=(len(dX), 1))
        Xs = np.vstack([S_in[:1], S_in[0] + np.cumsum(moves, axis=0)])
        reps[b] = min_nu(fit_var1(Xs), covariance(Xs), sub)[0]
    # Reality-check p-value: replicas whose minimum is at least as low as the true one
    p = (1 + int(np.sum(reps <= nu0))) / (B + 1)
    return dict(supports=len(sub), B=B, nu_true=nu0, best=int(i0), best_assets=" ".join(map(str, sub[i0])),
                p=p, beats=p <= cfg.DEFL_ALPHA, rep_median=float(np.median(reps)), rep_min=float(reps.min()))


# ---------------------------------------------------------------- the data, step by step
def sim_queries():
    """exp05's planted universes at DEFL_HALF_LIVES (its generator, every draw
    replayed), then the pure random walks of DEFL_SEED."""
    # Every exp05 half-life is drawn, so the generator stays in step; only some are kept
    rng = np.random.default_rng(cfg.PLANTED_SEED)
    for h in cfg.PLANTED_HALF_LIVES:
        for rep in range(1, cfg.PLANTED_REPS + 1):
            X, S, _ = planted_universe(cfg.N_ASSETS, cfg.K, cfg.T_IN + cfg.T_OUT, h, rng)
            if h in cfg.DEFL_HALF_LIVES:
                yield dict(group=f"{h:g}", rep=rep, S_in=X[:cfg.T_IN], planted=" ".join(map(str, S)))
    # The random walks use child 0 of DEFL_SEED (the replicas use the others, see main)
    rng_n = np.random.default_rng(np.random.SeedSequence(cfg.DEFL_SEED).spawn(9)[0])
    for rep in range(1, cfg.DEFL_NOISE_UNIVERSES + 1):
        X = random_walks(cfg.T_IN + cfg.T_OUT, cfg.N_ASSETS, rng_n)
        yield dict(group="noise", rep=rep, S_in=X[:cfg.T_IN], planted="")


def real_queries(name, data):
    """(universe, step, S_in, S_out) of one dataset, in the source experiment's order."""
    # exp24's layer: only the test steps (s >= BASE_FIRST_TEST_STEP)
    if name in ("spx", "sector"):
        D, ctx = data[name]
        for (u, s), c in ctx.items():
            if s >= TEST:
                yield u, s, c["S_in"], c["S_out"]
    # Every step of the source experiment: decision day t, in sample the T_IN days before it,
    # out of sample t to t + T_OUT - 1
    elif name == "tsy":
        X = data["tsy"].values
        for s, t in enumerate(EXP16.steps(len(X)), 1):
            yield "tsy", s, X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
    elif name.startswith("fx_"):
        X = data[name].values
        for s, t in enumerate(EXP26.steps(len(X)), 1):
            yield name[3:], s, X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
    else:
        X = data["energy"][0].values
        for s, t in enumerate(EXP23.steps(len(X)), 1):
            yield "energy", s, X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]


# Every real dataset: exp24's families with their contexts, Treasury, FX universes, energy
def load_data():
    """Dict of the datasets: 'spx' and 'sector' -> (exp24's table, its contexts per
    (universe, step)); 'tsy' -> yields; 'fx_U1'... -> log FX prices of each universe;
    'energy' -> (log prices of the futures, roll days per commodity)."""
    prices = {name: px for _, name, px in EXP08.universes()}
    data = {}
    for fam in EXP24.FAMILIES:
        D = EXP24.load_family(fam)
        data[fam] = (D, EXP24.contexts(D, prices))
    data["tsy"] = load_yields()
    X = load_ecb_fx()
    for u, out in cfg.FX_UNIVERSES.items():
        data[f"fx_{u}"] = X[[c for c in X.columns if c not in out]]
    Xe, d = load_futures(details=True)
    data["energy"] = (Xe, d["rolls"])
    return data


# The test on every query of a dataset under one null, saved to the cache (or read from
# it with reuse). Returns the table and whether it came from the cache.
def run_deflation(name, queries, rng, reuse, log=print, null="bootstrap"):
    """deflate() on every query (dicts with S_in and descriptive keys), one row each.

    The cache file is results/exp27_cache/<name>.parquet (signs_<name>.parquet for
    the random-sign null). Returns (table, True if read from the cache)."""
    path = CACHE / (f"{name}.parquet" if null == "bootstrap" else f"signs_{name}.parquet")
    if reuse and path.exists():
        return pd.read_parquet(path), True
    rows, t0 = [], time.perf_counter()
    for q in queries:
        meta = {k: v for k, v in q.items() if k not in ("S_in", "S_out")}
        rows.append(dict(dataset=name, **meta, **deflate(q["S_in"], rng, null)))
        if len(rows) % 10 == 0:
            log(f"    {name}: {len(rows)} done, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    out = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out, False


# ---------------------------------------------------------------- trading
def trading(name, data, Dq, Dq_signs):
    """Per step: the minimum-nu basket and the source experiment's random
    supports, with its trading layer and costs. Returns per-step rows, the
    daily net P&L per universe, and the gaps from the source CSVs.

    Dq and Dq_signs are run_deflation's tables of the dataset under the two
    nulls. The daily P&L is in dollars; step_row divides it by the unit
    (CAPITAL, or RATES_DV01 for the Treasury: bp of basket value). The gap is
    the largest absolute difference from the source experiment (1 where a
    basket differs)."""
    rows, daily, gaps = [], {}, []
    # Verdict of the test at each step, under each null: it gates the 'only if' strategies
    beats = Dq.set_index(["universe", "step"]).beats
    bs = Dq_signs.set_index(["universe", "step"]).beats                    # the random-sign null
    if name in ("spx", "sector"):
        # S&P 500: exp24's trade; gaps compare the basket and the nets with exp24's CSV
        rng = REPLAY["exp24"]
        D, ctx = data[name]
        ex = EX["exp24"]
        for (u, s), c in ctx.items():
            if s < TEST:
                continue
            ref, rd = EXP24.drawn_reference(D, c, rng)       # exp24's random series, replayed
            sup = EXP24.parse(Dq.set_index(["universe", "step"]).best_assets.loc[(u, s)])
            m, d = EXP24.trade(c, sup)
            # Gaps: net return and support of the basket, then costs and gross P&L of the random series
            r24 = ex.loc[(name, "nu_min", u, s)]
            gaps.append(max(abs(m["oos_net_return"] - r24.oos_net_return),
                            float(" ".join(map(str, sup)) != r24.assets)))
            rr = ex.loc[(name, "random", u, s)]
            gaps.append(max(abs(ref["costs"] - rr.costs), abs(ref["gross_pnl"] - rr.gross_pnl)))
            rows.append(step_row(name, u, s, m["gross_pnl"], m["costs"], d, beats[(u, s)], rd, beats_signs=bs[(u, s)], unit=cfg.CAPITAL))
            add_daily(daily, u, d, beats[(u, s)], rd, bs[(u, s)])
    elif name == "tsy":
        # Treasury: rates.run, P&L over RATES_DV01 (bp); checked against exp22's base
        rng = REPLAY["exp22"]
        ex = EX["exp22"]
        X = data["tsy"].values
        sub = subsets(X.shape[1])
        for s, t in enumerate(EXP16.steps(len(X)), 1):
            S_in, S_out = X[t - cfg.T_IN:t], X[t:t + cfg.T_OUT]
            # Every support scored again (the weights are needed); minimum nu among the valid ones
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), sub)
            valid = np.flatnonzero(np.isfinite(nu))
            best = int(valid[np.argmin(nu[valid])])
            rand = rng.choice(valid, min(R, len(valid)), replace=False)      # exp22's draws
            r = rates.run(S_in, S_out, sub[best], W[best])
            rd = np.array([rates.run(S_in, S_out, sub[i], W[i])["daily_net_pnl"] for i in rand])
            e = ex[ex.step == s]
            # Gaps: net bp of the basket, median net bp of the random supports, the basket's index
            gaps.append(max(abs(r["net_bp"] - e[e.basket == "best"].net_bp.iloc[0]),
                            abs(np.median(rd.sum(1)) / cfg.RATES_DV01 - e[e.selection == "random"].net_bp.median()),
                            float(best != int(Dq[Dq.step == s].best.iloc[0]))))
            rows.append(step_row(name, "tsy", s, r["gross_pnl"], r["costs"], r["daily_net_pnl"],
                                 beats[("tsy", s)], rd, beats_signs=bs[("tsy", s)], unit=cfg.RATES_DV01))
            add_daily(daily, "tsy", r["daily_net_pnl"], beats[("tsy", s)], rd, bs[("tsy", s)])
    elif name.startswith("fx_"):
        # Exchange rates: exp26's trade and draws, one generator per universe
        u = name[3:]
        rng = REPLAY[name]
        ex = EX["exp26"]
        X = data[name]
        V, cols = X.values, list(X.columns)
        sub = subsets(V.shape[1])
        for s, t in enumerate(EXP26.steps(len(V)), 1):
            S_in, S_out = V[t - cfg.T_IN:t], V[t:t + cfg.T_OUT]
            nu, Wn = support_nu(fit_var1(S_in), covariance(S_in), sub)
            valid = np.flatnonzero(np.isfinite(nu))
            rand = rng.choice(valid, R, replace=False)                       # exp26's draws
            best = int(valid[np.argmin(nu[valid])])
            m, r = EXP26.trade(S_in, S_out, sub[best], Wn[best])
            rr = [EXP26.trade(S_in, S_out, sub[i], Wn[i])[1] for i in rand]
            rd = np.array([x["daily_net_pnl"] for x in rr])
            e = ex.loc[(u, s)]
            # Gaps: net P&L of the basket, median net P&L of the random supports, the basket's currencies
            gaps.append(max(abs(m["net_pnl"] - e[e.selector == "nu_min"].net_pnl.iloc[0]),
                            abs(np.median([x["net_pnl"] for x in rr]) - e[e.selector == "random"].net_pnl.iloc[0]),
                            float(" ".join(cols[j] for j in sub[best]) != e[e.selector == "nu_min"].assets.iloc[0])))
            rows.append(step_row(name, u, s, m["gross_pnl"], m["costs"], r["daily_net_pnl"], beats[(u, s)], rd,
                                 beats_signs=bs[(u, s)], unit=cfg.CAPITAL))
            add_daily(daily, u, r["daily_net_pnl"], beats[(u, s)], rd, bs[(u, s)])
    else:
        # Energy futures: exp23's base variant, roll costs added to the trading costs
        rng = REPLAY["exp23"]
        ex = EX["exp23"]
        Xe, rolls = data["energy"]
        V, cols = Xe.values, list(Xe.columns)
        # Roll-day mask (days x contracts): each contract takes the roll days of its commodity
        RM = np.column_stack([rolls[EXP23.commodity(c)].values for c in cols])
        sub = subsets(V.shape[1])
        for s, t in enumerate(EXP23.steps(len(V)), 1):
            S_in, S_out = V[t - cfg.T_IN:t], V[t:t + cfg.T_OUT]
            nu, W = support_nu(fit_var1(S_in), covariance(S_in), sub)
            valid = np.flatnonzero(np.isfinite(nu))
            best = int(valid[np.argmin(nu[valid])])
            rand = rng.choice(valid, min(R, len(valid)), replace=False)      # exp23's draws (base variant)
            ov = dict(EXP23.BASE)
            m, d, _, _ = EXP23.trade_one(S_in, S_out, sub[best], W[best], RM[t:t + cfg.T_OUT], ov)
            rr = [EXP23.trade_one(S_in, S_out, sub[i], W[i], RM[t:t + cfg.T_OUT], ov) for i in rand]
            rd = np.array([x[1] for x in rr])
            e = ex[ex.step == s]
            # Gaps: net P&L of the basket, median net P&L of the random supports
            gaps.append(max(abs(m["net_pnl"] - e[e.basket == "best"].net_pnl.iloc[0]),
                            abs(np.median([x[0]["net_pnl"] for x in rr]) - e[e.basket != "best"].net_pnl.median())))
            rows.append(step_row(name, "energy", s, m["gross_pnl"], m["costs"] + m["roll_costs"], d,
                                 beats[("energy", s)], rd, beats_signs=bs[("energy", s)], unit=cfg.CAPITAL))
            add_daily(daily, "energy", d, beats[("energy", s)], rd, bs[("energy", s)])
    return pd.DataFrame(rows), daily, max(gaps)


def step_row(name, u, s, gross, costs, d, beats, rd, unit, beats_signs=False):
    """One step: the basket always, only if it beats chance (resampled days;
    random signs), and the random median.

    gross and costs are the step's totals, d the basket's daily net P&L (T_OUT,),
    rd the random supports' (one row each), all in dollars; net, gross and costs
    are divided by unit. A gated strategy that stays out books 0."""
    net = d.sum()
    signs = dict(beats_signs=bool(beats_signs), only_if_signs_net=net / unit if beats_signs else 0.0,
                 only_if_signs_gross=gross / unit if beats_signs else 0.0,
                 only_if_signs_costs=costs / unit if beats_signs else 0.0,
                 only_if_signs_position=bool(beats_signs and np.any(d != 0)))
    return dict(dataset=name, universe=u, step=s, unit=unit, beats=bool(beats),
                always_net=net / unit, always_gross=gross / unit, always_costs=costs / unit,
                always_position=bool(np.any(d != 0)),
                only_if_net=net / unit if beats else 0.0, only_if_gross=gross / unit if beats else 0.0,
                only_if_costs=costs / unit if beats else 0.0, only_if_position=bool(beats and np.any(d != 0)),
                random_net=float(np.median(rd.sum(1))) / unit, random_position=float(np.median(np.any(rd != 0, axis=1))),
                **signs)


# Append one step's daily net P&L per strategy; zeros where the gated basket stays out
def add_daily(daily, u, d, beats, rd, beats_signs=False):
    """daily[(strategy, universe)] gets d, zeros or rd (random: one row per support)."""
    daily.setdefault(("always", u), []).append(d)
    daily.setdefault(("only_if", u), []).append(d if beats else np.zeros_like(d))
    daily.setdefault(("only_if_signs", u), []).append(d if beats_signs else np.zeros_like(d))
    daily.setdefault(("random", u), []).append(rd)


def trade_summary(name, T, daily):
    """Totals over the contiguous walk-forward (mean over the universes), the
    whole-period Sharpe (median over the universes; random: median over its
    series), steps with a position, Wilcoxon per step against 'always'.

    T is trading()'s per-step table, daily its daily P&L. Returns per strategy
    a dict of net, gross, costs (% of capital; bp of basket for the Treasury),
    sharpe (annualised, exp04's), positions and, except for 'always', p."""
    unis = sorted(T.universe.unique())
    pct = 1.0 if name == "tsy" else 100.0                   # tsy in bp of basket value, the rest in % of capital
    out = {}
    for st in STRATEGIES:
        per_u = T.groupby("universe")
        if st == "random":
            # The steps side by side: random series j of a universe is its j-th draw at every step
            series = {u: np.concatenate(daily[("random", u)], axis=1) for u in unis}
            sh = np.median([np.median([EXP04.sharpe(x) for x in series[u]]) for u in unis])
            out[st] = dict(net=pct * per_u.random_net.sum().mean(), gross=np.nan, costs=np.nan, sharpe=sh,
                           positions=per_u.random_position.sum().mean())
        else:
            sh = np.median([EXP04.sharpe(np.concatenate(daily[(st, u)])) for u in unis])
            out[st] = dict(net=pct * per_u[f"{st}_net"].sum().mean(), gross=pct * per_u[f"{st}_gross"].sum().mean(),
                           costs=pct * per_u[f"{st}_costs"].sum().mean(), sharpe=sh,
                           positions=per_u[f"{st}_position"].sum().mean())
        # Paired per step: each strategy's net against always trading the basket
        if st != "always":
            d = (T[f"{st}_net"] - T.always_net).to_numpy()
            out[st]["p"] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return out


# replays of the source experiments' random draws, set in main
REPLAY, EX = {}, {}


# Rebuild the source experiments' generators (same seeds and children), load their CSVs
def setup_replays():
    """Fill REPLAY (one generator per source) and EX (the source CSVs, indexed)."""
    # The children the source experiments give to their random supports: exp24's first
    # (random series), exp22's first (all 11 series, K = 5), exp26's first (the walks),
    # spawned per universe, exp23's second (random supports of the 16 series)
    REPLAY["exp24"] = np.random.default_rng(np.random.SeedSequence(cfg.FINAL_SEED).spawn(5)[0])
    REPLAY["exp22"] = np.random.default_rng(np.random.SeedSequence(cfg.TSYTRADE_SEED).spawn(3)[0])
    s_walk = np.random.SeedSequence(cfg.FX_SEED).spawn(2)[0]
    for u, sw in zip(cfg.FX_UNIVERSES, s_walk.spawn(len(cfg.FX_UNIVERSES))):
        REPLAY[f"fx_{u}"] = np.random.default_rng(sw)
    REPLAY["exp23"] = np.random.default_rng(np.random.SeedSequence(cfg.ENERGY_SEED).spawn(3)[1])
    # Source results: trading() checks its baskets and nets against them (the gaps)
    e24 = pd.read_csv(cfg.RESULTS / "exp24_final_comparison.csv", low_memory=False)
    e24 = e24[e24.part == "selection"].astype({"step": int, "universe": str})
    EX["exp24"] = e24.set_index(["family", "selector", "universe", "step"])
    e22 = pd.read_csv(cfg.RESULTS / "exp22_treasury_trading.csv")
    EX["exp22"] = e22[e22.variant == "base"]
    e26 = pd.read_csv(cfg.RESULTS / "exp26_fx.csv", low_memory=False)
    EX["exp26"] = e26[e26.part == "walk"].astype({"step": int}).set_index(["universe", "step"])
    e23 = pd.read_csv(cfg.RESULTS / "exp23_energy_trading.csv")
    EX["exp23"] = e23[e23.variant == "base"]


# --trial: time the test on one universe of the simulator and one step of every dataset,
# then extrapolate to the full run; writes nothing
def trial():
    """Print the time of one simulated universe and of the first step of every dataset,
    and the estimated minutes of the full run (one null)."""
    t0 = time.perf_counter()
    data = load_data()
    print(f"data: {time.perf_counter() - t0:.0f} s", flush=True)
    rng = np.random.default_rng(0)
    est = {}
    q = next(iter(sim_queries()))
    t1 = time.perf_counter()
    deflate(q["S_in"], rng)
    t_sim = time.perf_counter() - t1
    est["simulator"] = t_sim * (len(cfg.DEFL_HALF_LIVES) * cfg.PLANTED_REPS + cfg.DEFL_NOISE_UNIVERSES)
    for name in DATASETS:
        qs = list(real_queries(name, data))
        n_steps = len({s for _, s, _, _ in qs})
        first = [x for x in qs if x[1] == qs[0][1]]           # every universe of the first step
        t1 = time.perf_counter()
        for _, _, S_in, _ in first:
            deflate(S_in, rng)
        est[name] = (time.perf_counter() - t1) * n_steps
        print(f"  {name}: one step ({len(first)} universes) {time.perf_counter() - t1:.1f} s; {n_steps} steps", flush=True)
    tot = sum(est.values()) / 60
    print("estimates (min): " + ", ".join(f"{k} {v / 60:.1f}" for k, v in est.items()) + f"; total {tot:.0f} min "
          f"plus a few minutes of trading")


def oos_persistence(name, data, Dq):
    """phi2 and half-life out of sample of the minimum-nu basket at every step."""
    best = Dq.set_index(["universe", "step"]).best_assets
    rows = []
    # Weights fitted in sample, basket value over the T_OUT days after the decision day
    for u, s, S_in, S_out in real_queries(name, data):
        sup = np.array(best.loc[(u, s)].split(), dtype=np.int64)
        W = support_nu(fit_var1(S_in), covariance(S_in), sup[None])[1]
        p2 = phi2_rows(basket(S_out, sup[None], W))[0]
        rows.append(dict(dataset=name, universe=u, step=s, oos_phi2=p2,
                         oos_half_life=half_life_rows(np.array([p2]))[0]))
    return pd.DataFrame(rows)


# The two nulls of the test: whole days resampled, or each day's vector sign-flipped
NULLS = {"bootstrap": "resampled days", "signs": "random signs"}
N_TAGS = {"bootstrap": "days", "signs": "signs"}


# The whole experiment: (a) simulator, (b) real data and persistence, (c) trading, outputs
def main(reuse=False):
    """Run (a), (b), (c); write results/exp27_deflated_nu.csv and the defl_* macros.

    reuse=True reads the resamplings from results/exp27_cache where present."""
    t0 = time.perf_counter()
    numbers = Numbers()
    seqs = np.random.SeedSequence(cfg.DEFL_SEED).spawn(17)
    # 0 noise universes; 1 simulator and 2-8 datasets for the resampled days; 9 and 10-16 for the random signs
    names = ("sim", *DATASETS)
    rng = {"bootstrap": {n: np.random.default_rng(s) for n, s in zip(names, seqs[1:9])},
           "signs": {n: np.random.default_rng(s) for n, s in zip(names, seqs[9:17])}}

    # ---- (a)
    t1 = time.perf_counter()
    print("=================== (a) the simulator: power and level, the two nulls", flush=True)
    A = {nl: run_deflation("simulator", sim_queries(), rng[nl]["sim"], reuse, null=nl)[0] for nl in NULLS}
    # Consistency: the true minimum must be exp05's best and the same under both nulls
    ex05 = pd.read_csv(cfg.RESULTS / "exp05_planted.csv").set_index(["half_life", "rep"])
    pl = A["bootstrap"][A["bootstrap"].group != "noise"]
    same05 = int(sum(r.best_assets == ex05.loc[(float(r.group), r.rep), "best"] for r in pl.itertuples()))
    same_nulls = bool((A["bootstrap"].best_assets == A["signs"].best_assets).all()
                      and np.allclose(A["bootstrap"].nu_true, A["signs"].nu_true, rtol=0, atol=0))
    print(f"  exp05 check: the true minimum-nu support equals exp05's best in {same05} of {len(pl)} planted universes; "
          f"the two nulls see the same true minimum in every universe: {same_nulls}")
    assert same05 == len(pl) and same_nulls
    print(f"  B = {A['bootstrap'].B.iloc[0]} replicas ({A['bootstrap'].supports.iloc[0]:,} supports); the planted "
          f"support is the minimum in {int((pl.best_assets == pl.planted).sum())} of {len(pl)}")
    print(f"  {'universes':<14}{'n':>4}{'beats chance':>22}{'p median':>18}{'nu true':>9}{'nu replicas':>18}")
    print(f"  {'':<18}" + "".join(f"{'days':>11}{'signs':>8}" for _ in range(2)) + f"{'':>9}{'days':>10}{'signs':>8}")
    # Power on the planted half-lives, level on the random walks: share that beats chance
    for g in A["bootstrap"].group.unique():
        h = {nl: A[nl][A[nl].group == g] for nl in NULLS}
        lab = f"half-life {g}" if g != "noise" else "random walks"
        b, sg = h["bootstrap"], h["signs"]
        print(f"  {lab:<14}{len(b):>4}{100 * b.beats.mean():10.0f}%{100 * sg.beats.mean():7.0f}%"
              f"{b.p.median():11.3f}{sg.p.median():8.3f}{b.nu_true.median():9.3f}{b.rep_median.median():10.3f}"
              f"{sg.rep_median.median():8.3f}")
        key = f"defl_sim_{SIM_TAGS[g]}"
        (numbers.set(f"{key}_beats", 100 * b.beats.mean(), 0).set(f"{key}_p", b.p.median(), 3)
         .set(f"{key}_nu", b.nu_true.median(), 3).set(f"{key}_nu_rep", b.rep_median.median(), 3)
         .set(f"{key}_beats_signs", 100 * sg.beats.mean(), 0).set(f"{key}_p_signs", sg.p.median(), 3)
         .set(f"{key}_nu_rep_signs", sg.rep_median.median(), 3))
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # ---- (b)
    t1 = time.perf_counter()
    print("\n=================== (b) real data, the two nulls", flush=True)
    data = load_data()
    Bq = {nl: {} for nl in NULLS}
    # The test at every step of every dataset, under each null (or from the cache)
    for nl in NULLS:
        for name in DATASETS:
            qs = ({"universe": u, "step": s, "S_in": S_in} for u, s, S_in, _ in real_queries(name, data))
            Bq[nl][name], hit = run_deflation(name, qs, rng[nl][name], reuse, null=nl)
            print(f"  {NULLS[nl]}, {name}: {len(Bq[nl][name])} queries ({(time.perf_counter() - t1) / 60:.1f} min"
                  f"{', cached' if hit else ''})", flush=True)
    # The two nulls share the true data, so the true minimum-nu support must coincide
    same = all((Bq["bootstrap"][n].best_assets == Bq["signs"][n].best_assets).all() for n in DATASETS)
    print(f"  the two nulls see the same true minimum at every step: {same}")
    assert same
    print(f"\n  {'dataset':<9}{'queries':>8}{'supports':>10}{'B':>4}{'beats chance':>16}{'p median':>16}{'nu true':>9}"
          f"{'nu replicas':>16}")
    print(f"  {'':<31}" + f"{'days':>8}{'signs':>8}" * 2 + f"{'':>9}{'days':>8}{'signs':>8}")
    for name in DATASETS:
        b, sg = Bq["bootstrap"][name], Bq["signs"][name]
        print(f"  {name:<9}{len(b):>8}{int(b.supports.median()):>10,}{int(b.B.median()):>4}{100 * b.beats.mean():7.0f}%"
              f"{100 * sg.beats.mean():7.0f}%{b.p.median():8.3f}{sg.p.median():8.3f}{b.nu_true.median():9.3f}"
              f"{b.rep_median.median():8.3f}{sg.rep_median.median():8.3f}")
        key = f"defl_{D_TAGS[name]}"
        (numbers.set(f"{key}_queries", len(b), 0).set(f"{key}_beats", 100 * b.beats.mean(), 0)
         .set(f"{key}_p", b.p.median(), 3).set(f"{key}_nu", b.nu_true.median(), 3)
         .set(f"{key}_nu_rep", b.rep_median.median(), 3)
         .set(f"{key}_beats_signs", 100 * sg.beats.mean(), 0).set(f"{key}_p_signs", sg.p.median(), 3)
         .set(f"{key}_nu_rep_signs", sg.rep_median.median(), 3))
    for nl in NULLS:
        sec = Bq[nl]["sector"]
        print(f"  sector sheets one by one, {NULLS[nl]}: " + "; ".join(
            f"{u} {100 * h.beats.mean():.0f}% (B = {h.B.iloc[0]})" for u, h in sec.groupby("universe")))

    # ---- does the test select structure that persists?
    print("\n  persistence out of sample of the minimum-nu basket, steps that beat chance vs the others: medians of "
          "phi2 and half-life out of sample; p = Mann-Whitney on phi2, two-sided")
    print(f"  {'dataset':<9}{'null':<15}{'beat / not':>11}{'phi2 beat':>10}{'phi2 not':>9}{'hl beat':>9}{'hl not':>8}{'p':>8}")
    pers = []
    for name in DATASETS:
        # OOS phi2 of the min-nu basket (same under both nulls), by each null's verdict
        Pq = oos_persistence(name, data, Bq["bootstrap"][name])
        for nl in NULLS:
            bt = Bq[nl][name].set_index(["universe", "step"]).beats
            m = Pq.assign(beats=[bool(bt[(u, s)]) for u, s in zip(Pq.universe, Pq.step)])
            yes, no = m[m.beats], m[~m.beats]
            p = mannwhitneyu(yes.oos_phi2, no.oos_phi2).pvalue if len(yes) and len(no) else np.nan
            # Eight-character cell, a dash where the median is NaN (an empty group)
            f = lambda x: "       -" if not np.isfinite(x) else f"{x:8.3f}"
            print(f"  {name:<9}{NULLS[nl]:<15}{len(yes):>5} /{len(no):>4}{f(yes.oos_phi2.median()):>10}"
                  f"{f(no.oos_phi2.median()):>9}{yes.oos_half_life.median():9.1f}{no.oos_half_life.median():8.1f}"
                  f"{(f'{p:8.4f}' if np.isfinite(p) else '       -')}")
            key = f"defl_persist_{D_TAGS[name]}_{N_TAGS[nl]}"
            numbers.set(f"{key}_beat", len(yes), 0).set(f"{key}_not", len(no), 0)
            for k, x in (("phi_beat", yes.oos_phi2.median()), ("phi_not", no.oos_phi2.median()),
                         ("hl_beat", yes.oos_half_life.median()), ("hl_not", no.oos_half_life.median())):
                if np.isfinite(x):
                    numbers.set(f"{key}_{k}", x, 3 if k.startswith("phi") else 1)
            if np.isfinite(p):
                numbers.set(f"{key}_p", p_value(p))
            pers.append(m.assign(null=nl))
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # ---- (c)
    t1 = time.perf_counter()
    print("\n=================== (c) trading, the frozen rule, costs of the source experiment", flush=True)
    setup_replays()
    tables, gaps = [], {}
    labels = {"always": "always", "only_if": "if beats (days)", "only_if_signs": "if beats (signs)", "random": "random"}
    print(f"  {'dataset':<9}{'strategy':<18}{'net':>9}{'gross':>9}{'costs':>9}{'Sharpe':>8}{'steps with position':>21}"
          f"{'p vs always':>12}   unit")
    # Per dataset: trade the four strategies; gaps = largest mismatch with the source CSV
    for name in DATASETS:
        T, daily, gaps[name] = trading(name, data, Bq["bootstrap"][name], Bq["signs"][name])
        S = trade_summary(name, T, daily)
        tables.append(T)
        unit = "bp of basket" if name == "tsy" else "% of capital"
        for st in STRATEGIES:
            m = S[st]
            # Signed cell, one decimal, a dash where NaN (the random strategy has no gross or costs)
            fmt = lambda x: "        -" if not np.isfinite(x) else f"{x:+9.1f}"
            pv = f"{m['p']:12.4f}" if "p" in m else "           -"
            print(f"  {name:<9}{labels[st]:<18}{fmt(m['net'])}{fmt(m['gross'])}{fmt(m['costs'])}{m['sharpe']:+8.2f}"
                  f"{m['positions']:21.1f}{pv}   {unit}")
            key = f"defl_trade_{D_TAGS[name]}_{st.replace('_', '')}"
            numbers.set(f"{key}_net", m["net"], 1).set(f"{key}_sharpe", m["sharpe"], 2).set(f"{key}_positions", m["positions"], 1)
            if np.isfinite(m["gross"]):
                numbers.set(f"{key}_gross", m["gross"], 1).set(f"{key}_costs", m["costs"], 1)
            if "p" in m:
                numbers.set(f"{key}_vs_always_p", p_value(m["p"]))
    print("  (net, gross, costs: totals over the contiguous walk-forward, mean over the universes of the dataset; "
          "Sharpe: whole period, median over the universes, random = median over its series; steps with position: "
          "mean over the universes; p: Wilcoxon per step on the net)")
    print("  checks against the source CSVs (minimum-nu basket and its net, median net or costs of the random "
          "supports): " + ", ".join(f"{k} {v:.1e}" for k, v in gaps.items()))
    assert all(v < 1e-6 for v in gaps.values()), gaps
    print(f"  ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)

    # One CSV with every part, then the LaTeX macros
    out = pd.concat([A["bootstrap"].assign(part="simulator").astype({"group": str}),
                     *(Bq["bootstrap"][n].assign(part="real") for n in DATASETS),
                     pd.concat(tables).assign(part="trading"),
                     A["signs"].assign(part="simulator_signs").astype({"group": str}),
                     *(Bq["signs"][n].assign(part="real_signs") for n in DATASETS),
                     pd.concat(pers).assign(part="persistence")], ignore_index=True)
    lead = ["part", "dataset", "universe", "step", "group", "rep"]
    out = out[[c for c in lead if c in out] + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp27_deflated_nu.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time one step of every dataset, write nothing")
    ap.add_argument("--reuse", action="store_true", help="load the cached resamplings")
    a = ap.parse_args()
    trial() if a.trial else main(a.reuse)
