"""A natural experiment on exchange rates: constraints set by central banks,
with known dates. Does the criterion find the constrained pairs by itself, and
only while the constraint holds? Is there out-of-sample persistence where the
constraint is, and does it vanish without those currencies?

Data: data_io.load_ecb_fx, the ECB reference rates (all fixed at the same
moment, unlike FRED's dollar quotes), log prices in dollars. Pairs against the
euro, FX_PAIRS: DKK pegged (ERM II) all along; CHF above the SNB minimum of
1.20 from 2011-09-06 to 2015-01-14; CZK above the CNB minimum of 27 from
2013-11-07 to 2017-04-05.

Walk-forward as exp04: T_IN in sample, T_OUT out, consecutive steps, K, nu with
the full numerator over every support, WF_RANDOM random supports per step.
Universes FX_UNIVERSES: U1 every currency, U2 without DKK, U3 without DKK, CHF
and CZK (no known constraint: the control). Two criteria on the same steps:
    nu_min    minimum nu, the criterion of the thesis (scale-invariant: how fast
              the basket reverts)
    min_var   minimum variance: the smallest eigenvalue of Gamma_0 on the
              support, weights its unit-norm eigenvector (how flat the level is)
(a) recovery: is the pair in the chosen support, the share of the weight it
    carries; for CHF and CZK by class of step (in-sample window inside the
    floor period, outside it, across it); how often each currency is chosen.
(b) premise as exp23 (exp14's walk) per universe, against FX_NOISE_PANELS
    random-walk panels of the same size; in U2 also split by class.
(c) noise filter as exp24 (c): half-life and variance over the median of the
    random supports, in sample -> out of sample.
(d) trading, secondary: backtest.run, the frozen rule: gross in bp of the gross
    notional, round trips, break-even proportional cost per side; net with
    exp04's costs for comparison only. ECB rates are reference rates, not
    executable prices.
"""
import sys, pathlib, time, argparse, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

import config as cfg
from src import backtest
from src.data_io import load_ecb_fx, ecb_fx_self_test
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows, half_life_rows
from src.simulate import random_walks
from src.diagnostics import sign_test
from src.reporting import Numbers, use_thesis_style, save_figure, p_value, ACCENT, CLOUD, INK, MUTED


# Import a sibling experiment script as a module, to reuse its functions
def _load(name):
    """Import experiments/<name>.py as a module (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Earlier experiments reused here
EXP04 = _load("exp04_walkforward")           # sharpe
EXP14 = _load("exp14_treasury")              # walk (premise)
# The *_TAGS spell universes and criteria without digits or underscores, for macro keys
R = cfg.WF_RANDOM
CRITERIA = ("nu_min", "min_var")
U_TAGS = {"U1": "uone", "U2": "utwo", "U3": "uthree"}
C_TAGS = {"nu_min": "numin", "min_var": "minvar", "random": "random"}
# Classes of a step: where its in-sample window lies against the period of a constraint (window_class)
CLASSES = ("inside", "outside", "across")
# The day the SNB dropped the CHF floor: its P&L is reported in (d)
SNB_EXIT = pd.Timestamp("2015-01-15")
# Caveat printed with the trading results
NOTE = ("ECB rates are reference rates fixed once a day, not executable prices: the trading numbers are a "
        "description of the baskets, not a strategy.")


# Decision days t of the walk-forward: a full T_IN behind, consecutive T_OUT windows ahead
def steps(n):
    """Decision days t (row indices) of a panel of n days: T_IN, T_IN + T_OUT, ..., while T_OUT days follow."""
    return list(range(cfg.T_IN, n - cfg.T_OUT + 1, cfg.T_OUT))


def window_class(dates, t, period):
    """In-sample window [t - T_IN, t - 1] against a period [first, last]:
    inside it, outside it (no overlap), across."""
    a, b = dates[t - cfg.T_IN], dates[t - 1]
    # No first day (DKK): the constraint is in force over the whole sample
    if period[0] is None:
        return "inside"
    lo, hi = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    if a >= lo and b <= hi:
        return "inside"
    if b < lo or a > hi:
        return "outside"
    return "across"


def min_variance(G, subsets):
    """Smallest eigenvalue of Gamma_0 on every support and its unit-norm eigenvector."""
    # (m, K, K) blocks, symmetrised; eigh sorts the eigenvalues in ascending order, so column 0 is the smallest
    Gs = G[subsets[:, :, None], subsets[:, None, :]]
    vals, vecs = np.linalg.eigh((Gs + Gs.transpose(0, 2, 1)) / 2)
    return vals[:, 0], vecs[:, :, 0]


def describe(S_in, S_out, sup, w):
    """Half-life and variance of the basket in sample and out of sample."""
    b_in, b_out = basket(S_in, sup[None], w[None])[0], basket(S_out, sup[None], w[None])[0]
    p_in, p_out = phi2_rows(b_in[None])[0], phi2_rows(b_out[None])[0]
    return dict(hl_is=half_life_rows(np.array([p_in]))[0], hl_oos=half_life_rows(np.array([p_out]))[0],
                phi2_is=p_in, phi2_oos=p_out, var_is=np.var(b_in, ddof=1), var_oos=np.var(b_out, ddof=1))


def trade(S_in, S_out, sup, w):
    """backtest.run with exp04's settings, plus the notional traded (every
    execution, every leg) from the trade log: break-even cost = gross / notional."""
    r = backtest.run(S_in, S_out, sup, w)
    # Notional of every execution: shares sized at entry, valued at entry and at exit
    P = np.exp(S_out[:, sup])
    # Signed dollars per leg: the gross capital split in proportion to |w|
    unit = cfg.CAPITAL * w / np.abs(w).sum()
    notional = 0.0
    for tr in r["trades"]:
        sh = tr["side"] * unit / P[tr["entry"]]
        notional += np.abs(sh * P[tr["entry"]]).sum() + np.abs(sh * P[tr["exit"]]).sum()
    return dict(gross_pnl=r["gross_pnl"], net_pnl=r["net_pnl"], costs=r["costs"], n_trades=r["n_trades"],
                notional=notional, days_in_market=r["days_in_market"]), r


def walk_universe(name, X, rng, n_steps=None):
    """Every step of one universe: both criteria and the random supports."""
    cols, dates = list(X.columns), X.index
    V = X.values
    # Every K-subset of the universe, and the constrained currencies present in it
    subsets = np.array(list(combinations(range(len(cols)), cfg.K)))
    pairs = [c for c in cfg.FX_PAIRS if c in cols]
    rows, daily = [], {}
    for s, t in enumerate(steps(len(V))[:n_steps], 1):
        # In sample: VAR(1) and Gamma_0, then nu and minimum variance on every support
        S_in, S_out = V[t - cfg.T_IN:t], V[t:t + cfg.T_OUT]
        A, G = fit_var1(S_in), covariance(S_in)
        nu, Wn = support_nu(A, G, subsets)
        lam, Wv = min_variance(G, subsets)
        # Random supports with finite nu: their medians are the reference of the step
        valid = np.flatnonzero(np.isfinite(nu))
        rand = rng.choice(valid, R, replace=False)
        ref = [describe(S_in, S_out, subsets[i], Wn[i]) for i in rand]
        med = {k: float(np.median([d[k] for d in ref])) for k in ref[0]}
        base = dict(universe=name, step=s, start=str(dates[t].date()), oos_end=str(dates[t + cfg.T_OUT - 1].date()),
                    **{f"class_{c}": window_class(dates, t, cfg.FX_PAIRS[c]) for c in pairs})
        # The basket of each criterion: recovery, persistence and trading out of sample
        # (nu_min among the finite nu; min_var over every support)
        picks = {"nu_min": (int(valid[np.argmin(nu[valid])]), Wn), "min_var": (int(np.argmin(lam)), Wv)}
        for crit, (i, W) in picks.items():
            sup, w = subsets[i], W[i]
            names = [cols[j] for j in sup]
            # Share of the absolute weight carried by currency c and EUR together
            share = lambda c: (np.abs(w[names.index(c)]) + np.abs(w[names.index("EUR")])) / np.abs(w).sum()
            m, r = trade(S_in, S_out, sup, w)
            d = describe(S_in, S_out, sup, w)
            rows.append(dict(**base, selector=crit, assets=" ".join(names),
                             weights=" ".join(f"{x:+.4f}" for x in w), nu=nu[i], min_eig=lam[i],
                             **{f"has_{c}": c in names and "EUR" in names for c in pairs},
                             **{f"share_{c}": share(c) if c in names and "EUR" in names else np.nan for c in pairs},
                             **{f"in_{c}": c in names for c in cols},
                             **d, var_is_rel=d["var_is"] / med["var_is"], var_oos_rel=d["var_oos"] / med["var_oos"],
                             **m))
            daily.setdefault(crit, []).append(r["daily_net_pnl"])
            # SNB exit in the OOS window, CHF in the basket: that day's P&L, position held
            if dates[t] <= SNB_EXIT <= dates[t + cfg.T_OUT - 1] and "CHF" in names:
                # k: the day's index in the out-of-sample block; held if a round trip spans it (entry < k <= exit)
                k = int(np.flatnonzero(dates[t:t + cfg.T_OUT] == SNB_EXIT)[0]) if SNB_EXIT in dates else None
                rows[-1].update(snb_day_pnl=r["daily_net_pnl"][k] if k is not None else np.nan,
                                snb_held=int(np.any([tr["entry"] < k <= tr["exit"] for tr in r["trades"]])) if k else 0)
        # Random row: medians over the draws, with every draw kept for the totals of (d)
        tr_rows = [trade(S_in, S_out, subsets[i], Wn[i])[0] for i in rand]
        rows.append(dict(**base, selector="random", assets="", **med, var_is_rel=1.0, var_oos_rel=1.0,
                         **{k: float(np.median([x[k] for x in tr_rows])) for k in tr_rows[0]},
                         rnd_gross=[x["gross_pnl"] for x in tr_rows], rnd_notional=[x["notional"] for x in tr_rows],
                         rnd_net=[x["net_pnl"] for x in tr_rows], rnd_trades=[x["n_trades"] for x in tr_rows]))
    return pd.DataFrame(rows), {k: np.concatenate(v) for k, v in daily.items()}


def premise(name, X, rng, n_steps=None):
    """exp14's walk (premise only) on the universe and on noise panels of the same size."""
    # Trial: only the days of the first n_steps steps; no split-half horizons, premise records only
    V = X.values[: (cfg.T_IN + cfg.T_OUT * n_steps) if n_steps else None]
    rows = EXP14.walk(V, cfg.K, (), True, dict(source="real", panel=0, universe=name))
    # Noise panels: driftless random walks with the real series' median daily volatility
    vol = float(np.median(np.diff(V, axis=0).std(axis=0, ddof=1)))
    for p in range(1, cfg.FX_NOISE_PANELS + 1):
        Z = random_walks(len(V), V.shape[1], rng, vol=vol, drift=0.0, level=float(np.median(V)))
        rows += EXP14.walk(Z, cfg.K, (), True, dict(source="noise", panel=p, universe=name))
    return pd.DataFrame(rows)


# Each known pair and the universe it is studied in (CHF and CZK in U2, without DKK)
PAIR_ROWS = (("DKK", "U1"), ("CHF", "U2"), ("CZK", "U2"))


def pair_diagnostics(unis):
    """The known pairs alone, at every step: the spread log P_a - log P_EUR in
    sample and out of sample (phi2, half-life, sd of the daily changes in bp),
    the lowest nu among the supports that hold the pair and its rank among all
    the supports of the step."""
    rows = []
    for c, u in PAIR_ROWS:
        X = unis[u]
        cols, V, dates = list(X.columns), X.values, X.index
        subsets = np.array(list(combinations(range(len(cols)), cfg.K)))
        a, b = cols.index(c), cols.index("EUR")
        # Supports that hold both the currency and EUR
        has = (subsets == a).any(axis=1) & (subsets == b).any(axis=1)
        for s, t in enumerate(steps(len(V)), 1):
            S_in, S_out = V[t - cfg.T_IN:t], V[t:t + cfg.T_OUT]
            # The spread in log prices; sd_bp below = 1e4 x the sd of its daily changes
            sp_in, sp_out = S_in[:, a] - S_in[:, b], S_out[:, a] - S_out[:, b]
            p_in, p_out = phi2_rows(sp_in[None])[0], phi2_rows(sp_out[None])[0]
            nu = support_nu(fit_var1(S_in), covariance(S_in), subsets)[0]
            # nu_pair: the lowest nu among the supports that hold the pair; its rank = 1 + the supports with a lower nu
            nu_pair = float(np.nanmin(nu[has]))
            rows.append(dict(part="pairs", universe=u, pair=f"{c}-EUR", step=s, start=str(dates[t].date()),
                             step_class=window_class(dates, t, cfg.FX_PAIRS[c]),
                             phi2_is=p_in, hl_is=half_life_rows(np.array([p_in]))[0],
                             phi2_oos=p_out, hl_oos=half_life_rows(np.array([p_out]))[0],
                             sd_bp_is=1e4 * np.std(np.diff(sp_in), ddof=1), sd_bp_oos=1e4 * np.std(np.diff(sp_out), ddof=1),
                             nu_pair=nu_pair, nu_all=float(np.nanmin(nu)), pair_rank=int(1 + np.sum(nu < nu_pair)),
                             supports=len(subsets), pair_supports=int(has.sum())))
    return pd.DataFrame(rows)


# Print part (e), medians by pair and class of step, and store them as macros
def report_pairs(Pd, numbers):
    """Print the medians of pair_diagnostics' rows Pd per pair and class of step, and set their macros."""
    print("\n(e) the known pairs alone: the spread log P_a - log P_EUR; phi2 and half-life in sample -> out of sample, "
          "sd of its daily changes in bp; the lowest nu among the supports that hold the pair, its rank among all the "
          "supports of the step and the lowest nu overall; medians over the steps of the class")
    print(f"  {'pair':<9}{'class':<9}{'steps':>6}{'phi2':>16}{'half-life (d)':>18}{'sd (bp)':>14}{'nu pair':>9}{'rank':>7}"
          f"{'nu min':>8}")
    for (pair, k), g in Pd.groupby(["pair", "step_class"], sort=False):
        print(f"  {pair:<9}{k:<9}{len(g):>6}{g.phi2_is.median():8.3f} -> {g.phi2_oos.median():.3f}"
              f"{g.hl_is.median():8.1f} -> {g.hl_oos.median():6.1f}{g.sd_bp_is.median():6.1f} -> {g.sd_bp_oos.median():5.1f}"
              f"{g.nu_pair.median():9.3f}{g.pair_rank.median():7.0f}{g.nu_all.median():8.3f}")
        key = f"fx_pairs_{pair[:3].lower()}_{k}"
        (numbers.set(f"{key}_steps", len(g), 0).set(f"{key}_phi_is", g.phi2_is.median(), 3)
         .set(f"{key}_phi_oos", g.phi2_oos.median(), 3).set(f"{key}_hl_is", g.hl_is.median(), 1)
         .set(f"{key}_hl_oos", g.hl_oos.median(), 1).set(f"{key}_sd_is", g.sd_bp_is.median(), 1)
         .set(f"{key}_sd_oos", g.sd_bp_oos.median(), 1).set(f"{key}_nu_pair", g.nu_pair.median(), 3)
         .set(f"{key}_rank", g.pair_rank.median(), 0).set(f"{key}_nu_min", g.nu_all.median(), 3))


def figure(W, dates_by_step):
    """Steps where the chosen support holds the pair: one row per pair."""
    # W: the walk rows; dates_by_step: the sorted decision dates, the extent of a band with no dates
    use_thesis_style()
    rows = [("DKK", "U1", "DKK-EUR (U1)"), ("CHF", "U2", "CHF-EUR (U2)"), ("CZK", "U2", "CZK-EUR (U2)")]
    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    # Band: constraint in force (whole walk if no dates); markers: picks holding the pair
    for y, (c, u, label) in enumerate(rows):
        lo, hi = cfg.FX_PAIRS[c]
        x0 = pd.Timestamp(lo) if lo else dates_by_step[0]
        x1 = pd.Timestamp(hi) if hi else dates_by_step[-1]
        ax.fill_between([x0, x1], y - 0.35, y + 0.35, color=CLOUD, lw=0, alpha=0.7,
                        label="constraint in force" if y == 1 else None)
        for crit, dy, mk, col, lab in (("nu_min", 0.12, "D", ACCENT, r"minimum $\nu$"),
                                       ("min_var", -0.12, "o", INK, "minimum variance")):
            g = W[(W.universe == u) & (W.selector == crit) & W[f"has_{c}"].astype(bool)]
            ax.plot(pd.to_datetime(g.start), np.full(len(g), y + dy), ls="", marker=mk, ms=4,
                    mfc=col if crit == "nu_min" else "none", mec=col, mew=0.9, label=lab if y == 0 else None)
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.set_xlabel("decision date of the step (start of the out-of-sample window)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7)
    fig.tight_layout()
    return save_figure(fig, "fx_pegs")


# The whole experiment; trial=True times three steps of each universe and writes nothing
def main(trial=False):
    """Run the loader's checks, the walks and premise walks of the three universes and parts (a)-(e);
    print the tables and write results/exp26_fx.csv, the macros and the figure fx_pegs."""
    t0 = time.perf_counter()
    numbers = Numbers()
    # Self-test of the ECB loader, then the data and the currencies left out
    st = ecb_fx_self_test()
    print("data_io.ecb_fx_self_test: " + ", ".join(f"{k} {v}" for k, v in st.items()))
    assert all(v for k, v in st.items() if k.endswith("_ok")), st
    X, d = load_ecb_fx(details=True)
    print(f"{len(X)} days, {X.index[0].date()} to {X.index[-1].date()} ({d['days_dropped']} dropped: a kept currency "
          f"missing); numeraire USD; assets ({X.shape[1]}): {', '.join(X.columns)}")
    print("excluded:")
    for c, why in d["excluded"].items():
        print(f"  {c:<4} {why}")
    # Cross-rate identity: log P_DKK - log P_EUR must equal -log of the ECB's EUR/DKK rate
    dev = float(np.max(np.abs(X["DKK"] - X["EUR"] + np.log(d["rates"]["DKK"]))))
    print(f"check: max |log P_DKK - log P_EUR + log EURDKK| = {dev:.1e}")
    print(NOTE)
    numbers.set("fx_days", len(X), 0).set("fx_assets", X.shape[1], 0).set("fx_dkk_identity", dev, 1)
    numbers.set("fx_first_day", str(X.index[0].date())).set("fx_last_day", str(X.index[-1].date()))
    # Seed streams for the walks and for the noise panels, one child per universe
    s_walk, s_noise = np.random.SeedSequence(cfg.FX_SEED).spawn(2)
    # Universe -> its log prices without the currencies FX_UNIVERSES leaves out
    unis = {u: X[[c for c in X.columns if c not in out]] for u, out in cfg.FX_UNIVERSES.items()}
    n_steps = 3 if trial else None
    t1 = time.perf_counter()
    walks, dailies, prem = [], {}, []
    # Per universe: the walk with both criteria (a, c, d) and the premise walk (b)
    for (u, Xu), sw, sn in zip(unis.items(), s_walk.spawn(len(unis)), s_noise.spawn(len(unis))):
        w, dl = walk_universe(u, Xu, np.random.default_rng(sw), n_steps)
        walks.append(w)
        dailies[u] = dl
        prem.append(premise(u, Xu, np.random.default_rng(sn), n_steps))
        print(f"  {u}: {Xu.shape[1]} assets, {len(list(combinations(range(Xu.shape[1]), cfg.K))):,} supports, "
              f"{w.step.nunique()} steps ({time.perf_counter() - t1:.0f} s)", flush=True)
    W, Pm = pd.concat(walks, ignore_index=True), pd.concat(prem, ignore_index=True)
    # Trial: extrapolate the run time of the full walk from the three steps, then stop
    if trial:
        n_full = len(steps(len(X)))
        el = time.perf_counter() - t1
        print(f"\ntrial: {el:.0f} s for {n_steps} steps of the three universes; estimate for {n_full} steps "
              f"{el * n_full / n_steps / 60:.1f} min")
        return
    W = W.copy()

    # (a) recovery
    print(f"\n(a) recovery: share of steps whose chosen support holds the pair (both currencies), and the median share "
          f"of the absolute weight the pair carries when it does; CHF and CZK by class of step (in-sample window "
          f"inside the period of the floor, outside it, across it)")
    print(f"  {'universe':<9}{'criterion':<9}{'pair':<6}{'class':<9}{'steps':>6}{'pair in':>9}{'weight':>8}")
    rec = []
    for u in unis:
        for crit in CRITERIA:
            g = W[(W.universe == u) & (W.selector == crit)]
            # Pairs present in the universe; DKK has no class split (pegged throughout)
            for c in [p for p in cfg.FX_PAIRS if f"has_{p}" in g and g[f"has_{p}"].notna().any()]:
                groups = [("all", g)] + ([] if c == "DKK" else [(k, g[g[f"class_{c}"] == k]) for k in CLASSES])
                for k, h in groups:
                    if len(h) == 0:
                        continue
                    has = h[f"has_{c}"].astype(bool)
                    sh = h.loc[has, f"share_{c}"].median() if has.any() else np.nan
                    print(f"  {u:<9}{crit:<9}{c:<6}{k:<9}{len(h):>6}{100 * has.mean():8.0f}%"
                          + (f"{100 * sh:7.0f}%" if np.isfinite(sh) else "       -"))
                    rec.append(dict(universe=u, selector=crit, pair=c, step_class=k, steps=len(h),
                                    share_steps=has.mean(), weight_share=sh))
                    key = f"fx_{U_TAGS[u]}_{C_TAGS[crit]}_{c.lower()}_{k}"
                    numbers.set(f"{key}_steps", len(h), 0).set(f"{key}_found", 100 * has.mean(), 0)
                    if np.isfinite(sh):
                        numbers.set(f"{key}_weight", 100 * sh, 0)
    print("\n  share of steps in which each currency is in the chosen support")
    cur = list(X.columns)
    print(f"  {'universe':<9}{'criterion':<9}" + "".join(f"{c:>5}" for c in cur))
    for u in unis:
        for crit in CRITERIA:
            g = W[(W.universe == u) & (W.selector == crit)]
            print(f"  {u:<9}{crit:<9}" + "".join(f"{100 * g[f'in_{c}'].mean():5.0f}" if f"in_{c}" in g and g[f"in_{c}"].notna().any()
                                                 else "    -" for c in cur))

    # (b) premise
    print(f"\n(b) premise: Spearman(in-sample nu, out-of-sample phi2) over every support, per step (noise: "
          f"{cfg.FX_NOISE_PANELS} panels of random walks of the same size, every step); percentile of the "
          f"minimum-nu basket out of sample (lower = better)")
    print(f"  {'universe':<9}{'source':<8}{'steps':>6}  {'premise':>25}{'> 0':>6}{'sign p':>8}{'pct best':>9}")
    pr = Pm[Pm.measure == "premise"]
    for (u, src), g in pr.groupby(["universe", "source"], sort=False):
        m, lo, hi = np.nanpercentile(g.value, [50, 25, 75])
        share, sp = sign_test(g.value)
        print(f"  {u:<9}{src:<8}{len(g):>6}  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{100 * share:5.0f}%{sp:8.4f}{g.pct_best.median():9.0f}")
        key = f"fx_{U_TAGS[u]}_{src}"
        (numbers.set(f"{key}_premise", m, 3).set(f"{key}_premise_positive", 100 * share, 0)
         .set(f"{key}_premise_sign_p", p_value(sp)).set(f"{key}_pct_best", g.pct_best.median(), 0))
    # U2's real steps grouped by where the in-sample window lies against the two floors
    g2 = pr[(pr.universe == "U2") & (pr.source == "real")].copy()
    X2 = unis["U2"]
    cls = {s: (window_class(X2.index, t, cfg.FX_PAIRS["CHF"]), window_class(X2.index, t, cfg.FX_PAIRS["CZK"]))
           for s, t in enumerate(steps(len(X2)), 1)}
    # inside a floor: inside either floor's period; outside both; otherwise across
    g2["group"] = ["inside a floor" if "inside" in cls[s] else ("outside both" if cls[s] == ("outside", "outside")
                   else "across") for s in g2.step]
    for k, h in g2.groupby("group", sort=False):
        m, lo, hi = np.nanpercentile(h.value, [50, 25, 75])
        share, sp = sign_test(h.value) if len(h) > 1 else (np.nan, np.nan)
        print(f"  U2 split {k:<15}{len(h):>4} steps  {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{100 * share:5.0f}%{sp:8.4f}"
              f"{h.pct_best.median():9.0f}")
        key = f"fx_utwo_{k.replace(' ', '').replace('afloor', 'floor')}"
        numbers.set(f"{key}_steps", len(h), 0).set(f"{key}_premise", m, 3).set(f"{key}_pct_best", h.pct_best.median(), 0)

    # (c) noise filter
    print("\n(c) the noise filter: in sample -> out of sample, medians over the steps; variance over the median of "
          "the random supports of the step (random: their median)")
    print(f"  {'universe':<9}{'selector':<9}{'half-life':>18}{'variance (rel.)':>20}")
    for u in unis:
        for sel in (*CRITERIA, "random"):
            g = W[(W.universe == u) & (W.selector == sel)]
            print(f"  {u:<9}{sel:<9}{g.hl_is.median():7.2f} -> {g.hl_oos.median():6.1f}"
                  f"{g.var_is_rel.median():11.3f} -> {g.var_oos_rel.median():6.3f}")
            key = f"fx_{U_TAGS[u]}_{C_TAGS[sel]}"
            (numbers.set(f"{key}_hl_is", g.hl_is.median(), 2).set(f"{key}_hl_oos", g.hl_oos.median(), 1)
             .set(f"{key}_var_is_rel", g.var_is_rel.median(), 3).set(f"{key}_var_oos_rel", g.var_oos_rel.median(), 3))

    # (d) trading
    print(f"\n(d) trading (secondary), the frozen rule; gross in bp of the gross notional ({cfg.CAPITAL:,.0f} USD), total "
          f"over the contiguous walk-forward; break-even = gross / notional traded, bp per side; net with exp04's "
          f"costs ({cfg.COST_BPS:g} bp + {cfg.COST_FIXED_LEG:g} USD per leg), for comparison only; random = median over "
          f"the {R} random series. {NOTE}")
    print(f"  {'universe':<9}{'selector':<9}{'gross bp':>10}{'trades/step':>12}{'break-even bp':>14}{'net %':>8}{'Sharpe':>8}"
          f"{'p vs random':>12}")
    for u in unis:
        # Every random draw of every step, to total each draw over the walk
        rnd = W[(W.universe == u) & (W.selector == "random")]
        G_r = np.array(rnd.rnd_gross.tolist())               # steps x R
        N_r = np.array(rnd.rnd_notional.tolist())
        Ne_r = np.array(rnd.rnd_net.tolist())
        T_r = np.array(rnd.rnd_trades.tolist())
        for sel in CRITERIA:
            g = W[(W.universe == u) & (W.selector == sel)]
            # Totals over the walk: gross in bp of CAPITAL, break-even in bp of the notional traded, net in % of CAPITAL
            gross_bp = 1e4 * g.gross_pnl.sum() / cfg.CAPITAL
            be = 1e4 * g.gross_pnl.sum() / g.notional.sum() if g.notional.sum() > 0 else np.nan
            net = 100 * g.net_pnl.sum() / cfg.CAPITAL
            # Wilcoxon per step: net of the pick against the random draws' median net
            d_ = g.net_pnl.to_numpy() - np.median(Ne_r, axis=1)
            p = wilcoxon(d_).pvalue if (d_ != 0).any() else 1.0
            sh = EXP04.sharpe(dailies[u][sel])
            print(f"  {u:<9}{sel:<9}{gross_bp:+10.0f}{g.n_trades.mean():12.2f}{be:+14.2f}{net:+8.1f}{sh:+8.2f}{p:12.4f}")
            key = f"fx_{U_TAGS[u]}_{C_TAGS[sel]}"
            (numbers.set(f"{key}_gross_bp", gross_bp, 0).set(f"{key}_trades", g.n_trades.mean(), 2)
             .set(f"{key}_breakeven", be, 2).set(f"{key}_net", net, 1).set(f"{key}_sharpe", sh, 2)
             .set(f"{key}_vs_random_p", p_value(p)))
        # Random reference: totals per draw over the walk, then the median over the draws
        gb = 1e4 * G_r.sum(axis=0) / cfg.CAPITAL
        bes = 1e4 * G_r.sum(axis=0) / np.where(N_r.sum(axis=0) > 0, N_r.sum(axis=0), np.nan)
        print(f"  {u:<9}{'random':<9}{np.median(gb):+10.0f}{np.median(T_r.mean(axis=0)):12.2f}{np.nanmedian(bes):+14.2f}"
              f"{100 * np.median(Ne_r.sum(axis=0)) / cfg.CAPITAL:+8.1f}{'':>8}")
        (numbers.set(f"fx_{U_TAGS[u]}_random_gross_bp", np.median(gb), 0)
         .set(f"fx_{U_TAGS[u]}_random_breakeven", np.nanmedian(bes), 2))
    # Rows flagged in walk_universe: baskets with CHF at the step that holds the SNB exit
    snb = W[W.get("snb_held", pd.Series(dtype=float)).notna()] if "snb_held" in W else W.iloc[:0]
    print(f"\n  the step whose out-of-sample window holds {SNB_EXIT.date()} (the SNB drops the floor), when the chosen "
          f"basket holds CHF:")
    if len(snb) == 0:
        print("    none of the chosen baskets holds CHF at that step")
    for r in snb.itertuples():
        print(f"    {r.universe} {r.selector}: step {r.step} ({r.start} -> {r.oos_end}), basket {r.assets} "
              f"[{r.weights}]; position open on {SNB_EXIT.date()}: {'yes' if r.snb_held else 'no'}; P&L that day "
              f"{r.snb_day_pnl:+.0f} USD; step gross {r.gross_pnl:+.0f} USD, net {r.net_pnl:+.0f} USD")
        key = f"fx_snb_{U_TAGS[r.universe]}_{C_TAGS[r.selector]}"
        numbers.set(f"{key}_day", r.snb_day_pnl, 0).set(f"{key}_step_net", r.net_pnl, 0).set(f"{key}_held", int(r.snb_held), 0)
    numbers.set("fx_steps", W.step.max(), 0)

    # (e) the known pairs alone
    Pd = pair_diagnostics(unis)
    report_pairs(Pd, numbers)
    # One CSV with every part (per-draw lists dropped), then the macros and the figure
    out = pd.concat([W.drop(columns=["rnd_gross", "rnd_notional", "rnd_net", "rnd_trades"]).assign(part="walk"),
                     pd.DataFrame(rec).assign(part="recovery"), Pm.assign(part="premise"), Pd], ignore_index=True)
    lead = ["part", "universe", "selector", "step"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.RESULTS / "exp26_fx.csv", index=False)
    numbers.write()
    print("\nfigure:", figure(W, pd.to_datetime(W.start).sort_values().unique()))
    print("numbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true", help="time three steps, write nothing")
    main(ap.parse_args().trial)
