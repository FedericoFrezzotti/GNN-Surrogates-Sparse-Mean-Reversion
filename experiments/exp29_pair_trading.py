"""The dual-class pair traded on its own.

In exp28 the spread of the dual-class pair persists out of sample, but it was
traded inside 5-asset baskets, which dilute it and pay the costs on 10 legs; in
sample, adding assets never raises the minimum nu, so the criterion always picks
5 assets. Here the pair is traded alone. Preregistered in
results/exp29_preregistration.md (committed alone before any computation).

exp28's data, windows and assignments, rebuilt with its functions and checked
against its preregistered table. Per window the spread of the pair with weights
from the in-sample window only: (i) +1 / -1 on the log prices, (ii) the
minimum-nu eigenvector of the 2-asset support. backtest.run with the frozen rule
and exp03's costs. Versions: the pair in every window; only where exp28's
minimum-variance support holds it; the same for minimum nu; in the test windows
the same for exp28's LightGBM and best GNN (PAIR_BEST_GNN). References:
PAIR_RANDOM random pairs of the same universe (never the dual-class one), same
weights and rule; exp28's 5-asset baskets. Robustness: delay 0, 1 bp per side.
Dilution: in-sample nu and out-of-sample phi2 of the pair and of the best 5-asset
support that holds it.
"""
import sys, pathlib, time, importlib.util
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as cfg
from src import backtest
from src.data_io import load_prices, load_dual_class
from src.estimation import fit_var1, covariance
from src.features import support_nu, basket, phi2_rows
from src.reporting import Numbers, p_value


# Import a sibling experiment script by its path (experiments/ is not a package)
def _load(name):
    """The module experiments/<name>.py, executed once (its main does not run)."""
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP28 = _load("exp28_dual_class")            # exp01_windows, assign, check_prereg
EXP08 = EXP28.EXP08                          # sharpe
# Two weightings of the pair; three trading variants (base, no execution delay, 1 bp cost)
WEIGHTS = {"unit": "+1 / -1", "nu": "minimum-nu eigenvector"}
VARIANTS = {"base": {}, "delay0": dict(exec_delay=0), "cost1": dict(cost_bps=1.0)}
# Versions: the pair always held, or only where that selector's exp28 support holds it
VERSIONS = ("all", "min_var", "nu_min", "lgbm", cfg.PAIR_BEST_GNN)
V_TAGS = {"all": "all", "min_var": "minvar", "nu_min": "numin", "lgbm": "lgbm", cfg.PAIR_BEST_GNN: cfg.PAIR_BEST_GNN}
# Preregistered groups: wide, slow spreads (net expected > 0) and tight, fast ones (< 0)
WIDE_SLOW, TIGHT_FAST = ("LEN", "HEI", "BF", "NWS", "FOX"), ("BRK", "MOG")


def flag(x):
    """A boolean read back from a CSV (True, "True", 1.0 -> True)."""
    return bool(x) if isinstance(x, (bool, np.bool_)) else str(x).strip() in ("True", "1", "1.0")


# backtest.run with the variant's overrides ov -> (net, gross, costs, trades), daily net P&L
def run(S_in, S_out, idx, w, ov):
    """Trade assets idx with weights w on S_out (S_in warms up z); P&L in dollars, (T_OUT,) daily."""
    r = backtest.run(S_in, S_out, idx, w, **ov)
    return dict(net=r["net_pnl"], gross=r["gross_pnl"], costs=r["costs"], trades=r["n_trades"]), r["daily_net_pnl"]


def window(px, logadj, a, rng):
    """Everything about one window: the pair with both weightings and every
    variant, the random pairs, the dilution.

    a is one row of exp28's assign(); rng draws the random pairs. Returns
    (metrics: out["pair"][(weights, variant)] and out["random"][(weights,
    variant)], one dict per random pair; daily net P&L in dollars, keyed by
    (basket, weights, variant); the dilution row)."""
    # The window: T_IN days in sample from row i0 of the panel, then T_OUT out of sample
    i0, L = a["i0"], cfg.T_IN + cfg.T_OUT
    # Window prices: log adjusted closes for the dual-class legs, panel log prices otherwise
    X = np.column_stack([logadj[c].to_numpy()[i0:i0 + L] if c in logadj else px[c].to_numpy()[i0:i0 + L]
                         for c in a["cols"]])
    S_in, S_out = X[:cfg.T_IN], X[cfg.T_IN:]
    # VAR(1) and Gamma_0 from the in-sample window only
    A, G = fit_var1(S_in), covariance(S_in)
    ia, ib = a["pos_a"], a["pos_b"]
    pair = np.array([ia, ib])
    # The pair's weightings: +1/-1 and the minimum-nu eigenvector of the 2-asset support
    nu2, W2 = support_nu(A, G, pair[None])
    weights = {"unit": np.array([1.0, -1.0]), "nu": W2[0]}
    out = {"pair": {}, "random": {}}
    daily = {}
    # The pair traded with each weighting under every variant
    for wn, w in weights.items():
        for vn, ov in VARIANTS.items():
            out["pair"][(wn, vn)], daily[("pair", wn, vn)] = run(S_in, S_out, pair, w, ov)
    # PAIR_RANDOM random pairs of the same universe, never the dual-class pair itself
    others = np.array([p for p in combinations(range(cfg.N_ASSETS), 2) if p != (ia, ib)])
    rp = others[rng.choice(len(others), cfg.PAIR_RANDOM, replace=False)]
    # Their minimum-nu weights, used by the "nu" weighting (the "unit" one is +1 / -1)
    Wr = support_nu(A, G, rp)[1]
    for wn in WEIGHTS:
        for vn, ov in VARIANTS.items():
            res = [run(S_in, S_out, rp[k], np.array([1.0, -1.0]) if wn == "unit" else Wr[k], ov) for k in range(len(rp))]
            out["random"][(wn, vn)] = [m for m, _ in res]
            daily[("random", wn, vn)] = np.array([d for _, d in res])
    # dilution: the pair against the best 5-asset support that holds it
    sub5 = np.array([s for s in combinations(range(cfg.N_ASSETS), cfg.K) if ia in s and ib in s])
    nu5, W5 = support_nu(A, G, sub5)
    # The minimum nu among the supports that hold both classes; phi2 in and out of sample with its weights
    k = int(np.nanargmin(nu5))
    dil = dict(nu_pair=float(nu2[0]), nu_five=float(nu5[k]),
               phi2_oos_pair=float(phi2_rows(basket(S_out, pair[None], W2))[0]),
               phi2_oos_five=float(phi2_rows(basket(S_out, sub5[k][None], W5[k][None]))[0]),
               phi2_is_pair=float(phi2_rows(basket(S_in, pair[None], W2))[0]),
               phi2_is_five=float(phi2_rows(basket(S_in, sub5[k][None], W5[k][None]))[0]),
               five=" ".join(a["cols"][j] for j in sub5[k]))
    return out, daily, dil


def summary(nets, gross, costs, trades, dailies, active):
    """Totals over the windows (% of the gross notional), pooled and median Sharpe.

    nets, gross, costs (dollars), trades and active (a position allowed) have
    one entry per window, dailies one daily net P&L each (zeros where inactive).
    Pooled Sharpe: the windows' days put together (not contiguous); median
    Sharpe: over the active windows only."""
    d = np.concatenate(dailies)
    per_w = [EXP08.sharpe(x) for x, on in zip(dailies, active) if on]
    return dict(net=100 * np.sum(nets) / cfg.CAPITAL, gross=100 * np.sum(gross) / cfg.CAPITAL,
                costs=100 * np.sum(costs) / cfg.CAPITAL, sharpe=EXP08.sharpe(d),
                sharpe_window=float(np.nanmedian(per_w)) if per_w else np.nan, trades=int(np.sum(trades)),
                profit=float(np.mean(np.array(nets) > 0)), positions=int(np.sum(active)), windows=len(nets))


def main():
    """Trade the pair in exp28's 40 windows; write results/exp29_pair_trading.csv and the pair_* macros."""
    t0 = time.perf_counter()
    numbers = Numbers()
    # exp28's data, windows and assignments rebuilt; they must equal its preregistered table
    px = load_prices()
    # On the panel's days; US holidays carry the last Yahoo price (data_io.load_dual_class)
    adj, _ = load_dual_class(px.index)
    logadj = np.log(adj)
    wins = EXP28.exp01_windows(px)
    rows = EXP28.assign(wins, logadj, px)
    ok = EXP28.check_prereg(rows)
    print(f"exp28's windows and assignment rebuilt ({time.perf_counter() - t0:.0f} s); equal to its preregistered "
          f"table: {ok}")
    assert ok
    # From exp28's results: in which windows each selector's support holds the pair
    e28 = pd.read_csv(cfg.RESULTS / "exp28_dual_class.csv", low_memory=False)
    W28 = e28[e28.part == "windows"].astype({"window": int}).set_index("window")
    S28 = e28[e28.part == "selection"].astype({"window": int})
    has = {w: {"all": True, "min_var": flag(W28.loc[w, "var_has"]), "nu_min": flag(W28.loc[w, "nu_has"])} for w in W28.index}
    # The learned selectors have exp28 rows only for the test windows
    for sel in ("lgbm", cfg.PAIR_BEST_GNN):
        for r in S28[S28.selector == sel].itertuples():
            has[r.window][sel] = flag(r.has)
    # One stream for the random pairs, consumed window by window in order
    rng = np.random.default_rng(cfg.PAIR_SEED)
    res, dil = [], []
    t1 = time.perf_counter()
    for a in rows:
        out, daily, d = window(px, logadj, a, rng)
        res.append((a, out, daily))
        dil.append(dict(window=a["window"], order=a["order"], split=a["split"], pair=a["pair"], **d))
    print(f"40 windows: {time.perf_counter() - t1:.0f} s", flush=True)
    D = pd.DataFrame(dil)

    # per window rows
    recs = []
    for a, out, daily in res:
        for (wn, vn), m in out["pair"].items():
            recs.append(dict(window=a["window"], order=a["order"], split=a["split"], pair=a["pair"], basket="pair",
                             weights=wn, variant=vn, **m))
        # Random pairs: the median of each metric over the PAIR_RANDOM pairs of the window
        for (wn, vn), ms in out["random"].items():
            recs.append(dict(window=a["window"], order=a["order"], split=a["split"], pair=a["pair"], basket="random_median",
                             weights=wn, variant=vn, **{k: float(np.median([m[k] for m in ms])) for k in ms[0]}))
    R = pd.DataFrame(recs)

    # Prints and returns the table of variant vn: every version and weighting, then random
    def version_table(vn, title):
        """One row per (weights, version) and per weights for random: totals in % of
        the gross notional, Sharpe, round trips, share in profit, p (versions only)."""
        print(f"\n{title}")
        print(f"  {'version':<9}{'weights':<8}{'windows':>8}{'positions':>10}{'net %':>8}{'gross %':>8}{'costs %':>8}"
              f"{'Sharpe':>8}{'Sharpe/w':>9}{'trips':>6}{'in profit':>10}{'p vs random':>12}")
        rows_out = []
        for wn in WEIGHTS:
            for ver in VERSIONS:
                # lgbm and the GNN only on the test windows; where the support lacks the pair,
                # no position: zero P&L, costs and trades
                sel = [(a, out, daily) for a, out, daily in res if ver in ("all", "min_var", "nu_min") or a["split"] == "test"]
                act = [has[a["window"]].get(ver, False) for a, _, _ in sel]
                m = [out["pair"][(wn, vn)] for _, out, _ in sel]
                dl = [daily[("pair", wn, vn)] if on else np.zeros(cfg.T_OUT) for (_, _, daily), on in zip(sel, act)]
                nets = [x["net"] if on else 0.0 for x, on in zip(m, act)]
                S = summary(nets, [x["gross"] if on else 0.0 for x, on in zip(m, act)],
                            [x["costs"] if on else 0.0 for x, on in zip(m, act)],
                            [x["trades"] if on else 0 for x, on in zip(m, act)], dl, act)
                # Paired Wilcoxon per window: the version's net minus the median random pair's
                rnd = [float(np.median([x["net"] for x in out["random"][(wn, vn)]])) for _, out, _ in sel]
                dd = np.array(nets) - np.array(rnd)
                S["p"] = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
                print(f"  {ver:<9}{wn:<8}{S['windows']:>8}{S['positions']:>10}{S['net']:+8.1f}{S['gross']:+8.1f}"
                      f"{S['costs']:8.1f}{S['sharpe']:+8.2f}{S['sharpe_window']:+9.2f}{S['trades']:6d}"
                      f"{100 * S['profit']:9.0f}%{S['p']:12.4f}")
                rows_out.append(dict(variant=vn, version=ver, weights=wn, **S))
            # the random pairs, all 40 windows
            series = np.stack([daily[("random", wn, vn)] for _, _, daily in res], axis=1)   # R x windows x days
            # Sharpe of each random pair over all windows put together, then the median
            sh = np.median([EXP08.sharpe(s.ravel()) for s in series])
            med = R[(R.basket == "random_median") & (R.weights == wn) & (R.variant == vn)]
            print(f"  {'random':<9}{wn:<8}{len(med):>8}{'':>10}{100 * med.net.sum() / cfg.CAPITAL:+8.1f}"
                  f"{100 * med.gross.sum() / cfg.CAPITAL:+8.1f}{100 * med.costs.sum() / cfg.CAPITAL:8.1f}{sh:+8.2f}"
                  f"{'':>9}{int(med.trades.sum()):6d}{100 * (med.net > 0).mean():9.0f}%")
            rows_out.append(dict(variant=vn, version="random", weights=wn, net=100 * med.net.sum() / cfg.CAPITAL,
                                 gross=100 * med.gross.sum() / cfg.CAPITAL, costs=100 * med.costs.sum() / cfg.CAPITAL,
                                 sharpe=sh, trades=int(med.trades.sum()), profit=float((med.net > 0).mean()),
                                 windows=len(med)))
        return pd.DataFrame(rows_out)

    print("\nnet, gross, costs: totals over the windows in % of the gross notional (10,000 $); Sharpe: daily net P&L "
          "of the windows put together (not contiguous), annualised; Sharpe/w: median over the windows with a "
          "position; trips: round trips; p: Wilcoxon per window on the net against the median of the random pairs "
          "(0 where the version holds no position); lgbm and gat on the 20 test windows only")
    # Main table, then the macros of each version and weighting
    T = version_table("base", "MAIN: the frozen rule, exp03's costs (5 bp per side + 1 $ per leg)")
    for _, r in T.iterrows():
        key = f"pair_{V_TAGS.get(r.version, r.version)}_{r.weights}"
        (numbers.set(f"{key}_net", r.net, 1).set(f"{key}_gross", r.gross, 1).set(f"{key}_costs", r.costs, 1)
         .set(f"{key}_sharpe", r.sharpe, 2).set(f"{key}_trips", r.trades, 0).set(f"{key}_profit", 100 * r.profit, 0))
        if "p" in r and np.isfinite(r.get("p", np.nan)):
            numbers.set(f"{key}_vs_random_p", p_value(r.p))
    # Robustness tables; macros only for the pair held in every window
    Tr = [version_table(vn, f"ROBUSTNESS: {lab}") for vn, lab in (("delay0", "execution delay 0"),
                                                                    ("cost1", "proportional cost 1 bp per side"))]
    for tab, tag in zip(Tr, ("delayzero", "costlow")):
        for _, r in tab[tab.version == "all"].iterrows():
            numbers.set(f"pair_rob_{tag}_{r.weights}_net", r.net, 1).set(f"pair_rob_{tag}_{r.weights}_sharpe", r.sharpe, 2)

    # exp28's 5-asset baskets
    print("\nexp28's 5-asset baskets, as traded there (same windows): net, gross, costs in % of the gross notional, "
          "round trips, windows in profit; p: Wilcoxon per window against the median random pair (weights +1/-1)")
    # Reference: the median random pair with +1/-1 weights, base variant, per window
    rnd_unit = R[(R.basket == "random_median") & (R.weights == "unit") & (R.variant == "base")].set_index("window").net
    for sel in ("nu_min", "min_var", "lgbm", cfg.PAIR_BEST_GNN):
        g = S28[S28.selector == sel].set_index("window")
        dd = (g.net - rnd_unit.reindex(g.index)).dropna()
        p = wilcoxon(dd).pvalue if (dd != 0).any() else 1.0
        print(f"  {sel:<9}{len(g):>3} windows  net {100 * g.net.sum() / cfg.CAPITAL:+7.1f}%  gross "
              f"{100 * g.gross.sum() / cfg.CAPITAL:+7.1f}%  costs {100 * g.costs.sum() / cfg.CAPITAL:6.1f}%  trips "
              f"{int(g.trades.sum()):4d}  in profit {100 * (g.net > 0).mean():3.0f}%  p {p:.4f}")
        numbers.set(f"pair_five_{V_TAGS[sel]}_net", 100 * g.net.sum() / cfg.CAPITAL, 1)

    # per pair, version 1
    print("\nper pair, the pair in every window, base: net / gross / costs (% of the gross notional, totals over the "
          "pair's windows), round trips, windows in profit; random pairs: median net")
    print(f"  {'pair':<5}{'win':>4}" + "".join(f"{'net ' + wn:>10}{'gross':>8}{'costs':>7}{'trips':>6}{'profit':>7}" for wn in WEIGHTS)
          + f"{'random':>9}")
    # Base variant: the pair's rows and the median random pair (+1/-1) of each window
    P = R[(R.basket == "pair") & (R.variant == "base")]
    Rm = R[(R.basket == "random_median") & (R.variant == "base") & (R.weights == "unit")]
    per_pair = []
    for pr, g in P.groupby("pair", sort=False):
        line = f"  {pr:<5}{g.window.nunique():>4}"
        rec = dict(pair=pr, windows=g.window.nunique())
        for wn in WEIGHTS:
            h = g[g.weights == wn]
            line += (f"{100 * h.net.sum() / cfg.CAPITAL:+10.1f}{100 * h.gross.sum() / cfg.CAPITAL:+8.1f}"
                     f"{100 * h.costs.sum() / cfg.CAPITAL:7.1f}{int(h.trades.sum()):6d}{100 * (h.net > 0).mean():6.0f}%")
            rec.update({f"net_{wn}": 100 * h.net.sum() / cfg.CAPITAL, f"gross_{wn}": 100 * h.gross.sum() / cfg.CAPITAL,
                        f"gross_pos_{wn}": float((h.gross > 0).mean())})
            numbers.set(f"pair_{pr.lower()}_{wn}_net", 100 * h.net.sum() / cfg.CAPITAL, 1)
            numbers.set(f"pair_{pr.lower()}_{wn}_gross", 100 * h.gross.sum() / cfg.CAPITAL, 1)
        line += f"{100 * Rm[Rm.pair == pr].net.sum() / cfg.CAPITAL:+9.1f}"
        print(line)
        per_pair.append(rec)
    PP = pd.DataFrame(per_pair).set_index("pair")

    # dilution
    # In sample the 5-asset minimum can only match or lower the pair's nu (the pair's weights, padded with
    # zeros, are a candidate on every support that holds it); phi2 out of sample tells them apart
    print("\ndilution: in-sample nu and out-of-sample phi2 of the pair (2 assets) and of the best 5-asset support that "
          "holds it (minimum-nu weights), medians over the windows")
    # Share of windows where 5 assets reach a lower or equal nu; paired test on the phi2 gap
    lower = float((D.nu_five <= D.nu_pair + 1e-12).mean())
    dphi = D.phi2_oos_five - D.phi2_oos_pair
    p_d = wilcoxon(dphi).pvalue
    print(f"  nu in sample: pair {D.nu_pair.median():.3f}, best 5 {D.nu_five.median():.3f} (5 lower or equal in "
          f"{100 * lower:.0f}% of the windows)")
    print(f"  phi2 in sample: pair {D.phi2_is_pair.median():.3f}, best 5 {D.phi2_is_five.median():.3f}; out of sample: "
          f"pair {D.phi2_oos_pair.median():.3f}, best 5 {D.phi2_oos_five.median():.3f} (pair lower in "
          f"{100 * (dphi > 0).mean():.0f}% of the windows; Wilcoxon p {p_d:.4f})")
    (numbers.set("pair_dil_nu_pair", D.nu_pair.median(), 3).set("pair_dil_nu_five", D.nu_five.median(), 3)
     .set("pair_dil_phi_pair", D.phi2_oos_pair.median(), 3).set("pair_dil_phi_five", D.phi2_oos_five.median(), 3)
     .set("pair_dil_pair_lower", 100 * (dphi > 0).mean(), 0).set("pair_dil_p", p_value(p_d)))

    # predictions
    base_all = P
    print("\npreregistered predictions")
    for wn in WEIGHTS:
        h = base_all[base_all.weights == wn]
        share = float((h.gross > 0).mean())
        print(f"  1. gross positive in most windows, weights {wn}: {100 * share:.0f}% of 40 -> "
              f"{'confirmed' if share > 0.5 else 'not confirmed'}")
        numbers.set(f"pair_pred_gross_{wn}", 100 * share, 0)
        # Prediction 2: sign of each pair's total net, from the per-pair table
        ok_w = [p for p in WIDE_SLOW if PP.loc[p, f"net_{wn}"] > 0]
        ok_t = [p for p in TIGHT_FAST if PP.loc[p, f"net_{wn}"] < 0]
        print(f"  2. weights {wn}: net positive for the wide and slow spreads in {len(ok_w)} of {len(WIDE_SLOW)} "
              f"({', '.join(ok_w) or 'none'}); negative for the tight and fast ones in {len(ok_t)} of {len(TIGHT_FAST)} "
              f"({', '.join(ok_t) or 'none'})")
    print("  3. no prediction on the sign of the overall net")

    # One CSV with every table, then the LaTeX macros
    out = pd.concat([R.assign(part="window"), T.assign(part="summary"), *(t.assign(part="robustness") for t in Tr),
                     D.assign(part="dilution"), PP.reset_index().assign(part="per_pair")], ignore_index=True)
    out.to_csv(cfg.RESULTS / "exp29_pair_trading.csv", index=False)
    numbers.write()
    print("\nnumbers:", cfg.NUMBERS_TEX)
    print(f"total time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
