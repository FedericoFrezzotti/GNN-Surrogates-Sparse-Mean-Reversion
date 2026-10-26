section("exp14")
md("""
## 2.6 Where the structure exists: the control markets

On stocks drawn at random neither the criterion nor the surrogates find structure. That alone does not separate "there is
none" from "the methods cannot see it". The same pipeline, unchanged, is applied to four datasets in which mean reversion
exists for economic reasons or is known in advance.

### exp14: the Treasury yield curve

**Question.** In a market where mean reversion has an economic reason (spreads and butterflies between maturities), is the
out-of-sample mean reversion of a basket a stable property?
**Design.** The [[TsySeries]] constant-maturity yields (FRED), in levels; $K$ = [[Cardinality]], every support enumerated, steps
as exp04. (a) The premise of exp01; (b) the split-half stability of exp11; (c) random-walk panels of the same size and
volatility; (d) the same with $K$ = [[cfg:TSY_SMALL_K]]. No trading here (exp22).
""")
code('''
show_code("exp14_treasury", ["walk"])
''')
code('''
t14 = csv("exp14_treasury")
rows = []
for src, g in t14[t14.measure == "premise"].groupby("source", sort=False):
    m, lo, hi = np.nanpercentile(g.value, [50, 25, 75])
    share, p = sign_test(g.value)
    rows.append({"data": {"real": "Treasury", "noise": "random walks, same size"}[src], "steps": len(g), "median Spearman": m,
                 "first quartile": lo, "third quartile": hi, "steps > 0 (%)": 100 * share, "p (sign)": pv(p),
                 "out-of-sample percentile of the minimum nu": g.pct_best.median()})
display(table(pd.DataFrame(rows), {"median Spearman": "{:+.3f}", "first quartile": "{:+.3f}", "third quartile": "{:+.3f}",
                                   "steps > 0 (%)": "{:.0f}", "out-of-sample percentile of the minimum nu": "{:.0f}"}))
eq = csv("exp11_target_reliability").groupby(["family", "measure", "horizon"]).r_within.median()
st = t14[(t14.measure != "premise") & (t14.K == 5)].groupby(["source", "measure", "horizon"]).value.median()
meas = {"phi2": "phi2", "vr10": "VR(10)", "crossings": "zero crossings", "df_t": "Dickey-Fuller t", "vol": "volatility (control)"}
rows = [{"measure": lab, "H": H, "Treasury": st[("real", m, H)], "S&P 500": eq[("spx", m, H)], "sectors": eq[("sector", m, H)],
         "random walks": st[("noise", m, H)]} for m, lab in meas.items() for H in cfg.REL_HORIZONS]
display(table(pd.DataFrame(rows), {c: "{:+.3f}" for c in ("Treasury", "S&P 500", "sectors", "random walks")},
              caption="Split-half reliability (median Spearman between the halves), baskets of five maturities"))
show_figure("treasury_reliability")
''')
md("""
**Comment.** On the curve the premise holds: median Spearman [[TsyPremiseSpearman]] between in-sample $\\nu$ and out-of-sample
persistence, positive in [[TsyPremisePositive]]% of the steps (noise: [[TsyNoisePremiseSpearman]]), and the minimum-$\\nu$ basket
ends at percentile [[TsyPremisePctBest]] out of sample. The label is stable: the correlation between halves is
[[TsyRealFivePhiHalfyearWithin]], [[TsyRealFivePhiYearWithin]] and [[TsyRealFivePhiTwoyearsWithin]] at the three horizons,
against values near zero on stocks. The same code that finds nothing on stocks finds the structure where it exists. Caveat:
constant-maturity yields are interpolated daily from a fitted curve, and part of the fast reversion of butterflies may be
curve-fitting error; they are not tradable instruments.
""")

section("exp16")
md("""
### exp16: the Treasury curve, deeper

**Question.** Is exp14 robust, what do the minimum-$\\nu$ baskets look like, and do features or models beat $\\nu$ where the
label is reliable?
**Design.** (1) Variants: without the short maturities, only steps whose estimation window avoids the zero-rate years, both.
(2) The minimum-$\\nu$ basket at every step: maturities, sign pattern along the curve, out-of-sample half-life. (3) Features and
models of exp10 (temporal split from step [[cfg:BASE_FIRST_TEST_STEP]]) on every support.
""")
code('''
show_code("exp16_treasury_deep", ["outside_zlb", "best_baskets"])
''')
code('''
r = csv("exp16_treasury_deep_robustness")
names = {"exp14": "all maturities, all steps (exp14)", "a": "(a) without 1m, 3m, 6m", "b": "(b) steps outside the zero-rate years",
         "c": "(c) both"}
rows = []
for v, lab in names.items():
    g = r[r.variant == v]
    p, ph = g[g.measure == "premise"], g[(g.measure == "phi2")]
    share, pp = sign_test(p.value)
    rows.append({"variant": lab, "series": int(g.series.iloc[0]), "steps": len(p), "premise (median Spearman)": p.value.median(),
                 "steps > 0 (%)": 100 * share, "phi2 split-half, shortest horizon": ph[ph.horizon == ph.horizon.min()].value.median()})
display(table(pd.DataFrame(rows), {"premise (median Spearman)": "{:+.3f}", "steps > 0 (%)": "{:.0f}",
                                   "phi2 split-half, shortest horizon": "{:+.3f}"}, caption="(1) Robustness"))
b = csv("exp16_treasury_deep_best")
display(table(b[["step", "date", "maturities", "nu", "phi2_oos", "half_life_oos", "sign_changes", "alternating"]].head(8)
              .rename(columns={"phi2_oos": "phi2 out", "half_life_oos": "half-life out (days)", "sign_changes": "sign changes",
                               "alternating": "signs alternate"}),
              {"nu": "{:.3f}", "phi2 out": "{:.3f}", "half-life out (days)": "{:.1f}"}, caption="(2) The minimum-nu basket, first steps"))
m = csv("exp16_treasury_deep_models")
mnames = {"random": "random", "nu": "nu in sample", "single": "best single feature", "ridge": "ridge", "lgbm": "LightGBM LambdaRank"}
mm = m.groupby("model").agg(**{"test queries": ("step", "size"), "median Spearman": ("spearman", "median"),
                              "phi2 out of the first (median)": ("first_phi2", "median")}).loc[list(mnames)]
mm.index = [mnames[k] for k in mm.index]
display(table(mm, {"median Spearman": "{:+.3f}", "phi2 out of the first (median)": "{:.3f}"}, index=True, caption="(3) Models (test queries)"))
show_figure("treasury_best_baskets")
''')
md("""
**Comment.** The premise survives every variant ([[TsydVariantAPremise]] without the short maturities, [[TsydVariantBPremise]]
outside the zero-rate years, [[TsydVariantCPremise]] with both). The minimum-$\\nu$ basket is almost always an extended butterfly:
the weights alternate in sign at every maturity in [[TsydAlternating]]% of the steps; consecutive baskets share
[[TsydCommonMean]] maturities on average; out of sample its half-life is [[TsydHalfLife]] days. Where the label is reliable there
is room to learn, yet no model beats $\\nu$: on the test queries $\\nu$ has [[TsydModelNuSpearman]], ridge
[[TsydModelRidgeSpearman]], LightGBM [[TsydModelLgbmSpearman]] (worse than $\\nu$, p = [[TsydModelLgbmVsNuP]]). Where the
structure is fast and $\\nu$ sees it, the classical criterion is already close to what can be reached.
""")

section("exp22")
md("""
### exp22: trading the Treasury curve

**Question.** On the curve $\\nu$ predicts persistence. Does trading the minimum-$\\nu$ basket pay?
**Design.** exp14's steps; the basket value in basis points, positions in DV01 ([[TsyTradeDv]] dollars per bp), cost
[[TsyTradeCostBp]] bp of yield per leg per execution (`src/rates.py`), the frozen rule. Selections: minimum $\\nu$; random
supports; a fixed textbook butterfly (`TSYTRADE_FLY` = `[[cfg:TSYTRADE_FLY]]`); the best basket traded in sample. Robustness: costs, execution at
the signal's close, without the short maturities, outside the zero-rate years, a smaller $K$.
""")
code('''
show_code("exp22_treasury_trading", ["walk"]); show_code(None, ["rates.run"])
''')
code('''
fly = "-".join(m.replace("DGS", "") for m, _ in cfg.TSYTRADE_FLY)
names = {"Best": "minimum nu", "Random": "random supports (median)", "Fly": f"{fly} butterfly", "Insample": "minimum nu, in sample"}
rows = [{"selection": lab, "Sharpe (whole period)": macro(f"TsyTrade{k}Sharpe"), "net (bp)": macro(f"TsyTrade{k}NetBp"),
         "days per round trip": macro(f"TsyTrade{k}Days"), "round trips per step": macro(f"TsyTrade{k}Trades"),
         "round trips in profit (%)": macro(f"TsyTrade{k}Win")} for k, lab in names.items()]
say("Whole-period measures, from numbers.json (the daily P&L is not saved); per-step medians below are from the CSV.")
display(table(pd.DataFrame(rows)))
lo, hi = cfg.RATES_COST_GRID
rob = {"Base": "base", "Costlow": f"cost {lo:g} bp", "Costhigh": f"cost {hi:g} bp", "Delayzero": "delay 0",
       "Noshort": "without " + ", ".join(cfg.TSY_SHORT), "Nozlb": "outside zero rates", "Three": f"K = {cfg.TSY_SMALL_K}"}
display(table(pd.DataFrame([{"variant": lab, "minimum nu": macro(f"TsyTradeRob{k}Sharpe"), "random": macro(f"TsyTradeRob{k}RandomSharpe"),
                             "butterfly": macro(f"TsyTradeRob{k}FlySharpe"), "p (min nu vs random)": macro(f"TsyTradeRob{k}VsRandomP")}
                            for k, lab in rob.items()]), caption="Sharpe of the variants"))
x = csv("exp22_treasury_trading")
st = x[x.variant == "base"].groupby("selection")[["gross_bp", "net_bp", "costs", "n_trades", "half_life"]].median()
st = st.loc[["best", "random", "fly", "insample"]].rename(columns={"gross_bp": "gross (bp)", "net_bp": "net (bp)", "costs": "costs ($)",
                                                                   "n_trades": "round trips", "half_life": "half-life (days)"})
st.index = [names[k.capitalize()] for k in st.index]
display(table(st, {"gross (bp)": "{:+.1f}", "net (bp)": "{:+.1f}", "costs ($)": "{:,.0f}", "round trips": "{:.0f}", "half-life (days)": "{:.1f}"},
              index=True, caption="Per-step medians, base variant"))
show_figure("treasury_equity")
''')
md("""
**Comment.** Every selection loses: the minimum-$\\nu$ basket has a Sharpe of [[TsyTradeBestSharpe]] over the period, random
supports [[TsyTradeRandomSharpe]], the fixed butterfly [[TsyTradeFlySharpe]]; the minimum-$\\nu$ basket is never distinguishable
from random ones (base p = [[TsyTradeBestVsRandomNetP]]), not even with lower costs ([[TsyTradeRobCostlowSharpe]]) or without
execution delay ([[TsyTradeRobDelayzeroSharpe]]). The mechanism is the delay: the basket reverts with a half-life of [[TsyTradeHalfLife]] days, so with
[[ExecDelay]] day of delay the deviation is mostly gone when the order is filled, and even at the signal's close the gross does not cover the
costs. On the curve the positive control is statistical (persistence can be predicted), not economic.
""")

section("exp23")
md("""
### exp23: energy futures, and mean reversion made by the data

**Question.** What does the criterion find when mean reversion is created by the construction of the data?
**Design.** Contracts 1-4 of WTI, RBOB gasoline, heating oil and natural gas (EIA), [[EnergySeries]] series on [[EnergyDays]]
common days. *Raw* series jump to the next contract at every expiry; *corrected* series glue the returns across the roll days
of the NYMEX calendar. (A) Premise and split-half stability as exp14, $K$ in [[cfg:ENERGY_KS]], against noise. (B) Trading the
corrected series as exp04, [[cfg:ENERGY_COST_BPS]] bp per side and [[cfg:ENERGY_COST_FIXED]] dollars per leg, plus one more round
trip on every leg rolled while a position is open.
""")
code('''
show_code("exp23_energy_futures", ["trade_one", "data_io.roll_adjust"])
''')
code('''
p = csv("exp23_energy_persistence")
w = p[p.part == "walk"]
rows = []
for (src, K), g in w.groupby(["source", "K"], sort=False):
    pr = g[g.measure == "premise"]
    share, pp = sign_test(pr.value)
    ph = g[g.measure == "phi2"]
    rows.append({"series": src, "K": int(K), "premise (median)": pr.value.median(), "steps > 0 (%)": 100 * share, "p (sign)": pv(pp),
                 "percentile of the minimum nu": pr.pct_best.median(),
                 "phi2 split-half, H = 125": ph[ph.horizon == 125].value.median(), "H = 250": ph[ph.horizon == 250].value.median()})
display(table(pd.DataFrame(rows), {"premise (median)": "{:+.3f}", "steps > 0 (%)": "{:.0f}", "percentile of the minimum nu": "{:.0f}",
                                   "phi2 split-half, H = 125": "{:+.3f}", "H = 250": "{:+.3f}"}, caption="(A) Persistence"))
t = csv("exp23_energy_trading")
rows = []
for v, g in t.groupby("variant", sort=False):
    best, rnd = g[g.basket == "best"].set_index("step"), g[g.basket != "best"].groupby("step")
    rows.append({"variant": v, "steps": len(best), "minimum nu: median step Sharpe": best.sharpe.median(),
                 "random: median step Sharpe": rnd.sharpe.median().median(), "minimum nu: net per step ($)": best.net_pnl.median(),
                 "random: net per step ($)": rnd.net_pnl.median().median(), "roll costs / costs (min nu)":
                 (best.roll_costs.sum() / (best.costs.sum() + best.roll_costs.sum()))})
display(table(pd.DataFrame(rows), {"minimum nu: median step Sharpe": "{:+.2f}", "random: median step Sharpe": "{:+.2f}",
                                   "minimum nu: net per step ($)": "{:+,.0f}", "random: net per step ($)": "{:+,.0f}",
                                   "roll costs / costs (min nu)": "{:.2f}"}, caption="(B) Trading the corrected series"))
show_figure("energy_reliability")
show_figure("energy_equity")
''')
md("""
**Comment.** On the corrected series the criterion finds nothing: the premise is [[EnergyCorrectedFivePremise]], at the level of
noise ([[EnergyNoiseFivePremise]]), and the chosen baskets end out of sample with a half-life of [[EnergyCompCorrectedFiveHalfLife]]
days. On the raw series it finds a strong, persistent structure: premise [[EnergyRawFivePremise]] (positive in
[[EnergyRawFivePremisePositive]]% of the steps), the chosen basket at percentile [[EnergyRawFivePctBest]] out of sample,
out-of-sample half-life [[EnergyCompRawFiveHalfLife]] days. That mean reversion is the roll of the series to the next contract: the
criterion finds construction artefacts with the same confidence as real structure. Traded on the corrected series every basket
loses (minimum $\\nu$ Sharpe [[EnergyTradeBaseBestSharpe]], random [[EnergyTradeBaseRandomSharpe]]; on the step Sharpe the
minimum-$\\nu$ basket is worse, p [[EnergyTradeBaseBestVsRandomSharpeP]]).
""")

section("exp26")
md("""
### exp26: exchange rates under central-bank constraints, a natural experiment

**Question.** The ECB reference rates contain three structures known by public decision, with their dates: the Danish krone
pegged to the euro throughout, the Swiss franc floor and the Czech koruna floor, each in force between known dates
(`FX_PAIRS` in config.py: [[cfg:FX_PAIRS]]). Does the
selection find these pairs by itself, and only while the constraint holds?
**Design.** [[FxAssets]] currencies in dollars, [[FxSteps]] walk-forward steps; universes U1 (all), U2 (without DKK), U3
(without DKK, CHF, CZK: the control). Two criteria: minimum $\\nu$ and minimum variance (the smallest eigenvalue of $\\Gamma_0$
on the support, unit-norm weights). Recovery of the pair by class of step (estimation window inside, outside or across the
constraint period). Appendix B re-runs this experiment live.
""")
code('''
show_code("exp26_fx", ["min_variance", "window_class"])
''')
code('''
f = csv("exp26_fx")
rec = f[(f.part == "recovery")]
t = rec.pivot_table(index=["universe", "selector", "pair"], columns="step_class", values="share_steps", sort=False) * 100
t = t[[c for c in ("all", "inside", "outside", "across") if c in t]]
t.index = [f"{u}, {'minimum nu' if s == 'nu_min' else 'minimum variance'}, {p}" for u, s, p in t.index]
say("Share of the steps (%) in which the chosen support holds the pair with the euro, by class of step.")
display(table(t, "{:.0f}", index=True))
show_figure("fx_pegs")
''')
md("""
**Comment.** Minimum variance finds the Danish peg in [[FxUoneMinvarDkkAllFound]]% of the steps and the Czech floor in
[[FxUtwoMinvarCzkInsideFound]]% of the steps where it was in force, against [[FxUtwoMinvarCzkOutsideFound]]% outside; the Swiss
floor less clearly ([[FxUtwoMinvarChfInsideFound]]% against [[FxUtwoMinvarChfOutsideFound]]%). $\\nu$ sees the Czech floor
([[FxUtwoNuminCzkInsideFound]]% inside, [[FxUtwoNuminCzkOutsideFound]]% outside) but the Danish peg in only
[[FxUoneNuminDkkAllFound]]% of the steps, and the franc equally inside and outside ([[FxUtwoNuminChfInsideFound]]% and
[[FxUtwoNuminChfOutsideFound]]%). A peg does not make a fast reversion; it squashes the level: the DKK-EUR spread moves
[[FxPairsDkkInsideSdIs]] bp a day against [[FxPairsChfInsideSdIs]] for CHF-EUR, but its in-sample half-life is
[[FxPairsDkkInsideHlIs]] days. $\\nu$ is scale-free, so a tiny slow spread does not look better than a wide slow one; minimum
variance measures exactly the amplitude. On the control universe the premise is null as on stocks
([[FxUthreeRealPremise]]). Reference rates are not executable prices; the trading is descriptive (break-even at most
[[FxUthreeMinvarBreakeven]] bp per side).
""")

section("exp28")
md("""
### exp28: dual-class shares as real planted baskets (preregistered)

**Question.** Two share classes of the same company are tied by construction. Planted into real equity universes, are they
found by the criterion, and by learned surrogates on pairs never seen in training? The first test in which the graph can matter.
**Design.** exp01's [[PremiseWindows]] windows; in each, two of the [[NAssets]] stocks replaced by the two classes of a pair.
The earlier half of the windows (pairs BRK, LEN, HEI, MOG) train the surrogates, the later half (BF, GEF, GOOG, NWS, FOX) test
them. (a) Recovery over all supports by minimum $\\nu$ and minimum variance; (b) persistence and trading; (c) LightGBM and the
GNNs "+feat" ranking [[cfg:DUAL_CANDIDATES]] random candidates per window; label = holds the pair; permutation test.
""")
code('''
show_prereg("exp28", "Predictions")
show_code("exp28_dual_class", ["assign", "best_single"])
''')
code('''
x = csv("exp28_dual_class")
W = x[x.part == "windows"].copy()
for c in ("nu_has", "var_has", "ref_has", "most_coint_is_pair"):
    W[c] = W[c].astype(str).eq("True")
groups = (("training windows", W[W.split == "train"]), ("test windows", W[W.split == "test"]), ("all", W),
          ("fast spread (in-sample half-life < 3 days)", W[W.spread_hl_is < 3]), ("slow spread (>= 3 days)", W[W.spread_hl_is >= 3]))
rows = [{"windows": lab, "n": len(g), "minimum nu holds it %": 100 * g.nu_has.mean(), "minimum variance %": 100 * g.var_has.mean(),
         "cointegration reference %": 100 * g.ref_has.mean(), "most cointegrated pair = the pair %": 100 * g.most_coint_is_pair.mean(),
         "spread half-life in sample": g.spread_hl_is.median()} for lab, g in groups]
say("**(a)** Recovery over all supports: share of windows whose chosen support holds the pair.")
display(table(pd.DataFrame(rows), {c: "{:.0f}" for c in ("minimum nu holds it %", "minimum variance %", "cointegration reference %",
                                                         "most cointegrated pair = the pair %")} | {"spread half-life in sample": "{:.1f}"}))
M = x[x.part == "ranking"].copy()
M["top1"] = M.top1.astype(str).eq("True")
names = {"lgbm": "LightGBM", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT", "single": "best single feature (max correlation)",
         "nu": "nu", "min_var": "minimum variance", "lgbm_perm": "LightGBM, permuted labels", "gcn_perm": "GCN, permuted labels"}
mv = M[M.scorer == "min_var"].set_index("window").first_rank
rows = []
for sc, lab in names.items():
    g = M[M.scorer == sc].set_index("window")
    dd = (g.first_rank - mv).dropna()
    p = wilcoxon(dd).pvalue if sc != "min_var" and (dd != 0).any() else np.nan
    rows.append({"scorer": lab, "first candidate holds the pair %": 100 * g.top1.mean(), "precision in the first 10 %": 100 * g.p_at_10.mean(),
                 "rank of the first that holds it": g.first_rank.median(), "p vs minimum variance": pv(p)})
say(f"**(c)** Surrogates on the {M.window.nunique()} test windows, {cfg.DUAL_CANDIDATES:,} random candidates per window.")
display(table(pd.DataFrame(rows), {"first candidate holds the pair %": "{:.0f}", "precision in the first 10 %": "{:.0f}",
                                   "rank of the first that holds it": "{:.0f}"}))
''')
md("""
**Comment.** Minimum variance finds the pair in [[DualAAllVar]]% of the windows, $\\nu$ in [[DualAAllNu]]% ([[DualATestNu]]% in the
test windows). As with exchange rates, $\\nu$ sees fast spreads and misses slow ones ([[DualAFastNu]]% against [[DualASlowNu]]%;
minimum variance [[DualASlowVar]]% on slow ones); the pair is the most cointegrated of its universe in only
[[DualAAllCoint]]% of the windows. On pairs never seen in training, LightGBM, GCN and GAT put a candidate holding the pair first
in [[DualCLgbmFirst]]% of the test windows against [[DualCNuFirst]]% for $\\nu$; but so does a one-line rule, the maximum return
correlation between two stocks of the support ([[DualSingleName]], training AUC [[DualSingleAuc]]), and minimum variance does
[[DualCMinvarFirst]]%. With permuted labels the models drop to [[DualCLgbmpermFirst]]%. The graph does not add to a pairwise
statistic. Against the predictions above: recovery by minimum variance and the ranking of the learned models held (not for
GraphSAGE, [[DualCSageFirst]]%), and $\\nu$ missed slow spreads less often than predicted.
""")

section("exp29")
md("""
### exp29: the dual-class pair traded on its own (preregistered)

**Question.** In exp28 the pair's spread persists but is traded inside [[Cardinality]]-stock baskets that dilute it and pay costs on every
leg. Does the pair alone pay?
**Design.** exp28's windows and assignments. Per window the spread with in-sample weights, +1/-1 or the minimum-$\\nu$
eigenvector of the two-stock support; the frozen rule, exp03's costs, [[ExecDelay]] day of delay. Versions: always; only where minimum
variance (or $\\nu$, or the test-window models) holds the pair. Reference: [[cfg:PAIR_RANDOM]] random pairs of the same universe.
Robustness: execution at the signal's close, a lower cost. Dilution: the pair against the best [[Cardinality]]-stock support that holds it.
""")
code('''
show_prereg("exp29", "Predictions")
show_code("exp29_pair_trading", ["window"])
''')
code('''
z = csv("exp29_pair_trading")
vers = {"all": "every window", "min_var": "if minimum variance holds it", "nu_min": "if minimum nu holds it",
        "lgbm": "if LightGBM holds it (test)", "gat": "if GAT holds it (test)", "random": "random pairs"}
wts = {"unit": "+1 / -1", "nu": "nu eigenvector"}
cols = {"windows": "windows", "positions": "with a position", "net": "net %", "gross": "gross %", "costs": "costs %",
        "sharpe": "Sharpe", "trades": "round trips", "profit": "windows in profit %", "p": "p vs random"}


def pair_table(part, variant):
    s = z[(z.part == part) & (z.variant == variant)].copy()
    s["profit"] *= 100
    s["p"] = s.p.map(pv)
    s = s.assign(selection=s.version.map(vers), weighting=s.weights.map(wts))
    return s[["selection", "weighting", *cols]].rename(columns=cols)


fmt = {"windows": "{:.0f}", "with a position": "{:.0f}", "net %": "{:+.1f}", "gross %": "{:+.1f}", "costs %": "{:.1f}",
       "Sharpe": "{:+.2f}", "round trips": "{:.0f}", "windows in profit %": "{:.0f}"}
say("**Main table**: execution the day after the signal, exp03's costs; totals over the windows in % of the notional; "
    "p = Wilcoxon per window against the median random pair.")
display(table(pair_table("summary", "base"), fmt))
say("**Execution at the signal's close** (delay 0), same costs.")
display(table(pair_table("robustness", "delay0"), fmt))
''')
md("""
**Comment.** With +1/-1 weights the pair earns [[PairAllUnitGross]]% gross over the windows, but the costs are
[[PairAllUnitCosts]]% and the net, [[PairAllUnitNet]]%, is no better than two random stocks ([[PairRandomUnitNet]]%,
p = [[PairAllUnitVsRandomP]]). With the $\\nu$ eigenvector the gross disappears ([[PairAllNuGross]]%). Without the execution
delay the pair earns [[PairRobDelayzeroUnitNet]]% net (Sharpe [[PairRobDelayzeroUnitSharpe]]) and beats random pairs, but at that
scale the gain is exposed to the bid-ask bounce, especially for the thinly traded classes. Dilution: in sample the best [[Cardinality]]-stock
support always has a lower $\\nu$ than the pair alone ([[PairDilNuFive]] against [[PairDilNuPair]]), out of sample the pair alone
reverts faster ($\\hat\\varphi^2$ [[PairDilPhiPair]] against [[PairDilPhiFive]], p = [[PairDilP]]): the criterion adds stocks for a gain that
exists only in sample. Even a true structure, found and traded in the most favourable way with [[ExecDelay]] day of delay and realistic
costs, does not earn more than two random stocks: the reversion has largely happened by the next close.
""")
