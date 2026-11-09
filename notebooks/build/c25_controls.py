section("exp14")
md("""
## 2.6 Where the structure exists: the control markets

On stocks drawn at random neither the criterion nor the surrogates find structure. That alone does not tell "there is
none" apart from "the methods cannot see it". So I applied the same pipeline, unchanged, to four datasets in which mean
reversion exists for economic reasons or is known in advance.

### exp14: the Treasury yield curve

**Question.** In a market where mean reversion has an economic reason (spreads and butterflies between maturities), is the
out-of-sample mean reversion of a basket a stable property?
**Design.** The [[TsySeries]] constant-maturity yields from FRED, in levels. $K$ = [[Cardinality]], every support is
enumerated, and the steps are as in exp04. I look at (a) the premise of exp01, (b) the split-half stability of exp11,
(c) random-walk panels of the same size and volatility and (d) the same with $K$ = [[cfg:TSY_SMALL_K]]. The trading comes
later, in exp22.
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
points("""
- On the Treasury curve the premise holds: median Spearman [[TsyPremiseSpearman]], against [[TsyNoisePremiseSpearman]] on
  noise.
- The label repeats too: [[TsyRealFivePhiHalfyearWithin]] at the shortest horizon.
- So the same code finds structure where it exists.
""")
md("""
**Comment.** On the curve the premise holds. The median Spearman between in-sample $\\nu$ and out-of-sample persistence is
[[TsyPremiseSpearman]], against [[TsyNoisePremiseSpearman]] on noise, and it is positive in [[TsyPremisePositive]]% of the
steps. Out of sample the minimum-$\\nu$ basket ends at percentile [[TsyPremisePctBest]]. The label is also stable. The
correlation between halves is [[TsyRealFivePhiHalfyearWithin]], [[TsyRealFivePhiYearWithin]] and
[[TsyRealFivePhiTwoyearsWithin]] at the three horizons, while on stocks it is near zero. The same code that finds nothing on
stocks finds the structure here, where it exists. One caveat: constant-maturity yields are interpolated daily from a fitted
curve, so part of the fast reversion of butterflies may be curve-fitting error. They are not tradable instruments either.
""")

section("exp16")
md("""
### exp16: the Treasury curve, deeper

**Question.** Is exp14 robust? What do the minimum-$\\nu$ baskets look like? And do features or models beat $\\nu$ where the
label is reliable?
**Design.** (1) Three variants: without the short maturities, only the steps whose estimation window avoids the zero-rate
years, and both. (2) The minimum-$\\nu$ basket at every step: its maturities, its sign pattern along the curve and its
out-of-sample half-life. (3) The features and models of exp10 on every support, with the temporal split from step
[[cfg:BASE_FIRST_TEST_STEP]].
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
points("""
- The premise survives every variant: from [[TsydVariantCPremise]] to [[TsydVariantAPremise]].
- The best basket is almost always a butterfly: its signs alternate in [[TsydAlternating]]% of the steps.
- No model beats $\\nu$: [[TsydModelNuSpearman]] for $\\nu$, [[TsydModelLgbmSpearman]] for LightGBM.
""")
md("""
**Comment.** The premise survives every variant: [[TsydVariantAPremise]] without the short maturities, [[TsydVariantBPremise]]
outside the zero-rate years and [[TsydVariantCPremise]] with both. The minimum-$\\nu$ basket is almost always an extended
butterfly. Its weights alternate in sign at every maturity in [[TsydAlternating]]% of the steps, and consecutive baskets share
[[TsydCommonMean]] maturities on average. Out of sample its half-life is [[TsydHalfLife]] days. Here the label is reliable, so
there is room to learn, yet no model beats $\\nu$. On the test queries $\\nu$ has a median Spearman of [[TsydModelNuSpearman]]
and ridge [[TsydModelRidgeSpearman]]. LightGBM, at [[TsydModelLgbmSpearman]], is worse than $\\nu$ (p = [[TsydModelLgbmVsNuP]]).
My reading is that where the structure is fast and $\\nu$ sees it, the classical criterion is already close to what can be
reached.
""")

section("exp22")
md("""
### exp22: trading the Treasury curve

**Question.** On the curve $\\nu$ predicts persistence. Does trading the minimum-$\\nu$ basket pay?
**Design.** I use exp14's steps and the frozen rule. The basket value is in basis points, and positions are sized in DV01
([[TsyTradeDv]] dollars per bp). The cost is [[TsyTradeCostBp]] bp of yield per leg per execution (`src/rates.py`). There are
four selections: minimum $\\nu$, random supports, a fixed textbook butterfly ([[cfg:TSYTRADE_FLY@item:0@item:1]] on [[cfg:TSYTRADE_FLY@item:0@item:0]], [[cfg:TSYTRADE_FLY@item:1@item:1]] on
[[cfg:TSYTRADE_FLY@item:1@item:0]] and [[cfg:TSYTRADE_FLY@item:2@item:1]] on [[cfg:TSYTRADE_FLY@item:2@item:0]], then unit norm) and the
best basket traded in sample. As robustness checks I vary the costs, execute at the signal's close, drop the short maturities,
keep only the steps outside the zero-rate years and use a smaller $K$.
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
say("Whole-period measures; the per-step medians are in the last table.")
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
points("""
- Every selection loses money. Minimum $\\nu$ has a Sharpe of [[TsyTradeBestSharpe]], random supports
  [[TsyTradeRandomSharpe]].
- The basket reverts in [[TsyTradeHalfLife]] days, so the day of delay eats most of the move.
- Even with no delay it loses (Sharpe [[TsyTradeRobDelayzeroSharpe]]).
""")
md("""
**Comment.** Every selection loses. Over the period the minimum-$\\nu$ basket has a Sharpe of [[TsyTradeBestSharpe]], random
supports [[TsyTradeRandomSharpe]] and the fixed butterfly [[TsyTradeFlySharpe]]. The minimum-$\\nu$ basket cannot be told apart
from random ones (base p = [[TsyTradeBestVsRandomNetP]]). The same holds with lower costs (Sharpe [[TsyTradeRobCostlowSharpe]])
and without execution delay ([[TsyTradeRobDelayzeroSharpe]]). The mechanism is the delay. The basket reverts with a half-life
of [[TsyTradeHalfLife]] days, so with [[ExecDelay]] day of delay the deviation is mostly gone when the order is filled. Even at
the signal's close the gross does not cover the costs. So on the curve the positive control holds statistically, because
persistence can be predicted, and fails economically.
""")

section("exp23")
md("""
### exp23: energy futures, and mean reversion made by the data

**Question.** What does the criterion find when mean reversion is created by the construction of the data?
**Design.** Contracts 1-4 of WTI, RBOB gasoline, heating oil and natural gas, from the EIA, give [[EnergySeries]] series on
[[EnergyDays]] common days. The *raw* series jump to the next contract at every expiry. The *corrected* series glue the returns
across the roll days of the NYMEX calendar. (A) Premise and split-half stability as in exp14, with $K$ = [[cfg:ENERGY_KS@list]],
against noise. (B) Trading of the corrected series as in exp04, at [[cfg:ENERGY_COST_BPS]] bp per side and
[[cfg:ENERGY_COST_FIXED]] dollars per leg. Every leg rolled while a position is open pays one more round trip.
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
points("""
- On the raw series the premise is strong, [[EnergyRawFivePremise]]. That is the contract roll, not real mean reversion.
- On the corrected series it is noise: [[EnergyCorrectedFivePremise]].
- Traded, minimum $\\nu$ loses: Sharpe [[EnergyTradeBaseBestSharpe]].
""")
md("""
**Comment.** On the corrected series the criterion finds nothing. The premise is [[EnergyCorrectedFivePremise]], at the level
of noise ([[EnergyNoiseFivePremise]]), and out of sample the chosen baskets have a half-life of
[[EnergyCompCorrectedFiveHalfLife]] days. On the raw series it finds a strong, persistent structure. The premise is
[[EnergyRawFivePremise]] and is positive in [[EnergyRawFivePremisePositive]]% of the steps. Out of sample the chosen basket ends
at percentile [[EnergyRawFivePctBest]], with a half-life of [[EnergyCompRawFiveHalfLife]] days. That mean reversion is the roll
of the series to the next contract. So the criterion finds construction artefacts with the same confidence as real structure.
Traded on the corrected series, every basket loses. The minimum-$\\nu$ basket has a Sharpe of [[EnergyTradeBaseBestSharpe]] and
random ones [[EnergyTradeBaseRandomSharpe]]. On the step Sharpe the minimum-$\\nu$ basket is worse than random
(p [[EnergyTradeBaseBestVsRandomSharpeP]]).
""")

section("exp26")
md("""
### exp26: exchange rates under central-bank constraints, a natural experiment

**Question.** The ECB reference rates contain three structures set by public decision, with known dates. The Danish krone is
pegged to the euro throughout. The Swiss franc floor was in force [[cfg:FX_PAIRS@item:CHF@list]], and the
Czech koruna floor [[cfg:FX_PAIRS@item:CZK@list]] (`FX_PAIRS` in config.py). Does the selection find these pairs by itself, and only while the constraint
holds?
**Design.** [[FxAssets]] currencies in dollars, [[FxSteps]] walk-forward steps. There are three universes: U1 has all the
currencies, U2 drops DKK, and U3, the control, drops DKK, CHF and CZK. Two criteria: minimum $\\nu$ and minimum variance, that
is the smallest eigenvalue of $\\Gamma_0$ on the support, with unit-norm weights. I measure the recovery of the pair by class of
step, according to whether the estimation window lies inside, outside or across the constraint period.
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
points("""
- Minimum variance finds the Danish peg in [[FxUoneMinvarDkkAllFound]]% of the steps, $\\nu$ in [[FxUoneNuminDkkAllFound]]%.
- Both see the Czech floor while it holds: [[FxUtwoMinvarCzkInsideFound]]% and [[FxUtwoNuminCzkInsideFound]]%.
- A peg makes a spread small, not fast, and $\\nu$ does not see size.
""")
md("""
**Comment.** Minimum variance finds the Danish peg in [[FxUoneMinvarDkkAllFound]]% of the steps. It finds the Czech floor in
[[FxUtwoMinvarCzkInsideFound]]% of the steps where the floor was in force, against [[FxUtwoMinvarCzkOutsideFound]]% outside.
The Swiss floor shows up less clearly ([[FxUtwoMinvarChfInsideFound]]% against [[FxUtwoMinvarChfOutsideFound]]%). $\\nu$ sees
the Czech floor ([[FxUtwoNuminCzkInsideFound]]% inside, [[FxUtwoNuminCzkOutsideFound]]% outside). It finds the Danish peg in
only [[FxUoneNuminDkkAllFound]]% of the steps, and the franc as often inside as outside ([[FxUtwoNuminChfInsideFound]]% and
[[FxUtwoNuminChfOutsideFound]]%). A peg does not make the spread revert fast. It squashes its level. The DKK-EUR spread moves
[[FxPairsDkkInsideSdIs]] bp a day, against [[FxPairsChfInsideSdIs]] for CHF-EUR, but its in-sample half-life is
[[FxPairsDkkInsideHlIs]] days. $\\nu$ is scale-free, so a tiny slow spread does not look better to it than a wide slow one.
Minimum variance measures exactly the amplitude. On the control universe the premise is null, as on stocks
([[FxUthreeRealPremise]]). Reference rates are not executable prices, so the trading is only descriptive (break-even at most
[[FxUthreeMinvarBreakeven]] bp per side).
""")

section("exp28")
md("""
### exp28: dual-class shares as real planted baskets

**Question.** Two share classes of the same company are tied by construction. If I plant them into real equity universes, does
the criterion find them? Do learned surrogates find them on pairs never seen in training? This is the first test in which the
graph can matter.
**Design.** exp01's [[PremiseWindows]] windows. In each, two of the [[NAssets]] stocks are replaced by the two classes of a
pair. The earlier half of the windows (pairs BRK, LEN, HEI, MOG) trains the surrogates, and the later half (BF, GEF, GOOG, NWS,
FOX) tests them. (a) Recovery over all supports, by minimum $\\nu$ and by minimum variance. (b) Persistence and trading.
(c) LightGBM and the "+feat" GNNs rank [[cfg:DUAL_CANDIDATES@thousands]] random candidates per window, with the label "holds the pair". I
also run a permutation test.
""")
code('''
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
points("""
- Minimum variance finds the dual-class pair in [[DualAAllVar]]% of the windows, $\\nu$ in [[DualAAllNu]]%.
- On pairs never seen in training LightGBM puts it first in [[DualCLgbmFirst]]% of the test windows, $\\nu$ in
  [[DualCNuFirst]]%.
- A one-line correlation rule does the same. The graph adds nothing.
""")
md("""
**Comment.** Minimum variance finds the pair in [[DualAAllVar]]% of the windows and $\\nu$ in [[DualAAllNu]]%
([[DualATestNu]]% in the test windows). As with exchange rates, $\\nu$ sees fast spreads and misses slow ones. It finds the pair
in [[DualAFastNu]]% of the windows with a fast spread and in [[DualASlowNu]]% of those with a slow one, where minimum variance
reaches [[DualASlowVar]]%. The pair is the most cointegrated of its universe in only [[DualAAllCoint]]% of the windows.

On pairs never seen in training, LightGBM, GCN and GAT put a candidate holding the pair first in [[DualCLgbmFirst]]% of the
test windows, against [[DualCNuFirst]]% for $\\nu$. A one-line rule does the same: the maximum return correlation between two
stocks of the support (training AUC [[DualSingleAuc]]). Minimum variance reaches [[DualCMinvarFirst]]%. With permuted labels
the models drop to [[DualCLgbmpermFirst]]%. So the graph adds nothing to a pairwise statistic. Among the learned models
GraphSAGE is the exception, at [[DualCSageFirst]]%.
""")

section("exp29")
md("""
### exp29: the dual-class pair traded on its own

**Question.** In exp28 the pair's spread persists, but it is traded inside [[Cardinality]]-stock baskets that dilute it and pay
costs on every leg. Does the pair pay when traded alone?
**Design.** exp28's windows and assignments. In each window the spread uses in-sample weights, either +1/-1 or the
minimum-$\\nu$ eigenvector of the two-stock support. The trading follows the frozen rule, with exp03's costs and [[ExecDelay]]
day of delay. One version trades the pair always; the others trade it only where minimum variance (or $\\nu$, or the
test-window models) holds it. The reference is [[cfg:PAIR_RANDOM]] random pairs of the same universe. For robustness I execute
at the signal's close and use a lower cost. For dilution I compare the pair with the best [[Cardinality]]-stock support that
holds it.
""")
code('''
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
points("""
- Traded alone, the pair earns [[PairAllUnitGross]]% gross, but the costs are [[PairAllUnitCosts]]%.
- Net it makes [[PairAllUnitNet]]%, no better than random pairs ([[PairRandomUnitNet]]%).
- Without the day of delay it would make [[PairRobDelayzeroUnitNet]]%: the reversion is fast.
""")
md("""
**Comment.** With +1/-1 weights the pair earns [[PairAllUnitGross]]% gross over the windows, but the costs are
[[PairAllUnitCosts]]%. The net, [[PairAllUnitNet]]%, is no better than that of two random stocks ([[PairRandomUnitNet]]%,
p = [[PairAllUnitVsRandomP]]). With the $\\nu$ eigenvector the gross disappears ([[PairAllNuGross]]%). Without the execution
delay the pair earns [[PairRobDelayzeroUnitNet]]% net (Sharpe [[PairRobDelayzeroUnitSharpe]]) and beats random pairs. At that
scale, however, the gain is exposed to the bid-ask bounce, especially for the thinly traded classes.

On dilution: in sample the best [[Cardinality]]-stock support always has a lower $\\nu$ than the pair alone ([[PairDilNuFive]]
against [[PairDilNuPair]]). Out of sample the pair alone reverts faster ($\\hat\\varphi^2$ [[PairDilPhiPair]] against
[[PairDilPhiFive]], p = [[PairDilP]]). So the criterion adds stocks for a gain that exists only in sample. A true structure,
found and traded in the most favourable way with [[ExecDelay]] day of delay and realistic costs, earns no more than two random
stocks. My explanation is that the reversion has largely happened by the next close.
""")
