section("part1")
md("""
# Part I: selecting sparse mean-reverting baskets

The classical method (Box and Tiao; d'Aspremont 2011) models the log prices $s_t$ of $N$ stocks as a VAR(1),
$s_{t+1} = c + A s_t + w_{t+1}$. It measures the mean reversion of a basket $x$ by its predictability
$$\\nu(x) = \\frac{x^\\top A \\Gamma_0 A^\\top x}{x^\\top \\Gamma_0 x},$$
where a small $\\nu$ means fast mean reversion. Once the support $S$ of $K$ stocks is fixed, the best weights come exactly
from a generalised eigenproblem. The hard decision is the support. Part I asks whether that decision, taken in sample, says
anything about the following months, and whether learned surrogates can take it better.

The protocol is the same throughout. I estimate on [[TIn]] trading days and verify on the next [[TOut]] days. A universe has
[[NAssets]] stocks and a basket has $K$ = [[Cardinality]] of them, so there are [[PremiseSubsets]] supports, and I enumerate them all.
Out of sample I freeze the weights and measure the basket by its persistence $\\hat\\varphi^2$, the squared lag-1 autocorrelation.
I also trade it with one frozen rule. The reference is always a *random support*, with its own optimal weights on the same data.
""")

section("exp01")
md("""
## 2.1 The classical benchmark and its out-of-sample collapse

### exp01: the premise

**Question.** Does a basket with low in-sample $\\nu$ stay mean-reverting in the next window?
**Design.** I draw [[PremiseWindows]] random windows, each with a random universe of [[NAssets]] S&P 500 stocks. In each window
I solve every one of the [[PremiseSubsets]] supports for its minimum-$\\nu$ weights and follow it out of sample. I use two rank
statistics. The first is the Spearman correlation, over all supports, between in-sample $\\nu$ and out-of-sample $\\hat\\varphi^2$.
The second is the out-of-sample percentile of the [[mod:exp01_premise.N_TOP]] best supports by $\\nu$, compared with as many random ones.
""")
code('''
show_code("exp01_premise", ["estimation.fit_var1", "selection.nu_weights", "diagnostics.phi2"])
''')
code('''
d = csv("exp01_premise")
q1, med, q3 = np.percentile(d.spearman, [25, 50, 75])
share, p_sign = sign_test(d.spearman)
tab = pd.DataFrame([{"windows": len(d), "median Spearman(nu in, phi2 out)": med, "first quartile": q1, "third quartile": q3,
                     "windows with Spearman > 0 (%)": 100 * share, "p (sign test)": pv(p_sign),
                     "out-of-sample percentile, top 100 by nu": d.pct_top.median(),
                     "percentile, 100 random": d.pct_random.median(),
                     "p (Wilcoxon, random - top)": pv(wilcoxon(d.pct_random - d.pct_top).pvalue),
                     "median best nu": d.nu_best.median(), "median best half-life (days)": d.half_life_best.median()}])
display(table(tab, {"median Spearman(nu in, phi2 out)": "{:+.3f}", "first quartile": "{:+.3f}", "third quartile": "{:+.3f}",
                    "windows with Spearman > 0 (%)": "{:.0f}", "out-of-sample percentile, top 100 by nu": "{:.0f}",
                    "percentile, 100 random": "{:.0f}", "median best nu": "{:.3f}", "median best half-life (days)": "{:.2f}"}))
display(table(d.rename(columns={"spearman": "Spearman", "nu_best": "best nu", "half_life_best": "best half-life",
                                "pct_top": "pct top 100", "pct_random": "pct random 100", "cond_ratio": "cond. ratio"}).head(10),
              {"Spearman": "{:+.3f}", "best nu": "{:.3f}", "best half-life": "{:.2f}", "pct top 100": "{:.1f}",
               "pct random 100": "{:.1f}", "cond. ratio": "{:.2f}"}, caption="First 10 of the windows"))
show_figure("premise_scatter")
''')
points("""
- In-sample $\\nu$ does not predict out-of-sample persistence: median Spearman [[PremiseSpearman]].
- It is positive in [[PremiseSpearmanPositive]]% of the windows, about a coin toss (p = [[PremiseSpearmanSignP]]).
- Out of sample the best supports by $\\nu$ sit at percentile [[PremisePctTop]], random ones at [[PremisePctRandom]].
- The best supports have $\\Gamma_0$ blocks [[PremiseCondRatio]] times worse conditioned. Low $\\nu$ looks like estimation noise.
""")
md("""
**Comment.** The median Spearman is [[PremiseSpearman]], with quartiles from [[PremiseSpearmanLowQuartile]] to
[[PremiseSpearmanHighQuartile]]. It is positive in [[PremiseSpearmanPositive]]% of the windows (sign test
p = [[PremiseSpearmanSignP]]). Out of sample, the best supports by $\\nu$ end at percentile [[PremisePctTop]] of persistence
and random supports at percentile [[PremisePctRandom]] (Wilcoxon p = [[PremiseTopBelowRandomWilcoxonP]]). So in-sample
$\\nu$ says nothing about the persistence that follows. One limit is that $\\hat\\varphi^2$ is univariate. In exp04 I check
two labels built from the VAR itself, and in exp20 other cardinalities and correlated universes.

The [[mod:exp01_premise.N_TOP]] best supports by $\\nu$ have $\\Gamma_0$ blocks [[PremiseCondRatio]] times worse conditioned than the
median candidate. This figure is the median over the windows of the ratio of the two median condition numbers, with quartiles
[[PremiseCondRatioLowQuartile]] and [[PremiseCondRatioHighQuartile]]. The ratio is above 1 in [[PremiseCondRatioAboveOne]]% of the
windows (sign test p = [[PremiseCondRatioSignP]]; Wilcoxon on its log, p = [[PremiseCondRatioWilcoxonP]]). So $\\nu$ favours nearly
collinear assets. I read this as consistent with the hypothesis that it selects estimation noise.

*Correction (26 October):* the ratio used to be computed on the first window's $\\Gamma_0$ for every window. It now uses each
window's own. No other number of exp01 changes.
""")

section("exp03")
md("""
### exp03: does the ranking pay?

**Question.** This is the economic counterpart of exp01. Once traded, do the best baskets by $\\nu$ earn more than random ones?
**Design.** I use the same windows and the same [[mod:exp03_trading.N_TOP]] random supports as exp01. The [[mod:exp03_trading.N_TOP]] best
and the [[mod:exp03_trading.N_TOP]] random baskets are traded over the verification window with the frozen z-score rule.
The score $z$ is computed on the last [[ZLookback]] days, excluding the current one. A position opens when [[ZEntry]] < |z| <= [[ZStop]]
and closes at z = [[ZExit]], or on a stop beyond [[ZStop]]. Execution is at the close [[ExecDelay]] day after the signal, as in
Gatev et al. (2006). The capital is [[Capital]] dollars. Costs are [[cfg:COST_BPS]] bp per side on the notional plus
[[cfg:COST_FIXED_LEG]] dollar per leg, that is [[TradeCostRoundtripBps]] bp per round trip.
""")
code('''
show_code("exp03_trading", ["backtest.zscore", "backtest._signal_states", "backtest.round_trip_cost"])
''')
code('''
def per_window(d):
    # median over the 100 baskets of a group inside a window (as exp03 does)
    d = d.assign(gross=d.gross_pnl / cfg.CAPITAL, cost=d.costs / cfg.CAPITAL)
    return d.groupby(["window", "group"])[["net_return", "gross", "cost", "n_trades", "days_in_market"]].median().unstack("group")


rows = []
for lab, name in (("1 day after the signal (frozen rule)", "exp03_trading"), ("at the close of the signal", "exp03_trading_delay0")):
    w = per_window(csv(name))
    diff = w["net_return"]["top"] - w["net_return"]["random"]
    n_top = module("exp03_trading").N_TOP
    for grp, glab in (("top", f"{n_top} best by nu"), ("random", f"{n_top} random")):
        rows.append({"execution": lab, "baskets": glab, "net % per window": 100 * w["net_return"][grp].median(),
                     "gross %": 100 * w["gross"][grp].median(), "costs %": 100 * w["cost"][grp].median(),
                     "round trips": w["n_trades"][grp].median(), "days in market": w["days_in_market"][grp].median(),
                     "windows top > random (%)": 100 * (diff > 0).mean() if grp == "top" else np.nan,
                     "p Wilcoxon (top - random)": pv(wilcoxon(diff).pvalue) if grp == "top" else ""})
say("Medians over the windows of the per-window medians; returns in % of the capital per verification window.")
display(table(pd.DataFrame(rows), {"net % per window": "{:+.2f}", "gross %": "{:+.2f}", "costs %": "{:.2f}",
                                   "round trips": "{:.1f}", "days in market": "{:.0f}", "windows top > random (%)": "{:.0f}"}))
show_figure("trading_net_returns")
''')
points("""
- Traded, the best baskets by $\\nu$ net [[TradeNetTop]]% per window, random ones [[TradeNetRandom]]%.
- The difference is not significant (p = [[TradeDiffWilcoxonP]]).
- Gross, both earn a little ([[TradeGrossTop]]% and [[TradeGrossRandom]]%), and the costs take it all.
""")
md("""
**Comment.** Once traded, the best baskets have a median net return of [[TradeNetTop]]% per window, and random ones
[[TradeNetRandom]]% (Wilcoxon on the paired differences, p = [[TradeDiffWilcoxonP]]). Gross of costs both earn a little
([[TradeGrossTop]]% and [[TradeGrossRandom]]%), and the costs absorb it. The best baskets are ahead in
[[TradeTopBeatsRandom]]% of the windows (sign test p = [[TradeTopBeatsRandomSignP]]). Executing at the signal's close
(second block, exp13 part D) does not change the comparison. I use the rule only as a measuring device. I froze its
parameters before these experiments and did not optimise them.
""")

section("exp04")
md("""
### exp04: the walk-forward

**Question.** Does the minimum-$\\nu$ basket keep out of sample the performance it shows in sample?
**Design.** I fix [[WfUniverses]] universes of [[NAssets]] stocks and run [[WfSteps]] consecutive steps, whose verification
windows tile the sample from [[WfFirstOos]]. At each step I estimate on [[TIn]] days, trade the next [[TOut]] and move forward.
The minimum-$\\nu$ support and [[WfRandom]] random supports are traded twice, in sample (after a warm-up) and out of sample.
The option `--alt-labels` adds two labels built from the VAR itself, and a persistence computed with weights re-estimated
out of sample.
""")
code('''
show_code("exp04_walkforward", ["trade", "alt_measures"])
''')
code('''
d = csv("exp04_walkforward")
best, rnd = d[d.basket == "best"], d[d.basket != "best"]
rows = {"is_sharpe": "Sharpe in sample", "oos_sharpe": "Sharpe out of sample",
        "is_half_life": "half-life in sample (days)", "oos_half_life": "half-life out of sample (days)",
        "is_net_return": "net in sample (%)", "oos_net_return": "net out of sample (%)", "oos_n_trades": "round trips out of sample"}
tab = pd.DataFrame({"minimum nu": best[list(rows)].median(), "random supports": rnd[list(rows)].median()})
tab.loc[["is_net_return", "oos_net_return"]] *= 100
tab.index = [rows[k] for k in tab.index]
beats = best.set_index(["universe", "step"]).oos_sharpe > rnd.groupby(["universe", "step"]).oos_sharpe.median()
say(f"Medians over {best.universe.nunique()} universes x {best.step.nunique()} steps; {rnd.basket.nunique()} random supports "
    f"per step. Out of sample the minimum-nu basket beats the median random one in {100 * beats.mean():.0f}% of the steps.")
display(table(tab, "{:+.2f}", index=True))

a = csv("exp04_alt_labels")
cols = {"r2_oos": "R2 of the levels, VAR fixed in sample", "r2_delta": "R2 of the changes, VAR fixed in sample",
        "phi2_re": "phi2 with weights re-estimated out of sample", "half_life_re": "half-life, re-estimated weights"}
rows = []
for ds, lab in (("spx", "S&P 500"), ("tsy", "Treasury (exp14 steps)")):
    g = a[a.dataset == ds]
    b, r = g[g.basket == "best"], g[g.basket != "best"].groupby(["universe", "step"])[list(cols)].median()
    for c, clab in cols.items():
        rows.append({"data": lab, "label": clab, "minimum nu": b[c].median(), "random (median)": r[c].median()})
display(table(pd.DataFrame(rows), {"minimum nu": "{:+.3f}", "random (median)": "{:+.3f}"},
              caption="--alt-labels: lower R2 of the levels and lower phi2 mean more mean reversion"))
show_figure("walkforward_equity")
show_figure("walkforward_is_vs_oos")
''')
points("""
- In sample the minimum-$\\nu$ basket looks great: Sharpe [[WfSharpeIsBest]], half-life [[WfHalfLifeIsBest]] days.
- Out of sample it collapses: Sharpe [[WfSharpeOosBest]], half-life [[WfHalfLifeOosBest]] days.
- Random supports do about as well out of sample (Sharpe [[WfSharpeOosRandom]]).
- The VAR-based labels do not rescue it: $R^2$ of the changes [[WfAltSpxRdeltaNumin]], against [[WfAltSpxRdeltaRandom]] for random.
""")
md("""
**Comment.** In sample the minimum-$\\nu$ basket has a Sharpe of [[WfSharpeIsBest]] (random supports [[WfSharpeIsRandom]])
and a half-life of [[WfHalfLifeIsBest]] days. Out of sample its Sharpe falls to [[WfSharpeOosBest]]
(random [[WfSharpeOosRandom]]) and the half-life rises to [[WfHalfLifeOosBest]] days. Over the whole period the median of its
Sharpe across the universes is [[WfSharpeFullBest]]. That puts it at percentile [[WfSharpeFullPct]] of the strategies that pick
the support at random.

I read the collapse as having two layers. Any support with in-sample weights overfits. On top of that, choosing the best of all
supports gains in sample what it then loses out of sample.

The two VAR-based labels do not rescue the criterion. The $R^2$ of the levels favours the minimum-$\\nu$ basket
([[WfAltSpxRtwoNumin]] against [[WfAltSpxRtwoRandom]]), but for a mechanical reason: the VAR forecasts almost no variance in
that direction. The $R^2$ of the changes is the real test, and on it the minimum-$\\nu$ basket does worse
([[WfAltSpxRdeltaNumin]] against [[WfAltSpxRdeltaRandom]]). With weights re-estimated out of sample its persistence is
[[WfAltSpxPhiNumin]] against [[WfAltSpxPhiRandom]] (p = [[WfAltSpxPhiP]]). One limit: [[WfUniverses]] universes give only
[[WfUniverses]] track records of the whole period, and the spread between them is large.
""")
