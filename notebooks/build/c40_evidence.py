section("datanotes")
md("""
# 4. Data notes

- **Universe.** The equity experiments on US stocks use the [[DataSeriesComplete]] current S&P 500 members with a complete series
  (exp35 all [[PairsmlSeries]] series, with a rule per cohort): survivors. Survivorship favours mean reversion and convergence; it is
  the same for every method compared inside an experiment.
- **No dividends.** Prices are adjusted for splits, not for dividends: an ex-dividend day is a small negative return, and every
  return and Sharpe ratio is a price return.
- **Holidays.** The price file has a row for every weekday, so the [[ResidHolidays]] US exchange holidays appear as days on which
  every price repeats: zero returns. exp32-exp36 drop them and work on trading days only (exp33's panel up to [[ReplEnd]] holds
  [[ReplHolidays]] of them; exp36 also drops the [[PairseuHolidays]] European closing days); the other experiments, Part I and
  exp38-exp41 included, keep them. Inside an experiment this is the same for every method compared, but it is declared: on those
  experiments a volatility is measured with a few zero-return days a year, and a rebalancing every so many days counts them as days.
""")

section("evidence")
md("""
<a id="evidence"></a>

# 5. What the evidence says

**1. Predicting persistence (Part I).** On daily stocks the target has no learnable dispersion: the out-of-sample persistence of a
basket does not repeat between the two halves of the same period (within-query correlation [[RelSpxPhiHalfyearWithin]] for
$\\hat\\varphi^2$ on the S&P 500, at most [[RelSectorVrTwoyearsWithin]] for any measure of mean reversion), while the volatility of
the same baskets does ([[RelSpxVolHalfyearWithin]] to [[RelSpxVolTwoyearsWithin]]; exp09, exp11). So the surrogates do not beat
$\\nu$ or the simple rules out of sample (no model above a median Spearman of [[BaseSectorPhiNuSpearman]], exp10; exp24), and in
this first part, the prediction of persistence, the graph adds no demonstrable information to LightGBM (exp18). Where the structure exists for economic reasons the same pipeline finds
it (Treasury butterflies, currency pegs, dual-class shares: exp14, exp26, exp28), but there a one-line rule finds it as well (exp28),
and the selected basket does not earn more than a random one after costs and one day of delay (exp22, exp23, exp26, exp29).

**2. Learned against the classical reference model in statistical arbitrage (exp33-exp34 and A1).** With the literature's
execution (weights decided at $t-1$ for the return of $t$, no costs, [[ReplStart]] to [[ReplEnd]]) the CNN+Transformer beats the OU
model and the best simple rule. The mean of the three seeds' gross Sharpe ratios is [[ReplCnnPaperSharpe]] against
[[ReplOuPaperSharpe]] for OU ([[ReplROneDiff]], exp33's preregistered R1); the seed-averaged portfolio,
[[PosthocAoneReplPaperGrossMeanSharpe]], is ahead of OU by [[PosthocAoneReplPaperGrossMeanDiff]] (Ledoit-Wolf p
[[PosthocAoneReplPaperGrossMeanP]]) and of the 20-day reversal, [[ReplRevtwentyPaperSharpe]], by [[ReplLwRulePaperMeanDiff]] (p
[[ReplLwRulePaperMeanP]]). With one more day of delay the seeds' mean Sharpe falls to [[ReplCnnDelaySharpe]], and the
seed-averaged portfolio, [[PosthocAoneReplDelayGrossMeanSharpe]], is no longer significantly ahead: of the 20-day reversal,
[[ReplRevtwentyDelaySharpe]], by [[ReplLwRuleDelayMeanDiff]] (p = [[ReplLwRuleDelayMeanP]]), of OU,
[[PosthocAoneReplDelayGrossMeanOu]], by [[PosthocAoneReplDelayGrossMeanDiff]] (Holm p = [[PosthocAoneReplDelayGrossMeanPholm]], post
hoc A1).

On [[CostTestStart]] to [[CostTestEnd]], trained with costs in the objective, the network stays positive net of
[[cfg:COST_RULE_BP]] bp per side (the seeds' mean Sharpe, the statistic of exp34's rule, [[CostCnnwithPaperTwo]]). Its seed-averaged
portfolio, [[PosthocAoneCostPaperNetMeanSharpe]] net, is ahead of OU, which loses money there ([[PosthocAoneCostPaperNetMeanOu]]), by
[[PosthocAoneCostPaperNetMeanDiff]], not significantly after Holm (p = [[PosthocAoneCostPaperNetMeanPholm]], A1), and it cannot be
told apart from the 20-day reversal, [[CostRevtwentyPaperTwo]] (difference [[CostLwMeanDiff]], p = [[CostLwMeanP]]); with the
paper's cost of the short side the seeds' mean net Sharpe falls to [[CostCnnwithPaperTwoshort]].

**3. Surrogate-guided search (exp30, exp38-exp40 and A2).**

- **(a) The graph against LightGBM.** The preregistered S2 holds: on the spread, at
  [[mod:exp38_guided_search.BUDGETS@first@thousands]] evaluations, the GraphSAGE filter has a lower regret than the LightGBM filter
  (median difference [[SearchStwoSpreadDiff]], lower in [[csv:exp38_guided_search|part=s2,obj=spread|sage_better]] windows against
  [[csv:exp38_guided_search|part=s2,obj=spread|lgbm_better]], Holm p = [[SearchStwoSpreadP]]). In exp38b the same direction appears
  in [[SearchcheckSpreadSageLower]] of [[csv:exp38b_robustness|part=part1_same_config,obj=spread|#count]] configurations, but no
  single configuration is significant after Holm ([[SearchcheckSpreadSageSig]] of them), and as a predictor of the gain of new moves
  LightGBM is the better model (Spearman [[SearchcheckOfflineSpreadNewLgbm]] against [[SearchcheckOfflineSpreadNewSage]]); on
  $\\nu$ the difference is not significant (p = [[SearchStwoNuP]]).
- **(b) Efficiency.** At the same budget of exact evaluations a learned filter reaches the best known spread with fewer
  evaluations than the classical search: GraphSAGE needs [[SearchSpreadSageHitEvals]], against
  [[SearchSpreadWarmHitEvals@thousands]] for the best classical method on the test windows, and it gets there before the classical
  competitor chosen on validation in [[SearchSoneSpreadSageFaster]] windows against [[SearchSoneSpreadSageSlower]] (Holm p =
  [[SearchSoneSpreadSageP]]); S1 fails only on the threshold of half the evaluations (ratio [[SearchSoneSpreadSageRatio]] to that
  competitor's [[SearchSpreadAnalyticHitEvals]], censored). On $\\nu$ no method reaches the best known in most runs. In seconds the
  learned filter is slower (on the spread [[SearchSthreeSpreadSageSeconds]] s to the best known against
  [[SearchSthreeSpreadSageClassical]] s for the analytical filter), because one exact evaluation costs microseconds (exp38).
- **(c) The pre-selection.** The learned pre-selection beats the classical search methods on the spread (against greedy + SA
  [[SearchcheckClassicalSpreadOneGreedysaDiff]], Holm p [[SearchcheckClassicalSpreadOneGreedysaP]], exp38b) and, on the sparse
  minimum-variance portfolio, the greedy in [[PosthocAtwoGreedyLearnedAhead]] of its
  [[csv:posthoc_2026-10-26_a2|classical=C4|#count]] comparisons, while it is never better than the classical Ledoit-Wolf
  pre-selection ([[PosthocAtwoLwLearnedAhead]] comparisons ahead, A2). The rule "the most correlated assets" ties with it (regret
  [[SearchpreselSpreadOneLearnedlgbmRegret]] against [[SearchpreselSpreadOneCorrRegret]]; median of the window-by-window differences
  [[SearchpreselSingleSpreadOneCorrDiff]], p = [[SearchpreselSingleSpreadOneCorrP]], exp38c), and simulated annealing on the whole
  universe beats it at the same time (at [[mod:exp40_sparse_gmv.B_RULE]] s regret [[SparsegmvTenOneLgbmRegret]] against
  [[SparsegmvTenOneSagreedyRegret]] for SA from the greedy; median of the window-by-window differences
  +[[SparsegmvCellTenOneLgbmDiff]], Holm p = [[SparsegmvCellTenOneLgbmP]], exp40). With an expensive objective the best filter is
  the plain $\\nu$ ([[RobustPzeroSmallHits]] windows hit against [[RobustLoneSmallHits]] and [[RobustLtwoSmallHits]] for the learned
  scores, exp39), and imitating the search passes none of exp30's stopping rules.

**4. Learning risk instead of mean reversion (exp41).** The run stops in validation: the simplified network of Bongiorno,
Manolakis and Mantegna has a long-only minimum-variance volatility of [[csv:exp41_val|est=L,cfg=steps4000,portfolio=P1|vol@pct@r3]]% against
[[csv:exp41_val|est=C1,cfg=W250,portfolio=P1|vol@pct@r3]]% for Ledoit-Wolf (a relative gain of [[CovnetStopGain]]%, where at least
[[mod:exp41_covnet.STOP_GAIN@pct]]% was required), and it does not beat Ledoit-Wolf; the test years were not touched.
It learned an eigenvalue profile close to the Average Oracle's and trades less, but its lag weights
stayed near their initialisation (exponent [[CovnetLagExponent]]) and it is far smaller and more briefly trained than the paper's.

**5. Bottom line.** The learned models beat the classical reference models under the conditions of the literature. A simple rule
ties with them once the comparison includes the strongest simple rule, one day of delay, costs and the years after [[ReplEnd]]; no
strategy of this work is an investment recommendation to be used on its own.
""")

section("questions")
md("""
<a id="questions"></a>

# 6. Open questions for the supervisor

1. **December or March?** Close the thesis for the December session with the results as they stand, or for March with one of the
   extensions below?
2. **The structure.** Is it presentable as: predicting persistence; accelerating the search; learned models against the classical
   reference models in statistical arbitrage, with the negative checks reported as results?
3. **DeepSets.** Should a DeepSets model (permutation-invariant over the assets of a support) be added as a baseline next to
   LightGBM and the graph networks?
4. **Road 1 (deep reinforcement learning).** Is a one-day pilot on road 1 worth running?
5. **For March.** Is the network with costs in the objective worth redoing with Bloomberg data: total-return prices, opening
   prices and the historical index composition?
""")
