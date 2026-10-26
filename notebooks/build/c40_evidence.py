section("datanotes")
md("""
# 4. Data notes

- **Universe.** The equity experiments on US stocks use the [[DataSeriesComplete]] current S&P 500 members with a complete series
  (exp35 uses all [[PairsmlSeries]] series, with a rule per cohort). These are survivors. Survivorship favours mean reversion and
  convergence, and it is the same for every method compared inside an experiment.
- **No dividends.** Prices are adjusted for splits but not for dividends. An ex-dividend day is therefore a small negative return,
  and every return and Sharpe ratio is a price return.
- **Holidays.** The price file has a row for every weekday, so the [[ResidHolidays]] US exchange holidays appear as days on which
  every price repeats, with zero returns. In exp32-exp36 I drop them and work on trading days only. exp33's panel, up to
  [[ReplEnd]], holds [[ReplHolidays]] of them, and exp36 also drops the [[PairseuHolidays]] European closing days. The other
  experiments keep them, Part I and exp38-exp41 included. This is the same for every method compared inside an experiment, but I
  declare it here. In the experiments that keep the holidays, a volatility is measured with a few zero-return days a year, and a
  rebalancing every so many days counts them as days.
""")

section("evidence")
md("""
<a id="evidence"></a>

# 5. What the evidence says

**1. Predicting persistence (Part I).** On daily stocks the target has no dispersion that a model can learn. The out-of-sample
persistence of a basket does not repeat between the two halves of the same period. The within-query correlation is
[[RelSpxPhiHalfyearWithin]] for $\\hat\\varphi^2$ on the S&P 500, and at most [[RelSectorVrTwoyearsWithin]] for any measure of mean
reversion. The volatility of the same baskets does repeat ([[RelSpxVolHalfyearWithin]] to [[RelSpxVolTwoyearsWithin]], exp09 and
exp11). So the surrogates do not beat $\\nu$ or the simple rules out of sample (exp24). In exp10 no model is above a median Spearman
of [[BaseSectorPhiNuSpearman]]. On the prediction of persistence the graph adds no demonstrable information to LightGBM (exp18).
Where the structure exists for economic reasons, the same pipeline finds it: Treasury butterflies, currency pegs and dual-class
shares (exp14, exp26, exp28). There, however, a one-line rule finds it as well (exp28), and after costs and one day of delay the
selected basket earns no more than a random one (exp22, exp23, exp26, exp29).

**2. Learned against the classical reference model in statistical arbitrage (exp33-exp34 and A1).** With the literature's
execution the CNN+Transformer beats the OU model and the best simple rule. In that execution the weights are decided at $t-1$ for
the return of $t$, there are no costs, and the period runs from [[ReplStart]] to [[ReplEnd]]. The mean of the three seeds' gross
Sharpe ratios is [[ReplCnnPaperSharpe]], against [[ReplOuPaperSharpe]] for OU, a difference of [[ReplROneDiff]] (exp33's R1,
fixed before the results). The seed-averaged portfolio has a gross Sharpe ratio of [[PosthocAoneReplPaperGrossMeanSharpe]]. It is ahead of
OU ([[ReplOuPaperSharpe]]) by [[PosthocAoneReplPaperGrossMeanDiff]], with a Ledoit-Wolf p [[PosthocAoneReplPaperGrossMeanP]]. Its
lead over the 20-day reversal ([[ReplRevtwentyPaperSharpe]]) is [[ReplLwRulePaperMeanDiff]] (p [[ReplLwRulePaperMeanP]]). With one
more day of delay the seeds' mean Sharpe falls to [[ReplCnnDelaySharpe]]. The seed-averaged portfolio, at
[[PosthocAoneReplDelayGrossMeanSharpe]], is then no longer significantly ahead. Against the 20-day reversal
([[ReplRevtwentyDelaySharpe]]) its lead is [[ReplLwRuleDelayMeanDiff]] (p = [[ReplLwRuleDelayMeanP]]). Against OU
([[PosthocAoneReplDelayGrossMeanOu]]) it is [[PosthocAoneReplDelayGrossMeanDiff]] (Holm p = [[PosthocAoneReplDelayGrossMeanPholm]],
post hoc A1).

I then put the costs in the training objective. From [[CostTestStart]] to [[CostTestEnd]] the network stays positive net of
[[cfg:COST_RULE_BP]] bp per side: the seeds' mean Sharpe, the statistic of exp34's rule, is [[CostCnnwithPaperTwo]]. The
seed-averaged portfolio has a net Sharpe of [[PosthocAoneCostPaperNetMeanSharpe]], against [[PosthocAoneCostPaperNetMeanOu]] for
OU, which loses money in these years. The difference, [[PosthocAoneCostPaperNetMeanDiff]], is not significant after Holm (p =
[[PosthocAoneCostPaperNetMeanPholm]], A1). Nor can the portfolio be told apart from the 20-day reversal:
[[PosthocAoneCostPaperNetMeanSharpe]] against [[CostRevtwentyPaperTwo]], a difference of [[CostLwMeanDiff]] (p = [[CostLwMeanP]]).
With the paper's cost of the short side the seeds' mean net Sharpe falls to [[CostCnnwithPaperTwoshort]].

**3. Surrogate-guided search (exp30, exp38-exp40 and A2).**

- **(a) The graph against LightGBM.** S2, fixed before the results, holds. On the spread, at
  [[mod:exp38_guided_search.BUDGETS@first@thousands]] evaluations, the GraphSAGE filter has a lower regret than the LightGBM filter
  (median difference [[SearchStwoSpreadDiff]], Holm p = [[SearchStwoSpreadP]]). GraphSAGE is lower in
  [[csv:exp38_guided_search|part=s2,obj=spread|sage_better]] windows and LightGBM
  in [[csv:exp38_guided_search|part=s2,obj=spread|lgbm_better]]. On $\\nu$ the difference is not significant (p = [[SearchStwoNuP]]).
  In exp38b the same direction appears in [[SearchcheckSpreadSageLower]] of
  [[csv:exp38b_robustness|part=part1_same_config,obj=spread|#count]] configurations on the spread, but after Holm no single
  configuration is significant ([[SearchcheckSpreadSageSig]] of them). In the same check LightGBM is the better predictor of the gain
  of new moves (Spearman [[SearchcheckOfflineSpreadNewLgbm]] against [[SearchcheckOfflineSpreadNewSage]]).
- **(b) Efficiency.** Within the same budget of exact evaluations, a learned filter reaches the best known spread with fewer
  evaluations than the classical search. GraphSAGE needs [[SearchSpreadSageHitEvals]] evaluations, against
  [[SearchSpreadWarmHitEvals@thousands]] for the best classical method on the test windows. It also gets there before the classical
  competitor chosen on validation, in [[SearchSoneSpreadSageFaster]] windows against [[SearchSoneSpreadSageSlower]] (Holm p =
  [[SearchSoneSpreadSageP]]). S1 fails only on its threshold of half the evaluations: the ratio to that competitor's
  [[SearchSpreadAnalyticHitEvals]] evaluations, a censored count, is [[SearchSoneSpreadSageRatio]]. On $\\nu$ no method reaches the
  best known in most runs. In seconds the learned filter is slower, because one exact evaluation costs only microseconds. On the
  spread GraphSAGE needs [[SearchSthreeSpreadSageSeconds]] s to the best known, against [[SearchSthreeSpreadSageClassical]] s for
  the analytical filter (exp38).
- **(c) The pre-selection.** The learned pre-selection beats the classical search methods on the spread (against greedy + SA
  [[SearchcheckClassicalSpreadOneGreedysaDiff]], Holm p [[SearchcheckClassicalSpreadOneGreedysaP]], exp38b). On the sparse
  minimum-variance portfolio it beats the greedy in [[PosthocAtwoGreedyLearnedAhead]] of its
  [[csv:posthoc_2026-10-26_a2|classical=C4|#count]] comparisons. But there it is never better than the classical Ledoit-Wolf
  pre-selection ([[PosthocAtwoLwLearnedAhead]] comparisons ahead, A2). The rule "the most correlated assets" ties with it (regret
  [[SearchpreselSpreadOneLearnedlgbmRegret]] for the learned pre-selection, [[SearchpreselSpreadOneCorrRegret]] for the rule). The
  median of the window-by-window differences is [[SearchpreselSingleSpreadOneCorrDiff]] (p =
  [[SearchpreselSingleSpreadOneCorrP]], exp38c). Simulated annealing on the whole universe beats it in the same time. At
  [[mod:exp40_sparse_gmv.B_RULE]] s the learned pre-selection has a regret of [[SparsegmvTenOneLgbmRegret]], against
  [[SparsegmvTenOneSagreedyRegret]] for SA from the greedy. The median of the window-by-window differences is
  +[[SparsegmvCellTenOneLgbmDiff]] (Holm p = [[SparsegmvCellTenOneLgbmP]], exp40). With an expensive objective the best filter is
  the plain $\\nu$, which hits the argmin in [[RobustPzeroSmallHits]] windows, against [[RobustLoneSmallHits]] and
  [[RobustLtwoSmallHits]] for the learned scores (exp39). Imitating the search passes none of exp30's stopping rules.

**4. Learning risk instead of mean reversion (exp41).** The run stops in validation. The simplified network of Bongiorno, Manolakis
and Mantegna has a long-only minimum-variance volatility of [[csv:exp41_val|est=L,cfg=steps4000,portfolio=P1|vol@pct@r3]]%,
against [[csv:exp41_val|est=C1,cfg=W250,portfolio=P1|vol@pct@r3]]% for Ledoit-Wolf. The relative gain is [[CovnetStopGain]]%, where
at least [[mod:exp41_covnet.STOP_GAIN@pct]]% was required. The network does not beat Ledoit-Wolf, and I did not touch the test
years. It learned an eigenvalue profile close to the Average Oracle's and trades less. Its lag weights, however, stayed near their
initialisation (exponent [[CovnetLagExponent]]), and it is far smaller and more briefly trained than the paper's network.

**5. Bottom line.** Under the conditions of the literature the learned models beat the classical reference models. Once the
comparison includes the strongest simple rule, one day of delay, costs and the years after [[ReplEnd]], a simple rule ties with
them; no strategy of this work is an investment recommendation to be used on its own.
""")

section("questions")
md("""
<a id="questions"></a>

# 6. Open questions for the supervisor

1. **December or March?** Should I close the thesis for the December session with the results as they stand, or for March with
   one of the extensions below?
2. **The structure.** Can I present the thesis in three parts (predicting persistence, accelerating the search, learned models
   against the classical reference models in statistical arbitrage), with the negative checks reported as results?
3. **DeepSets.** Should I add a DeepSets model, permutation-invariant over the assets of a support, as a baseline next to
   LightGBM and the graph networks?
4. **Road 1 (deep reinforcement learning).** Is a one-day pilot on road 1 worth running?
5. **For March.** Is it worth redoing the network with costs in the objective on Bloomberg data, with total-return prices,
   opening prices and the historical index composition?
""")
