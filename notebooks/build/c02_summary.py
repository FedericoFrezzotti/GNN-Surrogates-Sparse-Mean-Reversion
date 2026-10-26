section("summary")
P = {e: prereg(e) for e in ("exp28", "exp29", "exp30", "exp32", "exp33", "exp34", "exp35", "exp36", "exp38", "exp38b", "exp38c",
                             "exp39", "exp40", "exp41")}
P["posthoc"] = git("log", "--diff-filter=A", "--format=%h", "--", "results/posthoc_2026-10-26.md").splitlines()[-1] + " (plan)"
rows = [
    ("exp00", "Data", "Bloomberg workbook to `prices.pkl`", "[[DataSeriesComplete]] usable S&P 500 series of [[DataSeriesTotal]]", "data", ""),
    ("exp01", "Does in-sample $\\nu$ predict out-of-sample persistence?", "every support, [[PremiseWindows]] random windows",
     "median Spearman [[PremiseSpearman]]", "no", ""),
    ("exp02", "How low is the minimum of $\\nu$ on pure noise?", "independent random walks", "best $\\nu$ [[NoiseNuBest]], apparent half-life [[NoiseHalfLife]] days", "lottery effect", ""),
    ("exp03", "Does the in-sample ranking pay?", "best vs random baskets, frozen rule, costs", "net [[TradeNetTop]]% vs [[TradeNetRandom]]% per window", "no", ""),
    ("exp04", "Does the best basket keep its performance?", "walk-forward, [[WfUniverses]] universes x [[WfSteps]] steps", "Sharpe [[WfSharpeIsBest]] in sample, [[WfSharpeOosBest]] out", "collapse", ""),
    ("exp05", "Is a planted basket found?", "simulator, half-lives of [[cfg:PLANTED_HALF_LIVES@list]] days", "found [[PlantedRecoveryOne]]% at one day, [[PlantedRecoveryFive]]% at five", "only fast baskets", ""),
    ("exp06", "Is the market graph stable?", "consecutive steps vs random walks", "correlation [[GraphSpearmanCorrReal]] (noise [[GraphSpearmanCorrNoise]]); cointegration [[GraphSpearmanCointReal]] ([[GraphSpearmanCointNoise]])", "co-movement, not mean reversion", ""),
    ("exp07", "Is cointegration stable inside sectors?", "Euro Stoxx sectors vs noise", "banks [[SectorBanksCointShareReal]]% vs [[SectorBanksCointShareNoise]]%, unstable", "partial", ""),
    ("exp08", "Surrogate dataset; does a single feature predict?", "universes x steps x candidates", "best feature [[DatasetBestPhiSpxSpearman]]", "no", ""),
    ("exp09", "Fair null; how reliable is the label?", "asset-level null, split halves", "ceiling [[DiagCeilingSpxPhi]]", "label unreliable", ""),
    ("exp10", "Does a learned ranker beat $\\nu$?", "random, $\\nu$, single, ridge, LightGBM", "best median Spearman [[BaseSectorPhiNuSpearman]]", "no", ""),
    ("exp11", "Is any measure of mean reversion repeatable?", "split-half at three horizons", "$\\hat\\varphi^2$ [[RelSpxPhiHalfyearWithin]], volatility [[RelSpxVolHalfyearWithin]]", "no (volatility yes)", ""),
    ("exp12", "Where does the stability of VR come from?", "basket vs implied vs cross-asset", "implied [[VrSectorTwoyearsImplied]], cross-asset [[VrSectorTwoyearsCross]]", "single stocks", ""),
    ("exp13", "Are exp05 and exp11 robust?", "calibration, top supports, grid, delay", "see its tables (no macros)", "confirmed", ""),
    ("exp14", "Treasury curve: does the premise hold?", "same pipeline on yields", "Spearman [[TsyPremiseSpearman]]", "yes", ""),
    ("exp15", "Do longer windows help?", "estimation windows of [[cfg:LONG_T_INS@list]] days", "Spearman [[LongSpxthirtyFouryearsSharedSpearman]] with the longest", "no", ""),
    ("exp16", "Treasury: robustness, baskets, models", "variants; butterflies; exp10 models", "$\\nu$ [[TsydModelNuSpearman]], LightGBM [[TsydModelLgbmSpearman]]", "no model beats $\\nu$", ""),
    ("exp17", "Simulator: realised label vs truth", "planted regimes of [[cfg:SIMSUR_LEVELS@item:0]] days, [[cfg:SIMSUR_LEVELS@item:1@thousands]] days or a single one", "rank with truth [[SimsurPermanentLgbmtruthRank]] vs $\\nu$ long [[SimsurPermanentNulongRank]]", "truth helps, label does not", ""),
    ("exp18", "Do GNNs do better?", "GCN, GraphSAGE, GAT", "with features like LightGBM; graph alone rank [[GnnPermanentGcngraphtruthRank]]", "graph adds nothing", ""),
    ("exp19", "Does the simulator's model transfer?", "rank features, real data", "Treasury [[TransferTsyAllModelSpearman]] vs $\\nu$ [[TransferTsyAllNuSpearman]]", "no (shortcut)", ""),
    ("exp20", "Why $K$ = [[Cardinality]] and random universes?", "$K$ = [[cfg:CARD_KS@list]]; correlated universes", "premise [[CardSixPremise]] to [[CardThreePremise]]", "robust", ""),
    ("exp21", "Choose within a half-life band?", "bands and a rule", "half-life out [[BandRuleFivetwentySpxRuleHl]] vs [[BandRuleFivetwentySpxMinnuHl]] days", "no", ""),
    ("exp22", "Does the Treasury basket pay?", "DV01 positions, costs in bp of yield", "Sharpe [[TsyTradeBestSharpe]]", "no", ""),
    ("exp23", "Energy futures: what does the criterion find?", "raw vs corrected series", "premise raw [[EnergyRawFivePremise]], corrected [[EnergyCorrectedFivePremise]]", "finds artefacts", ""),
    ("exp24", "All selectors on the same layer", "search, models, GNNs, transfer", "minimum $\\nu$ Sharpe [[FinalSpxNuminSharpe]]; none better", "no", ""),
    ("exp25", "Variance floor, cleaned covariance, DSR", "new selectors; overfitting measures", "DSR median [[DenoiseDsrMedian]]", "remedies fail", ""),
    ("exp26", "FX pegs: found by the criterion?", "natural experiment, ECB rates", "DKK peg: minimum variance [[FxUoneMinvarDkkAllFound]]%, $\\nu$ [[FxUoneNuminDkkAllFound]]%", "variance sees pegs", ""),
    ("exp27", "Does the minimum of $\\nu$ beat chance?", "reality check, random-sign null", "Treasury [[DeflTsyBeatsSigns]]%, S&P 500 [[DeflSpxBeatsSigns]]% of steps", "a gate", ""),
    ("exp28", "Dual-class pairs: found? by surrogates?", "planted in real universes", "first candidate holds it: LightGBM [[DualCLgbmFirst]]%, $\\nu$ [[DualCNuFirst]]%", "yes, as a simple rule", P["exp28"]),
    ("exp29", "Does the pair alone pay?", "frozen rule, costs, [[ExecDelay]] day of delay", "net [[PairAllUnitNet]]% vs random [[PairRandomUnitNet]]%", "no", P["exp29"]),
    ("exp30", "Can a model amortise the search?", "learned pre-selection, stopping rule", "no objective passes", "stopped", P["exp30"]),
    ("exp31", "Surrogate of the selection test", "-", "not run (see 3.2)", "-", ""),
    ("exp32", "Residual learning to rank vs OU, reversal", "PCA residuals, hedged, costs", "net at [[cfg:RESID_COST_MAIN]] bp [[ResidLtrFiveSharpe]]", "stopping rule fails", P["exp32"]),
    ("exp33", "Replicate Guijarro-Ordonez, Pelger, Zanotti", "their models and conditions, up to [[ReplEnd]]", "CNN [[ReplCnnPaperSharpe]], next day [[ReplCnnDelaySharpe]]", "R1 holds, R2 fails", P["exp33"]),
    ("exp33b", "Simple rules and costs on exp33's residuals", "descriptive addendum", "reversal [[ReplRevtwentyPaperSharpe]]", "-", ""),
    ("exp34", "CNN trained with costs, later years", "cost-aware objective, banded rules", "net [[CostCnnwithPaperTwo]]", "rule fails", P["exp34"]),
    ("exp35", "Pairs with a learned filter (US)", "Gatev rule; simple, learned and random filters", "variant 7 [[PairsmlBothNextTwo]] against [[PairsmlCointNextTwo]] for the best simple filter: +[[PairsmlRuleDiff]]", "rule fails", P["exp35"]),
    ("exp36", "Same design in Europe; both combined", "exp35 plus two variants; D; meta-estimate", "D [[PairseuD]] (learned filter [[PairseuLearnedNextTwo]], best simple filter [[PairseuCointNextTwo]]); combined [[PairseuCombined]] (p = [[PairseuCombinedP]])", "not replicated", P["exp36"]),
    ("exp38", "Does a learned filter speed up the support search? (M4)", "same budget of exact evaluations; analytical, LightGBM and GraphSAGE filters",
     "spread: GraphSAGE hits in [[SearchSpreadSageHitEvals]] evaluations, [[SearchSoneSpreadSageRatio]] of the classical competitor, but [[SearchSthreeSpreadSageSeconds]] s against [[SearchSthreeSpreadSageClassical]] s",
     "S1 no, S2 yes", P["exp38"]),
    ("exp38b", "Is S2 the graph's or the configuration's? (addendum)", "every configuration; filters off the search; the graph in the pre-selection",
     "GraphSAGE lower in [[SearchcheckSpreadSageLower]] configurations on the spread; the pre-selection beats the classical searches there", "S2 robust on the spread by the preregistered reading (lower in [[SearchcheckSpreadSageLower]] of [[csv:exp38b_robustness|part=part1_same_config,obj=spread|#count]] configurations, the threshold; none significant alone)", P["exp38b"]),
    ("exp38c", "Learned pre-selection vs classical pre-selections", "correlation, Ledoit-Wolf, best companion, random",
     "regret, learned [[SearchpreselSpreadOneLearnedlgbmRegret]], correlation [[SearchpreselSpreadOneCorrRegret]]; median paired difference [[SearchpreselSingleSpreadOneCorrDiff]] (p = [[SearchpreselSingleSpreadOneCorrP]])", "a simple rule", P["exp38c"]),
    ("exp39", "A surrogate for an expensive objective (bootstrap $\\nu$)", "cheap score, exact on the best $b$; enumeration [[RobustExactSeconds]] s",
     "hits at the smaller $b$: $\\nu$ [[RobustPzeroSmallHits]], LightGBM [[RobustLoneSmallHits]], GraphSAGE [[RobustLtwoSmallHits]]", "a classical filter", P["exp39"]),
    ("exp40", "Sparse minimum variance at the same seconds", "budgets of wall clock, everything included",
     "$K$ = [[mod:exp40_sparse_gmv.K_MAIN]], [[mod:exp40_sparse_gmv.B_RULE]] s: LightGBM [[SparsegmvTenOneLgbmRegret]], SA from the greedy [[SparsegmvTenOneSagreedyRegret]]", "rule fails", P["exp40"]),
    ("exp41", "A network that learns the out-of-sample risk", "simplified Bongiorno-Manolakis-Mantegna vs classical estimators",
     "long-only validation volatility [[CovnetValLongonlyNetVol]]% vs Ledoit-Wolf [[CovnetValLongonlyLwVol]]%", "stop in validation", P["exp41"]),
    ("post hoc", "Network vs OU (A1); learned vs classical pre-selection (A2)", "saved series only; Holm within each part",
     "A1: [[PosthocAoneNetworkAhead]] of [[PosthocAoneComparisons]] significant; A2: ahead of truncation and low volatility in every comparison ([[PosthocAtwoTruncLearnedAhead]] and [[PosthocAtwoLowvolLearnedAhead]] of [[csv:posthoc_2026-10-26_a2|classical=C2|#count]]), of the greedy in [[PosthocAtwoGreedyLearnedAhead]] of [[csv:posthoc_2026-10-26_a2|classical=C4|#count]], of the Ledoit-Wolf pre-selection in [[PosthocAtwoLwLearnedAhead]]",
     "not preregistered", P["posthoc"]),
]
head = "| Exp. | Question | Design in one line | Result in one line | Verdict | Prereg. commit |\n|---|---|---|---|---|---|\n"
md("""
### All the experiments at a glance

The verdicts are kept short, and the sections below give the detail. The column "Prereg. commit" is the commit
that stored the preregistration alone, before any computation on the real data.

""" + head + "\n".join(f"| {e} | {q} | {d} | {r} | {v} | {c or '-'} |" for e, q, d, r, v, c in rows))
