section("posthoc")
md("""
## 3.12 Post hoc analyses of 26 October

**Post hoc: they do not change the outcome of any rule.** These are two secondary analyses, which I decided after the results
of exp33, exp34 and exp40 were known. Before computing any of the statistics I fixed the comparisons, the tests, the Holm
families and the threshold [[mod:posthoc_2026_10_26.ALPHA]]. Nothing was trained or run again: the inputs are the daily series
of those experiments.
**A1. The network against the classical OU model.** On exp34's test years ([[CostTestStart]] to [[CostTestEnd]]) I compare two
strategies, both chosen on the earlier years. One is the CNN+Transformer trained with costs (smoothing $\\lambda$ =
[[CostCnnwithLambda]]). The other is OU+threshold with its no-trade band ($k$ = [[CostOuBand]]). I use timings (a) and (b), and returns both gross and net of
[[cfg:COST_RULE_BP]] bp per side (the cost of exp34's rule). On exp33's years ([[ReplStart]] to [[ReplEnd]]) I compare the
CNN+Transformer with OU in the timing with one day of delay, gross. The paper's timing on those years is exp33's R1, so I show it
only as a reference. The test is exp32's Ledoit-Wolf HAC test on the difference of the Sharpe ratios, the one exp33 and exp34
used. I run it per seed and on the mean of the seeds' daily returns. The [[PosthocAoneComparisons]] comparisons form one Holm
family.
**A2. Learned against classical pre-selection (exp40).** The measure is the regret in each test window, averaged over the seeds.
I compare L1 (LightGBM) and L2 (GraphSAGE) with C1 (Ledoit-Wolf pre-selection), C2 (truncation), C3 (low volatility) and C4
(greedy), for both $K$ and every budget. The test is a paired Wilcoxon on the windows, and the [[PosthocAtwoComparisons]]
comparisons form one Holm family. SA on the whole universe (C5g, C5r) is already in exp40's rule, so I do not repeat it.
""")
code('''
show_code("posthoc_2026_10_26", ["lw", "a1", "a2"])
''')
code('''
a1 = pd.read_csv(cfg.RESULTS / "posthoc_2026-10-26_a1.csv")
SEEDS_A1 = {"one": "seed 1", "two": "seed 2", "three": "seed 3", "mean": "seed-averaged portfolio"}
a1 = a1.assign(timing=a1.timing.map(TIMING), seed=a1.seed.map(SEEDS_A1),
               level=a1.level.map({"net": f"net of {cfg.COST_RULE_BP:g} bp", "gross": "gross"}))
cols = ["study", "period", "timing", "level", "seed", "sharpe_net", "sharpe_ou", "diff", "se", "p", "p_holm", "outcome"]
ca1 = {"study": "experiment", "level": "returns", "seed": "network", "sharpe_net": "Sharpe, network", "sharpe_ou": "Sharpe, OU",
       "diff": "difference", "se": "standard error"}
display(part2(a1[a1.family == "A1"][cols],
              {"sharpe_net": "{:+.2f}", "sharpe_ou": "{:+.2f}", "diff": "{:+.2f}", "se": "{:.2f}", "p": "{:.3f}", "p_holm": "{:.3f}"},
              cols=ca1, caption="A1 (post hoc): network minus OU, annualised Sharpe ratios, Ledoit-Wolf HAC test; Holm on the 20"))
display(part2(a1[a1.family != "A1"][cols[:-2]],
              {"sharpe_net": "{:+.2f}", "sharpe_ou": "{:+.2f}", "diff": "{:+.2f}", "se": "{:.2f}", "p": "{:.4f}"},
              cols=ca1, caption="Reference, outside the family: exp33's R1 (timing a), recomputed; equal to exp33's own Ledoit-Wolf values"))
a2 = pd.read_csv(cfg.RESULTS / "posthoc_2026-10-26_a2.csv")
a2 = a2.assign(learned=a2.learned.map({"L1": "L1 LightGBM", "L2": "L2 GraphSAGE"}),
               classical=a2.classical.map({"C1": "C1 Ledoit-Wolf", "C2": "C2 truncation", "C3": "C3 low volatility", "C4": "C4 greedy"}))
display(part2(a2[["K", "budget", "learned", "classical", "regret_learned", "regret_classical", "median_diff", "learned_better",
                  "classical_better", "p", "p_holm", "outcome"]],
              {"budget": "{:g}", "regret_learned": "{:.4f}", "regret_classical": "{:.4f}", "median_diff": "{:+.4f}", "p": "{:.2g}",
               "p_holm": "{:.2g}"},
              cols={"budget": "budget (s)", "learned": "learned pre-selection", "regret_learned": "regret, learned",
                    "regret_classical": "regret, classical", "learned_better": "windows learned lower",
                    "classical_better": "windows classical lower"},
              caption="A2 (post hoc): learned minus classical pre-selection, regret per window (mean over seeds), Wilcoxon on the 20 "
                      "windows, Holm on the 64"))
cnt = a2.groupby("classical").outcome.value_counts().unstack(fill_value=0)
cnt.columns.name, cnt.index.name = None, "classical method"
display(table(cnt, index=True, caption="A2: outcomes by classical method (both models, both K, the four budgets)"))
''')
points("""
- A1: after Holm the network is never significantly ahead of OU ([[PosthocAoneNetworkAhead]] of
  [[PosthocAoneComparisons]] comparisons).
- A2: the learned pre-selection beats truncation and low volatility everywhere, and the greedy in
  [[PosthocAtwoGreedyLearnedAhead]] comparisons.
- It never beats the Ledoit-Wolf pre-selection ([[PosthocAtwoLwLearnedAhead]] ahead).
""")
md("""
**Comment, A1.** No comparison is significant after Holm. The network is ahead of OU in [[PosthocAoneNetworkAhead]] of the
[[PosthocAoneComparisons]] and behind in [[PosthocAoneOuAhead]]. All the levels below are those of the seed-averaged portfolio
(section 3.4).
On exp34's years, in timing (a), the network with costs has a net Sharpe of [[PosthocAoneCostPaperNetMeanSharpe]] against
[[PosthocAoneCostPaperNetMeanOu]] for OU, which loses money there. The difference is [[PosthocAoneCostPaperNetMeanDiff]], with
unadjusted p = [[PosthocAoneCostPaperNetMeanP]] and Holm p = [[PosthocAoneCostPaperNetMeanPholm]]. With one day of delay, still net, the
network has [[PosthocAoneCostDelayNetMeanSharpe]] against [[PosthocAoneCostDelayNetMeanOu]] for OU. That difference is
[[PosthocAoneCostDelayNetMeanDiff]] (Holm p = [[PosthocAoneCostDelayNetMeanPholm]]). Gross, in timing (a), the two Sharpe ratios
are [[PosthocAoneCostPaperGrossMeanSharpe]] and [[PosthocAoneCostPaperGrossMeanOu]]. The gap there is
[[PosthocAoneCostPaperGrossMeanDiff]] (Holm p = [[PosthocAoneCostPaperGrossMeanPholm]]). Each of these differences is about two
standard errors of a Sharpe ratio over these years, which is not enough once the family is corrected.
On exp33's years, in the timing with one day of delay, the CNN has a gross Sharpe of [[PosthocAoneReplDelayGrossMeanSharpe]]
against [[PosthocAoneReplDelayGrossMeanOu]] for OU. It is ahead by [[PosthocAoneReplDelayGrossMeanDiff]] (Holm p =
[[PosthocAoneReplDelayGrossMeanPholm]]). In the paper's timing, shown only as a reference, it has
[[PosthocAoneReplPaperGrossMeanSharpe]] against [[PosthocAoneReplPaperGrossMeanOu]]. There the difference is
[[PosthocAoneReplPaperGrossMeanDiff]] (p = [[PosthocAoneReplPaperGrossMeanP]]).
**Comment, A2.** The learned pre-selection is ahead in [[PosthocAtwoLearnedAhead]] of the [[PosthocAtwoComparisons]] comparisons and
behind in [[PosthocAtwoClassicalAhead]]. It beats the two weak orderings everywhere. Against truncation it is ahead in
[[PosthocAtwoTruncLearnedAhead]] comparisons, with median differences from [[PosthocAtwoTruncDiffMin]] to
[[PosthocAtwoTruncDiffMax]]. Against low volatility it is ahead in [[PosthocAtwoLowvolLearnedAhead]], with median differences from
[[PosthocAtwoLowvolDiffMin]] to [[PosthocAtwoLowvolDiffMax]]. It also beats the greedy in [[PosthocAtwoGreedyLearnedAhead]]
comparisons (median differences [[PosthocAtwoGreedyDiffMin]] to [[PosthocAtwoGreedyDiffMax]]). It cannot be told apart from the classical
Ledoit-Wolf pre-selection in any comparison ([[PosthocAtwoLwLearnedAhead]] ahead). There the median
differences go from [[PosthocAtwoLwDiffMin]] to [[PosthocAtwoLwDiffMax]], and the largest Holm p is [[PosthocAtwoLwPholmMax]].
SA on the whole universe beats the learned pre-selection at the longer budgets (exp40), so the best method is still a classical
one.
""")
