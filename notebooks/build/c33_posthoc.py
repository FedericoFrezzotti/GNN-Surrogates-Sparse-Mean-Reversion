section("posthoc")
md("""
## 3.12 Post hoc analyses of 26 October (post hoc, not preregistered)

**Post hoc, not preregistered; they do not change any preregistered outcome.** Two secondary analyses decided after the
results of exp33, exp34 and exp40 were known. Their plan (comparisons, tests, Holm families, threshold [[mod:posthoc_2026_10_26.ALPHA]])
was committed alone before any of the statistics was computed; nothing was trained or run again, the inputs are the daily series
and caches those experiments saved.
**A1. The network against the classical OU model.** exp34's test years ([[CostTestStart]] to [[CostTestEnd]]): the CNN+Transformer
trained with costs (smoothing $\\lambda$ = [[CostCnnwithLambda]]) against OU+threshold with its no-trade band ($k$ =
[[CostOuBand]]), both chosen on the earlier years; timings (a) and (b); net of [[cfg:COST_RULE_BP]] bp per side (exp34's
preregistered cost) and gross. exp33's years ([[ReplStart]] to [[ReplEnd]]): the CNN+Transformer against OU with one day of delay,
gross; the paper's timing is exp33's R1 and is shown only as a reference. Test: exp32's Ledoit-Wolf HAC test on the difference of
the Sharpe ratios, the one exp33 and exp34 used, per seed and on the mean of the seeds' daily returns. One Holm family for the
[[PosthocAoneComparisons]] comparisons.
**A2. Learned against classical pre-selection (exp40).** Per test window the mean regret over the seeds; L1 (LightGBM) and L2
(GraphSAGE) against C1 (Ledoit-Wolf pre-selection), C2 (truncation), C3 (low volatility) and C4 (greedy), for both $K$ and every
budget: paired Wilcoxon on the windows, one Holm family for the [[PosthocAtwoComparisons]] comparisons. SA on the whole universe
(C5g, C5r) is already in exp40's rule and is not repeated.
""")
code('''
print(git("log", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", "--", "results/posthoc_2026-10-26.md"))
print((cfg.RESULTS / "posthoc_2026-10-26.md").read_text(encoding="utf-8"))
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
md("""
**Comment, A1.** No comparison is significant after Holm: the network is ahead of OU in [[PosthocAoneNetworkAhead]] and behind in
[[PosthocAoneOuAhead]] of the [[PosthocAoneComparisons]]. The levels below are those of the seed-averaged portfolio (section 3.4).
On exp34's years the network with costs has a net Sharpe of [[PosthocAoneCostPaperNetMeanSharpe]] (timing a) against
[[PosthocAoneCostPaperNetMeanOu]] for OU, which loses money there: a difference of [[PosthocAoneCostPaperNetMeanDiff]], unadjusted
p = [[PosthocAoneCostPaperNetMeanP]], Holm p = [[PosthocAoneCostPaperNetMeanPholm]]; with one day of delay
[[PosthocAoneCostDelayNetMeanSharpe]] against [[PosthocAoneCostDelayNetMeanOu]], [[PosthocAoneCostDelayNetMeanDiff]] (Holm p =
[[PosthocAoneCostDelayNetMeanPholm]]); gross, [[PosthocAoneCostPaperGrossMeanSharpe]] against [[PosthocAoneCostPaperGrossMeanOu]],
[[PosthocAoneCostPaperGrossMeanDiff]] (Holm p = [[PosthocAoneCostPaperGrossMeanPholm]]). The differences are about two standard
errors of a Sharpe ratio over these years, too few once the family is corrected. On exp33's years with one day of delay the CNN is
ahead of OU, [[PosthocAoneReplDelayGrossMeanSharpe]] against [[PosthocAoneReplDelayGrossMeanOu]], by
[[PosthocAoneReplDelayGrossMeanDiff]] (Holm p = [[PosthocAoneReplDelayGrossMeanPholm]]); in the paper's timing, the reference,
[[PosthocAoneReplPaperGrossMeanSharpe]] against [[PosthocAoneReplPaperGrossMeanOu]], by [[PosthocAoneReplPaperGrossMeanDiff]] (p =
[[PosthocAoneReplPaperGrossMeanP]]).
**Comment, A2.** The learned pre-selection is ahead in [[PosthocAtwoLearnedAhead]] of the [[PosthocAtwoComparisons]] comparisons and
behind in [[PosthocAtwoClassicalAhead]]. It beats the weak orderings everywhere (truncation: [[PosthocAtwoTruncLearnedAhead]]
comparisons ahead, median differences [[PosthocAtwoTruncDiffMin]] to [[PosthocAtwoTruncDiffMax]]; low volatility:
[[PosthocAtwoLowvolLearnedAhead]], [[PosthocAtwoLowvolDiffMin]] to [[PosthocAtwoLowvolDiffMax]]) and the greedy in
[[PosthocAtwoGreedyLearnedAhead]] comparisons (median differences [[PosthocAtwoGreedyDiffMin]] to [[PosthocAtwoGreedyDiffMax]]), but
it cannot be told apart from the classical Ledoit-Wolf pre-selection in any ([[PosthocAtwoLwLearnedAhead]] ahead, median differences
[[PosthocAtwoLwDiffMin]] to [[PosthocAtwoLwDiffMax]], the largest Holm p [[PosthocAtwoLwPholmMax]]). With SA on the whole universe,
which beats it at the longer budgets (exp40), the classical side keeps the best method.
""")
