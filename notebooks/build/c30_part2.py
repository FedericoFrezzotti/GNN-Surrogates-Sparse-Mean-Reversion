section("part2")
md("""
<a id="part2"></a>

# Part II: amortised search, residual statistical arbitrage, pairs

Part I ended with a negative result for selecting sparse baskets on stocks. In Part II I tried three directions. The first
is learning to imitate the support search itself (exp30). The second is statistical arbitrage on factor
residuals with learned models, including a replication of Guijarro-Ordonez, Pelger and Zanotti (exp32-exp34). The third is
Gatev's pairs trading with a learned filter on the openings, on US and European stocks (exp35-exp36). In exp32-exp36 the stocks
are traded on trading days only, with holidays dropped, and the measure is a net Sharpe ratio after explicit costs per side.
Then exp38-exp40 go back to the support search of exp30, with a learned filter or pre-selection inside the search, and exp41
learns a covariance estimator. Two post hoc analyses close the chapter. These later ones use all the weekdays of the file, as in
Part I (section 4).
""")
code('''
import matplotlib.pyplot as plt
from src.reporting import use_thesis_style, ACCENT, INK, MUTED, CLOUD
use_thesis_style()
# Part I's colours, with line styles to tell up to six series apart
STYLES = [(ACCENT, "-"), (INK, "-"), (MUTED, "--"), (ACCENT, "--"), (INK, ":"), (MUTED, ":")]


def cumulative(series, title, ylabel="cumulative net return\\n(sum of daily returns)"):
    """Cumulative sums of daily return series (a dict label -> pd.Series indexed by date), one line each, the legend
    outside the curves."""
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for (lab, s), (col, ls) in zip(series.items(), STYLES):
        ax.plot(pd.to_datetime(s.index), s.cumsum().values, color=col, ls=ls, lw=1.1, label=lab)
    ax.axhline(0, color=CLOUD, lw=0.6)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    show_plot(fig)
''')

section("exp30")
md("""
## 3.1 exp30: learned pre-selection, an amortised support search

**Question.** Instead of predicting out-of-sample behaviour, can a model imitate the in-sample *search*, scoring every asset,
keeping the best [[cfg:AMORT_KEEP]] and searching exactly among them?
**Design.** A LightGBM ranker on node features of the universe, trained on universes of [[NAssets]] assets where every support
is enumerated. It is tried on three objectives, minimised in sample: global minimum variance (gmv), the smallest eigenvalue of
$\\Gamma_0$ (spread), and $\\nu$. Test A uses windows with [[cfg:AMORT_A_N]] assets, where every support is enumerated, and
measures the recall of the best support and the regret. Test B takes all the S&P 500 assets and compares the learned
pre-selection with greedy search and simulated annealing at fixed budgets.

**Rule, fixed before the results.** The objectives gmv and the spread each continue only if (a) the recall of the learned pre-selection in
test A is at least 30%, (b) in test B it beats simulated annealing of [[cfg:AMORT_SA_SECONDS@first]] s in at least 55% of
the windows, and (c) its median regret is no worse than that of the better of the classical and the correlation
pre-selection, in both tests. $\\nu$ has no test B: there (b) is judged on the windows of test A, and (c) compares the
learned pre-selection with the greedy search. If no objective passes, the line of work stops.
""")
code('''
show_code("exp30_amortisation", ["orderings", "preselect", "gmv_eval"])
''')
code('''
x = csv("exp30_amortisation")
st = x[x.part == "stop"][["objective", "cond_a", "cond_b", "cond_c", "passes", "detail"]]
display(table(st.rename(columns={"cond_a": "(a) recall", "cond_b": "(b) beats SA", "cond_c": "(c) regret"}), caption="The stopping rule"))
s = x[x.part == "summary"]
measures = {"recall30": f"recall@{cfg.AMORT_KEEP}", "regret": "regret", "beats_sa9": "beats SA 9 s", "time": "seconds"}
methods = {"learned": "learned pre-selection", "single": "single best feature", "corr": "correlation pre-selection",
           "classical": "classical pre-selection", "greedy": "greedy", "sa9": "SA 9 s", "sa60": "SA 60 s", "random": "random pre-selection",
           "exact": "exact (every support)", "best": "best known"}
for test in ("A", "B"):
    g = s[s.test == test].pivot_table(index="method", columns="objective", values=list(measures), sort=False)
    g = g[[m for m in measures if m in g.columns.get_level_values(0)]].rename(columns=measures, level=0)
    g.index = [methods.get(k, k) for k in g.index]
    display(table(g, "{:.3f}", index=True, caption=f"Test {test}: medians over the windows (recall and beats-SA as shares)"))
sp = x[x.part == "spearman"].groupby(["test", "objective"]).rho.agg(["median", lambda r: (r > 0).mean()])
sp.columns = ["median Spearman (in-sample objective, out-of-sample measure)", "share of windows > 0"]
display(table(sp, "{:.3f}", index=True))
''')
points("""
- No objective passes the stopping rule, so this line stopped.
- On gmv the learned pre-selection keeps the best support in [[AmortAGmvLearnedRecallthirty]]% of the windows of test A.
- At full scale it beats a short simulated annealing in only [[AmortBGmvLearnedBeatssanine]]% of the windows.
""")
md("""
**Comment.** No objective passes the stopping rule, neither gmv nor the spread nor $\\nu$, so I stopped this line of work, as
the rule required. On gmv the learned pre-selection keeps the best support in [[AmortAGmvLearnedRecallthirty]]% of the windows of
test A, against [[AmortAGmvClassicalRecallthirty]]% for the classical pre-selection. At full scale, however, it beats a short
simulated annealing in only [[AmortBGmvLearnedBeatssanine]]% of the windows. The recall is [[AmortASpreadLearnedRecallthirty]]% on
the spread and [[AmortANuLearnedRecallthirty]]% on $\\nu$. The search is not the bottleneck. On gmv the in-sample objective
predicts the realised variance (Spearman [[AmortAGmvSpearman]]), while on $\\nu$ it does not ([[AmortANuSpearman]]).
""")

section("exp31")
md("""
## 3.2 exp31: not run

exp31 was meant to be a surrogate of the selection test of exp27, learning the null distribution of the minimum of $\\nu$. I did
not run it, for two reasons. First, the exact test of exp27 with random signs is already cheap enough per step that a surrogate
would have no time to save. At large $N$ the test can also use simulated annealing inside the replicas. Second, the cache of
exp27 keeps per step only the p-value, the decision and two summaries of the replica minima. The target would have been the
minima of the single replicas, which the cache does not keep.
""")

section("exp32")
md("""
## 3.3 exp32: residual statistical arbitrage with learning to rank

**Question.** Does a learning-to-rank model on factor residuals beat the two classical residual rules after costs, on the same
days and with the same execution? The two rules are the Ornstein-Uhlenbeck s-score of Avellaneda and Lee (2010) and the
short-term residual reversal of Blitz et al. (2013).
**Design.** The [[ResidStocks]] complete S&P 500 series, with holidays dropped. Every day, on the [[cfg:RESID_WINDOW]] returns up
to $t$, a PCA gives [[cfg:RESID_FACTORS]] eigenportfolios, and an OLS of every stock on the factor returns gives the residuals.
The signal is formed at the close of $t$ and traded at the close of $t+1$. Each position is hedged with the eigenportfolios, and
costs are charged on the notional netted per stock. The strategies are the OU s-score, the reversal over [[cfg:RESID_REV_DAYS@list]]
days (long the [[ResidSide]] lowest, short the highest) and LightGBM LambdaRank on residual features. The features are cumulative
residuals, OU parameters, reversals, volatility and loadings. The label is the quintile of the residual return over the next
days, and the model is trained on a growing window with an embargo. The comparison runs from [[ResidStart]] to [[ResidEnd]].

**Rule, fixed before the results.** The line continues only if the model's annualised net Sharpe at [[cfg:RESID_COST_MAIN]] bp
over the comparison period is above the better of OU and reversal-5 by more than [[cfg:RESID_STOP_MARGIN]], and above
[[cfg:RESID_STOP_MIN]].
""")
code('''
show_code("exp32_residual_ltr", ["factor_model", "ou_step", "lw_sharpe_test"])
''')
code('''
r = csv("exp32_residual_ltr")
s = r[(r.part == "summary") & (r.period == "all")]
t = s.pivot_table(index="strategy", columns="cost", values="sharpe", sort=False)
t = t[["gross", "2.0", "5.0", "10.0"]]
t.columns = ["gross", "net 2 bp", "net 5 bp", "net 10 bp"]
turn = s[s.cost == "gross"].set_index("strategy").turnover
t["turnover / day"] = turn
t.index = [{"ou": "OU s-score", "rev5": "reversal 5 days", "rev20": "reversal 20 days", "ltr": "learning to rank"}.get(k, k)
           for k in t.index]
display(table(t, {c: "{:+.2f}" for c in t.columns[:-1]} | {"turnover / day": "{:.2f}"}, index=True, caption="Annualised Sharpe"))
display(table(r[r.part.isin(["lw", "stop"])][["part", "strategy", "diff", "p", "value", "threshold", "holds"]],
              {"diff": "{:+.2f}", "p": "{:.3f}", "value": "{:+.3f}", "threshold": "{:.2f}"}, caption="Tests and the stopping rule"))
d = parquet("exp32_daily").assign(net=lambda x: x.gross - cfg.RESID_COST_MAIN / 1e4 * x.traded)
STRAT32 = {"ltr": "learning to rank", "ou": "OU s-score", "rev5": "reversal 5 days", "rev20": "reversal 20 days"}
cumulative({STRAT32.get(k, k): g.set_index("date").net for k, g in d.groupby("strategy")},
           f"exp32: net of {cfg.RESID_COST_MAIN:g} bp per side")
''')
points("""
- After costs every strategy loses. Net Sharpe at [[cfg:RESID_COST_MAIN]] bp: ranker [[ResidLtrFiveSharpe]], OU
  [[ResidOuFiveSharpe]].
- Gross, the ranker is level with OU: [[ResidLtrGrossSharpe]] against [[ResidOuGrossSharpe]].
- It beats OU net only because it trades less. The stopping rule fails.
""")
md("""
**Comment.** Every strategy has a negative Sharpe ratio after costs. At [[cfg:RESID_COST_MAIN]] bp the learned ranker nets
[[ResidLtrFiveSharpe]], OU [[ResidOuFiveSharpe]], and the reversal [[ResidRevfiveFiveSharpe]] over 5 days and
[[ResidRevtwentyFiveSharpe]] over 20 days. Gross, the ranker reaches [[ResidLtrGrossSharpe]], about the same as OU
([[ResidOuGrossSharpe]]) and reversal-20 ([[ResidRevtwentyGrossSharpe]]). Net of costs it beats OU and reversal-5 significantly,
but only because those two trade more. Against OU the net Sharpe ratios are [[ResidLtrFiveSharpe]] and [[ResidOuFiveSharpe]], a
Ledoit-Wolf difference of [[ResidLtrVsOuDiff]] (p [[ResidLtrVsOuP]]). OU turns over [[ResidOuTurnover]] a day, against
[[ResidLtrTurnover]] for the ranker. Against reversal-20, at [[ResidRevtwentyFiveSharpe]], the difference is
[[ResidLtrVsRevtwentyDiff]]. The stopping rule fails, and the pilot gave me no reason to make a learned ranker the second part of
the thesis.
""")

section("exp33")
md("""
## 3.4 exp33: replication of Guijarro-Ordonez, Pelger and Zanotti, stage 1

**Question.** Under the paper's conditions, on the data used here up to [[ReplEnd]], do I find the ordering CNN+Transformer >
Fourier+FFN > OU+threshold? And how much of the performance survives one more day of delay? The paper's conditions are PCA
residuals with [[cfg:REPL_FACTORS]] factors, its three models, a Sharpe objective, no costs, and weights decided at $t-1$ for the
return of $t$.
**Design.** The [[ReplStocks]] complete series, in excess returns. The residuals are out of sample, from a
[[cfg:REPL_CORR_DAYS]]-day correlation PCA and [[cfg:REPL_BETA_DAYS]]-day loadings, and the input is the cumulative residuals of
the last [[cfg:REPL_LOOKBACK]] days. The networks are trained to maximise the Sharpe ratio on a rolling window of
[[cfg:REPL_TRAIN_DAYS@thousands]] days and refitted every [[cfg:REPL_REFIT]] days ([[ReplRefits]] refits), with [[cfg:REPL_SEEDS]] seeds.
The out-of-sample period runs from [[ReplStart]] to [[ReplEnd]]. Timing (a) is the paper's. Timing (b) applies the same weights
to the next day's return.

**Rules, fixed before the results.** R1 (replication) holds if, over the out-of-sample period in timing (a), the gross Sharpe of
CNN+Transformer exceeds that of OU by at least [[cfg:REPL_R1_MARGIN]]. R2 (go to a second stage, on the later years) holds
if R1 holds and the gross Sharpe of CNN+Transformer in timing (b) is at least [[cfg:REPL_R2_MIN]].
""")
code('''
show_code("exp33_gpz_replication", ["residual_pass", "CNNTransformer", "train"])
''')
code('''
s = csv("exp33_summary")
s = s[s.seed.astype(str).isin(["mean", "-"])]
MODELS33 = {"cnn": "CNN+Transformer", "fourier": "Fourier+FFN", "ou": "OU+threshold", "rev5": "reversal 5 days", "rev20": "reversal 20 days"}
TIMING = {"paper": "(a) paper", "delay": "(b) next day"}
t = s.pivot_table(index="model", columns="timing", values=["sharpe", "mu", "sigma", "breakeven_bp"]).loc[["cnn", "fourier", "ou"]]
t = t[[(v, tm) for v in ("sharpe", "mu", "sigma", "breakeven_bp") for tm in TIMING]]
t[("paper", "Sharpe")] = s.groupby("model").paper_sharpe.first()
t = t.rename(columns={"sharpe": "Sharpe", "mu": "mean (annual)", "sigma": "sd (annual)", "breakeven_bp": "break-even (bp)",
                      "paper": "the paper"}, level=0).rename(columns=TIMING, level=1)
t.index = [MODELS33[k] for k in t.index]
display(table(t, "{:.3f}", index=True, caption="Out of sample, no costs; networks: mean of the per-seed values"))
r33 = csv("exp33_rules")
display(table(r33[r33.part.isin(["rule", "lw"])], {"value": "{:+.3f}", "diff": "{:+.2f}", "se": "{:.2f}", "p": "{:.4f}"}))
d = parquet("exp33_daily")
dd = d.groupby(["date", "model", "timing"]).ret.mean().reset_index()
g33 = {k: g.set_index("date").ret for k, g in dd.groupby(["model", "timing"])}
cumulative({f"{MODELS33[m]}, timing {'(a)' if tm == 'paper' else '(b)'}": g33[(m, tm)] for m in ("cnn", "ou") for tm in ("paper", "delay")},
           "exp33: gross excess returns, timings (a) and (b); networks: mean over seeds",
           ylabel="cumulative gross excess return\\n(sum of daily returns)")
''')
points("""
- The paper's ordering holds. Gross Sharpe in the paper's timing: CNN+Transformer [[ReplCnnPaperSharpe]], Fourier+FFN
  [[ReplFourierPaperSharpe]], OU [[ReplOuPaperSharpe]].
- One more day of delay cuts the CNN to [[ReplCnnDelaySharpe]].
- So R1 holds and R2 fails.
""")
md("""
**Comment.** The ordering is replicated. In timing (a) CNN+Transformer has a gross Sharpe of [[ReplCnnPaperSharpe]] (paper
[[ReplPaperCnnSharpe]]), Fourier+FFN [[ReplFourierPaperSharpe]] (paper [[ReplPaperFourierSharpe]]) and OU [[ReplOuPaperSharpe]]
(paper [[ReplPaperOuSharpe]]). R1 holds: the CNN beats OU by [[ReplROneDiff]]. One more day of delay removes [[ReplCnnDelayCut]]% of
the CNN's mean return, and its Sharpe drops to [[ReplCnnDelaySharpe]]. This is below the bar of R2, so R2 fails. OU falls to
[[ReplOuDelaySharpe]]. The CNN turns over [[ReplCnnTurnover]] of the book a day, so its break-even cost is
[[ReplCnnPaperBreakeven]] bp per side in timing (a) and [[ReplCnnDelayBreakeven]] in timing (b). Stage 2, on the later years, was
conditional on R2, so I did not run it. exp34 is a separate, new experiment.

**Two averages of the three seeds.** In this notebook every difference of Sharpe ratios is quoted with the two levels of the
same average. The rules fixed before the results (exp33's R1 and R2, exp34's rule) use the mean of the three seeds' Sharpe
ratios. For R1
in timing (a) this mean is [[ReplCnnPaperSharpe]], against [[ReplOuPaperSharpe]] for OU, a difference of [[ReplROneDiff]]. The
Ledoit-Wolf tests (exp33b, exp34, post hoc A1) need a single series of daily returns. For them I use the seed-averaged
portfolio: the three seeds side by side, each with a third of the capital, so that its daily return is the mean of the three.
Gross, this is the same as averaging their weights; net of costs, each seed pays for its own trades. The Sharpe ratio of this
portfolio is higher than the mean of the seeds' Sharpe ratios, because averaging the seeds diversifies their errors. In timing
(a) it is [[PosthocAoneReplPaperGrossMeanSharpe]], against the same [[ReplOuPaperSharpe]] for OU, a difference of
[[PosthocAoneReplPaperGrossMeanDiff]].
""")

section("exp33b")
md("""
### exp33b: addendum to exp33 (descriptive, decided after its results)

**Question.** How do simple rules do on the same residuals, what do costs do, and why is the amplitude here smaller than in the
paper? The addendum changes neither R1 nor R2 and uses no data after [[ReplEnd]].
**Design.** Residual reversal over 5 and 20 days on exp33's residuals, with the same stock weights, and a Ledoit-Wolf HAC test
between the CNN and the better rule in each timing. I add a cost curve at [[cfg:REPL_COSTS_BP@list]] bp per side, diagnostics of the
scale and the correlations of the daily P&L.
""")
code('''
show_code("exp33b_addendum", ["reversal_weights", "rule_returns"])
''')
code('''
ru = csv("exp33b_rules")
ru = ru.assign(model=ru.model.map(MODELS33), timing=ru.timing.map(TIMING)).rename(
    columns={"sharpe": "Sharpe", "mu": "mean (annual)", "sigma": "sd (annual)", "breakeven_bp": "break-even (bp)"})
display(table(ru, {"Sharpe": "{:+.2f}", "mean (annual)": "{:.4f}", "sd (annual)": "{:.4f}", "turnover": "{:.2f}",
                   "break-even (bp)": "{:.2f}"}, caption="Simple rules on exp33's residuals"))
lw = csv("exp33b_lw")
lw = lw.assign(timing=lw.timing.map(TIMING), rule=lw.rule.map(MODELS33)).rename(
    columns={"cnn": "CNN seed", "sharpe_cnn": "Sharpe CNN", "sharpe_rule": "Sharpe rule", "diff": "difference"})
display(table(lw, {"Sharpe CNN": "{:+.2f}", "Sharpe rule": "{:+.2f}", "difference": "{:+.2f}", "p": "{:.4f}"},
              caption="Ledoit-Wolf: CNN (each seed, and the mean of their returns) against the better rule"))
c = csv("exp33b_costs")
c = c[c.seed.astype(str).isin(["mean", "-"])]
c = c.assign(model=c.model.map(MODELS33), timing=c.timing.map(TIMING), cost=c.cost_bp.map(lambda v: f"{v:g} bp"))
cc = c.pivot_table(index=["model", "timing"], columns="cost", values="sharpe", sort=False)
cc = cc[sorted(cc.columns, key=lambda k: float(k.split()[0]))]
cc.columns.name = None
display(table(cc, "{:+.2f}", index=True,
              caption="Net Sharpe by cost per side; networks approximate in the volatility (see the docstring)"))
co = csv("exp33b_corr")
co = co.assign(timing=co.timing.map(TIMING), model=co.model.map(MODELS33)).rename(columns=MODELS33)
display(table(co, "{:+.2f}", caption="Correlation of the daily P&L"))
''')
points("""
- The reversal over [[cfg:REPL_REV_DAYS@item:1]] days has a Sharpe of [[ReplRevtwentyPaperSharpe]] in timing (a).
- The CNN beats it in timing (a), but not in timing (b) (p = [[ReplLwRuleDelayMeanP]]).
- At [[cfg:COST_RULE_BP]] bp per side the CNN's net Sharpe is about [[ReplCostCnnPaperTwoApprox]].
""")
md("""
**Comment.** A one-line rule, reversal over 20 days, has a Sharpe of [[ReplRevtwentyPaperSharpe]] in timing (a) and
[[ReplRevtwentyDelaySharpe]] in timing (b). The seed-averaged CNN portfolio beats it clearly in timing (a), with a Sharpe of
[[csv:exp33b_lw|timing=paper,cnn=mean|sharpe_cnn@r2]] against [[ReplRevtwentyPaperSharpe]] and a Ledoit-Wolf difference of
[[ReplLwRulePaperMeanDiff]] (p [[ReplLwRulePaperMeanP]]). In timing (b) it does not:
[[csv:exp33b_lw|timing=delay,cnn=mean|sharpe_cnn@r2]] against [[ReplRevtwentyDelaySharpe]], a difference of
[[ReplLwRuleDelayMeanDiff]] (p = [[ReplLwRuleDelayMeanP]]). Costs remove the advantage. At [[cfg:COST_RULE_BP]] bp per side the
CNN's net Sharpe in timing (a) is about [[ReplCostCnnPaperTwoApprox]]. The networks' daily P&L has a correlation of only
[[ReplCorrCnnOu]] with that of OU.
""")

section("exp34")
md("""
## 3.5 exp34: the CNN+Transformer trained with costs, one verification on later years

**Question.** I set this question after exp33's R2 failed. If the network is trained with costs in the objective, does it keep
a margin after costs over simple rules with a no-trade band, on years never used by this line?
**Design.** exp33's residuals, inputs, hyperparameters, refits and seeds, now up to [[CostTestEnd]]. The objective is the Sharpe
of $r_t - c\\,\\lVert w_t - w_{t-1} \\rVert_1 - s\\,\\lVert \\min(w_t, 0) \\rVert_1$, the form of the paper, with [[cfg:COST_TC]]
per unit of turnover. Before seeing any result after 2016, I added the previous allocation as an input of the allocation
layer, trained exactly and sequentially, and a smoothing of the traded weights,
$w_t = (1-\\lambda) w_{t-1} + \\lambda \\hat w_t$, with $\\lambda$ chosen on exp33's test years ([[CostCnnwithLambda]]). The
references are the CNN without costs, residual reversal over 20 and 5 days, and OU, each with a no-trade band chosen on the same
years. The test runs from [[CostTestStart]] to [[CostTestEnd]] ([[CostTestDays]] days).

**Rule, fixed before the results.** On the test years, in timing (a) at [[cfg:COST_RULE_BP]] bp per side, the CNN with costs
succeeds if its net Sharpe is at least [[cfg:COST_MIN_SHARPE]] and exceeds by at least [[cfg:COST_MARGIN]] the highest net
Sharpe of the three rules with a band.
""")
code('''
show_code("exp34_cost_aware", ["net_returns", "smoothed", "banded"])
''')
code('''
s = csv("exp34_summary")
s = s[s.seed.astype(str).isin(["mean", "-"])]
names = {"cnncost": "CNN with costs", "cnn": "CNN without costs", "rev20": "reversal 20 (band)", "rev5": "reversal 5 (band)", "ou": "OU (band)"}
t = s.pivot_table(index="config", columns=["timing", "cost_bp"], values="sharpe").loc[list(names)]
t.index = [names[k] for k in t.index]
t = t[[c for tm in TIMING for c in t.columns if c[0] == tm]].rename(columns=TIMING, level=0)
t.columns.names = ["timing", "cost (bp per side)"]
display(table(t, "{:+.2f}", index=True, caption=f"Test period: Sharpe by timing and cost (2+short = {cfg.COST_RULE_BP:g} bp with the short cost)"))
tu = s[s.cost_bp.astype(str) == "0.0"].pivot_table(index="config", columns="timing", values=["turnover", "breakeven_bp"]).loc[list(names)]
tu.index = [names[k] for k in tu.index]
tu = tu[[(v, tm) for v in ("turnover", "breakeven_bp") for tm in TIMING]]
tu = tu.rename(columns={"turnover": "turnover / day", "breakeven_bp": "break-even (bp per side)"}, level=0).rename(columns=TIMING, level=1)
display(table(tu, "{:.2f}", index=True))
r34 = csv("exp34_rules")
display(table(r34[r34.part.isin(["rule", "lw"])], {"value": "{:+.3f}", "p": "{:.3f}"}))
d = parquet("exp34_daily").assign(net=lambda x: x.gross - cfg.COST_RULE_BP / 1e4 * x.turnover)
d = d[d.timing == "paper"].groupby(["date", "config"]).net.mean().reset_index()
cumulative({names[k]: g.set_index("date").net for k, g in d.groupby("config") if k != "cnn"},
           f"exp34: net of {cfg.COST_RULE_BP:g} bp per side, timing (a); networks: mean over seeds")
''')
points("""
- The rule is not met. Net Sharpe at [[cfg:COST_RULE_BP]] bp: CNN with costs [[CostCnnwithPaperTwo]], best banded rule
  [[CostRevtwentyPaperTwo]].
- The gap, [[csv:exp34_rules|part=rule,item=cnncost_minus_rev20_ge_0.3|value@r2]], is short of the required
  [[cfg:COST_MARGIN]].
- Training with costs cuts the turnover from [[CostCnnwithoutTurnover]] to [[CostCnnwithTurnover]] a day.
- The CNN trained without costs has a net Sharpe of [[CostCnnwithoutPaperTwo]].
""")
md("""
**Comment.** The rule is not met. In timing (a) at [[cfg:COST_RULE_BP]] bp the CNN with costs has a net Sharpe of
[[CostCnnwithPaperTwo]], just below the bar. This is the mean of the seeds' Sharpe ratios, the statistic of the rule. The best
banded rule, reversal, has [[CostRevtwentyPaperTwo]], so the difference is
[[csv:exp34_rules|part=rule,item=cnncost_minus_rev20_ge_0.3|value@r2]], short of the required [[cfg:COST_MARGIN]]. The
seed-averaged portfolio has a net Sharpe of [[PosthocAoneCostPaperNetMeanSharpe]] against the same [[CostRevtwentyPaperTwo]], a
Ledoit-Wolf difference of [[CostLwMeanDiff]] (p = [[CostLwMeanP]]). On turnover, training with costs does what I intended: the
CNN with costs has a turnover of [[CostCnnwithTurnover]] a day, against [[CostCnnwithoutTurnover]] without costs. The gross did
not fall: the mean gross return of the CNN with costs is [[CostGrossCut@neg]]% higher than that of the CNN without costs.
Without costs the CNN has a gross Sharpe of
[[CostCnnwithoutPaperZero]] and a net Sharpe of [[CostCnnwithoutPaperTwo]] at [[cfg:COST_RULE_BP]] bp. With the paper's short
cost, the net Sharpe of the CNN with costs falls to [[CostCnnwithPaperTwoshort]].
""")

section("tradstat")
md("""
<a id="tradstat"></a>

### Trading statistics of exp33 and exp34 (descriptive, decided after the results)

**Question.** Beyond the Sharpe ratio, what do the strategies of exp33 and exp34 look like as track records: total profit,
maximum drawdown, time under water, share of positive days?
**Design.** The statistics of slide 19 of deck 06 of the course of Statistics of Financial Markets. Nothing is run or tested
again: the script reads the daily series that exp33 and exp34 saved. Daily returns are summed, not compounded, and RRR is the
net profit a year over the maximum drawdown. For the networks every statistic is the mean over the [[cfg:REPL_SEEDS]] seeds.
exp33's reversal rules are missing, because exp33b did not save their daily series. The Sharpe ratio of every series equals
the one in the tables of exp33 and exp34.
""")
code('''
ts = csv("trading_stats_33_34")
# one row per strategy, timing and cost: the mean over the seeds for a network, the single series for a rule
single = ts.groupby(["exp", "strategy", "timing", "cost_bp"]).seed.transform("nunique") == 1
ts = ts[(ts.seed == "mean") | single].copy()
ts["dd_longest"] = [f"{v:,.0f}" + (" (open)" if o else "") for v, o in zip(ts.dd_longest, ts.dd_longest_open)]
ts["drawdown"] = ts.dd_peak + " to " + ts.dd_trough
COLS_TS = {"strategy": "strategy", "timing": "timing", "cost_bp": "cost (bp per side)", "net_sum": "net profit (%)",
           "net_annual": "net a year (%)", "max_dd": "maximum drawdown (%)", "drawdown": "maximum drawdown, from - to",
           "dd_longest": "longest drawdown (days)", "rrr": "RRR", "positive": "positive days (%)",
           "gross_day_bp": "gross a day (bp)", "cost_day_bp": "cost a day (bp)", "sharpe": "Sharpe"}
FMT_TS = {"cost_bp": "{:g}", "net_sum": "{:+.1f}", "net_annual": "{:+.2f}", "max_dd": "{:.1f}", "rrr": "{:+.2f}",
          "positive": "{:.1f}", "gross_day_bp": "{:+.2f}", "cost_day_bp": "{:.2f}", "sharpe": "{:+.2f}"}
STRAT_TS = {"exp33": MODELS33, "exp34": {"cnncost": "CNN with costs", "cnn": "CNN without costs", "rev20": "reversal 20 (band)",
                                         "rev5": "reversal 5 (band)", "ou": "OU (band)"}}
PERIOD_TS = {"exp33": f"{macro('ReplStart')} to {macro('ReplEnd')}, gross",
             "exp34": f"{macro('CostTestStart')} to {macro('CostTestEnd')}, net of 0 and {cfg.COST_RULE_BP:g} bp per side"}
for exp, names in STRAT_TS.items():
    x = ts[ts.exp == exp].assign(order=lambda d: d.strategy.map(list(names).index), timing=lambda d: d.timing.map(TIMING))
    x = x.sort_values(["order", "timing", "cost_bp"]).assign(strategy=lambda d: d.strategy.map(names))
    cols = [c for c in COLS_TS if exp == "exp34" or c not in ("cost_bp", "cost_day_bp")]
    display(table(x[cols].rename(columns=COLS_TS), {COLS_TS[c]: f for c, f in FMT_TS.items() if c in cols},
                  caption=f"{exp}, {PERIOD_TS[exp]}: sums of daily returns in % of the capital; networks: mean over the seeds "
                          "(drawdown dates: the seed with the median drawdown)"))
''')
points("""
- exp33, paper's timing: the CNN makes [[TradstatReplCnnPaperNetsum]]% in total, with a maximum drawdown of only
  [[TradstatReplCnnPaperMaxdd]]%.
- With one more day of delay it makes [[TradstatReplCnnDelayNetsum]]%, and its longest drawdown goes from
  [[TradstatReplCnnPaperDddays]] to [[TradstatReplCnnDelayDddays]] days.
- OU stays under water for [[TradstatReplOuPaperDddays]] trading days, up to the end of the period.
- exp34, net at [[cfg:COST_RULE_BP]] bp, paper's timing: the CNN with costs makes [[TradstatCostCnnwithPaperTwoNetsum]]%
  (drawdown [[TradstatCostCnnwithPaperTwoMaxdd]]%), the [[cfg:REPL_REV_DAYS@item:1]]-day reversal
  [[TradstatCostRevtwentyPaperTwoNetsum]]% (drawdown [[TradstatCostRevtwentyPaperTwoMaxdd]]%).
- The CNN trained without costs ends at [[TradstatCostCnnwithoutPaperTwoNetsum]]%: the costs eat everything.
""")

section("exp35")
md("""
## 3.6 exp35: pairs trading with a learned filter on the openings

**Question.** Does a filter learned on the openings of Gatev's rule make the distance method profitable after costs, against the
simple pair filters of the literature? The filter decides whether to act or pass on each opening (meta-labeling), and the leg
weights come from each stock's distance from the market.
**Design.** All [[PairsmlSeries]] S&P 500 series, with holidays dropped. A new cohort starts every month, with formation over
[[cfg:PAIRSML_FORM_MONTHS]] months and trading over the next [[cfg:PAIRSML_TRADE_MONTHS]]. It trades the [[cfg:PAIRSML_TOP]] pairs
with the smallest distance. A pair opens at [[cfg:PAIRSML_OPEN_SD]] formation standard deviations and closes at the crossing or
at the end. The primary timing is (b), with execution at the next close, and the cost is [[cfg:PAIRSML_COST_MAIN]] bp per side.
Variant 1 is the base, and variants 2-4 add a simple filter (crossings, correlation, Engle-Granger). Variant 5 is a LightGBM
filter with a three-barrier label, trained monthly walk-forward with an embargo. Variant 6 takes the leg weights from the
[[cfg:PAIRSML_RESID_DAYS]]-day factor residuals, hedged with the market. Variant 7 combines 5 and 6 and is the primary one;
variant 8 trades random pairs. The evaluation runs from [[PairsmlEvalStart]] to [[PairsmlEvalEnd]].

**Rule, fixed before the results.** In timing (b) at [[cfg:PAIRSML_COST_MAIN]] bp, on committed capital, variant 7 succeeds if
its net Sharpe is at least [[cfg:PAIRSML_MIN_SHARPE]] and exceeds by at least [[cfg:PAIRSML_MARGIN]] the best net Sharpe of
variants 1-4.
""")
code('''
show_code("exp35_pairs_filter", ["signal_path", "trade_cells", "walk_forward"])
''')
code('''
S = csv("exp35_summary")
order = ["base", "crossings", "correlation", "coint", "learned", "weights", "both", "random", "logit"]


VARIANT = {"base": "1 base", "crossings": "2 crossings", "correlation": "3 correlation", "coint": "4 Engle-Granger",
           "learned": "5 learned filter", "weights": "6 residual weights", "both": "7 = 5 + 6", "random": "8 random pairs",
           "volatility": "9 volatility filter", "transfer": "10 US filter, transferred", "logit": "logistic filter"}


def variant_table(S, order, cost="2.0"):
    c = S[(S.capital == "committed") & (S.period == "all")]
    rows = []
    for v in order:
        g = c[c.variant == v]
        sh = lambda tm, k: float(g[(g.timing == tm) & (g.cost.astype(str) == k)].sharpe.iloc[0])
        b = g[(g.timing == "b") & (g.cost.astype(str) == cost)].iloc[0]
        rows.append({"variant": VARIANT[v], "(a) gross": sh("a", "0.0"), "(a) net": sh("a", cost), "(b) gross": sh("b", "0.0"), "(b) net": sh("b", cost),
                     "(b) net, invested": float(S[(S.variant == v) & (S.capital == "invested") & (S.timing == "b") & (S.period == "all")
                                                  & (S.cost.astype(str) == cost)].sharpe.iloc[0]),
                     "trades": int(b.trades), "days held": b.duration, "not converged %": 100 * b.nonconverged,
                     "profitable %": 100 * b.profitable, "break-even bp": b.breakeven_bp})
    return pd.DataFrame(rows)


say(f"Sharpe on committed capital; net at {cfg.PAIRSML_COST_MAIN:g} bp per side; trade statistics in timing (b).")
display(table(variant_table(S, order), {c: "{:+.2f}" for c in ("(a) gross", "(a) net", "(b) gross", "(b) net", "(b) net, invested")}
              | {"days held": "{:.1f}", "not converged %": "{:.1f}", "profitable %": "{:.1f}", "break-even bp": "{:.1f}"}))
r35 = csv("exp35_rules")
display(table(r35[r35.part.isin(["rule", "lw", "filter"])][["part", "item", "value", "holds", "p"]], {"value": "{:+.3f}", "p": "{:.3f}"}))
d = parquet("exp35_daily")
d = d[d.timing == "b"].assign(net=lambda x: x.gross - cfg.PAIRSML_COST_MAIN / 1e4 * x.turnover)
cumulative({VARIANT[v]: d[d.variant == v].set_index("date").net for v in ("base", "coint", "learned", "both", "random")},
           f"exp35: net of {cfg.PAIRSML_COST_MAIN:g} bp per side, timing (b), committed capital")
''')
points("""
- Variant 7 has a net Sharpe of [[PairsmlBothNextTwo]], only [[PairsmlRuleDiff]] above Engle-Granger
  ([[PairsmlCointNextTwo]]). The rule fails.
- The learned filter barely tells good openings from bad ones: AUC [[PairsmlAucLgbm]].
- It raises the Sharpe mostly by skipping [[PairsmlRejectedLgbm]]% of the openings.
""")
md("""
*Reading the figure.* The learned filter (variant 5) enters about half of the openings. It skips [[PairsmlRejectedLgbm]]% of them
and makes [[PairsmlLearnedNextTrades]] trades, against [[PairsmlBaseNextTrades]] for the base. Its volatility is therefore lower,
[[PairsmlLearnedNextSigma]]% a year against [[PairsmlBaseNextSigma]]%. Its gross return is lower too ([[PairsmlLearnedNextGrossMu]]%
a year against [[PairsmlBaseNextGrossMu]]%), and its net return is about the same ([[PairsmlLearnedNextMu]]% against
[[PairsmlBaseNextMu]]%). So its Sharpe is higher, [[PairsmlLearnedNextTwo]] against [[PairsmlBaseNextTwo]], while its cumulative
net curve stays close to the base's. That curve lies below those of the Engle-Granger filter and of variant 7.
""")
md("""
**Comment.** The rule is not met. Variant 7 has a net Sharpe of [[PairsmlBothNextTwo]], above [[cfg:PAIRSML_MIN_SHARPE]], but
only [[PairsmlRuleDiff]] above the best simple filter, Engle-Granger at [[PairsmlCointNextTwo]]. The Ledoit-Wolf p-value is
[[PairsmlLwBestP]] against Engle-Granger and [[PairsmlLwRandomP]] against random pairs. The base rule nets
[[PairsmlBaseNextTwo]], and it does better before the split year than after ([[PairsmlBaseNextTwoPre]] against
[[PairsmlBaseNextTwoPost]]). The learned filter barely separates the outcome. Its AUC is [[PairsmlAucLgbm]], and it raises the
share of profitable trades by only [[PairsmlLearnedGain]] points. Even so, the Sharpe goes from [[PairsmlBaseNextTwo]] to [[PairsmlLearnedNextTwo]]. The filter gets
there by skipping [[PairsmlRejectedLgbm]]% of the openings, which add variance with little mean. The leg weights do not help
([[PairsmlWeightsNextTwo]]), and the market leg takes [[PairsmlWeightsMarket]]% of the pair's capital. Borrowing fees matter more
than trading costs. With the higher of the two annual fees tested ([[cfg:PAIRSML_BORROW@item:1@pct]]% a year, `PAIRSML_BORROW` in config.py) the base goes to
[[PairsmlBaseNextBorrowhigh]]. One limit is that the stocks are current index members, survivors, which favours convergence.
Another is that the prices are without dividends.
""")

section("exp36")
md("""
## 3.7 exp36: exp35's design on European stocks, and the two markets combined

**Question.** In the US the learned filter had an edge over the simple filters. Does it come back on a market never used for
pairs or residuals, and what does the combination of the two markets say?
**Design.** exp35's code and parameters, unchanged, on the Euro Stoxx 50 and Euro Stoxx sector sheets merged
([[PairseuColumns]] columns, [[PairseuSeries]] stocks). Days with at least [[cfg:PAIRSEU_HOLIDAY]] of zero returns are dropped
([[PairseuHolidays]] days). There are two more variants. Variant 9 is a simple volatility filter, counted among the simple
filters: it enters if the [[cfg:PAIRSML_VOL_DAYS]]-day volatility of the equally weighted portfolio is above its median of the
previous [[cfg:PAIRSEU_VOL_DAYS]] days. Variant 10 is the US LightGBM applied without retraining (transfer). The main measure D
is the net Sharpe of variant 5 minus the best of 2, 3, 4 and 9, with a Ledoit-Wolf interval. The same D is recomputed on the US
with variant 9, and the two are combined with inverse-variance weights. The evaluation runs from [[PairseuEvalStart]] to
[[PairseuEvalEnd]].

**Rule, fixed before the results.** exp35's rule applies in Europe, with variant 9 among the simple filters: variant 7 must
net at least [[cfg:PAIRSML_MIN_SHARPE]] and at least [[cfg:PAIRSML_MARGIN]] more than the best of variants 1-4 and 9. D, its
interval and the combined estimate were fixed before the results too, as measures without a threshold.
""")
code('''
show_code("exp36_pairs_europe", ["holidays_mask", "transfer", "combine"])
''')
code('''
S6 = csv("exp36_summary")
eu = S6[S6.market == "eu"]
order6 = ["base", "crossings", "correlation", "coint", "learned", "weights", "both", "random", "volatility", "transfer", "logit"]
say(f"Europe. Sharpe on committed capital; net at {cfg.PAIRSML_COST_MAIN:g} bp per side; trade statistics in timing (b).")
display(table(variant_table(eu, order6), {c: "{:+.2f}" for c in ("(a) gross", "(a) net", "(b) gross", "(b) net", "(b) net, invested")}
              | {"days held": "{:.1f}", "not converged %": "{:.1f}", "profitable %": "{:.1f}", "break-even bp": "{:.1f}"}))
R6 = csv("exp36_rules")
display(table(R6[R6.part.isin(["d", "combined"])][["part", "item", "value", "se", "low", "high", "p", "sharpe_target", "sharpe_best", "weight_eu"]],
              {c: "{:+.3f}" for c in ("value", "low", "high", "sharpe_target", "sharpe_best")} | {"se": "{:.3f}", "p": "{:.3f}", "weight_eu": "{:.2f}"},
              caption="D and the combined estimate"))
display(table(R6[~R6.part.isin(["d", "combined", "prediction", "check"])][["part", "item", "value", "holds"]], {"value": "{:+.3f}"}))
d = parquet("exp36_daily")
d = d[(d.timing == "b") & (d.market == "eu")].assign(net=lambda x: x.gross - cfg.PAIRSML_COST_MAIN / 1e4 * x.turnover)
cumulative({VARIANT[v]: d[d.variant == v].set_index("date").net for v in ("base", "coint", "learned", "volatility", "transfer")},
           f"exp36, Europe: net of {cfg.PAIRSML_COST_MAIN:g} bp per side, timing (b), committed capital")
''')
points("""
- In Europe the learned filter is not ahead of the simple ones: D = [[PairseuD]] (p = [[PairseuDP]]).
- In the US a one-line volatility filter does almost as well as the learned one: [[PairseuUsVolatility]] against
  [[PairsmlLearnedNextTwo]].
- The two markets together: D = [[PairseuCombined]] (p = [[PairseuCombinedP]]).
""")
md("""
**Comment.** In Europe D is [[PairseuD]] against the best simple filter, Engle-Granger: variant 5 nets [[PairseuLearnedNextTwo]]
and Engle-Granger [[PairseuCointNextTwo]]. The standard error of D is [[PairseuDSe]], its 95% interval runs from [[PairseuDLow]]
to [[PairseuDHigh]], and p = [[PairseuDP]]. Recomputed on the US with the volatility filter added, D shrinks to [[PairseuDus]];
the best simple filter there is now the volatility filter. The surprise is how well this one-line filter does in the US. It
reaches [[PairseuUsVolatility]], against [[PairsmlLearnedNextTwo]] for the learned filter, so exp35's edge was mostly volatility
timing. In Europe the same filter does not work ([[PairseuVolatilityNextTwo]]). Combined, the two markets give a D of
[[PairseuCombined]] (standard error [[PairseuCombinedSe]], p = [[PairseuCombinedP]]). The European base nets
[[PairseuBaseNextTwo]], and exp35's full rule is not met in Europe either. The US filter,
transferred without any European label, nets [[PairseuTransferNextTwo]], close to the [[PairseuLearnedNextTwo]] of the filter
trained locally. The limits are those of exp35, plus a smaller universe ([[PairseuStocksMedian]] stocks per cohort in median).
""")
