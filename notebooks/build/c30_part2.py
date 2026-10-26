section("part2")
md("""
<a id="part2"></a>

# Part II: amortised search, residual statistical arbitrage, pairs

Part I closed on a negative result for selecting sparse baskets on stocks. Part II tried three directions, each preregistered:
learning to imitate the support search itself (exp30), statistical arbitrage on factor residuals with learned models,
including a replication of Guijarro-Ordonez, Pelger and Zanotti (exp32-exp34), and Gatev's pairs trading with a learned filter on
the openings, on US and European stocks (exp35-exp36). In exp32-exp36 the stocks are traded on trading days only (holidays dropped)
and the measure is a net Sharpe ratio after explicit costs per side. exp38-exp40 then go back to the support search of exp30, with
a learned filter or pre-selection inside the search, exp41 learns a covariance estimator, and two post hoc analyses close the
chapter; these use all the weekdays of the file, as Part I (section 4).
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
## 3.1 exp30: learned pre-selection, an amortised support search (preregistered)

**Question.** Instead of predicting out-of-sample behaviour, can a model imitate the in-sample *search*: score every asset,
keep the best [[cfg:AMORT_KEEP]] and search exactly among them?
**Design.** A LightGBM ranker on node features of the universe, trained on universes of [[NAssets]] assets where every support
is enumerated. Three objectives, minimised in sample: global minimum variance (gmv), the smallest eigenvalue of $\\Gamma_0$
(spread), and $\\nu$. Test A: windows with [[cfg:AMORT_A_N]] assets, every support enumerated (recall of the best support,
regret). Test B: all the S&P 500 assets, against greedy and simulated annealing with fixed budgets. A stopping rule per
objective, written before the results (printed below): a minimum recall in test A, beating a short simulated annealing in most
windows of test B, and a regret not worse than the best classical pre-selection.
""")
code('''
show_prereg("exp30", "Stopping rule", "Predictions")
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
md("""
**Comment.** No objective passes the stopping rule, neither gmv nor the spread nor $\\nu$, so this line of work stopped as
preregistered. On gmv the learned pre-selection keeps the best
support in [[AmortAGmvLearnedRecallthirty]]% of the windows of test A (the classical pre-selection [[AmortAGmvClassicalRecallthirty]]%),
but at full scale it beats a short simulated annealing in only [[AmortBGmvLearnedBeatssanine]]% of the windows; on spread the
recall is [[AmortASpreadLearnedRecallthirty]]%; on $\\nu$ [[AmortANuLearnedRecallthirty]]%. The search is not the bottleneck: on gmv
the in-sample objective predicts the realised variance (Spearman [[AmortAGmvSpearman]]), on $\\nu$ it does not ([[AmortANuSpearman]]).
""")

section("exp31")
md("""
## 3.2 exp31: not run

exp31 was to be a surrogate of the selection test of exp27 (learning the null distribution of the minimum of $\\nu$). It was not
run, for two reasons recorded in the repository before any computation: the exact test of exp27 with random signs is already cheap
enough per step that a surrogate has no time to save (and at large $N$ the test can use simulated annealing inside the replicas);
and the cache of exp27 keeps only the p-value, the decision and two summaries of the replica minima per step, not the minima of
the single replicas that would be the target. The note, as committed (in Italian):
""")
code('''
print(git("log", "--diff-filter=A", "--format=%h %ad", "--date=short", "--", "results/exp31_not_run.md"))
print((cfg.RESULTS / "exp31_not_run.md").read_text(encoding="utf-8"))
''')

section("exp32")
md("""
## 3.3 exp32: residual statistical arbitrage with learning to rank (preregistered)

**Question.** Does a learning-to-rank model on factor residuals beat the two classical residual rules, the Ornstein-Uhlenbeck
s-score of Avellaneda and Lee (2010) and the short-term residual reversal of Blitz et al. (2013), after costs, on the same days and
with the same execution?
**Design.** The [[ResidStocks]] complete S&P 500 series, holidays dropped. Every day, on the [[cfg:RESID_WINDOW]] returns up to $t$:
PCA with [[cfg:RESID_FACTORS]] eigenportfolios, OLS of every stock on the factor returns, residuals. Signal at the close of $t$,
trade at the close of $t+1$, each position hedged with the eigenportfolios, costs on the notional netted per stock. Strategies:
OU s-score; reversal over [[cfg:RESID_REV_DAYS]] days (long the [[ResidSide]] lowest, short the highest); LightGBM LambdaRank on
residual features (cumulative residuals, OU parameters, reversals, volatility, loadings), label = quintile of the residual return over the next days, growing window with an embargo. Comparison from
[[ResidStart]] to [[ResidEnd]]; stopping rule: the model's net Sharpe at [[cfg:RESID_COST_MAIN]] bp above the better of OU and
reversal-5 by [[cfg:RESID_STOP_MARGIN]], and above [[cfg:RESID_STOP_MIN]].
""")
code('''
show_prereg("exp32", "Stopping rule", "Predictions")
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
display(table(r[r.part.isin(["lw", "stop", "prediction"])][["part", "strategy", "diff", "p", "value", "threshold", "holds"]],
              {"diff": "{:+.2f}", "p": "{:.3f}", "value": "{:+.3f}", "threshold": "{:.2f}"}, caption="Tests, stopping rule, predictions"))
d = parquet("exp32_daily").assign(net=lambda x: x.gross - cfg.RESID_COST_MAIN / 1e4 * x.traded)
STRAT32 = {"ltr": "learning to rank", "ou": "OU s-score", "rev5": "reversal 5 days", "rev20": "reversal 20 days"}
cumulative({STRAT32.get(k, k): g.set_index("date").net for k, g in d.groupby("strategy")},
           f"exp32: net of {cfg.RESID_COST_MAIN:g} bp per side")
''')
md("""
**Comment.** Every strategy is negative after costs: at [[cfg:RESID_COST_MAIN]] bp the learned ranker has a net Sharpe of
[[ResidLtrFiveSharpe]], OU [[ResidOuFiveSharpe]], reversal over 5 days [[ResidRevfiveFiveSharpe]] and over 20 days
[[ResidRevtwentyFiveSharpe]]. Gross, the ranker reaches [[ResidLtrGrossSharpe]], like OU ([[ResidOuGrossSharpe]]) and reversal-20
([[ResidRevtwentyGrossSharpe]]). Net of [[cfg:RESID_COST_MAIN]] bp it beats OU and reversal-5 significantly (against OU,
[[ResidLtrFiveSharpe]] against [[ResidOuFiveSharpe]]: Ledoit-Wolf difference [[ResidLtrVsOuDiff]], p [[ResidLtrVsOuP]]), but only
because those trade more ([[ResidOuTurnover]] against [[ResidLtrTurnover]] a day); against reversal-20, [[ResidRevtwentyFiveSharpe]],
the difference is [[ResidLtrVsRevtwentyDiff]]. The stopping rule fails; the pilot did not justify a
learned ranker as the second part.
""")

section("exp33")
md("""
## 3.4 exp33: replication of Guijarro-Ordonez, Pelger and Zanotti, stage 1 (preregistered)

**Question.** Under the paper's conditions (PCA residuals with [[cfg:REPL_FACTORS]] factors, its three models, a Sharpe objective,
no costs, weights decided at $t-1$ for the return of $t$), on our data up to [[ReplEnd]], do we find the ordering
CNN+Transformer > Fourier+FFN > OU+threshold, and how much survives one more day of delay?
**Design.** The [[ReplStocks]] complete series, excess returns; out-of-sample residuals from a [[cfg:REPL_CORR_DAYS]]-day correlation
PCA and [[cfg:REPL_BETA_DAYS]]-day loadings; input = cumulative residuals of the last [[cfg:REPL_LOOKBACK]] days. Networks trained
to maximise the Sharpe ratio on a rolling window of [[cfg:REPL_TRAIN_DAYS]] days, refitted every [[cfg:REPL_REFIT]] days
([[ReplRefits]] refits), [[cfg:REPL_SEEDS]] seeds. Out of sample [[ReplStart]] to [[ReplEnd]]. Timing (a) as the paper; (b) the same
weights on the next day's return. Rules: R1 CNN - OU >= [[cfg:REPL_R1_MARGIN]] in timing (a); R2: R1 and CNN >= [[cfg:REPL_R2_MIN]]
in timing (b).
""")
code('''
show_prereg("exp33", "Rules", "Predictions")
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
display(table(csv("exp33_rules"), {"value": "{:+.3f}", "diff": "{:+.2f}", "se": "{:.2f}", "p": "{:.4f}"}))
d = parquet("exp33_daily")
dd = d.groupby(["date", "model", "timing"]).ret.mean().reset_index()
g33 = {k: g.set_index("date").ret for k, g in dd.groupby(["model", "timing"])}
cumulative({f"{MODELS33[m]}, timing {'(a)' if tm == 'paper' else '(b)'}": g33[(m, tm)] for m in ("cnn", "ou") for tm in ("paper", "delay")},
           "exp33: gross excess returns, timings (a) and (b); networks: mean over seeds",
           ylabel="cumulative gross excess return\\n(sum of daily returns)")
''')
md("""
**Comment.** The ordering is replicated: in timing (a) CNN+Transformer has a gross Sharpe of [[ReplCnnPaperSharpe]] (paper
[[ReplPaperCnnSharpe]]), Fourier+FFN [[ReplFourierPaperSharpe]] (paper [[ReplPaperFourierSharpe]]), OU [[ReplOuPaperSharpe]] (paper
[[ReplPaperOuSharpe]]); R1 holds (difference [[ReplROneDiff]]). One more day of delay removes [[ReplCnnDelayCut]]% of the CNN's mean
return: Sharpe [[ReplCnnDelaySharpe]], below the bar of R2, so R2 fails; OU falls to [[ReplOuDelaySharpe]]. The CNN
turns over [[ReplCnnTurnover]] of the book a day, so its break-even cost is [[ReplCnnPaperBreakeven]] bp per side in timing (a) and
[[ReplCnnDelayBreakeven]] in timing (b). Stage 2 (the later years) was conditional on R2 and was not run; exp34 is a different, new
experiment.

**Two averages of the three seeds.** Every difference of Sharpe ratios in this notebook is quoted with the levels of the same
average. The preregistered rules (exp33's R1 and R2, exp34's rule) use the mean of the three seeds' Sharpe ratios: in timing (a)
[[ReplCnnPaperSharpe]], against [[ReplOuPaperSharpe]] for OU, the difference [[ReplROneDiff]] of R1. The Ledoit-Wolf tests (exp33b,
exp34, post hoc A1) need one series of daily returns, and use the seed-averaged portfolio: the three seeds side by side with a third
of the capital each, whose daily return is the mean of the three (gross, the same as averaging their weights; net of costs, each
seed pays its own trades). Its Sharpe ratio is higher than the mean of the seeds' ([[PosthocAoneReplPaperGrossMeanSharpe]] in timing
(a), against the same [[ReplOuPaperSharpe]] for OU: [[PosthocAoneReplPaperGrossMeanDiff]]), because averaging the seeds diversifies
their errors.
""")

section("exp33b")
md("""
### exp33b: addendum to exp33 (descriptive, decided after its results)

**Question.** How do simple rules do on the same residuals, what do costs do, and why is our amplitude smaller than the paper's?
It changes neither R1 nor R2; no data after [[ReplEnd]].
**Design.** Residual reversal over 5 and 20 days on exp33's residuals with the same stock weights; Ledoit-Wolf HAC between the CNN
and the better rule per timing; cost curve at [[cfg:REPL_COSTS_BP]] bp per side; scale diagnostics; correlations of the daily P&L.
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
md("""
**Comment.** A one-line rule, reversal over 20 days, has a Sharpe of [[ReplRevtwentyPaperSharpe]] in timing (a) and
[[ReplRevtwentyDelaySharpe]] in timing (b). The seed-averaged CNN portfolio beats it clearly in timing (a)
([[csv:exp33b_lw|timing=paper,cnn=mean|sharpe_cnn@r2]] against [[ReplRevtwentyPaperSharpe]]: Ledoit-Wolf difference
[[ReplLwRulePaperMeanDiff]], p [[ReplLwRulePaperMeanP]]) but not in timing (b)
([[csv:exp33b_lw|timing=delay,cnn=mean|sharpe_cnn@r2]] against [[ReplRevtwentyDelaySharpe]]: [[ReplLwRuleDelayMeanDiff]],
p = [[ReplLwRuleDelayMeanP]]). With costs the advantage vanishes: at [[cfg:COST_RULE_BP]] bp per side the CNN's net Sharpe in timing (a) is about
[[ReplCostCnnPaperTwoApprox]]. The networks' daily P&L correlates with OU only at
[[ReplCorrCnnOu]].
""")

section("exp34")
md("""
## 3.5 exp34: the CNN+Transformer trained with costs, one verification on later years (preregistered, two amendments)

**Question.** Decided after exp33's R2 failed: trained with costs in the objective, does the network keep a margin after costs
on years never used by this line, against simple rules with a no-trade band?
**Design.** exp33's residuals, inputs, hyperparameters, refits and seeds, now up to [[CostTestEnd]]. Objective: the Sharpe of
$r_t - c\\,\\lVert w_t - w_{t-1} \\rVert_1 - s\\,\\lVert \\min(w_t, 0) \\rVert_1$ (the form of the paper, with [[cfg:COST_TC]] per
unit of turnover). Amendments 1-2 (before any result after 2016): the previous allocation as an input of the allocation layer,
trained exactly and sequentially, and smoothing of the traded weights, $w_t = (1-\\lambda) w_{t-1} + \\lambda \\hat w_t$ with
$\\lambda$ chosen on exp33's test years ([[CostCnnwithLambda]]). References: the CNN without costs, residual reversal over 20 and 5 days and
OU, each with a no-trade band chosen on the same years. Test [[CostTestStart]] to [[CostTestEnd]] ([[CostTestDays]] days). Rule
(timing a, [[cfg:COST_RULE_BP]] bp): net Sharpe >= [[cfg:COST_MIN_SHARPE]] and >= best banded rule + [[cfg:COST_MARGIN]].
""")
code('''
show_prereg("exp34", "Rule", "Predictions")
print(git("log", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", "--", "results/exp34_preregistration.md"))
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
display(table(csv("exp34_rules"), {"value": "{:+.3f}", "p": "{:.3f}"}))
d = parquet("exp34_daily").assign(net=lambda x: x.gross - cfg.COST_RULE_BP / 1e4 * x.turnover)
d = d[d.timing == "paper"].groupby(["date", "config"]).net.mean().reset_index()
cumulative({names[k]: g.set_index("date").net for k, g in d.groupby("config") if k != "cnn"},
           f"exp34: net of {cfg.COST_RULE_BP:g} bp per side, timing (a); networks: mean over seeds")
''')
md("""
**Comment.** The rule is not met. The CNN with costs has a net Sharpe of [[CostCnnwithPaperTwo]] at
[[cfg:COST_RULE_BP]] bp in timing (a) (the mean of the seeds' Sharpe ratios, the rule's statistic), just below the bar, against
[[CostRevtwentyPaperTwo]] for the best banded rule (reversal): a difference of
[[csv:exp34_rules|part=rule,item=cnncost_minus_rev20_ge_0.3|value@r2]], short of the required [[cfg:COST_MARGIN]]. The seed-averaged
portfolio has a net Sharpe of [[PosthocAoneCostPaperNetMeanSharpe]] against the same [[CostRevtwentyPaperTwo]]: Ledoit-Wolf
difference [[CostLwMeanDiff]] (p = [[CostLwMeanP]]). Training with costs works as
intended on turnover ([[CostCnnwithTurnover]] a day against [[CostCnnwithoutTurnover]] without costs), and the gross did not fall
(the preregistered "gross cut" is [[CostGrossCut]]%); without costs the CNN has a gross Sharpe of [[CostCnnwithoutPaperZero]] and a
net of [[CostCnnwithoutPaperTwo]] at [[cfg:COST_RULE_BP]] bp. With the paper's short cost the net falls to [[CostCnnwithPaperTwoshort]].
""")

section("exp35")
md("""
## 3.6 exp35: pairs trading with a learned filter on the openings (preregistered)

**Question.** Does a filter learned on the openings of Gatev's rule (meta-labeling: act or pass on each opening), with leg weights
from each stock's distance from the market, make the distance method profitable after costs, against the simple pair filters
of the literature?
**Design.** All [[PairsmlSeries]] S&P 500 series, holidays dropped; one cohort a month: formation over [[cfg:PAIRSML_FORM_MONTHS]]
months, trading over the next [[cfg:PAIRSML_TRADE_MONTHS]]; the [[cfg:PAIRSML_TOP]] pairs with the smallest distance; open at
[[cfg:PAIRSML_OPEN_SD]] formation standard deviations, close at the crossing or at the end; timing (b), execution at the next
close, is primary; [[cfg:PAIRSML_COST_MAIN]] bp per side. Variants: 1 base; 2-4 a simple filter (crossings, correlation,
Engle-Granger); 5 LightGBM filter (three-barrier label, monthly walk-forward with an embargo); 6 leg weights from the [[cfg:PAIRSML_RESID_DAYS]]-day
factor residuals, hedged with the market; 7 = 5 + 6 (primary); 8 random pairs. Evaluation from [[PairsmlEvalStart]] to
[[PairsmlEvalEnd]]. Rule: variant 7 net >= [[cfg:PAIRSML_MIN_SHARPE]] and >= best of 1-4 + [[cfg:PAIRSML_MARGIN]].
""")
code('''
show_prereg("exp35", "Rule", "Predictions")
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
display(table(csv("exp35_rules")[["part", "item", "value", "holds", "p"]], {"value": "{:+.3f}", "p": "{:.3f}"}))
d = parquet("exp35_daily")
d = d[d.timing == "b"].assign(net=lambda x: x.gross - cfg.PAIRSML_COST_MAIN / 1e4 * x.turnover)
cumulative({VARIANT[v]: d[d.variant == v].set_index("date").net for v in ("base", "coint", "learned", "both", "random")},
           f"exp35: net of {cfg.PAIRSML_COST_MAIN:g} bp per side, timing (b), committed capital")
''')
md("""
*Reading the figure.* The learned filter (variant 5) enters about half of the openings: it skips [[PairsmlRejectedLgbm]]% of them,
[[PairsmlLearnedNextTrades]] trades against [[PairsmlBaseNextTrades]] for the base. Its volatility is therefore lower
([[PairsmlLearnedNextSigma]]% a year against [[PairsmlBaseNextSigma]]%), and so its Sharpe is higher ([[PairsmlLearnedNextTwo]]
against [[PairsmlBaseNextTwo]]) with a lower gross return ([[PairsmlLearnedNextGrossMu]]% a year against
[[PairsmlBaseNextGrossMu]]%) and a net return of about the same size ([[PairsmlLearnedNextMu]]% against [[PairsmlBaseNextMu]]%):
its cumulative net curve stays close to the base's, below those of the Engle-Granger filter and of variant 7.
""")
md("""
**Comment.** The rule is not met: variant 7 has a net Sharpe of [[PairsmlBothNextTwo]], above
[[cfg:PAIRSML_MIN_SHARPE]], but only [[PairsmlRuleDiff]] above the best simple filter (Engle-Granger,
[[PairsmlCointNextTwo]]); Ledoit-Wolf p = [[PairsmlLwBestP]] against it and [[PairsmlLwRandomP]] against random pairs. The base
rule nets [[PairsmlBaseNextTwo]] (inside the predicted range), better before the split year than after
([[PairsmlBaseNextTwoPre]] against [[PairsmlBaseNextTwoPost]], as predicted). The learned filter barely separates the outcome (AUC
[[PairsmlAucLgbm]], just below the predicted range) and raises the share of profitable trades by only [[PairsmlLearnedGain]] points
(below the predicted range), yet it raises the Sharpe from [[PairsmlBaseNextTwo]] to [[PairsmlLearnedNextTwo]]: it skips
[[PairsmlRejectedLgbm]]% of the openings, which add variance with little mean. The leg weights do not help ([[PairsmlWeightsNextTwo]]),
and the market leg weighs [[PairsmlWeightsMarket]]% of the pair's capital. Borrowing fees matter more than trading costs: with the higher
of the two annual fees tested (`PAIRSML_BORROW` = `[[cfg:PAIRSML_BORROW]]`) the base goes to [[PairsmlBaseNextBorrowhigh]]. Limits: current index members (survivors, which favours convergence), prices
without dividends.
""")

section("exp36")
md("""
## 3.7 exp36: exp35's design on European stocks, and the two markets combined (preregistered)

**Question.** Does the edge of the learned filter over the simple filters found in the US come back on a market never used for
pairs or residuals, and what does the combination of the two markets say?
**Design.** exp35's code and parameters unchanged, on the Euro Stoxx 50 and the Euro Stoxx sector sheets merged
([[PairseuColumns]] columns, [[PairseuSeries]] stocks), days with at least [[cfg:PAIRSEU_HOLIDAY]] of zero returns dropped
([[PairseuHolidays]] days). Two more variants: 9, a simple volatility filter (enter if the [[cfg:PAIRSML_VOL_DAYS]]-day volatility of the equally
weighted portfolio is above its median of the previous [[cfg:PAIRSEU_VOL_DAYS]] days), among the simple filters; 10, the US
LightGBM applied without retraining (transfer). Main measure D: net Sharpe of variant 5 minus the best of 2, 3, 4, 9, with a
Ledoit-Wolf interval; the same D recomputed on the US with variant 9; the two combined with inverse-variance weights. Evaluation
from [[PairseuEvalStart]] to [[PairseuEvalEnd]].
""")
code('''
show_prereg("exp36", "Measures and rule", "Predictions")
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
display(table(R6[~R6.part.isin(["d", "combined"])][["part", "item", "value", "holds"]], {"value": "{:+.3f}"}))
d = parquet("exp36_daily")
d = d[(d.timing == "b") & (d.market == "eu")].assign(net=lambda x: x.gross - cfg.PAIRSML_COST_MAIN / 1e4 * x.turnover)
cumulative({VARIANT[v]: d[d.variant == v].set_index("date").net for v in ("base", "coint", "learned", "volatility", "transfer")},
           f"exp36, Europe: net of {cfg.PAIRSML_COST_MAIN:g} bp per side, timing (b), committed capital")
''')
md("""
**Comment.** In Europe D is [[PairseuD]] (standard error [[PairseuDSe]], 95% interval [[PairseuDLow]] to [[PairseuDHigh]],
p = [[PairseuDP]]) against the best simple filter (Engle-Granger): variant 5 nets [[PairseuLearnedNextTwo]], the simple filter
[[PairseuCointNextTwo]]. Recomputed on the US with the volatility filter added, D
shrinks to [[PairseuDus]] (best simple filter: the volatility filter); combined, [[PairseuCombined]] (standard error
[[PairseuCombinedSe]], p = [[PairseuCombinedP]]). The surprise is in the US: the one-line volatility filter reaches
[[PairseuUsVolatility]] against [[PairsmlLearnedNextTwo]] for the learned filter, so exp35's edge was mostly volatility timing; in
Europe the same filter does not work ([[PairseuVolatilityNextTwo]]). The European base nets [[PairseuBaseNextTwo]] (just outside
the predicted range); exp35's full rule is not met in Europe either; the US filter transferred without any European label
nets [[PairseuTransferNextTwo]], close to the locally trained [[PairseuLearnedNextTwo]]. Limits as exp35, and a smaller universe
([[PairseuStocksMedian]] stocks per cohort in median).
""")
