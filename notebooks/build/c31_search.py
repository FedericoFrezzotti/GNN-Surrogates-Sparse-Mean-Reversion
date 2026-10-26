section("exp38")
md("""
<a id="exp38"></a>

## 3.8 exp38: surrogate-guided support search at the same budget of exact evaluations (milestone M4, preregistered)

**Question.** Milestone M4 of the approved plan, as the supervisor wrote it: "the GNN surrogate as a filter inside the
metaheuristics (greedy, simulated annealing) ... compared at the same budget of evaluations: direct search, SA+ELM, LightGBM
and GNN-guided search". I took the efficiency of the search as the primary criterion, as in the supervisor's two papers.
Racz-Fogarasi 2024 measure computing time and the objective reached; van Zyl et al. count the evaluations needed to reach the
known optimum. The second criterion is the value of the graph over LightGBM. Out of sample and trading are descriptive only.
**Design.** I used the [[DataSeriesComplete]] complete S&P 500 series on exp30's windows. The decision day is
$t_s = T_{in} + (s-1) T_{out}$. The estimate uses the [[cfg:T_IN]] days before it, the out-of-sample measure the
[[cfg:T_OUT]] days after. Models and configurations are chosen on the training steps, steps [[cfg:AMORT_TRAIN_STEPS@item:0]] to [[cfg:AMORT_TRAIN_STEPS@item:1]].
Within them, the models are fitted on the earlier steps and validated on steps [[mod:exp38_guided_search.VAL_STEPS@list]].
Then there is one test run on steps [[cfg:AMORT_TEST_STEPS@item:0]] to [[cfg:AMORT_TEST_STEPS@item:1]], with [[mod:exp38_guided_search.SEEDS_TEST]] seeds.
Two objectives are minimised in sample on supports of $K$ = [[mod:exp38_guided_search.K_MAIN]] assets. One is the local
$\\nu$, from a VAR(1) of the $K$ assets only. The other is the spread, the smallest eigenvalue of $\\Gamma_0[S, S]$. The unit
of cost is one exact evaluation of the objective, and the budgets are [[mod:exp38_guided_search.BUDGETS@list]].
Every method runs on the same skeleton: greedy additions, then simulated annealing with swaps (Fogarasi-Levendovszky),
Ben-Ameur's initial temperature and geometric cooling. A filter scores $m$ proposed moves, and only the best one is evaluated
exactly. The analytical filter scores a move by the optimum in the subspace of the current portfolio and the asset in.
LightGBM works on features of the move and is trained on records of moves from the training windows. GraphSAGE uses node
embeddings of the window's correlation graph; GCN and GAT are secondary. The other methods are random supports, SA from
random, greedy + SA, SA+ELM (exp24), a warm start from the previous window, and exp30's learned pre-selection.
The best known $f^*$ is the minimum over every run of every method and a long SA. The normalised regret is
$r = (f - f^*)/(f_{med} - f^*)$, where $f_{med}$ is the median of [[mod:exp38_guided_search.MEDIAN_RANDOM@thousands]] random supports.
So 0 is the best known and 1 a typical random support. A run "hits" when $r \\le$ [[mod:exp38_guided_search.HIT]].
**Rules.** S1 is about efficiency. A learned filter must reach the hit in at most half the evaluations of the classical
competitor chosen on validation. It must also be faster in enough windows for a sign test at Holm p <= 0.05. S2 is about the
graph:
GraphSAGE's regret at the smallest budget must be below LightGBM's (Wilcoxon, Holm on the two objectives). S3 is about real
time: S1 must hold in seconds too, preparation and inference included.
""")
code('''
show_prereg("exp38", "Success rules", "Predictions")
show_code("exp38_guided_search", ["guided_search.evaluate", "guided_search.estimates", "guided_search.LGBMFilter",
                                  "guided_search.GNNFilter", "guided_search.anneal"])
''')
code('''
# Part II tables (exp38-exp41, post hoc): methods, objectives and configurations in words, readable column names, counts as
# integers. part2() renames and formats; fmt is keyed by the original column names.
OBJ = {"nu": "ν", "spread": "spread"}
NAMES2 = {"random": "random", "sa_random": "SA from random", "greedy_sa": "greedy + SA", "sa_elm": "SA+ELM", "warm": "warm start",
          "filter_an": "analytical filter", "filter_lgbm": "LightGBM filter", "filter_sage": "GraphSAGE filter",
          "presel": "learned pre-selection", "filter_gcn": "GCN filter", "filter_gat": "GAT filter",
          "filter_perm": "GraphSAGE, permuted gains (control)", "analytic": "analytical filter",
          "analytic_d2": "analytical filter (2-dim)", "analytic_d3": "analytical filter (3-dim)", "lgbm": "LightGBM filter",
          "sage": "GraphSAGE filter", "gcn": "GCN filter", "gat": "GAT filter", "perm": "GraphSAGE, permuted gains (control)",
          "presel_sage": "GraphSAGE pre-selection", "presel_corr": "correlation pre-selection", "presel_lw": "Ledoit-Wolf pre-selection",
          "presel_pair": "best-companion pre-selection", "presel_random": "random pre-selection"}
COLS2 = {"obj": "objective", "cfg": "configuration", "cfg_1000": "configuration at 1,000", "cfg_16000": "configuration at 16,000",
         "method": "method", "model": "model", "classical": "classical method", "budget": "budget", "median_diff": "median difference",
         "mean_diff": "mean difference", "sage_better": "windows GraphSAGE lower", "lgbm_better": "windows LightGBM lower",
         "p": "p", "p_holm": "Holm p", "evals_model": "evaluations to the hit, model",
         "evals_classical": "evaluations to the hit, classical", "ratio": "ratio", "faster": "windows faster", "slower": "windows slower",
         "passes": "passes", "better": "GraphSAGE better (Holm)", "worse": "GraphSAGE worse (Holm)",
         "seconds_model": "seconds to the hit, model", "seconds_classical": "seconds to the hit, classical", "holds": "holds",
         "regret_diff_vs3": "regret minus greedy + SA", "p_regret": "p (regret)", "faster_vs3": "windows faster than greedy + SA",
         "slower_vs3": "windows slower than greedy + SA", "p_evals": "p (evaluations)", "regret_diff_vs_sage": "regret minus GraphSAGE",
         "p_vs_sage": "p (against GraphSAGE)", "back_to_3": "back to greedy + SA's level",
         "records_evals": "evaluations of the training records", "saving_per_date": "evaluations saved per window",
         "payback_dates": "windows to repay", "spearman": "Spearman", "sharpe": "net Sharpe", "dsr": "DSR",
         "max_drawdown": "maximum drawdown", "turnover_year": "turnover a year", "analytic": "analytical filter",
         "lgbm": "LightGBM filter", "sage": "GraphSAGE filter", "sage_cfg": "configuration, GraphSAGE",
         "lgbm_cfg": "configuration, LightGBM", "presel": "learned pre-selection", "classical_regret": "regret, classical method",
         "presel_better": "windows pre-selection lower", "classical_better": "windows classical lower",
         "beats": "pre-selection better (Holm)", "loses": "classical better (Holm)", "outcome": "outcome", "name": "item"}
CFG_COLS = ("cfg", "cfg_1000", "cfg_16000", "sage_cfg", "lgbm_cfg", "an_cfg", "configuration")
VALUE_COLS = ("method", "model", "classical", "learned", "a", "b", "set", "kind")


def cfg_label(s):
    """A configuration id in words: m4_phi0.01 -> m = 4, φ = 0.01; keep120_phi0.1 -> P = 120, φ = 0.1; W250_h5 -> W = 250,
    h = 5; steps4000 -> 4,000 steps; hl21 -> half-life 21. Anything else is returned as it is."""
    if not isinstance(s, str):
        return s
    words = {"m": "m = {}", "keep": "P = {}", "P": "P = {}", "phi": "φ = {}", "chi": "χ0 = {}", "W": "W = {}", "h": "h = {}",
             "hl": "half-life {}", "steps": "{} steps"}
    out = []
    for tok in s.split("_"):
        m = re.fullmatch(r"(hl|h|m|keep|P|phi|chi|W|steps)(\\d+(?:\\.\\d+)?)", tok)
        if not m:
            return s
        v = float(m.group(2))
        out.append(words[m.group(1)].format(f"{v:,.0f}" if v.is_integer() else f"{v:g}"))
    return ", ".join(out)


def yes_no(v):
    """True / False (also as text, as a CSV gives them back) in words; anything else unchanged."""
    if isinstance(v, (bool, np.bool_)) or v in ("True", "False"):
        return "yes" if v in (True, "True") else "no"
    return v


def part2(df, fmt=None, caption=None, index=False, names=None, cols=None):
    """table() for Part II: names of methods, objectives and configurations in words, booleans as yes / no, integral numbers
    without decimals, readable column names (COLS2, then `cols`)."""
    d = df.copy()
    nm = {**NAMES2, **(names or {})}
    for c in d.columns:
        if c == "obj":
            d[c] = d[c].map(lambda v: OBJ.get(v, v))
        elif c in CFG_COLS:
            d[c] = d[c].map(cfg_label)
        elif c in VALUE_COLS:
            d[c] = d[c].map(lambda v: nm.get(v, v) if isinstance(v, str) else v)
        if d[c].dtype == bool or d[c].dtype == object:
            d[c] = d[c].map(yes_no)
    fmt = dict(fmt or {})
    for c in d.columns:
        if c not in fmt and pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
            v = d[c].dropna()
            fmt[c] = "{:,.0f}" if len(v) and bool((v == v.round()).all()) else "{:.4g}"
    ren = {c: {**COLS2, **(cols or {})}.get(c, c.replace("_", " ")) for c in d.columns}
    return table(d.rename(columns=ren), {ren.get(k, k): f for k, f in fmt.items()}, index=index, caption=caption)


def predictions(part, texts):
    """The preregistered predictions (short text) beside their outcome."""
    rows = [{"prediction": f"{n[1:]}. {texts.get(n, n)}", "outcome": {"True": "yes", "False": "no"}.get(str(o), "not evaluated")}
            for n, o in zip(part["name"], part["outcome"])]
    return table(pd.DataFrame(rows), caption="Predictions: outcomes")


g38 = csv("exp38_guided_search")
METH38 = NAMES2
s = g38[g38.part == "summary"]
for obj, sub in s.groupby("obj", sort=False):
    t = sub.set_index("method")[["regret_1000", "regret_4000", "evals_hit", "hit_share", "seconds_hit"]].copy()
    t["hit_share"] = 100 * t.hit_share
    t.index = [METH38[k] for k in t.index]
    t.columns = ["regret at 1,000", "regret at 4,000", "evaluations to the hit", "runs hit at 16,000 (%)", "seconds to the hit"]
    display(table(t, {"regret at 1,000": "{:.3f}", "regret at 4,000": "{:.3f}", "evaluations to the hit": "{:,.0f}",
                      "runs hit at 16,000 (%)": "{:.0f}", "seconds to the hit": "{:.2f}"}, index=True,
                  caption=f"exp38, {OBJ[obj]}: regret = median over the test windows of the mean over seeds; evaluations and seconds "
                          "to the hit = median over windows of the median over seeds, censored at 16,000 (seconds: the run's, "
                          "with the learned filters' preparation of the window)"))
cols = ["obj", "model", "classical", "evals_model", "evals_classical", "ratio", "faster", "slower", "p", "p_holm", "passes"]
f1 = {"ratio": "{:.2f}", "p": "{:.3f}", "p_holm": "{:.3f}"}
display(part2(g38[g38.part == "s1"][cols], f1,
              caption="S1: evaluations to the hit against the classical competitor chosen on validation (sign test, Holm on 4)"))
display(part2(g38[g38.part == "s1_posterior"][cols], f1, caption="S1 against the best classical chosen on the test windows (robustness)"))
display(part2(g38[g38.part == "s2"][["obj", "median_diff", "sage_better", "lgbm_better", "p", "p_holm", "better", "worse"]],
              {"median_diff": "{:+.4f}", "p": "{:.3f}", "p_holm": "{:.3f}"},
              caption="S2: GraphSAGE minus LightGBM, regret at 1,000, Wilcoxon over the windows, Holm on the 2 objectives"))
display(part2(g38[g38.part == "s3"][["obj", "model", "classical", "seconds_model", "seconds_classical", "holds"]],
              {"seconds_model": "{:.2f}", "seconds_classical": "{:.2f}"}, caption="S3: seconds to the hit (not applicable: S1 fails)"))
show_figure("search_anytime")
show_figure("search_hits")
show_figure("search_times")
''')
md("""
**Comment.** S1 does not hold. On $\\nu$ the median evaluations to the hit are censored for every method (GraphSAGE
[[SearchNuSageHitEvals]]), because few runs reach the best known at any budget. On the spread GraphSAGE hits in a median of
[[SearchSpreadSageHitEvals]] evaluations. That is [[SearchSoneSpreadSageRatio]] of the evaluations of the classical competitor
chosen on validation, the analytical filter, which is censored at [[SearchSpreadAnalyticHitEvals]]. So GraphSAGE needs fewer
evaluations, but more than half. It is faster in [[SearchSoneSpreadSageFaster]] windows and slower in
[[SearchSoneSpreadSageSlower]] (Holm p = [[SearchSoneSpreadSageP]]). The classical methods that did best on the test windows,
the warm start and SA from random, hit in [[SearchSpreadWarmHitEvals@thousands]] and
[[SearchSpreadSarandomHitEvals@thousands]] evaluations.
S2 holds. On the spread GraphSAGE's regret at the smallest budget is below LightGBM's (median difference
[[SearchStwoSpreadDiff]], Holm p = [[SearchStwoSpreadP]]). On $\\nu$ the difference is [[SearchStwoNuDiff]]
(p = [[SearchStwoNuP]]).
In seconds the learned filters lose. On the spread GraphSAGE needs [[SearchSthreeSpreadSageSeconds]] s to the hit, the
analytical filter [[SearchSthreeSpreadSageClassical]] s. The reason is that one exact evaluation costs microseconds, and the
inference of a model on the proposed moves costs as much.
On the spread the lowest regret at the smallest budget belongs to the learned pre-selection: [[SearchSpreadPreselRegretOne]],
against [[SearchSpreadGreedysaRegretOne]] for greedy + SA. I took this up in exp38b and exp38c.
""")
code('''
p = g38[g38.part == "permutation"]
display(part2(p[["obj", "regret_diff_vs3", "p_regret", "faster_vs3", "slower_vs3", "p_evals", "regret_diff_vs_sage", "p_vs_sage", "back_to_3"]],
              {"regret_diff_vs3": "{:+.4f}", "p_regret": "{:.4f}", "p_evals": "{:.3f}", "regret_diff_vs_sage": "{:+.4f}", "p_vs_sage": "{:.2g}"},
              caption="Control (a): GraphSAGE trained on gains permuted within each date, against greedy + SA and against GraphSAGE"))
pl = g38[g38.part == "planted"].assign(method=lambda x: x.method.map(METH38), obj=lambda x: x.obj.map(OBJ))
pt = 100 * pl.pivot_table(index="method", columns="obj", values=["found", "at_least"], sort=False)
pt = pt.rename(columns={"found": "planted support returned (%)", "at_least": "value at most the planted one (%)"}, level=0)
pt.columns.names = [None, "objective"]
display(table(pt, "{:.0f}", index=True, caption="Control (b): planted basket, share of the runs"))
pr = g38[g38.part == "planted_rule"][["name", "outcome"]].assign(name=lambda x: x.name.map(OBJ))
display(part2(pr, cols={"name": "objective", "outcome": "rule holds"}, caption="Control (b): the rule"))
print((cfg.RESULTS / "exp38_repro_md5.txt").read_text(encoding="utf-8"))
pb = g38[g38.part == "payback"][["obj", "model", "records_evals", "saving_per_date", "payback_dates"]]
pb = pb.assign(payback_dates=pb.payback_dates.map(lambda v: f"{v:,.0f}" if np.isfinite(v) else "never"))
display(part2(pb, caption="Amortisation: evaluations spent on the training records, saving per test window, windows to repay"))
oo = g38[g38.part == "oos_trading"]
display(part2(oo[["obj", "method", "spearman", "sharpe", "dsr", "max_drawdown", "turnover_year"]],
              {"spearman": "{:+.3f}", "sharpe": "{:+.2f}", "dsr": "{:.3f}", "max_drawdown": "{:.3f}", "turnover_year": "{:.1f}"},
              caption="Out of sample, descriptive (baskets found at 4,000): Spearman of the in-sample value with the next window's "
                      "measure; the frozen rule, net Sharpe, DSR against 24 trials, maximum drawdown, turnover a year"))
display(predictions(g38[g38.part == "prediction"], {
    "p1": "learned filters better than SA from random at 1,000 (both filters, both objectives)",
    "p2": "S1 for at least one objective", "p3": "S2", "p4": "S3, given S1",
    "p5": "a net Sharpe above 0.3 out of sample for some method"}))
''')
md("""
**Controls.** (a) Permutation. GraphSAGE trained on gains permuted within each date is worse than greedy + SA: the p of the
regret is [[SearchPermNuP]] on $\\nu$ and [[SearchPermSpreadP]] on the spread. On both objectives it falls back to
greedy + SA's level or below. So what the filters gain comes from what they learn.
(b) Planted basket ($N$ = [[mod:exp38_guided_search.PLANTED_N]], half-life
[[mod:exp38_guided_search.PLANTED_HALF_LIFE]] days). For $\\nu$ the rule asks every run of the guided methods to return the
planted support, and it fails. GraphSAGE returns it in [[SearchPlantedNuSageFound]]% of the runs, LightGBM in
[[SearchPlantedNuLgbmFound]]% and the analytical filter in [[SearchPlantedNuAnalyticFound]]%. Greedy + SA returns it in
[[SearchPlantedNuGreedysaFound]]% and the pre-selection in [[SearchPlantedNuPreselFound]]%. For the spread every run reaches
a value at most the planted one, so there the rule holds.
(c) Double run. I ran the training stage and all test windows again, and the CSVs are byte-identical.
**Amortisation.** The training records cost [[SearchRecordsSpreadEvals]] exact evaluations per objective. Against S1's
competitor the learned filters save nothing per window on $\\nu$, so they never pay back. On the spread GraphSAGE would need
[[SearchPaybackSpreadSage]] windows to repay its records, and LightGBM would never repay them.
**Out of sample (descriptive).** Every basket found loses money with the frozen rule after costs. The warm start, for
example, has a net Sharpe of [[SearchOosNuWarmSharpe]] on $\\nu$ and [[SearchOosSpreadWarmSharpe]] on the spread. Its DSR is
[[SearchOosNuWarmDsr]] against [[SearchOosTrials]] trials. On the spread the in-sample value predicts the variance of the
spread's changes in the next window: the Spearman is [[SearchOosSpreadSageSpearman]] for GraphSAGE and
[[SearchOosSpreadGreedysaSpearman]] for greedy + SA. On $\\nu$ it does not ([[SearchOosNuSageSpearman]] and
[[SearchOosNuGreedysaSpearman]]).
**Predictions against outcomes.** (1) Learned filters better than SA from random at the smallest budget:
[[SearchPredictionOne]]. (2) S1: [[SearchPredictionTwo]]. (3) S2: [[SearchPredictionThree]]. (4) S3 given S1: not
evaluated, since S1 fails. (5) A net Sharpe above the threshold out of sample: [[SearchPredictionFive]].
""")

section("exp38b")
md("""
<a id="exp38b"></a>

### exp38b: is exp38's S2 the graph's or the configuration's? (an addendum decided after exp38)

**This is an addendum I decided after exp38's results**, and I preregistered it before its own runs. It does not change
exp38's outcomes (S1 no, S2 yes, S3 not applicable) and only serves to describe them. It uses exp38's final models, not
retrained, with $K$ = [[mod:exp38_guided_search.K_MAIN]] and the same windows, best known and regret.
**Design.** Part 1 runs the three filters at every configuration of exp38's grid ($m$ = [[mod:exp38_guided_search.GRID_M@list]], each with
$\\varphi$ = [[mod:exp38_guided_search.GRID_PHI@list]]) at the smallest budget. It takes GraphSAGE minus LightGBM at the same
configuration. The reading "S2 robust" requires GraphSAGE to be lower in most configurations and LightGBM never to be better
with Holm p <= 0.05; the threshold is in the file printed below. Part 2 measures the quality of the filters outside the
search, as the mean within-group Spearman of score and realised gain. It uses the validation records and new moves of test
steps. Part 3 tests the graph in the pre-selection, with a GraphSAGE node ranker in place of exp30's LightGBM. Part 4
compares the pre-selection with each classical search; it uses exp38's CSV and was not preregistered in exp38.
""")
code('''
show_prereg("exp38b", "Part 1", "Predictions")
show_code("exp38b_robustness", ["part1", "ranker_class", "part4"])
''')
code('''
r38b = csv("exp38b_robustness")
SETS = {"validation_tuning_models": "validation, models of the tuning", "validation": "validation records", "new_moves": "new moves"}
KINDS = {"addition": "additions", "swap": "swaps", "all": "all"}
p1 = r38b[r38b.part == "part1_same_config"]
display(part2(p1[["obj", "cfg", "analytic", "lgbm", "sage", "median_diff", "sage_better", "lgbm_better", "p", "p_holm"]],
              {"analytic": "{:.3f}", "lgbm": "{:.3f}", "sage": "{:.3f}", "median_diff": "{:+.4f}", "p": "{:.3f}", "p_holm": "{:.3f}"},
              caption="Part 1: regret at 1,000 by configuration (median over windows of the mean over seeds); GraphSAGE minus LightGBM, "
                      "Wilcoxon, Holm on the 9 configurations of each objective"))
display(part2(r38b[r38b.part == "reading"][["obj", "outcome"]], cols={"outcome": "reading"},
              caption="Part 1: the preregistered reading"))
p2 = r38b[(r38b.part == "part2") & (r38b.kind == "all")].assign(model=lambda x: x.model.map(NAMES2), obj=lambda x: x.obj.map(OBJ),
                                                               set=lambda x: x.set.map(SETS))
t2 = p2.pivot_table(index="model", columns=["obj", "set"], values="spearman", sort=False)
t2.columns.names = ["objective", "moves"]
display(table(t2, "{:.3f}", index=True,
              caption="Part 2: mean within-group Spearman of score and realised gain (validation records: in the final models' training data; "
                      "new moves: test steps)"))
p2k = r38b[(r38b.part == "part2") & (r38b.kind != "all") & (r38b.set == "new_moves")].assign(
    model=lambda x: x.model.map(NAMES2), obj=lambda x: x.obj.map(OBJ), kind=lambda x: x.kind.map(KINDS))
t2k = p2k.pivot_table(index="model", columns=["obj", "kind"], values="spearman", sort=False)
t2k.columns.names = ["objective", "kind of move"]
display(table(t2k, "{:.3f}", index=True, caption="Part 2, new moves, by kind of move"))
display(part2(r38b[r38b.part == "part3"][["obj", "budget", "sage_cfg", "lgbm_cfg", "sage", "lgbm", "median_diff", "p", "p_holm"]],
              {"sage": "{:.3f}", "lgbm": "{:.3f}", "median_diff": "{:+.4f}", "p": "{:.3f}", "p_holm": "{:.3f}"},
              cols={"sage": "regret, GraphSAGE pre-selection", "lgbm": "regret, LightGBM pre-selection"},
              caption="Part 3: pre-selection with the GraphSAGE ranker minus exp38's (LightGBM), Holm on the 4"))
display(part2(r38b[r38b.part == "part4"][["obj", "budget", "classical", "presel", "classical_regret", "median_diff", "presel_better",
                                          "classical_better", "p_holm", "beats", "loses"]],
              {"presel": "{:.3f}", "classical_regret": "{:.3f}", "median_diff": "{:+.4f}", "p_holm": "{:.2g}"},
              cols={"presel": "regret, learned pre-selection"},
              caption="Part 4: learned pre-selection minus each classical search method, Wilcoxon, Holm on the 20"))
display(predictions(r38b[r38b.part == "prediction"], {
    "p1": "Part 1: S2 robust", "p2": "Part 2: GraphSAGE's Spearman on new moves below LightGBM's on the spread",
    "p3": "Part 3: GraphSAGE beats LightGBM in the pre-selection on at least one objective",
    "p4": "Part 4: the pre-selection beats every classical method on the spread at 1,000", "p5": "Part 4: the same on ν"}))
''')
md("""
**Comment.** By the preregistered reading, S2 survives the change of configuration on the spread. GraphSAGE is lower than
LightGBM in [[SearchcheckSpreadSageLower]] configurations. With Holm over the configurations, though, neither model is
significantly better in any of them (LightGBM in [[SearchcheckSpreadLgbmSig]], GraphSAGE in [[SearchcheckSpreadSageSig]]).
On $\\nu$ the result depends on the configuration: GraphSAGE is lower in [[SearchcheckNuSageLower]].
Outside the search the order is reversed, and LightGBM ranks the gains of new moves better than GraphSAGE. On the spread the
Spearman is [[SearchcheckOfflineSpreadNewLgbm]] against [[SearchcheckOfflineSpreadNewSage]]; on $\\nu$ it is
[[SearchcheckOfflineNuNewLgbm]] against [[SearchcheckOfflineNuNewSage]]. The gap comes mostly from additions, which the graph
networks rank poorly ([[SearchcheckOfflineSpreadNewAdditionSage]] against [[SearchcheckOfflineSpreadNewAdditionLgbm]]). Swaps
they rank about as well ([[SearchcheckOfflineSpreadNewSwapSage]] against [[SearchcheckOfflineSpreadNewSwapLgbm]]). I read S2,
then, as a property of the search; GraphSAGE is not the better model of the gains.
In the pre-selection the graph adds nothing: GraphSAGE minus LightGBM is [[SearchcheckPreselSpreadOneDiff]] on the spread at
the smallest budget (p = [[SearchcheckPreselSpreadOneP]]).
The learned pre-selection beats every classical search method on the spread at the smallest budget. Against greedy + SA the
difference is [[SearchcheckClassicalSpreadOneGreedysaDiff]] (Holm p [[SearchcheckClassicalSpreadOneGreedysaP]]), against the
analytical filter [[SearchcheckClassicalSpreadOneAnalyticDiff]] (p [[SearchcheckClassicalSpreadOneAnalyticP]]). On $\\nu$ at
the larger budget it is worse than every one of them (against greedy + SA [[SearchcheckClassicalNuFourGreedysaDiff]],
p [[SearchcheckClassicalNuFourGreedysaP]]).
""")

section("exp38c")
md("""
<a id="exp38c"></a>

### exp38c: the learned pre-selection against classical pre-selections (preregistered)

**Question.** In exp38b the learned pre-selection beat every classical *search* method on the spread. No classical
*pre-selection* was among them, though, and in exp30 the correlation rule had been as good as the learned ranker. Does the
advantage come from learning or from pre-selecting?
**Design.** I kept exp38's windows, objectives, $K$, budgets and seeds. Every pre-selection keeps $P$ assets and runs exp38's
greedy + SA among them, with the same grid of $P$ and greedy share. L1 is exp38's LightGBM pre-selection, with its runs
repeated identically. L2 is exp38b's GraphSAGE pre-selection. C1 keeps the assets with the largest maximum |correlation| of
the daily returns with another asset (exp30's rule). C2 keeps the largest Ledoit-Wolf precision of the levels (exp30's
classical rule of the spread). C3 is the best companion: each asset is scored by its best objective over all pairs. C4 takes
random assets, as a control.
The rule takes L1 minus the best classical (C1-C3, chosen on validation), with a Wilcoxon test on the test windows and Holm
on the four (objective, budget) pairs. If the median difference on the spread at the smallest budget is below zero with Holm
p <= 0.05, the reading is "the learned pre-selection beats the classical one". Otherwise it is "the advantage of the
pre-selection is that of a simple rule".
""")
code('''
show_prereg("exp38c", "The rule", "Predictions")
show_code("exp38c_classical_presel", ["corr_score", "lw_score", "pair_score"])
''')
code('''
c38 = csv("exp38c_classical_presel")
NAMES38C = {"L1": "L1 LightGBM", "L2": "L2 GraphSAGE", "C1": "C1 correlation", "C2": "C2 Ledoit-Wolf", "C3": "C3 best companion",
            "C4": "C4 random", "best without pre-selection": "best search without pre-selection"}
rg = c38[c38.part == "regret"]
t = rg.pivot_table(index="method", columns=["obj", "budget"], values="regret", sort=False)
t.index = [NAMES38C.get(k, k) for k in t.index]
t.columns = pd.MultiIndex.from_tuples([(OBJ[o], f"{int(b):,} evaluations") for o, b in t.columns], names=["objective", "budget"])
display(table(t, "{:.4f}", index=True, caption="exp38c: regret on the test windows (median over windows of the mean over seeds)"))
cols = ["obj", "budget", "a", "b", "a_regret", "b_regret", "median_diff", "a_better", "b_better", "p", "p_holm", "a_beats", "b_beats"]
fm = {"a_regret": "{:.4f}", "b_regret": "{:.4f}", "median_diff": "{:+.4f}", "p": "{:.2g}", "p_holm": "{:.2g}"}
ab = {"a": "method A", "b": "method B", "a_regret": "regret A", "b_regret": "regret B", "median_diff": "median difference, A minus B",
      "a_better": "windows A lower", "b_better": "windows B lower", "a_beats": "A better (Holm)", "b_beats": "B better (Holm)"}
display(part2(c38[c38.part == "rule"][cols], fm, names=NAMES38C, cols=ab,
              caption="The rule: L1 minus the best classical pre-selection (C3 on every pair), Holm on 4"))
display(part2(c38[c38.part == "l1_vs_classical"][cols], fm, names=NAMES38C, cols=ab, caption="L1 minus each classical pre-selection, Holm on 16"))
display(part2(c38[c38.part == "c1_vs_nopresel"][cols], fm, names=NAMES38C, cols=ab,
              caption="C1 (correlation) minus every search method without pre-selection, spread, 1,000, Holm on 10"))
sec = c38[c38.part == "seconds"].pivot_table(index="method", columns=["obj", "budget"], values="seconds_run", sort=False)
sec.index = [NAMES38C.get(k, NAMES2.get(k, k)) for k in sec.index]
sec.columns = pd.MultiIndex.from_tuples([(OBJ[o], f"{int(b):,} evaluations") for o, b in sec.columns], names=["objective", "budget"])
display(table(sec, "{:.3f}", index=True, caption="Seconds per run, scores of the assets included (median over runs)"))
display(predictions(c38[c38.part == "prediction"], {
    "p1": "L1 beats the best classical on the spread at 1,000 (the rule)",
    "p2": "C1 (correlation) beats every method without pre-selection on the spread at 1,000",
    "p3": "L1 beats the best classical on ν at some budget"}))
''')
md("""
**Comment.** The rule's answer is "the advantage of the pre-selection is that of a simple rule". On the spread at the
smallest budget, L1 minus the best classical pre-selection (the best companion) is [[SearchpreselRuleSpreadOneDiff]], with
Holm p = [[SearchpreselRuleSpreadOneP]]. On $\\nu$ at the larger budget the classical rule is significantly better
([[SearchpreselRuleNuFourDiff]], p = [[SearchpreselRuleNuFourP]]).
The advantage over the search methods comes from pre-selecting rather than from learning. The correlation rule alone costs
[[SearchpreselSecondsSpreadOneCorr]] s a run. On the spread at the smallest budget its regret is
[[SearchpreselSpreadOneCorrRegret]], against [[SearchpreselSpreadOneLearnedlgbmRegret]] for L1. The median of the
window-by-window differences is [[SearchpreselSingleSpreadOneCorrDiff]] (p = [[SearchpreselSingleSpreadOneCorrP]]). The
correlation rule also beats every search method without pre-selection, each with Holm p <= 0.05. Against the LightGBM
filter, the best on validation, the median difference is [[SearchpreselCorrvsSpreadOneLgbmDiff]]
(p [[SearchpreselCorrvsSpreadOneLgbmP]]). Against the GraphSAGE filter, the best on the test windows, it is
[[SearchpreselCorrvsSpreadOneSageDiff]] (p [[SearchpreselCorrvsSpreadOneSageP]]).
Pre-selecting with a poor ordering does not work: the regret is [[SearchpreselSpreadOneLwRegret]] for Ledoit-Wolf and
[[SearchpreselSpreadOneRandomRegret]] for random assets.
Predictions. L1 beats the best classical: [[SearchpreselPredictionOne]]. C1 beats every method without pre-selection:
[[SearchpreselPredictionTwo]]. L1 beats the best classical on $\\nu$: [[SearchpreselPredictionThree]].
""")

section("exp39")
md("""
## 3.9 exp39: a surrogate for an expensive objective, the bootstrap-robust $\\nu$ (pilot, preregistered)

**Question.** exp38 lost in seconds because one exact evaluation costs as much as a model's inference. When the objective is
expensive, does a learned score save the exact computation better than the best cheap classical filter? As the expensive
objective I took one that would actually be needed: a robust $\\nu$ that penalises supports whose $\\nu$ is low only because
of estimation noise.
**Design.** I used exp04's universes of $N$ = [[mod:exp39_robust_objective.N]] series and its steps. With $K$ =
[[mod:exp39_robust_objective.K]], all the supports of every window can be enumerated. $\\nu_{boot}(S)$ is the
[[mod:exp39_robust_objective.QUANT]]th percentile of $\\nu(S)$ over [[RobustResamplings]] stationary-bootstrap resamplings of
the window's daily changes (Politis-Romano, mean block [[mod:exp39_robust_objective.BLOCK]] days). Part one's VAR(1) and
$\\Gamma_0$ are refitted on each resampling. The truth is $\\nu_{boot}$ on every support of each of the [[RobustTestWindows]]
test windows, by exact enumeration. Each method scores every support cheaply, computes $\\nu_{boot}$ exactly on its $b$ best
($b$ = [[mod:exp39_robust_objective.BUDGETS@list]]) and returns the best of them. The methods differ in the cheap score. P0 is the
plain $\\nu$, P1 exp25's variance floor, P2 the larger $\\nu$ of the two halves of the window, and P3 $\\nu_{boot}$ with
[[mod:exp39_robust_objective.B_CHEAP]] resamplings. L1 (LightGBM) and L2 (GraphSAGE) are trained on the percentile rank of
$\\nu_{boot}$. R is random.
**Rules.** First a gate. If the argmin of $\\nu_{boot}$ equals that of $\\nu$ in more than
[[mod:exp39_robust_objective.GATE_MAX]] test windows, the expensive objective adds nothing and the experiment stops. The main
rule is judged at the smaller $b$. A learned model beats the best classical chosen on the training windows if it hits the
argmin in more windows and has a lower median regret. The regret must pass a sign test at Holm p <= 0.05.
""")
code('''
show_prereg("exp39", "Preregistered rules", "Predictions")
show_code("exp39_robust_objective", ["boot_indices", "nu_boot", "scores_and_features"])
''')
code('''
r39 = csv("exp39_robust_objective")
NAMES39 = {"P0": "P0 ν", "P1": "P1 variance floor", "P2": "P2 two halves", "P3": "P3 ν_boot, few resamplings", "L1": "L1 LightGBM",
           "L2": "L2 GraphSAGE", "R": "R random"}
sm = r39[r39.part == "summary"].copy()
sm["method"] = sm.method.map(NAMES39)
t = sm.pivot_table(index="method", columns="b", values=["hits", "regret_median", "recall10", "seconds"], sort=False)
t = t[[(v, b) for b in sorted(sm.b.unique()) for v in ("hits", "regret_median", "recall10", "seconds")]]
fm = {c: ("{:.0f}" if c[0] == "hits" else "{:.2f}" if c[0] == "seconds" else "{:.3f}") for c in t.columns}
MEAS = {"hits": "hits", "regret_median": "median regret", "recall10": "recall of the 10 best", "seconds": "seconds"}
t.columns = pd.MultiIndex.from_tuples([(f"b = {int(b):,}", MEAS[v]) for v, b in t.columns])
fm = {(f"b = {int(b):,}", MEAS[v]): f for (v, b), f in fm.items()}
display(table(t, fm, index=True,
              caption=f"exp39: hits of the argmin over the test windows, median regret (0 = argmin, 1 = median support), recall of the "
                      f"10 best, median seconds per window; the exact enumeration takes {macro('RobustExactSeconds')} s"))
display(part2(r39[r39.part == "rule"][["model", "classical", "hits_model", "hits_classical", "regret_model", "regret_classical",
                                       "model_better", "classical_better", "p", "p_holm", "holds"]],
              {"regret_model": "{:.3f}", "regret_classical": "{:.3f}", "p": "{:.3f}", "p_holm": "{:.3f}"}, names=NAMES39,
              cols={"hits_model": "hits, model", "hits_classical": "hits, classical", "regret_model": "median regret, model",
                    "regret_classical": "median regret, classical", "model_better": "windows model lower",
                    "classical_better": "windows classical lower"},
              caption="The rule at the smaller b: the learned models against the classical filter chosen on training (P2)"))
# Not preregistered: the learned models against P0, the plain nu, the best filter on the test windows
runs = csv("exp39_runs")
reg = runs.pivot_table(index=["universe", "step", "b"], columns="method", values="regret").reset_index()
rows = []
for b, gb in reg.groupby("b"):
    for m in ("L1", "L2"):
        d = gb[m] - gb["P0"]
        rows.append({"b": int(b), "model": NAMES39[m], "windows the model lower": int((d < 0).sum()), "windows P0 lower": int((d > 0).sum()),
                     "ties": int((d == 0).sum()), "sign test p": sign_test(d.to_numpy())[1] if (d != 0).any() else 1.0})
display(table(pd.DataFrame(rows), {"b": "{:,}", "sign test p": "{:.3f}"},
              caption="Not preregistered: the learned models against P0 (plain ν), regret window by window"))
o = r39[r39.part == "oos"][["phi2_boot", "phi2_nu", "phi2_random", "hl_boot", "hl_nu", "hl_random", "boot_better", "nu_better", "p"]]
display(part2(o, {c: "{:.3f}" for c in ("phi2_boot", "phi2_nu", "phi2_random", "p")} | {c: "{:.1f}" for c in ("hl_boot", "hl_nu", "hl_random")},
              cols={"phi2_boot": "φ², argmin of ν_boot", "phi2_nu": "φ², argmin of ν", "phi2_random": "φ², random supports",
                    "hl_boot": "half-life (days), argmin of ν_boot", "hl_nu": "half-life (days), argmin of ν",
                    "hl_random": "half-life (days), random", "boot_better": "windows ν_boot better", "nu_better": "windows ν better",
                    "p": "Wilcoxon p"},
              caption="Out of sample, descriptive: part one's labels over the next 125 days (medians over the test windows)"))
display(predictions(r39[r39.part == "prediction"], {
    "p1": "the gate passes (the argmins differ in at least 3 of 20 windows)",
    "p2": "P0 hits the argmin of ν_boot at b = 2,850 in at least 16 of 20 windows", "p3": "the main rule holds",
    "p4": "the argmin of ν_boot is more persistent out of sample than the argmin of ν (p ≤ 0.05)"}))
''')
md("""
**Comment.** The gate passes. The argmin of $\\nu_{boot}$ coincides with that of $\\nu$ in only [[RobustGateSame]] of
[[RobustTestWindows]] test windows, and in median the argmin of $\\nu$ sits at position [[RobustGateRankMedian]] in the order of $\\nu_{boot}$. So
the robust objective does change the answer. Computing it exactly takes [[RobustExactSeconds]] s per window, while scoring
cheaply and evaluating only the best $b$ takes a few seconds.
The rule's answer is "the saving comes from a classical filter". At the smaller $b$ LightGBM hits the argmin in
[[RobustLoneSmallHits]] windows and GraphSAGE in [[RobustLtwoSmallHits]], as many as the classical filter chosen on training
(P2, [[RobustPtwoSmallHits]]). Their median regret is lower ([[RobustLoneSmallRegret]] against [[RobustPtwoSmallRegret]]),
but the sign test does not confirm it after Holm (p = [[RobustRuleLoneP]]).
The filter chosen on training was not the best on the test windows. The plain $\\nu$ (P0) is the cheapest score
([[RobustPzeroSmallSeconds]] s). It hits in [[RobustPzeroSmallHits]] windows at the smaller $b$ and [[RobustPzeroLargeHits]]
at the larger, with median regret [[RobustPzeroSmallRegret]] and [[RobustPzeroLargeRegret]]. I also compared the learned
models with P0, which I had not preregistered (table above): they do not beat it at either $b$.
Out of sample the robust argmin is not more persistent: $\\hat\\varphi^2$ is [[RobustOosPhisqboot]] against
[[RobustOosPhisqnu]] for the argmin of $\\nu$ (Wilcoxon p = [[RobustOosP]]).
Predictions. The gate passes: [[RobustPredictionOne]]. P0 hits in most windows at the larger $b$: [[RobustPredictionTwo]].
The main rule holds: [[RobustPredictionThree]]. The robust argmin is more persistent: [[RobustPredictionFour]].
""")

section("exp40")
md("""
## 3.10 exp40: the surrogate for the sparse minimum-variance portfolio, at the same seconds (pilot, preregistered)

**Question.** Take an investor who wants $K$ = [[mod:exp40_sparse_gmv.KS@list]] assets out of the whole S&P 500 universe. At
the same wall-clock time, does the surrogate find a portfolio of lower in-sample variance than the classical heuristics and
simulated annealing? And does the difference show in the realised volatility?
**Design.** The objective is exp30's gmv, $v(S) = 1/(\\mathbf 1' \\Sigma_S^{-1} \\mathbf 1)$, with the sample covariance of
the window's daily log returns. It runs on the [[DataSeriesComplete]] survivors and exp30's steps (training
steps [[cfg:AMORT_TRAIN_STEPS@item:0]] to [[cfg:AMORT_TRAIN_STEPS@item:1]], test steps [[cfg:AMORT_TEST_STEPS@item:0]] to
[[cfg:AMORT_TEST_STEPS@item:1]]). The budgets are wall-clock seconds per run,
[[mod:exp40_sparse_gmv.BUDGETS@list]] s, with everything included (features, scores, ordering, search), on one process and one
thread. The methods are as follows. C1 is the Ledoit-Wolf minimum-variance pre-selection followed by greedy + SA inside it, and C2 the truncation of that
portfolio. C3 is the lowest-volatility pre-selection and C4 the greedy on all $N$. C5r and C5g run SA on all $N$, from a
random support and from the greedy. L1 is exp30's LightGBM asset ranker, with its node features except the costly
Engle-Granger pair. L2 is exp38b's GraphSAGE ranker. Both are used as pre-selections followed by greedy + SA. I chose the
configurations ($P$, $\\chi_0$) on the validation steps [[mod:exp40_sparse_gmv.VAL_STEPS@list]] and ran
[[mod:exp40_sparse_gmv.SEEDS_TEST]] seeds on the test. Regret is as in exp38, with the best known from a long SA of fixed
moves. A run with no portfolio at its deadline counts as 1.
**Rule.** For $K$ = [[mod:exp40_sparse_gmv.K_MAIN]] at [[mod:exp40_sparse_gmv.B_RULE]] s, the rule takes L1 and L2 minus the
best classical chosen on validation. The test is a Wilcoxon on the test windows, with Holm on the two models. If one of them has a
median difference below zero with Holm p <= 0.05, the reading is "the surrogate beats the classical methods at the same
time".
""")
code('''
show_prereg("exp40", "The rule", "Predictions")
show_code("exp40_sparse_gmv", ["Clock", "run", "Models", "features16"])
''')
code('''
s40 = csv("exp40_sparse_gmv")
NAMES40 = {"C1": "C1 Ledoit-Wolf pre-selection", "C2": "C2 truncation", "C3": "C3 low volatility", "C4": "C4 greedy",
           "C5g": "C5g SA from the greedy", "C5r": "C5r SA from random", "L1": "L1 LightGBM pre-selection", "L2": "L2 GraphSAGE pre-selection"}
sm = s40[s40.part == "summary"].copy()
sm["method"] = sm.method.map(NAMES40)
t = sm.pivot_table(index="method", columns=["K", "budget"], values="regret", sort=False)
t.columns = pd.MultiIndex.from_tuples([(f"K = {int(k)}", f"{b:g} s") for k, b in t.columns])
display(table(t, "{:.4f}", index=True, caption="exp40: regret on the test windows (median over windows of the mean over seeds), "
                                               "configurations chosen on validation"))
cl = s40[s40.part == "cells"][["K", "budget", "model", "classical", "regret_model", "regret_classical", "median_diff", "model_better",
                               "classical_better", "p", "p_holm", "beats", "loses"]]
display(part2(cl, {"budget": "{:g}", "regret_model": "{:.4f}", "regret_classical": "{:.4f}", "median_diff": "{:+.4f}", "p": "{:.3f}",
                   "p_holm": "{:.3f}"}, names=NAMES40,
              cols={"budget": "budget (s)", "regret_model": "regret, learned", "regret_classical": "regret, classical",
                    "model_better": "windows learned lower", "beats": "learned better (Holm)"},
              caption="The rule (K = 10, 1 s) and every cell: learned minus the best classical chosen on validation, Holm on the 2 models"))
vb = s40[s40.part == "vol_by_method"].set_index("method")[["10", "20"]]
vb.index = [NAMES40[k] for k in vb.index]
vb.columns = ["K = 10", "K = 20"]
display(table(vb, "{:.2f}", index=True, caption="Realised volatility (annualised %, the 125 days after the window) of the portfolios found "
                                                "at 1 s: median over windows of the mean over seeds; descriptive"))
display(part2(s40[s40.part == "vol"][["K", "learned", "classical", "vol_learned", "vol_classical", "median_diff", "learned_lower",
                                      "classical_lower", "p"]],
              {"vol_learned": "{:.2f}", "vol_classical": "{:.2f}", "median_diff": "{:+.2f}", "p": "{:.3f}"}, names=NAMES40,
              cols={"learned": "best learned", "classical": "best classical", "vol_learned": "volatility, learned (%)",
                    "vol_classical": "volatility, classical (%)", "learned_lower": "windows learned lower",
                    "classical_lower": "windows classical lower"},
              caption="Realised volatility: the best learned against the best classical (both chosen on validation), Wilcoxon"))
print((cfg.RESULTS / "exp40_repro_md5.txt").read_text(encoding="utf-8"))
display(predictions(s40[s40.part == "prediction"], {
    "p1": "the rule holds", "p2": "C2 (truncation) is the best classical at 1 s",
    "p3": "the best learned has a lower realised volatility than the best classical (p ≤ 0.05)"}))
''')
md("""
**Comment.** The rule is not met. At [[mod:exp40_sparse_gmv.B_RULE]] s the best classical chosen on validation is SA from
the greedy on the whole universe. Its regret is [[SparsegmvTenOneSagreedyRegret]], against [[SparsegmvTenOneLgbmRegret]] for
L1 and [[SparsegmvTenOneSageRegret]] for L2. The classical method is better. The median of the window-by-window differences,
L1 minus it, is [[SparsegmvCellTenOneLgbmDiff]] (Holm p = [[SparsegmvCellTenOneLgbmP]]). For L2 it is
[[SparsegmvCellTenOneSageDiff]] (p = [[SparsegmvCellTenOneSageP]]). The gap stays at the largest budget
(L1 [[SparsegmvCellTenThreeLgbmDiff]], p = [[SparsegmvCellTenThreeLgbmP]]).
At the smallest budgets the learned pre-selections are level with the classical ones. They beat the weak orderings by far.
Truncation stays at [[SparsegmvTenOneTruncRegret]], the low-volatility pre-selection at [[SparsegmvTenOneLowvolRegret]] and
the greedy at [[SparsegmvTenOneGreedyRegret]]. The tests against each classical method are the post hoc A2 below.
Nothing separates the methods in the realised volatility. The best learned and the best classical differ by a median of
[[SparsegmvVolTenDiff]] points (p = [[SparsegmvVolTenP]]).
**Double run.** The runs at a fixed number of evaluations and the references (fixed moves) are byte-identical. The timed runs
are not, by construction. They stop on the clock and their cooling follows the clock, so the moves made, and the solution
found, depend on the machine's speed in that run. The same solution came out in both runs for [[SparsegmvReproTimedSame]]% of
the timed runs, among them every run of C2 and C4, which do not anneal.
Predictions. The rule: [[SparsegmvPredictionOne]]. Truncation the best classical: [[SparsegmvPredictionTwo]]. A lower
realised volatility for the best learned: [[SparsegmvPredictionThree]].
""")
