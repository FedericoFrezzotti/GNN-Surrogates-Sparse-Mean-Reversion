section("exp08")
md("""
## 2.4 Learned surrogates on real data

A surrogate is a model that, given a candidate support and the data available at the decision date, estimates its
out-of-sample persistence and ranks the candidates. The task is learning to rank: a *query* is a (universe, decision
date) pair, its documents are candidate supports, the label is the out-of-sample $\\hat\\varphi^2$ (or the Sharpe of the
frozen rule). The main metric is the Spearman correlation inside a query between predicted and realised order.

### exp08: the dataset, and a univariate check

**Question.** Build the dataset for every surrogate; before any model, does a single feature predict the label?
**Design.** Queries: the [[WfUniverses]] S&P 500 universes of exp04 and the Euro Stoxx sector sheets, [[WfSteps]] steps each.
Candidates: every support where a universe has at most [[cfg:DATASET_MAX_ALL]], otherwise [[cfg:DATASET_RANDOM]] random
supports plus the [[cfg:DATASET_TOP]] best by $\\nu$. Features from the estimation window only (`src/features.py`): basket
statistics, graph aggregates over the support, the previous step's $\\nu$ and realised persistence. Non-anticipation is checked on
the pipeline itself (`experiments/check_leakage_exp08.py`): on [[LeakcheckSteps]] steps exp08's construction runs on the true prices
and on prices whose days from the decision date on are replaced by an unrelated path; the candidates are the same in
[[LeakcheckCandidatesSame]], all [[LeakcheckFeatures]] features identical in [[LeakcheckFeaturesIdentical]] and the labels different in
[[LeakcheckLabelsDiffer]], and the positive control, a deliberate one-day leak, is found in [[LeakcheckLeaksFound]]. Labels: $\\hat\\varphi^2$, half-life,
net return and Sharpe over the next [[TOut]] days.
""")
code('''
show_code("exp08_dataset", ["features.candidate_features", "features.no_leakage", "univariate"])
show_code("check_leakage_exp08", ["check_step", "main"])
print((cfg.RESULTS / "check_leakage_exp08_log.txt").read_text(encoding="utf-8"))
''')
code('''
ds = parquet("exp08_dataset", columns=["family", "origin"])
say(f"exp08_dataset.parquet: {len(ds):,} candidates.")
fam = {"spx": "S&P 500", "sector": "sectors", "noise": "noise"}
display(table(ds.assign(family=ds.family.map(fam)).groupby(["family", "origin"]).size().unstack("origin").fillna(0).astype(int),
              "{:,}", index=True, caption="Candidates by family and origin"))
u = csv("exp08_univariate")
u["abs"] = u["median"].abs()
top = u.sort_values("abs", ascending=False).groupby(["family", "label"]).head(4)
display(table(top[["family", "label", "feature", "median", "q25", "q75", "same_sign"]]
              .rename(columns={"median": "median Spearman", "same_sign": "share of steps with that sign"}),
              {"median Spearman": "{:+.3f}", "q25": "{:+.3f}", "q75": "{:+.3f}", "share of steps with that sign": "{:.2f}"},
              caption="The four features with the largest median per-step Spearman, by family and label (random candidates)"))
''')
md("""
**Comment.** The dataset holds the candidates counted in the first table. No feature predicts the label: the best
single feature for $\\hat\\varphi^2$ on the S&P 500 is the volatility of the basket with a median Spearman of
[[DatasetBestPhiSpxSpearman]], in the sectors the largest Engle-Granger cointegration score between two of its assets with [[DatasetBestPhiSectorSpearman]]; in-sample $\\nu$
itself gives [[DatasetNuPhiSpx]] and [[DatasetNuPhiSector]]. exp09 shows that even these small values need a fair null.

*Correction (26 October):* the check run inside exp08 compared two identical inputs and could not detect a leak; the
pipeline-level check, with a positive control, replaces it. No number changes.
""")

section("exp09")
md("""
### exp09: an honest null, the reliability of the label, a noise family

**Question.** Are the univariate correlations of exp08 above chance once the dependence between candidates is respected?
How repeatable is the label itself?
**Design.** (a) Null: a noise feature drawn per *asset* and averaged over the support (candidates share assets), repeated
[[cfg:DIAG_NULL_REPS]] times. (b) Reliability: [[cfg:DIAG_RELIABILITY_N]] random candidates per query, verification window
split in two halves, Spearman between the halves, Spearman-Brown to full length, ceiling $\\sqrt{r}$. (c) The same
dataset on [[cfg:DIAG_NOISE_UNIVERSES]] universes of independent random walks.
""")
code('''
show_code("exp09_dataset_diagnostics", ["null_draws", "reliability"])
''')
code('''
n = csv("exp09_univariate_null")
pas = n.groupby(["family", "label"]).agg(features=("feature", "size"), passing=("passes", "sum"),
                                         null_bar=("null_p95_abs_median", "first")).reset_index()
display(table(pas, {"null_bar": "{:.3f}"}, caption="Features whose median per-step Spearman clears the 95th percentile of the null"))
r = csv("exp09_reliability")
rows = []
for fam, g in r.groupby("family"):
    for lab, col in (("phi2", "r_phi"), ("Sharpe", "r_sharpe")):
        half = g[col].median()
        full = 2 * half / (1 + half)
        rows.append({"family": fam, "label": lab, "r between halves": half, "full length (Spearman-Brown)": full,
                     "ceiling sqrt(r)": np.sqrt(full) if full > 0 else 0.0})
display(table(pd.DataFrame(rows), {c: "{:+.3f}" for c in ("r between halves", "full length (Spearman-Brown)", "ceiling sqrt(r)")}))
''')
md("""
**Comment.** Against the honest null, [[DiagPassingSpxPhi]] features pass for $\\hat\\varphi^2$ on the S&P 500 and
[[DiagPassingSectorPhi]] in the sectors; the bar a feature must clear is a median Spearman of [[DiagNullMedianSpxPhi]] on the
S&P 500, comparable to the values of exp08. The label barely repeats: the correlation between the two halves of the
verification window is [[DiagHalfSpxPhi]] for $\\hat\\varphi^2$ on the S&P 500 ([[DiagHalfSectorPhi]] in the sectors), so the
ceiling on what any predictor can reach is [[DiagCeilingSpxPhi]] and [[DiagCeilingSectorPhi]]. These halves are short
(half of the verification window); exp11 measures the same thing at longer horizons.
""")

section("exp10")
md("""
### exp10: the first models

**Question.** Does a learned ranker beat in-sample $\\nu$ and a random choice?
**Design.** A ladder of complexity fixed in advance: random, $\\nu$, the best single feature (chosen on training steps),
ridge, LightGBM LambdaRank with relevance = label quintile inside the query (fixed hyperparameters, no tuning). Temporal
split: to test step $s$, train on every step up to $s-1$, whose labels close exactly at the decision date; first test step
[[cfg:BASE_FIRST_TEST_STEP]]. Families: S&P 500, sectors, and the noise family of exp09. Objectives: $\\hat\\varphi^2$ and Sharpe.
""")
code('''
show_code("exp10_baselines", ["quintiles", "fit_lgbm", "query_metrics"])
''')
code('''
b = csv("exp10_baselines")
names = {"random": "random", "nu": "nu in sample", "single": "best single feature", "ridge": "ridge", "lgbm": "LightGBM LambdaRank"}
t = (b.assign(family=b.family.map({"spx": "S&P 500", "sector": "sectors", "noise": "noise"}),
              objective=b.objective.map({"phi": "label phi2", "sharpe": "label Sharpe"}))
     .pivot_table(index="model", columns=["family", "objective"], values="spearman", aggfunc="median").loc[list(names)])
t.index = [names[k] for k in t.index]
say("Median Spearman inside the test queries between predicted and realised order (positive = good for both objectives).")
display(table(t, "{:+.3f}", index=True))
rows = []
for (fam, obj), g in b.groupby(["family", "objective"]):
    nu = g[g.model == "nu"].set_index(["universe", "step"]).spearman
    for m in ("random", "single", "ridge", "lgbm"):
        x = g[g.model == m].set_index(["universe", "step"]).spearman
        dd = (x - nu).dropna()
        rows.append({"family": fam, "objective": obj, "model": names[m], "queries": len(dd),
                     "share of queries above nu": (dd > 0).mean(), "p Wilcoxon vs nu": pv(wilcoxon(dd).pvalue)})
display(table(pd.DataFrame(rows), {"share of queries above nu": "{:.2f}"}))
show_figure("baselines_spearman")
''')
md("""
**Comment.** No model exceeds a median Spearman of [[BaseSectorPhiNuSpearman]] on any target, and that value is $\\nu$'s in the
sectors. On persistence no model beats $\\nu$ significantly (S&P 500: LightGBM [[BaseSpxPhiLgbmSpearman]], $\\nu$
[[BaseSpxPhiNuSpearman]]). On the Sharpe of the S&P 500 the single feature and ridge beat $\\nu$
(p [[BaseSpxSharpeSingleVsNuP]]), but only because $\\nu$ orders the candidates the wrong way there ([[BaseSpxSharpeNuSpearman]]);
against random the gain is a few hundredths. On the noise family every model is near zero (LightGBM
[[BaseNoisePhiLgbmSpearman]]): the pipeline does not invent signal.
""")

section("exp11")
md("""
### exp11: the reliability of the label, at longer horizons

**Question.** Is there an out-of-sample measure of mean reversion that is a stable property of a basket?
**Design.** The universes and steps of exp08; [[cfg:REL_N]] random supports per query with in-sample weights. For each horizon
$H$ in [[cfg:REL_HORIZONS]] days, the period after the decision is split in two halves and every candidate is measured on
each: $\\hat\\varphi^2$, variance ratio at [[cfg:REL_VR_LAG]] days, zero crossings, Dickey-Fuller $t$, the Sharpe of the frozen
rule, and the volatility as a positive control. Within-query reliability (Spearman between the halves over the candidates
of a query) and between-query reliability (the medians of the queries, correlated across queries).
""")
code('''
show_code("exp11_target_reliability", ["half_measures", "crossing_rate"])
''')
code('''
r = csv("exp11_target_reliability")
meas = {"phi2": "phi2", "vr10": "VR(10)", "crossings": "zero crossings", "df_t": "Dickey-Fuller t", "sharpe": "Sharpe",
        "vol": "volatility (control)"}
rows = []
for (fam, m, H), g in r.groupby(["family", "measure", "horizon"], sort=False):
    w = g.r_within.median()
    full = 2 * w / (1 + w)
    ok = g.median_h1.notna() & g.median_h2.notna()
    rows.append({"family": {"spx": "S&P 500", "sector": "sectors"}[fam], "measure": meas[m], "H": H, "within": w,
                 "ceiling": np.sqrt(full) if full > 0 else 0.0,
                 "between queries": spearmanr(g.median_h1[ok], g.median_h2[ok]).statistic})
R = pd.DataFrame(rows)
display(table(R.pivot_table(index="measure", columns=["family", "H"], values="within", sort=False), "{:+.3f}", index=True,
              caption="Within-query reliability: median Spearman between the two halves"))
display(table(R.pivot_table(index="measure", columns=["family", "H"], values="between queries", sort=False), "{:+.3f}",
              index=True, caption="Between-query reliability: the level of the period"))
show_figure("target_reliability")
''')
md("""
**Comment.** Within a query the out-of-sample persistence does not repeat: the correlation between the halves is
[[RelSpxPhiHalfyearWithin]] on the S&P 500 and [[RelSectorPhiHalfyearWithin]] in the sectors at the shortest horizon, and stays
near zero for every measure of mean reversion and for the Sharpe at every horizon. The method works: the volatility of the
same baskets repeats ([[RelSpxVolHalfyearWithin]], [[RelSpxVolYearWithin]], [[RelSpxVolTwoyearsWithin]] at the three
horizons). Between queries part of the level repeats at the shortest horizon ([[RelSpxPhiHalfyearBetween]] on the S&P 500):
some periods are more mean-reverting than others for every basket, which says *when*, not *which*. The one exception is the
variance ratio in the sectors at long horizons ([[RelSectorVrTwoyearsWithin]]); exp12 shows where it comes from. exp13 (part
E) shows that the test would see heterogeneous half-lives if they were there.
""")

section("exp12")
md("""
### exp12: where the stable part of the variance ratio comes from

**Question.** Is the repeatable part of VR(10) in the sectors a property of the combination (what $\\nu$ looks for) or of the
single stocks?
**Design.** The candidates of exp11 at its two longer horizons. The VR the basket would have if its stocks were
independent (*implied*, from the stocks' own VRs) and the cross-asset part (VR minus implied); the reliability of each, and
how well in-sample features predict the out-of-sample VR.
""")
code('''
show_code("exp12_vr_decomposition", ["vr_parts"])
''')
code('''
v = csv("exp12_vr_decomposition")
rows = [{"family": {"spx": "S&P 500", "sector": "sectors"}[fam], "horizon": H, "queries": len(g),
         "VR of the basket": g.r_basket.median(), "VR implied by the single stocks": g.r_implied.median(),
         "cross-asset part": g.r_cross.median(), "predicted by in-sample VR": g.pred_vr_is.median(),
         "predicted by nu": g.pred_nu.median()} for (fam, H), g in v.groupby(["family", "horizon"], sort=False)]
say("Median within-query reliability (Spearman between halves) of each part, and median Spearman of two in-sample predictors "
    "with the out-of-sample VR.")
display(table(pd.DataFrame(rows), {c: "{:+.3f}" for c in ("VR of the basket", "VR implied by the single stocks",
                                                         "cross-asset part", "predicted by in-sample VR", "predicted by nu")}))
show_figure("vr_decomposition")
''')
md("""
**Comment.** In the sectors at 500 days the basket's VR repeats with [[VrSectorTwoyearsBasket]]; the VR implied by the
single stocks repeats more ([[VrSectorTwoyearsImplied]]), the cross-asset part much less ([[VrSectorTwoyearsCross]]). The
stable part is the serial correlation of individual stocks, not the combination that $\\nu$ and cointegration look for.
""")

section("exp15")
md("""
### exp15: longer estimation windows

**Question.** In the simulator longer windows recover slower baskets (exp13 part A). Do they help on real data?
**Design.** Estimation windows of [[cfg:LONG_T_INS]] days, steps forward by [[TOut]]; on the steps shared by all windows
(like-for-like) the premise of exp01 (Spearman of $\\nu$ with $\\hat\\varphi^2$), the out-of-sample percentile of the
minimum-$\\nu$ support, and its overlap with the previous step. Families: S&P 500 with [[NAssets]] stocks, sectors,
S&P 500 with [[cfg:LONG_N_SMALL]] stocks.
""")
code('''
show_code("exp15_long_windows", ["walk"])
''')
code('''
L = csv("exp15_long_windows")
S = L[L.shared]
rows = []
for (fam, T), g in S.groupby(["family", "T_in"]):
    share, p = sign_test(g.spearman.dropna())
    rows.append({"family": fam, "estimation days": T, "steps": len(g), "median Spearman": g.spearman.median(),
                 "steps > 0 (%)": 100 * share, "p (sign)": pv(p), "pct of the best out of sample": g.pct_best.median(),
                 "phi2 best": g.phi2_best.median(), "phi2 random (median)": g.phi2_random_median.median()})
say("Steps shared by every estimation window only.")
display(table(pd.DataFrame(rows), {"median Spearman": "{:+.3f}", "steps > 0 (%)": "{:.0f}", "pct of the best out of sample": "{:.0f}",
                                   "phi2 best": "{:.3f}", "phi2 random (median)": "{:.3f}"}))
show_figure("long_windows")
''')
md("""
**Comment.** The longest estimation window does not help on the S&P 500: on the shared steps the premise is
[[LongSpxthirtyFouryearsSharedSpearman]] (shortest window: [[LongSpxthirtyOneyearSharedSpearman]]) and the best basket ends at
percentile [[LongSpxthirtyFouryearsSharedPctBest]] out of sample. In the sectors the correlation is a little higher with
the longest window ([[LongSectorFouryearsSharedSpearman]]) but the chosen basket is no more persistent
([[LongSectorFouryearsSharedPhiBest]] against [[LongSectorFouryearsSharedPhiRandom]] for random supports). In the simulator
the planted basket lasts the whole window; in the data a structure that lasts that long is not there.
""")

section("exp20")
md("""
### exp20: why [[Cardinality]] stocks, why [[NAssets]] at random?

**Question.** Do the premise and the reliability of the label depend on the cardinality $K$ or on drawing universes at
random?
**Design.** (a) $K$ in [[cfg:CARD_KS]] on the windows of exp01 (the same draws, so $K$ = [[Cardinality]] gives back exp01),
against one panel of random walks per window. (b) Correlated universes: a seed stock and the [[NAssets]] - 1 stocks most
correlated with it over the estimation window, against exp01's random universes and noise.
""")
code('''
show_code("exp20_robustness", ["correlated_universe", "premise", "split_half"])
''')
code('''
x = csv("exp20_robustness")
c = x[x.part == "card"]
rows = []
for (K, src), g in c.groupby(["K", "source"]):
    w = g.r_within.median()
    full = 2 * w / (1 + w)
    share, p = sign_test(g.spearman)
    rows.append({"K": K, "data": src, "supports": int(g.supports.iloc[0]), "premise Spearman (median)": g.spearman.median(),
                 "windows > 0 (%)": 100 * share, "split-half r": w, "ceiling": np.sqrt(full) if full > 0 else 0.0})
display(table(pd.DataFrame(rows), {"supports": "{:,}", "premise Spearman (median)": "{:+.3f}", "windows > 0 (%)": "{:.0f}",
                                   "split-half r": "{:+.3f}", "ceiling": "{:.3f}"}, caption="(a) Cardinality"))
cl = x[x.part == "clust"]
# the references of (b): part (a) at K = cfg.K, exp01's random universes ("real") and their panels of random walks ("noise")
c5 = x[(x.part == "card") & (x.K == cfg.K)]
groups = [("most correlated with a seed stock", cl), ("random universes (exp01)", c5[c5.source == "real"]),
          ("noise", c5[c5.source == "noise"])]
display(table(pd.DataFrame([{"universe": name, "windows": len(g), "premise Spearman": g.spearman.median(),
                             "split-half r": g.r_within.median(), "pairs cointegrated (%)": 100 * g.coint_share.median(),
                             "mean correlation": g.mean_corr.median()} for name, g in groups]),
              {"premise Spearman": "{:+.3f}", "split-half r": "{:+.3f}", "pairs cointegrated (%)": "{:.1f}", "mean correlation": "{:.3f}"},
              caption="(b) Correlated universes, against exp01's random universes and noise"))
''')
md("""
**Comment.** With $K$ in [[cfg:CARD_KS]] the premise stays between [[CardSixPremise]] and [[CardThreePremise]], like noise
([[CardFiveNoisePremise]] at $K$ = [[Cardinality]]), and the ceiling of the label from [[CardSixCeiling]] to
[[CardThreeCeiling]] (noise up to [[CardFourNoiseCeiling]]); it does not grow with $K$. Correlated universes have more mean
correlation ([[ClustMeanCorr]] against [[ClustRandomMeanCorr]]) and slightly more cointegrated pairs ([[ClustCointShare]]% against
[[ClustRandomCointShare]]%, p = [[ClustVsRandomCointP]]), but the premise is [[ClustPremise]] and the full-length reliability
[[ClustFull]] (random universes [[CardFiveFull]], p = [[ClustVsRandomWithinP]]).
""")

section("exp21")
md("""
### exp21: choosing within a band of half-lives

**Question.** The minimum-$\\nu$ basket reverts in sample in a day or two, mostly by chance. Do baskets with a "reasonable"
in-sample half-life hold better out of sample?
**Design.** Read-only on the datasets of exp08 and exp09. (1) Bands of in-sample half-life ([[cfg:BAND_EDGES]] days): share
of the candidates, out-of-sample half-life, persistence, return. (2) A rule: in each query, the minimum-$\\nu$ candidate
inside a band ([[cfg:BAND_RULES]]), against the unconstrained minimum, a random candidate in the band and a random
candidate.
""")
code('''
show_code("exp21_halflife_band", ["bands", "picks"])
''')
code('''
x = csv("exp21_halflife_band")
bd = x[x.part == "bands"]
display(table(bd[["family", "band", "candidates", "share", "median_oos_half_life", "median_oos_phi2", "median_oos_sharpe", "spearman"]]
              .rename(columns={"share": "share of candidates", "median_oos_half_life": "half-life out (days)",
                               "median_oos_phi2": "phi2 out", "median_oos_sharpe": "Sharpe out",
                               "spearman": "Spearman(half-life in, out) inside the band"}),
              {"candidates": "{:,.0f}", "share of candidates": "{:.3f}", "half-life out (days)": "{:.1f}", "phi2 out": "{:.3f}",
               "Sharpe out": "{:+.2f}", "Spearman(half-life in, out) inside the band": "{:+.3f}"}, caption="(1) Bands, random candidates"))
ru = x[x.part == "rule"]
sel = {"rule": "rule: minimum nu inside the band", "min_nu": "minimum nu", "random_band": "random in the band", "random_any": "random"}
rows = []
for (fam, band), g in ru.groupby(["family", "band"], sort=False):
    for s, lab in sel.items():
        h = g[g.selector == s]
        rows.append({"family": fam, "band": band, "selector": lab, "half-life in": h.half_life_is.median(),
                     "half-life out": h.oos_half_life.median(), "phi2 out": h.oos_phi2.median(), "Sharpe out": h.oos_sharpe.median(),
                     "p vs rule (phi2)": pv(h.p_oos_phi2_vs_rule.iloc[0]) if s != "rule" else ""})
display(table(pd.DataFrame(rows), {"half-life in": "{:.2f}", "half-life out": "{:.1f}", "phi2 out": "{:.3f}", "Sharpe out": "{:+.2f}"},
              caption="(2) The rule against the other selectors (medians over the queries)"))
''')
md("""
**Comment.** Out of sample the median half-life is about the same in every band of in-sample half-life: on the S&P 500
[[BandSpxTwofiveOosHl]], [[BandSpxFivetenOosHl]] and [[BandSpxTentwentyOosHl]] days in the three central bands (first
table), [[BandNoiseFivetenOosHl]] on noise. The rule picks the lower edge of its band and gives no advantage: with its first band on the
S&P 500 its out-of-sample half-life is [[BandRuleFivetwentySpxRuleHl]] days against [[BandRuleFivetwentySpxMinnuHl]] for
the unconstrained minimum (p = [[BandRuleFivetwentySpxMinnuHlVsRuleP]]).
""")

section("exp24")
md("""
<a id="exp24"></a>

### exp24: every selector on the same out-of-sample layer

**Question.** The comparison the supervisor asked for: the classical criterion and every surrogate on the same
walk-forward, with the same trading rule and the same costs.
**Design.** exp08's universes and candidates, test steps from [[cfg:BASE_FIRST_TEST_STEP]], training on every earlier step.
Each selector picks one support per step with data up to $t-1$; the weights are always the minimum-$\\nu$ eigenvector; the
basket is traded over the next [[TOut]] days with the frozen rule. Selectors: exhaustive minimum $\\nu$; greedy
(d'Aspremont 2011); SA+ELM (Racz and Fogarasi 2024, with our objective); random; ridge and LightGBM on $\\hat\\varphi^2$ and on
the Sharpe (exp10); GCN, GraphSAGE and GAT with features (exp18's architectures), retrained every [[FinalGnnEvery]] test steps;
the model transferred from the simulator (exp19).
""")
code('''
show_code("exp24_final_comparison", ["greedy_support", "anneal", "elm_fit"])
''')
code('''
d = csv("exp24_final_comparison")
summ, sel = d[d.part == "summary"], d[d.part == "selection"]
order = {"nu_min": "minimum nu (exhaustive)", "greedy": "greedy on nu", "sa_elm": "SA + ELM", "random": "random support",
         "ridge_phi": "ridge, label phi2", "ridge_sharpe": "ridge, label Sharpe", "lgbm_phi": "LightGBM, label phi2",
         "lgbm_sharpe": "LightGBM, label Sharpe", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT", "transfer": "transferred from the simulator"}
cols = {"hl_is": "half-life in", "var_is_rel": "variance in (rel.)", "phi2_oos": "phi2 out", "hl_oos": "half-life out",
        "net_total": "net %", "gross_total": "gross %", "costs_total": "costs %", "sharpe": "Sharpe",
        "profit_share": "steps in profit %", "vs_numin_p": "p vs minimum nu", "vs_random_p": "p vs random"}
for fam, lab in (("spx", "S&P 500"), ("sector", "sectors")):
    s = summ[summ.family == fam].set_index("selector").loc[list(order)]
    q = sel[sel.family == fam]
    t = s[list(cols)].rename(columns=cols)
    t["steps in profit %"] *= 100
    for c in ("p vs minimum nu", "p vs random"):
        t[c] = t[c].map(pv)
    t.insert(0, "selector", [order[k] for k in s.index])
    say(f"**{lab}**: steps {int(q.step.min())}-{int(q.step.max())} of {q.universe.nunique()} universes. Net, gross, costs: total over "
        f"the walk-forward, mean over the universes, % of the capital; Sharpe over the whole period; p: Wilcoxon per step on the net.")
    display(table(t, {"half-life in": "{:.2f}", "variance in (rel.)": "{:.2f}", "phi2 out": "{:.3f}", "half-life out": "{:.1f}",
                      "net %": "{:+.1f}", "gross %": "{:+.1f}", "costs %": "{:.1f}", "Sharpe": "{:+.2f}", "steps in profit %": "{:.0f}"}))
show_figure("final_equity")
''')
md("""
**Comment.** No selector beats the minimum-$\\nu$ basket or a random support. On the S&P 500 the minimum-$\\nu$ basket loses
[[FinalSpxNuminNet]]% of the capital over the test steps (Sharpe [[FinalSpxNuminSharpe]]), random supports [[FinalSpxRandomNet]]%;
the only p-values below 0.05 are against the models: LightGBM on $\\hat\\varphi^2$ (p = [[FinalSpxLgbmphiVsNuminP]] against
$\\nu$, [[FinalSpxLgbmphiVsRandomP]] against random) and the model transferred from the simulator (p = [[FinalSpxTransferVsRandomP]]
against random), about what chance gives over this many comparisons. The graph networks behave like LightGBM (GAT
[[FinalSpxGatSharpe]], GCN [[FinalSpxGcnSharpe]]). In the sectors the minimum-$\\nu$ basket loses [[FinalSectorNuminNet]]% and
the only positive net, LightGBM on the Sharpe with [[FinalSectorLgbmsharpeNet]]%, is not significant
(p = [[FinalSectorLgbmsharpeVsNuminP]]). Every selector picks baskets with an in-sample half-life of a few days that end out
of sample at the half-life of a random walk measured over the verification window. Search quality is not the issue: SA+ELM is within
[[FinalSpxGapSaelm]] of the exact minimum and greedy within [[FinalSpxGapGreedy]], and both trade like the exact minimum.
""")

section("exp25")
md("""
### exp25: variance floor, cleaned covariance, overfitting measures

**Question.** The minimum-$\\nu$ basket has [[FinalVarWfFull]] of the median in-sample variance (exp24, part d). Do the classical
remedies help: a variance floor (Cuturi and d'Aspremont 2016) or a cleaned covariance (Ledoit-Wolf shrinkage,
Marchenko-Pastur eigenvalue clipping)? And what do the standard overfitting measures say of the in-sample backtest?
**Design.** A: new selectors on exp24's layer: drop the supports whose in-sample variance is below the quantile $q$ of the
step ($q$ in [[cfg:DENOISE_FLOOR_QS]]) then minimum $\\nu$; minimum $\\nu$ with a cleaned $\\Gamma_0$; traded weights always
from the plain $\\Gamma_0$. B: the same on exp05's planted universes. C: Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014)
of the in-sample Sharpe of exp04's basket, and a walk-forward version of the probability of backtest overfitting.
""")
code('''
show_code("exp25_denoising", ["lw_clean", "mp_clean"])
''')
code('''
x = csv("exp25_denoising")
names = {"nu_min": "minimum nu", "random": "random support", "nu_floor_25": "floor q = 0.25", "nu_floor_50": "floor q = 0.50",
         "nu_floor_75": "floor q = 0.75", "nu_lw": "Ledoit-Wolf", "nu_mp": "Marchenko-Pastur"}
s = x[x.part == "summary"].copy()
s["selector"] = s.selector.map(names)
s["changed"] = 100 * pd.to_numeric(s.changed, errors="coerce")
s["vs_random_p"] = s.vs_random_p.map(pv)
display(table(s[["family", "selector", "var_is_rel", "phi2_oos", "hl_oos", "net_total", "sharpe", "changed", "vs_random_p"]]
              .rename(columns={"var_is_rel": "variance in (rel.)", "phi2_oos": "phi2 out", "hl_oos": "half-life out", "net_total": "net %",
                               "changed": "support changed (%)", "vs_random_p": "p vs random"}),
              {"variance in (rel.)": "{:.2f}", "phi2 out": "{:.3f}", "half-life out": "{:.1f}", "net %": "{:+.1f}", "Sharpe": "{:+.2f}",
               "sharpe": "{:+.2f}", "support changed (%)": "{:.0f}"}, caption="A. On exp24's layer"))
pl = x[x.part == "planted"]
rows = [{"half-life (days)": h, "planted first with nu (%)": 100 * (g.rank_nu == 1).mean(),
         "excluded by the floor (%)": 100 * g.excluded_by_floor.astype(str).eq("True").mean(),
         "first with Ledoit-Wolf (%)": 100 * (g.rank_nu_lw == 1).mean(), "first with Marchenko-Pastur (%)": 100 * (g.rank_nu_mp == 1).mean(),
         "planted variance / median": g.var_rel.median()} for h, g in pl.groupby("half_life")]
display(table(pd.DataFrame(rows), {"half-life (days)": "{:g}", "planted variance / median": "{:.2f}",
                                   **{c: "{:.0f}" for c in ("planted first with nu (%)", "excluded by the floor (%)",
                                                            "first with Ledoit-Wolf (%)", "first with Marchenko-Pastur (%)")}},
              caption="B. The planted basket of exp05"))
o = x[x.part == "overfit"]
display(table(pd.DataFrame([{"steps": len(o), "in-sample Sharpe (median)": o.sr_is.median(), "expected max by chance": o.sr0.median(),
                             "DSR median": o.dsr.median(), "DSR max": o.dsr.max(), "steps with DSR > 0.95": int((o.dsr > 0.95).sum())}]),
              {"in-sample Sharpe (median)": "{:.2f}", "expected max by chance": "{:.2f}", "DSR median": "{:.3f}", "DSR max": "{:.2f}"},
              caption="C. Deflated Sharpe Ratio of the in-sample backtest of exp04's minimum-nu basket"))
''')
md("""
**Comment.** Neither remedy helps (A). The floors pick baskets with more variance in and out of sample, but the out-of-sample
persistence does not change ([[DenoiseSpxFloorhighPhiOos]] with the highest floor against [[DenoiseSpxNuminPhiOos]] for minimum
$\\nu$); Ledoit-Wolf changes the support in [[DenoiseSpxLwChanged]]% of the steps although it moves the covariance by about
[[DenoiseSpxDeltaMedian]], and is worse than random (p = [[DenoiseSpxLwVsRandomP]]). The simulator explains why (B): a true
mean-reverting basket also has low variance, so the floor always excludes it ([[DenoisePlantedOneExcluded]]% at one day) and
Marchenko-Pastur loses it already at one day ([[DenoisePlantedOneNumpFirst]]% first against [[DenoisePlantedOneNuFirst]]% for
$\\nu$). In one window the true basket and the lucky one have the same signature. C: the in-sample Sharpe of the minimum-$\\nu$
basket, median [[DenoiseSrIs]], is below the maximum expected by chance over [[DenoiseTrials]] trials ([[DenoiseSrChance]]); the
Deflated Sharpe Ratio has median [[DenoiseDsrMedian]] and never passes 0.95 ([[DenoiseDsrShare]]% of the steps); in the
walk-forward version of the probability of backtest overfitting, the basket ends below the median out of sample in
[[DenoisePbo]]% of the steps.
""")

section("exp27")
md("""
### exp27: does the minimum of $\\nu$ beat chance? A reality check

**Question.** In a given window, before trading, can one tell whether the minimum of $\\nu$ is lower than what the same data
give without any dependence in time? (White's 2000 reality check, applied to $\\nu$ instead of returns.)
**Design.** $B$ replicas of the estimation window without time dependence; on each, the whole selection repeated and the
minimum kept; $p$ = (1 + replicas at least as low)/(B + 1). Main null: random signs (each day's vector of returns multiplied
by $\\pm 1$: same-day correlations, tails and volatility clusters kept); variant: whole days resampled. Simulator (power and
level), then S&P 500, sectors, Treasury yields, exchange rates and energy futures; trading only in the steps that pass.
""")
code('''
show_code("exp27_deflated_nu", ["deflate", "min_nu"])
''')
code('''
e = csv("exp27_deflated_nu")
labels = {"spx": "S&P 500", "sector": "sectors", "tsy": "Treasury", "fx_U1": "FX U1", "fx_U2": "FX U2", "fx_U3": "FX U3",
          "energy": "energy futures"}
rows = []
for ds, lab in labels.items():
    b, s = e[(e.part == "real") & (e.dataset == ds)], e[(e.part == "real_signs") & (e.dataset == ds)]
    rows.append({"data": lab, "steps": len(b), "supports": int(b.supports.median()), "replicas B": int(b.B.median()),
                 "beats chance, signs (%)": 100 * s.beats.astype(bool).mean(), "beats chance, days (%)": 100 * b.beats.astype(bool).mean()})
say(f"Share of steps in which the true minimum of nu beats chance at the level {cfg.DEFL_ALPHA:g}.")
display(table(pd.DataFrame(rows), {"supports": "{:,}", "beats chance, signs (%)": "{:.0f}", "beats chance, days (%)": "{:.0f}"}))
sim = []
for g in e[e.part == "simulator"].group.dropna().unique():
    b, s = e[(e.part == "simulator") & (e.group == g)], e[(e.part == "simulator_signs") & (e.group == g)]
    sim.append({"simulator": "random walks only" if g == "noise" else f"planted basket, half-life {g} days", "universes": len(b),
                "rejects, signs (%)": 100 * s.beats.astype(bool).mean(), "rejects, days (%)": 100 * b.beats.astype(bool).mean()})
display(table(pd.DataFrame(sim), {"rejects, signs (%)": "{:.0f}", "rejects, days (%)": "{:.0f}"}, caption="Power and level"))
''')
md("""
**Comment.** On [[cfg:DEFL_NOISE_UNIVERSES]] universes of random walks the test with random signs rejects in [[DeflSimNoiseBeatsSigns]]% of the cases:
it is prudent. Its power has the shape of the planted recovery of exp05 ([[DeflSimOneBeatsSigns]]% at one day,
[[DeflSimTwoBeatsSigns]]% at two, [[DeflSimFiveBeatsSigns]]% at five). On the Treasury curve the minimum beats chance in
[[DeflTsyBeatsSigns]]% of the steps; on the S&P 500 in [[DeflSpxBeatsSigns]]%, in the sectors [[DeflSectorBeatsSigns]]%,
in the exchange rates [[DeflFxutwoBeatsSigns]]-[[DeflFxuoneBeatsSigns]]%, in the energy futures [[DeflEnergyBeatsSigns]]% (with
resampled days [[DeflEnergyBeats]]%, almost all volatility clustering). The steps that pass do not hold better out of sample
(S&P 500: $\\hat\\varphi^2$ [[DeflPersistSpxSignsPhiBeat]] against [[DeflPersistSpxSignsPhiNot]], p = [[DeflPersistSpxSignsP]]).
The test is a gate, not a criterion: on equities it stays closed most of the time, which is the right answer.
""")
