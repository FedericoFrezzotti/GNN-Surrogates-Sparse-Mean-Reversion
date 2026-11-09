section("exp08")
md("""
## 2.4 Learned surrogates on real data

A surrogate is a model that ranks candidate supports. Given a support and the data available at the decision date, it
estimates the support's out-of-sample persistence. I set this up as a learning-to-rank task. A *query* is a pair
(universe, decision date), its documents are the candidate supports, and the label is the out-of-sample $\\hat\\varphi^2$
(or the Sharpe of the frozen rule). The main metric is the Spearman correlation, inside a query, between the predicted and
the realised order.

### exp08: the dataset, and a univariate check

**Question.** I build the dataset that every surrogate uses. Before fitting any model, does a single feature predict the
label?
**Design.** The queries are the [[WfUniverses]] S&P 500 universes of exp04 and the Euro Stoxx sector sheets, with
[[WfSteps]] steps each. When a universe has at most [[cfg:DATASET_MAX_ALL@thousands]] supports, every support is a candidate.
Otherwise the candidates are [[cfg:DATASET_RANDOM@thousands]] random supports plus the [[cfg:DATASET_TOP]] best by $\\nu$. The
features come from the estimation window only (`src/features.py`). They are basket statistics, graph aggregates over the
support, and the previous step's $\\nu$ and realised persistence. The labels are $\\hat\\varphi^2$, the half-life, the net
return and the Sharpe over the next [[TOut]] days.

I checked non-anticipation on the pipeline itself (`experiments/check_leakage_exp08.py`). On [[LeakcheckSteps]] steps,
exp08's construction runs twice. It runs once on the true prices, and once on prices whose days from the decision date on
are replaced by an unrelated path. The candidates are the same in [[LeakcheckCandidatesSame]] steps, and all
[[LeakcheckFeatures]] features are identical in [[LeakcheckFeaturesIdentical]]. The labels differ in
[[LeakcheckLabelsDiffer]]. The positive control, a deliberate one-day leak, is found in [[LeakcheckLeaksFound]].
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
points("""
- No single feature predicts persistence.
- The best one on the S&P 500, the basket's volatility, has a median Spearman of [[DatasetBestPhiSpxSpearman]].
- In-sample $\\nu$ gives [[DatasetNuPhiSpx]].
""")
md("""
**Comment.** The first table counts the candidates in the dataset. No single feature predicts the label. For
$\\hat\\varphi^2$ on the S&P 500 the best feature is the volatility of the basket, with a median Spearman of
[[DatasetBestPhiSpxSpearman]]. In the sectors it is the largest Engle-Granger cointegration score between two assets of
the basket, with [[DatasetBestPhiSectorSpearman]]. In-sample $\\nu$ itself gives [[DatasetNuPhiSpx]] and
[[DatasetNuPhiSector]] in the two families. exp09 shows that even values this small need a fair null.

*Correction (26 October):* the check that ran inside exp08 compared two identical inputs, so it could not detect a leak.
The pipeline-level check, with its positive control, replaces it. No number changes.
""")

section("exp09")
md("""
### exp09: a fair null, the reliability of the label, a noise family

**Question.** Once the dependence between candidates is respected, are the univariate correlations of exp08 above
chance? And how repeatable is the label itself?
**Design.** (a) The null. Candidates share assets, so I drew a noise feature per *asset* and averaged it over the
support, [[cfg:DIAG_NULL_REPS]] times. (b) Reliability. For [[cfg:DIAG_RELIABILITY_N]] random candidates per query I split
the verification window in two halves and took the Spearman between the halves. Spearman-Brown brings it to full length,
and the ceiling is $\\sqrt{r}$. (c) The same dataset built on [[cfg:DIAG_NOISE_UNIVERSES]] universes of independent random
walks.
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
points("""
- Against a fair null only [[DiagPassingSpxPhi]] features pass on the S&P 500.
- The label barely repeats between the two halves: [[DiagHalfSpxPhi]].
- So no model can reach a Spearman above about [[DiagCeilingSpxPhi]].
""")
md("""
**Comment.** Against the honest null, [[DiagPassingSpxPhi]] features pass for $\\hat\\varphi^2$ on the S&P 500 and
[[DiagPassingSectorPhi]] in the sectors. To pass on the S&P 500 a feature needs a median Spearman of
[[DiagNullMedianSpxPhi]], which is comparable to the values of exp08. The label barely repeats. For $\\hat\\varphi^2$ the
correlation between the two halves of the verification window is [[DiagHalfSpxPhi]] on the S&P 500 and
[[DiagHalfSectorPhi]] in the sectors. The ceiling on what any predictor can reach is therefore [[DiagCeilingSpxPhi]] and
[[DiagCeilingSectorPhi]]. One limit: these halves are short, each being half of the verification window. exp11 measures
the same thing at longer horizons.
""")

section("exp10")
md("""
### exp10: the first models

**Question.** Does a learned ranker beat in-sample $\\nu$ and a random choice?
**Design.** I fixed a ladder of complexity in advance: random, $\\nu$, the best single feature (chosen on the training
steps), ridge, and LightGBM LambdaRank. For LambdaRank the relevance is the quintile of the label inside the query. Its
hyperparameters are fixed, with no tuning. The split is temporal. To test step $s$, the models are trained on every step
up to $s-1$, whose labels close exactly at the decision date. The first test step is [[cfg:BASE_FIRST_TEST_STEP]]. The
families are the S&P 500, the sectors and the noise family of exp09; the objectives are $\\hat\\varphi^2$ and the Sharpe.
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
points("""
- No model beats $\\nu$ on persistence. On the S&P 500 LightGBM gives [[BaseSpxPhiLgbmSpearman]], $\\nu$
  [[BaseSpxPhiNuSpearman]].
- The best median Spearman anywhere is [[BaseSectorPhiNuSpearman]], and it is $\\nu$'s.
- On noise every model is near zero (LightGBM [[BaseNoisePhiLgbmSpearman]]): the pipeline does not invent signal.
""")
md("""
**Comment.** No model exceeds a median Spearman of [[BaseSectorPhiNuSpearman]] on any target, and the one that reaches
it is $\\nu$ itself, in the sectors. On persistence no model beats $\\nu$ significantly. On the S&P 500, for instance,
LightGBM gives [[BaseSpxPhiLgbmSpearman]] and $\\nu$ [[BaseSpxPhiNuSpearman]]. On the Sharpe of the S&P 500 the single
feature and ridge do beat $\\nu$ (p [[BaseSpxSharpeSingleVsNuP]]). This happens only because $\\nu$ orders the candidates
the wrong way there ([[BaseSpxSharpeNuSpearman]]); against random the gain is a few hundredths. On the noise family every
model is near zero (LightGBM [[BaseNoisePhiLgbmSpearman]]), so the pipeline does not invent signal.
""")

section("exp11")
md("""
### exp11: the reliability of the label, at longer horizons

**Question.** Is there an out-of-sample measure of mean reversion that is a stable property of a basket?
**Design.** The universes and steps of exp08, with [[cfg:REL_N]] random supports per query and in-sample weights. For
each horizon $H$ of [[cfg:REL_HORIZONS@list]] days, I split the period after the decision in two halves and measured every
candidate on each. The measures are $\\hat\\varphi^2$, the variance ratio at [[cfg:REL_VR_LAG]] days, the zero crossings,
the Dickey-Fuller $t$ and the Sharpe of the frozen rule. The volatility serves as a positive control. I computed two
reliabilities. Within a query, it is the Spearman between the halves over the candidates of that query. Between queries,
I correlated the medians of the queries across queries.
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
points("""
- Persistence does not repeat between the two halves: correlation [[RelSpxPhiHalfyearWithin]].
- Volatility does: [[RelSpxVolHalfyearWithin]].
- The same holds at every horizon and for every measure of mean reversion.
- So there is almost nothing to learn.
""")
md("""
**Comment.** Within a query the out-of-sample persistence does not repeat. At the shortest horizon the correlation
between the halves is [[RelSpxPhiHalfyearWithin]] on the S&P 500 and [[RelSectorPhiHalfyearWithin]] in the sectors. It
stays near zero at every horizon, for every measure of mean reversion and for the Sharpe. The method itself works, since
the volatility of the same baskets repeats ([[RelSpxVolHalfyearWithin]], [[RelSpxVolYearWithin]] and
[[RelSpxVolTwoyearsWithin]] at the three horizons). Between queries, part of the level repeats at the shortest horizon
([[RelSpxPhiHalfyearBetween]] on the S&P 500). Some periods are more mean-reverting than others for every basket. This says
something about *when*, but nothing about *which* basket. The one exception is the variance ratio in the sectors at long
horizons ([[RelSectorVrTwoyearsWithin]]), and exp12 shows where it comes from. exp13 (part E) shows that the test would see
heterogeneous half-lives if they were there.
""")

section("exp12")
md("""
### exp12: where the stable part of the variance ratio comes from

**Question.** In the sectors, part of VR(10) repeats. Is that part a property of the combination, which is what $\\nu$
looks for, or of the single stocks?
**Design.** I took the candidates of exp11 at its two longer horizons and split the basket's VR in two parts. The
*implied* VR is the one the basket would have if its stocks were independent, computed from the stocks' own VRs. The
cross-asset part is the VR minus the implied one. For each part I measured the reliability, and I checked how well
in-sample features predict the out-of-sample VR.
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
points("""
- In the sectors the variance ratio repeats a little: [[VrSectorTwoyearsBasket]].
- That part comes from the single stocks ([[VrSectorTwoyearsImplied]]), not from the combination ([[VrSectorTwoyearsCross]]).
""")
md("""
**Comment.** In the sectors at 500 days the basket's VR repeats with [[VrSectorTwoyearsBasket]]. The VR implied by the
single stocks repeats more ([[VrSectorTwoyearsImplied]]), and the cross-asset part much less ([[VrSectorTwoyearsCross]]).
I read the stable part as the serial correlation of individual stocks. It does not come from the combination that $\\nu$
and cointegration look for.
""")

section("exp15")
md("""
### exp15: longer estimation windows

**Question.** In the simulator, longer windows recover slower baskets (exp13 part A). Do they help on real data?
**Design.** Estimation windows of [[cfg:LONG_T_INS@list]] days, moving forward by [[TOut]] days at each step. To compare like
with like, I measured everything on the steps shared by all windows. The measures are the premise of exp01 (the Spearman
of $\\nu$ with $\\hat\\varphi^2$), the out-of-sample percentile of the minimum-$\\nu$ support, and its overlap with the
previous step. The families are the S&P 500 with [[NAssets]] stocks, the sectors, and the S&P 500 with
[[cfg:LONG_N_SMALL]] stocks.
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
points("""
- Longer windows do not help on the S&P 500: premise [[LongSpxthirtyFouryearsSharedSpearman]] with the longest,
  [[LongSpxthirtyOneyearSharedSpearman]] with the shortest.
- In the sectors it rises a little ([[LongSectorFouryearsSharedSpearman]]), but the chosen basket is no more persistent.
""")
md("""
**Comment.** The longest estimation window does not help on the S&P 500. On the shared steps the premise is
[[LongSpxthirtyFouryearsSharedSpearman]], against [[LongSpxthirtyOneyearSharedSpearman]] with the shortest window. The
best basket ends at percentile [[LongSpxthirtyFouryearsSharedPctBest]] out of sample. In the sectors the correlation is a
little higher with the longest window ([[LongSectorFouryearsSharedSpearman]]). The chosen basket, however, is no more
persistent: [[LongSectorFouryearsSharedPhiBest]] against [[LongSectorFouryearsSharedPhiRandom]] for random supports. In
the simulator the planted basket lasts the whole window. In the data there is no structure that lasts that long.
""")

section("exp20")
md("""
### exp20: why [[Cardinality]] stocks, why [[NAssets]] at random?

**Question.** Do the premise and the reliability of the label depend on the cardinality $K$ or on drawing universes at
random?
**Design.** (a) $K$ = [[cfg:CARD_KS@list]] on the windows of exp01, against one panel of random walks per window. The draws
are the same, so $K$ = [[Cardinality]] gives exp01 back. (b) Correlated universes. Each is made of a seed stock
and the [[NAssets]] - 1 stocks most correlated with it over the estimation window. I compared them with exp01's random
universes and with noise.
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
points("""
- The premise stays near zero for every $K$: from [[CardSixPremise]] to [[CardThreePremise]].
- Noise gives [[CardFiveNoisePremise]].
- Correlated universes do not help either: premise [[ClustPremise]].
""")
md("""
**Comment.** With $K$ = [[cfg:CARD_KS@list]] the premise stays between [[CardSixPremise]] and [[CardThreePremise]]. That is
like noise, which gives [[CardFiveNoisePremise]] at $K$ = [[Cardinality]]. The ceiling of the label goes from
[[CardSixCeiling]] to [[CardThreeCeiling]] (noise up to [[CardFourNoiseCeiling]]), and it does not grow with $K$.
Correlated universes have a higher mean correlation ([[ClustMeanCorr]] against [[ClustRandomMeanCorr]]). They also have
slightly more cointegrated pairs ([[ClustCointShare]]% against [[ClustRandomCointShare]]%, p = [[ClustVsRandomCointP]]).
Their premise, however, is [[ClustPremise]]. Their full-length reliability is [[ClustFull]], against [[CardFiveFull]] for
random universes (p = [[ClustVsRandomWithinP]]).
""")

section("exp21")
md("""
### exp21: choosing within a band of half-lives

**Question.** The minimum-$\\nu$ basket reverts in sample in a day or two, mostly by chance. Do baskets with a "reasonable"
in-sample half-life hold better out of sample?
**Design.** This experiment only reads the datasets of exp08 and exp09. (1) Bands of in-sample half-life
(edges at [[cfg:BAND_EDGES@list]] days). For each band I report the share of the candidates and their out-of-sample half-life,
persistence and return. (2) A rule. In each query it picks the minimum-$\\nu$ candidate inside a band
([[cfg:BAND_RULES@list]] days). I compared it with the unconstrained minimum, a random candidate in the band and a random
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
points("""
- Out of sample the half-life is about the same in every band: [[BandSpxTwofiveOosHl]] to [[BandSpxTentwentyOosHl]] days on
  the S&P 500.
- The band rule gives [[BandRuleFivetwentySpxRuleHl]] days, the plain minimum [[BandRuleFivetwentySpxMinnuHl]]
  (p = [[BandRuleFivetwentySpxMinnuHlVsRuleP]]).
""")
md("""
**Comment.** Out of sample the median half-life is about the same in every band of in-sample half-life. On the S&P 500
it is [[BandSpxTwofiveOosHl]], [[BandSpxFivetenOosHl]] and [[BandSpxTentwentyOosHl]] days in the three central bands
(first table). On noise it is [[BandNoiseFivetenOosHl]]. The rule picks the lower edge of its band and gives no advantage.
With its first band on the S&P 500, its out-of-sample half-life is [[BandRuleFivetwentySpxRuleHl]] days, against
[[BandRuleFivetwentySpxMinnuHl]] for the unconstrained minimum (p = [[BandRuleFivetwentySpxMinnuHlVsRuleP]]).
""")

section("exp24")
md("""
<a id="exp24"></a>

### exp24: every selector on the same out-of-sample layer

**Question.** This is the comparison the supervisor asked for. How do the classical criterion and every surrogate do on
the same walk-forward, with the same trading rule and the same costs?
**Design.** exp08's universes and candidates, with test steps from [[cfg:BASE_FIRST_TEST_STEP]] and training on every
earlier step. Each selector picks one support per step with data up to $t-1$. The weights are always the minimum-$\\nu$
eigenvector, and the basket is traded over the next [[TOut]] days with the frozen rule. The selectors are the exhaustive
minimum of $\\nu$, greedy search (d'Aspremont 2011), SA+ELM (Racz and Fogarasi 2024, with the objective used here) and a
random support. Then come ridge and LightGBM on $\\hat\\varphi^2$ and on the Sharpe (exp10). Then GCN, GraphSAGE and GAT
with features (exp18's architectures), retrained every [[FinalGnnEvery]] test steps. The last is the model transferred
from the simulator (exp19).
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
points("""
- No selector beats minimum $\\nu$, and none beats a random support.
- On the S&P 500 minimum $\\nu$ nets [[FinalSpxNuminNet]]% (Sharpe [[FinalSpxNuminSharpe]]), random supports
  [[FinalSpxRandomNet]]%.
- The graph networks behave like LightGBM: Sharpe [[FinalSpxGatSharpe]] for GAT, [[FinalSpxGcnSharpe]] for GCN.
- The search is not the problem: SA+ELM gets within [[FinalSpxGapSaelm]] of the exact minimum.
""")
md("""
**Comment.** No selector beats the minimum-$\\nu$ basket, and none beats a random support. On the S&P 500 the
minimum-$\\nu$ basket ends the test steps with a net [[FinalSpxNuminNet]]% of the capital (Sharpe [[FinalSpxNuminSharpe]]),
and random supports with [[FinalSpxRandomNet]]%. The three p-values below 0.05 all go against a learned model. LightGBM on
$\\hat\\varphi^2$ does worse than $\\nu$ (p = [[FinalSpxLgbmphiVsNuminP]]) and than random (p = [[FinalSpxLgbmphiVsRandomP]]).
The model transferred from the simulator does worse than random (p = [[FinalSpxTransferVsRandomP]]). That is about as many
as I would expect by chance with this many comparisons. The graph networks behave like LightGBM, with a Sharpe of
[[FinalSpxGatSharpe]] for GAT and [[FinalSpxGcnSharpe]] for GCN.

In the sectors the minimum-$\\nu$ basket ends with a net [[FinalSectorNuminNet]]%. The only positive net is LightGBM on the
Sharpe, with [[FinalSectorLgbmsharpeNet]]%, and it is not significant (p = [[FinalSectorLgbmsharpeVsNuminP]]). Every
selector picks baskets with an in-sample half-life of a few days. Out of sample these baskets end at the half-life of a
random walk measured over the verification window. The quality of the search is not the problem. SA+ELM gets within
[[FinalSpxGapSaelm]] of the exact minimum and greedy within [[FinalSpxGapGreedy]], and both trade like the exact minimum.
""")

section("exp25")
md("""
### exp25: variance floor, cleaned covariance, overfitting measures

**Question.** The minimum-$\\nu$ basket has [[FinalVarWfFull]] of the median in-sample variance (exp24, part d). Do the
classical remedies help? I mean a variance floor (Cuturi and d'Aspremont 2016) or a cleaned covariance (Ledoit-Wolf
shrinkage, Marchenko-Pastur eigenvalue clipping). And what do the standard overfitting measures say of the in-sample
backtest?
**Design.** A: new selectors on exp24's layer. The floor drops the supports whose in-sample variance is below the
quantile $q$ of the step ($q$ = [[cfg:DENOISE_FLOOR_QS@list]]), then takes the minimum $\\nu$. The cleaning takes the minimum
$\\nu$ computed with a cleaned $\\Gamma_0$. In both cases the traded weights come from the plain $\\Gamma_0$. B: the same
on exp05's planted universes. C: the Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014) of the in-sample Sharpe of
exp04's basket, and a walk-forward version of the probability of backtest overfitting.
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
points("""
- Neither a variance floor nor a cleaned covariance helps: persistence [[DenoiseSpxFloorhighPhiOos]] with the highest floor,
  [[DenoiseSpxNuminPhiOos]] for minimum $\\nu$.
- In the simulator the floor excludes a true one-day basket in [[DenoisePlantedOneExcluded]]% of the cases.
- The Deflated Sharpe Ratio has median [[DenoiseDsrMedian]]: the in-sample Sharpe is what chance gives.
""")
md("""
**Comment.** Neither remedy helps (A). The floors pick baskets with more variance, in and out of sample, but the
out-of-sample persistence does not change. It is [[DenoiseSpxFloorhighPhiOos]] with the highest floor, against
[[DenoiseSpxNuminPhiOos]] for minimum $\\nu$. Ledoit-Wolf moves the covariance by only about [[DenoiseSpxDeltaMedian]], yet
it changes the support in [[DenoiseSpxLwChanged]]% of the steps. It is also worse than random (p = [[DenoiseSpxLwVsRandomP]]).

The simulator explains why (B). A true mean-reverting basket also has low variance, so the floor always excludes it
([[DenoisePlantedOneExcluded]]% at one day). Marchenko-Pastur loses it already at one day: the planted basket comes first in
[[DenoisePlantedOneNumpFirst]]% of the cases, against [[DenoisePlantedOneNuFirst]]% for $\\nu$. Within one window, the
true basket and the lucky one have the same signature.

In C, the median in-sample Sharpe of the minimum-$\\nu$ basket is [[DenoiseSrIs]]. That is below the maximum expected by
chance over [[DenoiseTrials]] trials ([[DenoiseSrChance]]). The Deflated Sharpe Ratio has median [[DenoiseDsrMedian]] and
never passes 0.95 ([[DenoiseDsrShare]]% of the steps). In the walk-forward version of the probability of backtest
overfitting, the basket ends below the median out of sample in [[DenoisePbo]]% of the steps.
""")

section("exp27")
md("""
### exp27: does the minimum of $\\nu$ beat chance? A reality check

**Question.** In a given window, before trading, can one tell whether the minimum of $\\nu$ is lower than what the same data
give without any dependence in time? This is White's 2000 reality check, applied to $\\nu$ instead of returns.
**Design.** I built $B$ replicas of the estimation window without time dependence. On each I repeated the whole selection
and kept the minimum, and $p$ = (1 + replicas at least as low)/(B + 1). The main null uses random signs: each day's vector
of returns is multiplied by $\\pm 1$, which keeps same-day correlations, tails and volatility clusters. A variant
resamples whole days. I ran the test first on the simulator (power and level), then on the S&P 500, the sectors, Treasury
yields, exchange rates and energy futures. Trading happens only in the steps that pass.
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
points("""
- On random walks the test never rejects ([[DeflSimNoiseBeatsSigns]]%), so it is conservative.
- The minimum of $\\nu$ beats chance on the Treasury curve in [[DeflTsyBeatsSigns]]% of the steps.
- On the S&P 500 only in [[DeflSpxBeatsSigns]]%.
- So on stocks there is usually nothing to select.
""")
md("""
**Comment.** On pure random walks the test with random signs never rejects ([[DeflSimNoiseBeatsSigns]]% of
[[cfg:DEFL_NOISE_UNIVERSES]] universes), so it is conservative. Its power falls with the half-life in the same way as the
planted recovery of exp05: [[DeflSimOneBeatsSigns]]% at one day, [[DeflSimTwoBeatsSigns]]% at two, [[DeflSimFiveBeatsSigns]]%
at five. On the Treasury curve the minimum of $\\nu$ beats chance in [[DeflTsyBeatsSigns]]% of the steps. On stocks it does
so in [[DeflSpxBeatsSigns]]% of the steps on the S&P 500 and [[DeflSectorBeatsSigns]]% in the sectors. The exchange rates
give [[DeflFxutwoBeatsSigns]]-[[DeflFxuoneBeatsSigns]]% and the energy futures [[DeflEnergyBeatsSigns]]%. With resampled
days the energy futures reach [[DeflEnergyBeats]]%, almost all of it volatility clustering. The steps that pass do not hold
up better out of sample (S&P 500: $\\hat\\varphi^2$ [[DeflPersistSpxSignsPhiBeat]] against [[DeflPersistSpxSignsPhiNot]],
p = [[DeflPersistSpxSignsP]]). I read the test as a check of whether there is anything to select at all. On equities the
answer is no in most steps.
""")
