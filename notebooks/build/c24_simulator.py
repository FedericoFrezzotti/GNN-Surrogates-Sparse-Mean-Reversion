section("exp17")
md("""
## 2.5 Learned surrogates on the simulator

On stocks there is nothing stable to learn. The simulator answers the opposite question: if the structure were there and
persisted, would a surrogate learn it, and beat the classical criterion?

### exp17: realised label against the truth

**Design.** Universes of [[NAssets]] series in which a support of [[Cardinality]] stocks forms a basket with a half-life in
[[cfg:SIMSUR_HALF_LIFE]] days (above the threshold where $\\nu$ finds it alone, exp05); the planted support changes by
regime, with regime lengths [[cfg:SIMSUR_LEVELS]] days (None: one regime for ever; `src/simulate.planted_regimes`). Per level, [[cfg:SIMSUR_TRAIN]] training and
[[cfg:SIMSUR_TEST]] test universes of [[cfg:SIMSUR_STEPS]] steps. Candidates per query: [[cfg:SIMSUR_RANDOM]] random supports,
the [[cfg:SIMSUR_TOP]] best by $\\nu$ and the planted one (always present: the task is to reorder, not to search, a declared
advantage). Models trained on the realised $\\hat\\varphi^2$ or on the truth (1 for the planted support); references: $\\nu$
on the estimation window and on the [[TIn]] + [[TOut]] days the surrogate's features see ($\\nu_\\ell$), and an "oracle" ordering by the
realised label.
""")
code('''
show_code("exp17_sim_surrogate", ["fit_lgbm_truth", "query_metrics"])
''')
code('''
s17 = csv("exp17_sim_surrogate")
models = {"nu": "nu, estimation window", "nu375": "nu, 375 days", "prev_phi2": "previous step's phi2",
          "ridge": "ridge, realised phi2", "lgbm": "LightGBM, realised phi2", "ridge_h500": "ridge, phi2 over 500 days",
          "ridge_truth": "ridge, truth", "lgbm_truth": "LightGBM, truth", "oracle": "oracle: order by realised phi2"}
levels = {"250": "regimes of 250 days", "1000": "regimes of 1,000 days", "none": "one regime"}
rows = []
for m, lab in models.items():
    g = s17[s17.model == m]
    row = {"model": lab}
    for lv, lvlab in levels.items():
        h = g[g.level.astype(str) == lv]
        row[(lvlab, "median rank")] = h["rank"].median()
        row[(lvlab, "first %")] = 100 * h.top1.astype(bool).mean()
    rows.append(row)
t = pd.DataFrame(rows).set_index("model")
t.columns = pd.MultiIndex.from_tuples(t.columns)
cand = s17[s17.model == "nu"].candidates.median()
say(f"Rank of the planted support among about {cand:.0f} candidates per test query (1 = top); "
    f"{len(s17[(s17.model == 'nu') & (s17.level.astype(str) == 'none')])} test queries per level.")
display(table(t, "{:.0f}", index=True))
show_figure("sim_surrogate")
''')
md("""
**Comment.** Trained on the realised label, no model beats $\\nu_\\ell$: with permanent structure LightGBM ranks the planted
support at [[SimsurPermanentLgbmRank]] and ridge at [[SimsurPermanentRidgeRank]], against [[SimsurPermanentNulongRank]] for
$\\nu_\\ell$ ([[SimsurPermanentNuRank]] for $\\nu$ on the estimation window). The reason is the label: even ordering the candidates
by the realised persistence, i.e. knowing the outcome, puts the planted support only at [[SimsurPermanentOracleRank]], because
dozens of random walks look more mean-reverting over one verification window by chance. Trained on the truth, LightGBM brings it to
[[SimsurPermanentLgbmtruthRank]] and first in [[SimsurPermanentLgbmtruthTopone]]% of the queries, against
[[SimsurPermanentNulongTopone]]% for $\\nu_\\ell$ (p = [[SimsurPermanentLgbmtruthVsNulongP]]). With the shortest regimes the truth
helps little (rank [[SimsurShortLgbmtruthRank]] against [[SimsurShortNulongRank]]): the estimation window straddles two regimes.
""")

section("exp18")
md("""
<a id="exp18"></a>

### exp18: graph neural networks on the same simulator

**Question.** Does a GNN, which sees the market graph, do better than LightGBM on the truth, and does it also fail on the
realised label?
**Design.** exp17's universes, queries and split. Graph of the estimation window (nodes: volatility, beta, mean correlation;
edges: correlation, partial correlation, cointegration). GCN and GraphSAGE with one propagation per relation, GAT with the
three signed values as edge features; a candidate's score from the sum and max of its [[Cardinality]] node embeddings and a
small MLP; "+feat" also receives LightGBM's features. Targets: truth (softmax over the candidates) or realised $\\hat\\varphi^2$
(MSE inside the query). Hyperparameters fixed in advance ([[cfg:GNN_PARAMS]]). First a permutation test: the "planted" support
of every training query replaced by a random candidate.
""")
code('''
show_code("exp18_gnn", ["Relational", "EdgeGAT", "loss_fn"])
''')
code('''
g18 = csv("exp18_gnn")
arch = {"gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT"}
var = {"feat_truth": "+feat, truth", "graph_truth": "graph only, truth", "feat_realized": "+feat, realised phi2"}
levels = {"250": "regimes of 250 days", "1000": "regimes of 1,000 days", "none": "one regime"}
rows = []
for a, alab in arch.items():
    for v, vlab in var.items():
        g = g18[g18.model == f"{a}_{v}"]
        row = {"network": alab, "input, target": vlab}
        for lv, lvlab in levels.items():
            h = g[g.level.astype(str) == lv]
            row[f"{lvlab}: median rank"] = h["rank"].median()
            row[f"{lvlab}: first %"] = 100 * h.top1.astype(bool).mean()
        rows.append(row)
perm = g18[g18.model == "gcn_feat_truth_permuted"]
rows.append({"network": "GCN", "input, target": "+feat, PERMUTED truth (one regime)",
             "one regime: median rank": perm["rank"].median(), "one regime: first %": 100 * perm.top1.astype(bool).mean()})
display(table(pd.DataFrame(rows), {c: "{:.0f}" for c in pd.DataFrame(rows).columns[2:]}))
tr = csv("exp18_gnn_training")
vl = tr[tr.model.str.contains("graph_truth")].groupby(["model", "level"]).val_loss.median().unstack("level")
vl = vl.rename(index={"gcn_graph_truth": "GCN, graph only", "sage_graph_truth": "GraphSAGE, graph only",
                      "gat_graph_truth": "GAT, graph only"}, columns=levels)[list(levels.values())]
vl.index.name, vl.columns.name = "network", None
cand = csv("exp17_sim_surrogate").query("model == 'nu'").candidates.median()
display(table(vl, "{:.2f}", index=True,
              caption=f"Validation loss of the graph-only networks (uniform guess: ln {cand:.0f} = {np.log(cand):.2f})"))
show_figure("gnn_sim")
''')
md("""
**Comment.** The permutation test passes: with a random "planted" support in training the true one ends at rank
[[GnnPermutationRank]] of [[GnnPermutationCandidates]] (last row), so nothing leaks from the construction of the data. With the
features and the truth the networks match LightGBM (permanent structure: GCN rank [[GnnPermanentGcnfeattruthRank]], LightGBM
[[SimsurPermanentLgbmtruthRank]], p = [[GnnPermanentGcnfeattruthVsLgbmtruthP]]); with the graph alone they learn nothing (rank
[[GnnPermanentGcngraphtruthRank]], validation loss at the level of a uniform guess); on the realised label they do worse than
$\\nu_\\ell$ (GAT [[GnnPermanentGatfeatrealizedRank]], p = [[GnnPermanentGatfeatrealizedVsNulongP]]). exp19 (part A) shows why the
graph cannot see the planted basket in this simulator.
""")

section("exp19")
md("""
### exp19: why the graph is blind here, and transfer to real data

**Question.** (A) Why does the graph alone not find the planted basket? (B) A model trained on the simulator's truth, where it
exists, applied to real data, where it is unknown: does it rank real baskets well?
**Design.** A: on exp17's test universes, correlation and partial correlation of the planted pairs against the others, and the
share of pairs cointegrated by Engle-Granger. B: LightGBM on the truth with features replaced by their percentile rank inside the
query (scale-free), trained on the persistent levels; applied unchanged to the Treasury curve (exp16's steps), the S&P 500 and the
sectors (exp08). A *restricted* variant is trained on queries without the [[cfg:SIMSUR_TOP]] best by $\\nu$.
""")
code('''
show_code("exp19_transfer", ["within_query", "deciles"])
''')
code('''
x = csv("exp19_transfer")
real = x[(x["sample"] == "all") & x.dataset.isin(["tsy", "spx", "sector"])]
names = {"transfer": "transferred", "transfer_restricted": "transferred, restricted", "nu": "nu", "nu375": "nu, 375 days",
         "random": "random"}
t = real.pivot_table(index="model", columns="dataset", values="spearman", aggfunc="median").loc[list(names), ["tsy", "spx", "sector"]]
t.index = [names[k] for k in t.index]
t.columns = ["Treasury", "S&P 500", "sectors"]
say("Median Spearman between score and out-of-sample persistence (sign chosen so that positive is good), every step.")
display(table(t, "{:+.3f}", index=True))
dec = (x[(x["sample"] == "deciles")]
       .assign(dataset=lambda d: d.dataset.map({"sim": "simulator", "tsy": "Treasury"}),
               model=lambda d: d.model.map({"transfer": "transferred", "transfer_restricted": "restricted"}),
               decile=lambda d: d.decile.astype(int))
       .pivot_table(index="decile", columns=["dataset", "model"], values="mean_score"))
display(table(dec, "{:+.2f}", index=True, caption="Mean score of the transferred models per decile of the nu rank inside the query "
              "(decile 1 = lowest nu)"))
''')
md("""
**Comment.** A: the planted basket exists only as a combination. Its pairs have a correlation of [[TransferPairsCorrPlanted]]
(others [[TransferPairsCorrOther]], expected [[TransferPairsCorrTheory]] from $\\kappa$ between [[TransferPairsKappaMin]] and
[[TransferPairsKappaMax]]), and Engle-Granger flags [[TransferPairsCointPlanted]]% of the planted pairs against [[TransferPairsCointAll]]%
of all pairs: invisible to the graph by construction. B: the transfer fails. On the Treasury curve the transferred model has
[[TransferTsyAllModelSpearman]] against [[TransferTsyAllNuSpearman]] for $\\nu$ (p [[TransferTsyAllModelVsNuP]]); on the S&P 500
[[TransferSpxAllModelSpearman]] like $\\nu$ ([[TransferSpxAllNuSpearman]]); in the sectors [[TransferSectorAllModelSpearman]], worse
than $\\nu$ (p = [[TransferSectorAllModelVsNuP]]). The decile table shows the mechanism: in the simulator the lowest-$\\nu$
candidates are mostly lucky noise and the model learns to penalise them; on the Treasury curve they are the best baskets. A
shortcut learned in one world reverses in another. Even the restricted model, without that shortcut, reaches only
[[TransferTsyAllModelSpearmanRestricted]] on the Treasury curve, and its score resembles $-\\nu$ (correlation
[[TransferTsyAgreeNuRestricted]]).
""")
