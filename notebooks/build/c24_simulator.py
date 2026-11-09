section("exp17")
md("""
## 2.5 Learned surrogates on the simulator

On stocks there is nothing stable to learn. The simulator asks the opposite question: if the structure were there and
persisted, would a surrogate learn it and beat the classical criterion?

### exp17: realised label against the truth

**Design.** Each universe has [[NAssets]] series, and in each one a support of [[Cardinality]] stocks forms a mean-reverting
basket. Its half-life is between [[cfg:SIMSUR_HALF_LIFE@item:0]] and [[cfg:SIMSUR_HALF_LIFE@item:1]] days (log-uniform), above the threshold where $\\nu$ finds it alone (exp05). The planted
support changes by regime, with regimes of [[cfg:SIMSUR_LEVELS@item:0]] days, of [[cfg:SIMSUR_LEVELS@item:1@thousands]] days, or a single regime for the
whole sample (`src/simulate.planted_regimes`). Per level there are [[cfg:SIMSUR_TRAIN]] training and [[cfg:SIMSUR_TEST]] test universes of
[[cfg:SIMSUR_STEPS]] steps. Each query has [[cfg:SIMSUR_RANDOM@thousands]] random supports, the [[cfg:SIMSUR_TOP]] best by $\\nu$ and the
planted one. The planted support is always among the candidates. This is an advantage for the models, and I declare it: they
only have to reorder the candidates, without any search. The models are trained either on the realised $\\hat\\varphi^2$ or on
the truth (1 for the planted support). The references are $\\nu$ on the estimation window, $\\nu$ on the [[TIn]] + [[TOut]] days
that the surrogate's features see ($\\nu_\\ell$), and an "oracle" that orders the candidates by the realised label.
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
points("""
- With one regime, LightGBM trained on the realised label puts the planted support at median rank
  [[SimsurPermanentLgbmRank]]; $\\nu_\\ell$ puts it at [[SimsurPermanentNulongRank]].
- Even the oracle, which knows the realised label, reaches only rank [[SimsurPermanentOracleRank]]. The label is the problem.
- Trained on the truth, LightGBM reaches rank [[SimsurPermanentLgbmtruthRank]].
""")
md("""
**Comment.** Trained on the realised label, no model beats $\\nu_\\ell$. With permanent structure LightGBM puts the planted
support at median rank [[SimsurPermanentLgbmRank]] and ridge at [[SimsurPermanentRidgeRank]], against
[[SimsurPermanentNulongRank]] for $\\nu_\\ell$. $\\nu$ on the estimation window alone gives [[SimsurPermanentNuRank]]. The problem
is the label. Even ordering the candidates by the realised persistence, that is knowing the outcome, puts the planted support
only at rank [[SimsurPermanentOracleRank]]. Over one verification window, dozens of random walks look more mean-reverting than
the planted basket by chance. Trained on the truth, LightGBM brings it to rank [[SimsurPermanentLgbmtruthRank]]. It puts it
first in [[SimsurPermanentLgbmtruthTopone]]% of the queries, against [[SimsurPermanentNulongTopone]]% for $\\nu_\\ell$
(p = [[SimsurPermanentLgbmtruthVsNulongP]]). With the shortest regimes the truth helps little (rank [[SimsurShortLgbmtruthRank]]
against [[SimsurShortNulongRank]]), because the estimation window straddles two regimes.
""")

section("exp18")
md("""
<a id="exp18"></a>

### exp18: graph neural networks on the same simulator

**Question.** Does a GNN, which sees the market graph, do better than LightGBM on the truth, and does it also fail on the
realised label?
**Design.** exp17's universes, queries and split. The graph is built on the estimation window, with volatility, beta and mean
correlation on the nodes and correlation, partial correlation and cointegration on the edges. GCN and GraphSAGE use one
propagation per relation. GAT takes the three signed values as edge features. A candidate's score comes from the sum and max of
its [[Cardinality]] node embeddings, passed through a small MLP. The "+feat" variants also receive LightGBM's features. The
target is either the truth (softmax over the candidates) or the realised $\\hat\\varphi^2$ (MSE inside the query). I fixed the
hyperparameters in advance: [[cfg:GNN_PARAMS@item:layers]] layers of [[cfg:GNN_PARAMS@item:hidden]] units, [[cfg:GNN_PARAMS@item:heads]] heads for GAT, dropout
[[cfg:GNN_PARAMS@item:dropout]], learning rate [[cfg:GNN_PARAMS@item:lr]], weight decay [[cfg:GNN_PARAMS@item:weight_decay]], batches of [[cfg:GNN_PARAMS@item:batch]] queries, at
most [[cfg:GNN_PARAMS@item:max_epochs]] epochs with a patience of [[cfg:GNN_PARAMS@item:patience]], [[cfg:GNN_PARAMS@item:seeds]] seeds, and the last
[[cfg:GNN_PARAMS@item:val_universes]] training universes for validation. Before the main runs I did a permutation test, in which the "planted" support
of every training query is replaced by a random candidate.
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
points("""
- With features and the truth the graph networks match LightGBM: GCN rank [[GnnPermanentGcnfeattruthRank]], LightGBM
  [[SimsurPermanentLgbmtruthRank]].
- With the graph alone they learn nothing: rank [[GnnPermanentGcngraphtruthRank]].
- The permutation check passes: rank [[GnnPermutationRank]] of [[GnnPermutationCandidates]].
""")
md("""
**Comment.** The permutation test passes. With a random "planted" support in training, the true one ends at rank
[[GnnPermutationRank]] of [[GnnPermutationCandidates]] (last row), so nothing leaks from the way the data are built. With the
features and the truth the networks match LightGBM. With permanent structure GCN reaches rank [[GnnPermanentGcnfeattruthRank]]
against [[SimsurPermanentLgbmtruthRank]] for LightGBM (p = [[GnnPermanentGcnfeattruthVsLgbmtruthP]]). With the graph alone they
learn nothing: rank [[GnnPermanentGcngraphtruthRank]], and a validation loss at the level of a uniform guess. On the realised
label they do worse than $\\nu_\\ell$ (GAT [[GnnPermanentGatfeatrealizedRank]], p = [[GnnPermanentGatfeatrealizedVsNulongP]]).
Part A of exp19 shows why the graph cannot see the planted basket in this simulator.
""")

section("exp19")
md("""
### exp19: why the graph is blind here, and transfer to real data

**Question.** (A) Why does the graph alone not find the planted basket? (B) Take a model trained on the simulator's truth,
where the truth exists, and apply it to real data, where it is unknown. Does it rank real baskets well?
**Design.** A: on exp17's test universes I compare the correlation and partial correlation of the planted pairs with those of
the other pairs, and I count the share of pairs that Engle-Granger finds cointegrated. B: LightGBM is trained on the truth, on
the persistent levels, with each feature replaced by its percentile rank inside the query (so it is scale-free). It is then
applied unchanged to the Treasury curve (exp16's steps), the S&P 500 and the sectors (exp08). A *restricted* variant is trained
on queries without the [[cfg:SIMSUR_TOP]] best by $\\nu$.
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
points("""
- The planted pairs show no correlation ([[TransferPairsCorrPlanted]]), so the graph cannot see the basket.
- Transfer to the Treasury curve fails: Spearman [[TransferTsyAllModelSpearman]], against [[TransferTsyAllNuSpearman]] for
  $\\nu$.
- The simulator taught the model to avoid low $\\nu$, which is the wrong way on real yields.
""")
md("""
**Comment.** A: the planted basket exists only as a combination. Its pairs have a correlation of [[TransferPairsCorrPlanted]],
against [[TransferPairsCorrOther]] for the other pairs. The expected value is [[TransferPairsCorrTheory]], from $\\kappa$ between
[[TransferPairsKappaMin]] and [[TransferPairsKappaMax]]. Engle-Granger flags [[TransferPairsCointPlanted]]% of the planted pairs
and [[TransferPairsCointAll]]% of all pairs. By construction, the graph cannot see the basket.

B: the transfer fails. On the Treasury curve the transferred model has a Spearman of [[TransferTsyAllModelSpearman]], against
[[TransferTsyAllNuSpearman]] for $\\nu$ (p [[TransferTsyAllModelVsNuP]]). On the S&P 500 it scores [[TransferSpxAllModelSpearman]],
the same as $\\nu$ ([[TransferSpxAllNuSpearman]]). In the sectors it scores [[TransferSectorAllModelSpearman]], worse than $\\nu$
(p = [[TransferSectorAllModelVsNuP]]). The decile table shows the mechanism. In the simulator the lowest-$\\nu$ candidates are
mostly lucky noise, and the model learns to penalise them. On the Treasury curve they are the best baskets. The model learned a
rule that works in the simulator and points the wrong way on real yields. Even the restricted model, which never sees the
lowest-$\\nu$ candidates in training, reaches only [[TransferTsyAllModelSpearmanRestricted]] on the Treasury curve. Its score
resembles $-\\nu$ (correlation [[TransferTsyAgreeNuRestricted]]).
""")
