# exp38d - Does exp38's GraphSAGE filter use its graph? A post hoc diagnostic: preregistration

Written on 2026-11-01 at 20:53, before any run on the test steps 22-41. Script: experiments/exp38d_graph_null.py.

## What this is

A diagnostic addendum to exp38, decided after the results of exp38, exp38b and exp38c: post hoc, and declared so
everywhere. It does not change exp38's preregistered outcomes (S1 no, S2 yes, S3 not applicable).

The question: does the trained GraphSAGE filter of exp38 depend on its graph? The same network, not retrained, is
given a wrong graph, and the guided search is run again with the same seeds. If the search gets worse, the network
uses the graph. It is the permutation importance of the course of Statistics of Financial Markets (Guizzardi,
slide 173: one input shuffled, everything else fixed, and the loss measured), applied to the graph. It is not the
DeepSets baseline, which would ask whether a network trained without the graph does as well; here the question is
whether the network trained with the graph uses it.

## What was seen before this file

- exp38: on the spread at B = 1,000 the GraphSAGE filter has a lower regret than the LightGBM filter (0.055 against
  0.078, median paired difference -0.029, GraphSAGE lower in 15 of 20 windows, Holm p = 0.019); on nu 0.226 against
  0.250 (p = 0.13).
- exp38b: at the same configuration the difference is never significant; at each filter's best configuration it is
  0.049 against 0.059 (p = 0.35). As a predictor of the gains of new moves GraphSAGE is worse than LightGBM
  (Spearman 0.81 against 0.90 on the spread).
- exp38c: the learned pre-selection is no better than a classical one.
- While designing null A: the edge counts of the true graphs of test steps 22, 30 and 41 (no run of any method, no
  regret): the literal recipe "k random neighbours per asset, symmetrised as the true graph" gives 16-26% more
  edges than the true graph, because in the true graph many choices are mutual (30-48% of the edges).
- The trial (training steps 17-18, 1 seed, 2 draws; results/exp38d_trial_log.txt): times, and the checks of the
  null graphs.

## Conditions (exp38's)

- Test steps 22-41 (20 windows), B = 1,000 exact evaluations, both objectives (spread and nu), 5 seeds.
- exp38's final GraphSAGE model, not retrained, at the filter configuration chosen in exp38's tuning (the one of
  S2): nu m = 4, phi = 0.01; spread m = 16, phi = 0.1. Its graph's k, chosen in exp38: 10 for nu, 30 for the spread.
- The LightGBM filter of exp38 at its configuration (nu m = 64, phi = 0.01; spread m = 4, phi = 0.4), as the
  reference.
- exp38's search seeds (stream S_TEST): every run with a null graph uses the same random stream as the run with the
  true graph of the same window, objective and seed, so the graph is the only difference.
- Normalised regret as in exp38: exp38's best known f* of the test window (lowered by an exp38d run if one is
  lower; the number of such pairs is reported) and exp38's median of random supports; per window the mean over the
  seeds.

## Part 0. Reproduction

With the true graph, the GraphSAGE and LightGBM cells must give exp38's test runs exactly (value, support and
evaluations): 2 filters x 2 objectives x 20 windows x 5 seeds = 400 runs, 400/400. The node embeddings computed by
this script's graph function on the true graph must equal exp38's. If not, the experiment stops and is reported.

## Part 1. Two wrong graphs

The true graph of a date joins each asset to its k neighbours by |correlation| of the window's returns,
symmetrised (an edge if either end chose it), with the window's |correlation| as edge weight (GraphSAGE's mean
aggregation uses the row-normalised weights; it uses no other edge attribute). Unchanged: the nodes, their 18
features and their standardisation, the move features, the network's weights. Only which edges exist changes; every
edge of a null graph takes the current window's |correlation| of the pair it joins.

- Null A, random graph. Deviation from the literal recipe, decided before any test run: since "k random neighbours
  per asset, symmetrised" gives 16-26% more edges than the true graph, and the check asks for the same number of
  edges, null A is the true graph rewired at random by double-edge swaps (a-b, c-d -> a-d, c-b, refused if it makes
  a self loop or an existing edge): 10 x (number of edges) successful swaps. Every asset keeps its number of
  neighbours (at least k, as in the true graph), so the graph keeps its number of edges; the neighbours are random.
  In the trial the overlap with the true graph no longer falls after 10 swaps per edge (0.27-0.28 at k = 30 with 10,
  30 and 60). Stream [110, 0, objective index, step, draw] (110 = SEED + 37; objective index 0 nu, 1 spread).
- Null B, the graph of another date. For date d, the true graph (same k) of another test date: R distinct dates
  drawn without replacement among the other 19, stream [110, 1, objective index, step]; draw r uses the r-th date.
  It has a realistic structure, but not the current window's.
- R = 10 draws of each null per date and objective (the trial estimates about 6 minutes of runs with the second run,
  plus 2-3 minutes of graphs and embeddings: below 90 minutes, so R stays 10).
- Per date, the regret of a null is the mean over the R draws and the 5 seeds.

## Part 2. Comparisons

- Main: GraphSAGE with the true graph against GraphSAGE with null A and with null B, regret at B = 1,000; per window
  d = null - true; paired Wilcoxon (two-sided) on the 20 windows; Holm on the 4 comparisons (2 nulls x 2 objectives).
  "The null worsens the search" = median d > 0 with Holm p <= 0.05.
- Also reported: the median d, the windows in which the null is worse (of 20), GraphSAGE with each null against
  LightGBM (median difference, windows below LightGBM, Wilcoxon, no Holm, descriptive), GraphSAGE with the true
  graph against LightGBM (exp38's S2 with exp38d's best known), and the dispersion over the draws: per draw the
  median over the windows of the regret, its 10th and 90th percentiles (and minimum and maximum) over the R draws.

## Readings (written before)

On the spread:
- "The network uses the graph" if the regret with the true graph is lower than with null A and with null B, with
  Holm p <= 0.05 in both comparisons.
- "It uses the structure, not the current correlations" if only null A worsens the search significantly.
- "It does not use the graph measurably" if neither null worsens it significantly.
- If only null B worsens it significantly: reported as it is, with no reading.

On nu: the same readings, reported apart.

In every case the sentence for the thesis says that GraphSAGE's advantage over LightGBM is not significant at the
same configuration (exp38b): this experiment clarifies where the difference comes from, it does not make it
significant.

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| Spread: null A worsens the search with p <= 0.05 after Holm | 40% | 30% |
| Spread: null B worsens the search with p <= 0.05 after Holm | 25% | 15% |
| Spread: reading "the network uses the graph" | 20% | 10% |
| Spread: GraphSAGE with null A stays below LightGBM in at least 12 of 20 windows | 50% | 55% |
| nu: either null worsens the search with p <= 0.05 after Holm | 10% | 10% |

## Checks

- Double run on steps 22-26: Parts 0 and 1 (every draw) run again with the tag repro; the CSV of the runs without
  the times compared byte for byte (md5) with the same rows of the first run.
- Null graphs, per date and draw: null A has exactly the number of edges (and the degrees) of the true graph, and an
  overlap with it close to the one expected by chance for a random graph with those degrees (configuration model);
  null B differs from the current date's graph. The mean overlaps are reported.

## Order, outputs

1. This file, committed alone.
2. `--run` (Parts 0 and 1, main), log results/exp38d_run_log.txt.
3. `--run --tag repro --first 5`, then `--compare`, log results/exp38d_repro_log.txt.
4. `--report`, log results/exp38d_report_log.txt.

Outputs: results/exp38d_graph_null.csv (the tables), exp38d_runs.csv (runs without times), exp38d_times.csv,
exp38d_graph_checks.csv, exp38d_repro_md5.txt; macros with the prefix Graphnull (no existing macro changed).
