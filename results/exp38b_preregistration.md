# exp38b - Is exp38's S2 the graph's or the configuration's? And the graph in the pre-selection: preregistration

Written 2026-10-25 14:25 (Europe/Rome, CET), after exp38's results (commit 42099b6) and before any run of this
addendum on the test steps 22-41. A diagnostic addendum decided after seeing exp38's results: it does not change
exp38's preregistered outcomes (S1 no, S2 yes, S3 not applicable); it serves to describe them to the supervisor.
Committed alone. Code: experiments/exp38b_robustness.py (imports exp38 and src/guided_search.py, changes neither).

## What was seen before this file

- exp38's whole report (results/exp38_report_log.txt, _train_log.txt). In particular, regret at B = 1,000 at the
  configurations chosen on validation, spread: GraphSAGE (m = 16, phi = 0.1) 0.055, LightGBM (m = 4, phi = 0.4) 0.078,
  analytical 0.075, pre-selection 0.033, the classical methods 0.072-0.076; nu: pre-selection 0.296, the worst
  method but random (0.523) and the permutation control (0.306). Validation Spearman of the filters (models fitted on 1-16): spread LightGBM 0.896, GraphSAGE 0.880.
- Not seen: any filter at another configuration on the test steps; the paired tests of the pre-selection against the
  classical methods; Part 2's new moves on test steps; any GraphSAGE pre-selection on test steps.
- The trial (results/exp38b_trial_log.txt), on training windows only, every code path at a small size, output
  discarded: Part 1 on steps 17-18 (1 seed; in the final models' training data): on the spread GraphSAGE lower than
  LightGBM in 3 of 9 configurations. Part 2: records of step 17 regenerated equal to exp38's; on new moves of step 18
  (a training window) Spearman LightGBM 0.905, GraphSAGE 0.818 (spread); by kind, the GNNs rank additions poorly
  (0.32-0.53, LightGBM 0.83-0.91, analytical 0.87-0.96) and swaps about as LightGBM (0.89-0.92 against 0.92-0.93).
  Part 3: the GraphSAGE ranker trains in 5 s; its validation Spearman with the label is close to LightGBM's
  (0.10 against 0.10 spread, -0.02 against 0.01 nu).

## Common to every part

- exp38's final models (results/exp38_cache/main), not retrained; K = 10; exp38's filter variants (analytical d = 3,
  LightGBM regression, GraphSAGE k = 10 nu / 30 spread) and chi0 of method 3 (B = 1,000: nu 0.3, spread 0.8;
  B = 4,000: 0.3). Seeds: exp38's SEED38 = 106 and its stream layout; new codes: method 13 (GraphSAGE pre-selection),
  stream 20 (Part 2's moves), stage 2300 in exp38's S_GNN.
- Best known f* per window and objective: exp38's (long SA and every exp38 run), lowered by any run of exp38b on the
  window (the number of such windows is reported). Regret r = (f - f*) / (f_med - f*), f_med exp38's median of 1,000
  random supports; per window the mean over the seeds. Part 4 uses exp38's regrets as they are in its CSV.
- Tests: paired Wilcoxon, two-sided, over the 20 test windows (exp38's wilcox); Holm (exp38's holm). Direction = sign
  of the median of the paired differences (exp38's S2): "lower", "better", "beats" mean a median below 0.
- Seeds: 5. The trial estimates the whole addendum at 9 minutes, below the 90 minutes of the rule.

## Part 1 - sensitivity to the configuration

- Steps 22-41, B = 1,000, both objectives, 5 seeds. Filters: analytical, LightGBM, GraphSAGE, each with every one of
  the 9 configurations m in {4, 16, 64} x phi in {0.01, 0.1, 0.4} (exp38's tuning grid: the same as asked).
- exp38's seeds (stream S_TEST, method code, budget index, seed index) do not depend on the configuration, so the
  cells at the configuration exp38 chose repeat exp38's runs; checked run by run (value, support, evaluations).
- Reported: median regret per filter x configuration x objective; GraphSAGE - LightGBM at the same configuration,
  Wilcoxon on the 20 windows for each of the 9 configurations, Holm on the 9 (per objective); the same comparison
  with each filter's best configuration chosen on the test windows (lowest mean regret over windows and seeds),
  declared optimistic for both, Holm on the 2 objectives; exp38's S2 recomputed with exp38b's best known.
- Reading (written before): "S2 robust" if on the spread GraphSAGE has lower regret than LightGBM (median paired
  difference < 0) in at least 7 of the 9 configurations, and in no configuration LightGBM is better (median > 0) with
  Holm p <= 0.05; otherwise "S2 depends on the configuration". The same rule on nu is reported, descriptive.
- Double run of this part only: a second run (tag repro) on the first 5 test steps (22-26); its CSV of the runs
  (times excluded) compared byte for byte (md5) with the same rows of the first run.

## Part 2 - quality of the filter outside the search

- Metric: exp38's model-level metric, the mean over groups (moves proposed at one state, at least 5) of the Spearman
  between predicted and true gain (energy before - after the move). Analytical: minus its estimated energy (d = 3; d = 2
  also shown). Models: analytical, LightGBM, GraphSAGE, GCN, GAT (and exp38's permutation control, as a check of the
  metric), per objective.
- Set (a): the validation records of steps 17-20 (exp38's training records, not cached), regenerated with exp38's
  tasks and seeds; equal to exp38's if the best value and the evaluations of each window match exp38's and exp38's
  tuning LightGBM and analytical filter give exactly the validation Spearman of exp38's log. The final models were
  refitted on 1-20, so (a) is inside the learned filters' training data; exp38's out-of-sample values on 17-20
  (models fitted on 1-16: analytical, LightGBM, GraphSAGE only; the tuning GCN and GAT were not kept) are shown beside.
- Set (b): new moves on 5 test steps, 22, 26, 30, 34, 38. Per step and objective one greedy + SA run of method 3's
  kind (one proposal per move, Ben-Ameur with chi0 = 0.3, exp24's cooling ratio over 1,025 SA moves) that at its states
  evaluates exactly groups of 40 random moves: at each of the 9 additions after the first (additions) and every 25 SA
  moves (41 groups of swaps): 2,000 moves per step and objective, 10,000 per objective. 3,115 evaluations per step and
  objective, counted apart (no budget). Prediction 2 is judged on (b), the out-of-sample set.
- Descriptive: the same by kind of move (additions, swaps), and on the groups common to every model.

## Part 3 - the graph in the pre-selection (exp38's method 9)

- Mechanism as exp38's method 9 (score the assets, keep the P best, greedy + SA among them); the score from a GraphSAGE
  node ranker instead of exp30's LightGBM.
- Same conditions: the same training data (exp38's labels: per training window the share of the best 1,000 distinct
  supports holding the asset, plus 1 in the best known; checked: exp30's LightGBM refitted on them predicts exactly as
  exp38's final ranker); the same node inputs (exp30's 18 features, standardised on the training windows); the graph
  of exp38's GraphSAGE filter (k-NN of |correlation| of returns, k = 10 nu, 30 spread); exp38's GraphSAGE layers and
  hyperparameters (cfg.GNN_PARAMS), one seed, head Linear-ReLU-Linear per node; ListNet on the softmax of the quintile
  grades that exp30's lambdarank uses, one window per query; fitted on 1-16 with early stopping on 17-20 and refitted
  on 1-20 for the best epoch count (exp38's protocol for every GNN). The same 9 tuning configurations as exp38's
  method 9 (P in {30, 60, 120} x phi in {0.01, 0.1, 0.4}), on 17-20 with the model fitted on 1-16, 3 seeds, the lowest
  mean regret per objective and budget (exp38's rule below 16,000; validation best known: exp38's, lowered by these runs).
- Test: 22-41, B = 1,000 and 4,000, 5 seeds: GraphSAGE pre-selection - exp38's (LightGBM) pre-selection at their
  chosen configurations, Wilcoxon on the 20 windows, Holm on the 4 comparisons (2 objectives x 2 budgets).
  "GraphSAGE beats LightGBM on an objective": median < 0 with Holm p <= 0.05 at one budget or both.
- Skip rule: if training the GraphSAGE ranker takes more than 30 minutes, the part is skipped (trial: 5 s).
- Descriptive: within-window Spearman of score and label on 17-20, recall of the best known support in the P kept.

## Part 4 - from exp38's CSV, no new runs

Not preregistered in exp38, and written so. From results/exp38_runs.csv: pre-selection (method 9) - each classical
method (greedy + SA, SA+ELM, warm start, analytical filter, SA from random), regret at 1,000 and 4,000, per objective:
20 comparisons, Wilcoxon on the 20 windows, Holm on all 20. "Beats": median < 0 with Holm p <= 0.05.

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| Part 1: "S2 robust" | 45% | 25% |
| Part 2: offline Spearman of GraphSAGE lower than LightGBM's on the spread (new moves) | 60% | 90% |
| Part 3: GraphSAGE beats LightGBM in the pre-selection on at least one objective | 25% | 10% |
| Part 4: the pre-selection beats every classical method on the spread at 1,000 (Holm p <= 0.05) | 60% | 65% |
| Part 4: the same on nu | 5% | 1% |

The author's column was written before anything of exp38b; Claude's after the trial. Claude's reasons: (1) at the
chosen configurations the two filters differ in the configuration as well as in the model; LightGBM ranks moves
better on validation, and in the trial GraphSAGE was lower in only 3 of 9 configurations (2 training windows, 1 seed);
(2) the validation ordering and the trial's new moves; (3) 20 training queries for the GNN, and in the trial its
ranking was no better than LightGBM's; (4) exp38's table halves the regret of every classical method on the spread,
but Holm over 20 comparisons needs raw p of about 0.0025 for the first; (5) on nu the pre-selection is exp38's worst
method at 1,000 but random and the permutation control.

## Order, outputs, times

- Order: this commit; --part1 (and the unattended-PC helpers of exp38: SetThreadExecutionState and power throttling off
  for the python processes only, the power plan unchanged; stopped at the end); --part1 --tag repro --first 5;
  --compare; --part2; --part3; --report; commit.
- Outputs: results/exp38b_config_runs.csv (+ _config_times.csv), exp38b_offline.csv, exp38b_presel_runs.csv,
  exp38b_robustness.csv, exp38b_*_log.txt, exp38b_repro_md5.txt; results/exp38b_cache/ (not committed); macros with
  the prefix Searchcheck (letters only), no existing macro changed; commits of my files only, explicit paths; no push.

## Note added after the runs (2026-10-25 14:45)

The time in the first line ("14:25") is wrong: the file was committed at 14:22:42 (commit b5bc3d7) and the first run
of exp38b on the test steps started at 14:22:53 (results/exp38b_runs_clock.txt). Nothing else in this file was changed.
