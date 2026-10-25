# exp38 - Surrogate-guided support search at the same budget of exact evaluations (M4): preregistration

Written 2026-10-25 02:55 (Europe/Rome, CEST), before any computation on the test steps 22-41. Committed alone. From this commit the
design does not change; if something cannot be done as written, it is stated in an amendment committed before the run
it concerns, or the run stops. Seed SEED38 = SEED + 33 = 106 (the first free stream after exp36's SEED + 32). The
parameters live at the top of experiments/exp38_guided_search.py, not in config.py: for this experiment the author asked
that no existing file be changed.

## Question

M4 of the approved plan: "the GNN surrogate as a filter inside the metaheuristics (greedy, simulated annealing) ...
compared at the same budget of evaluations: direct search, SA+ELM, LightGBM and GNN-guided search". The primary
criterion is the efficiency of the search, as in the two papers of the supervisor (Racz-Fogarasi 2024: computing time
and objective reached; van Zyl et al., ParDen-Sur: evaluations to reach 99% of the known optimum, AESR@99). The second
criterion is the value of the graph over LightGBM. Out-of-sample and trading measures are descriptive only.

## What was seen before this file

Only training windows (steps 1-2 for the times; steps 1-9 in a dry run of the code at tiny budgets, output discarded;
steps 1-20 for the check of the local nu below) and simulated panels. No computation of any kind on the windows of
steps 21-41. Seen: the trial's times (below); on step 2, the within-group
Spearman of score and realised gain of the analytical filter (nu 0.81, spread 0.85 with d = 2) and of a LightGBM
trained on step 1 (0.81-0.87); the probe of the planted basket on simulated panels (below).

## Data and split

- The 345 complete S&P 500 series (src.data_io.load_prices: log prices). Windows of exp30: decision day
  t_s = T_IN + (s - 1) T_OUT, estimation window the 250 days before, out-of-sample window the 125 days after.
- exp30 numbers the split as training steps 1-20, step 21 a buffer, test steps 22-41 (not 1-21 / 22-41): that split is
  used, as the author asked. Every model and every hyperparameter is chosen on steps 1-20; the internal validation is
  steps 17-20 (the models of the tuning are fitted on 1-16). Step 21 enters only as the first window of method 5's
  chain on the test (a cold start whose result is not evaluated); step 16 plays the same role on validation.
- Test: one run on steps 22-41, 20 windows.

## Objectives (both minimised on the estimation window, support |S| = K)

- O1 nu, local: VAR(1) with drift fitted by OLS on the K assets of S only (the local definition of Racz-Fogarasi; the
  VAR of all 345 assets is not identified with 250 days); nu(S) = min_x x'AGA'x / x'Gx, A and G = Gamma_0 of the
  subsystem; weights the minimising generalised eigenvector. Direction: the minimum, as in part one and as decided in
  chapter 3 (the thesis follows Box-Tiao and d'Aspremont; of Racz-Fogarasi it uses the search procedure, applied to the
  minimum). src had no local nu: it is written in src/guided_search.py (OLS on the cross-products of the window,
  checked equal to fit_var1 on the subsystem + scipy.linalg.eigh within 2e-13 relative).
- O2 spread: smallest eigenvalue of Gamma_0[S, S] (exp30's O2), weights its eigenvector.
- Check (reported, not a criterion), N = 30, K = 5, exp04's first universe, the 20 training windows, 2,000 random
  supports each: Spearman of the local nu with part one's nu (VAR of the whole universe, full numerator): median 0.978,
  range 0.957-0.991.
- Energy of the annealing: nu; log lambda for the spread (scale-free, exp30).

## Sparsity and budget

- K = 10 primary. K = 5 and K = 15 secondary, after the primary run, 3 seeds, with the configurations and models of
  K = 10; descriptive, no success rule.
- Unit of cost: one exact evaluation of the objective on one support (of any size: a greedy step on k assets counts).
  A filter's score is not an evaluation; its time is always measured.
- Budgets B = 1,000 and 4,000 (primary) and 16,000. Each budget is a separate run (its own greedy share and cooling);
  the anytime curves and the evaluations to the hit come from the 16,000 runs.

## Best known, regret, hit

- f*(window, objective, K) = minimum over every run of every method on that window (secondary methods and controls
  included) and over a long SA: 5 restarts x 200,000 evaluations, the first from the full greedy, four from random
  supports (classical SA, chi0 = 0.3).
- Normalised regret r = (f - f*) / (f_med - f*), f_med the median of 1,000 random supports.
- Hit: r <= 0.01 (the analogue of AESR@99). Evaluations to the hit: index of the first evaluation of the 16,000 run at
  which the best value found has r <= 0.01; 16,000 (censored) if never. Seconds to the hit likewise (the run's total time
  if censored), plus, for the learned filters, the preparation of the window: node features (LightGBM, GNN,
  pre-selection), graph and embeddings (GNN), ranking (pre-selection). Training time excluded, reported apart.

## The search skeleton (src/guided_search.py, every method)

- Greedy phase: K additions; c = max(1, floor(phi B / K)) candidates are evaluated at each. The first addition
  evaluates c random single assets for every method. Without a filter the c candidates are random among the assets
  left; with a filter m c random candidates are proposed and the c the filter ranks best are evaluated.
- SA phase (Fogarasi-Levendovszky): move = one asset out, one in (a swap); Metropolis acceptance; the best support ever
  evaluated is the result. As in Racz-Fogarasi 2024: weights from the Rayleigh quotient (the generalised
  eigenvector), and the initial temperature by Ben-Ameur (2004): from the start, 50 proposals of the method's own kind
  are evaluated (counted), and T0 solves mean(exp(-dE+/T0)) = chi0 on the energy increases, by Ben-Ameur's iteration
  (p = 1); with no increase T0 = 1e-9. Geometric cooling from T0 to 0.002 T0 (exp24's FINAL_SA_T1 / FINAL_SA_T0) over
  the evaluations left. Each move proposes m random swaps (out uniform in S, in uniform outside), the filter picks one,
  it is evaluated. Without a filter m = 1.
- Start: greedy if phi > 0; a given support (method 5) evaluated as an alternative; the better start is annealed;
  neither: a random support.

## Methods (same budget; 5 seeds on the test, 3 on validation)

1. random: B random supports.
2. sa_random: SA from a random support (chi0 tuned).
3. greedy_sa: greedy + SA (phi and chi0 tuned).
4. sa_elm: exp24's SA+ELM adapted to the budget: the greedy phase of method 3; exp24's ELM (FINAL_ELM_HIDDEN = 20
   sigmoid units, ridge FINAL_ELM_RIDGE, inputs greedy value, N, K, the same code: a port returning the parameters,
   checked equal to exp24.elm_fit) predicts whether greedy is "far"; far = greedy's regret > 0.01 against the best known
   (exp24: 0.008 above the exhaustive minimum, which does not exist at N = 345), trained on one full greedy per training
   window (16 for the tuning, 20 for the test); if far, SA on the budget left, otherwise the run stops (evaluations
   saved, the value is greedy's).
5. warm: greedy + SA whose start is the better of the greedy result (phi in {0.01, 0.1, 0.4}; phi = 0: no greedy) and
   the method's own best support of the window before (same seed and budget): the simple amortisation rule.
6. filter_an: the analytical filter: the optimum in the subspace spanned by the current portfolio (for a swap, without
   the asset out) and the asset in: for nu a VAR(1) of two variables with drift, for the spread a 2 x 2 Rayleigh-Ritz
   problem (an upper bound of the true lambda). Variant d = 3 (the classical estimate "equally cheap" that may be
   better): the portfolio of the second eigenvector added to the basis. d chosen on validation (below).
7. filter_lgbm: LightGBM on 32 features of a move: the 9 node features of exp30 (percentile ranks) of the asset in and
   of the asset out; addition or swap; size of S; current energy; with respect to S without the asset out: max and mean
   |correlation| of returns with the members, correlation of the asset in with the asset out, R^2 of the asset in's log
   price on the members' (the multiple / partial correlation given S), correlation with the current portfolio (levels
   and daily changes), |weight| of the asset out; the analytical estimates (d = 2 and 3) and the implied gains.
   Target: the gain = energy before - energy after the move. Lambdarank (relevance = quintile of the gain inside the
   group of moves proposed together, exp10's quintiles) or L2 regression on the gain, chosen on validation. Fixed
   parameters: num_leaves 31, learning rate 0.05, min_child_samples 100, feature and bagging fraction 0.8, lambda_l2 1,
   300 rounds (exp10's), deterministic.
8. filter_sage: the same scalar features and records, plus node embeddings of a GNN on the window's graph: nodes the
   assets (inputs exp30's 18 node features, standardised), edges joining each asset to its k neighbours by |correlation|
   of the daily returns, symmetrised, weights |corr|; k in {10, 30} chosen on validation. Score of a move =
   MLP([h_in, h_out, mean of h over S without the asset out, scalars]). exp18's layers (GraphSAGE primary, GCN and a GAT
   restricted to the edges secondary; one relation) and hyperparameters (cfg.GNN_PARAMS: 2 layers, 64 units, dropout
   0.1, Adam 1e-3, weight decay 1e-4, at most 100 epochs, patience 10), one seed. The loss follows method 7's choice:
   MSE on the standardised gain, or ListNet (softmax of the scores against the softmax of the same quintile grades)
   within the groups. Training: fit on 1-16 with early stopping on 17-20; the final model refitted on 1-20 for the best
   epoch count. Inference in numpy (embeddings once per window), checked against torch. Note: part one's GNN code
   (exp18) is dense PyTorch, not PyTorch Geometric (not installed); its layers are imported.
9. presel: exp30's learned pre-selection adapted: exp30's LightGBM node ranker (its code, features and parameters) with
   exp30's label computed on the supports seen instead of an enumeration (share of the best 1,000 distinct supports of
   the window - long SA and records - holding the asset, plus 1 in the best known); the P best assets kept
   (P in {30, 60, 120}); greedy + SA among them.
Secondary: filter_gcn, filter_gat (method 8 with GCN, GAT; GraphSAGE's k, loss and search configuration).
Control: filter_perm (method 8 trained on the gains permuted within each date).

## Training data and its cost

Per training window and objective: a full greedy (every candidate at every addition after the first: one group of
moves per addition) and two classical SA runs (4,000 moves, from the greedy result and from a random support,
chi0 = 0.3) that every 25 moves also evaluate a group of 32 random swaps at their current state: about 21,700
evaluations and 21,300 recorded moves per window and objective, 434,920 evaluations per objective over the 20 windows.
These are the amortised cost of methods 7 and 8 (and the label data of 9); the payback is computed as cost / (median
over the test windows of the evaluations saved per window against S1's classical competitor). The long SA of the
training windows (needed by the labels of 4 and 9 and by the validation of every method) and the tuning runs are
reported apart.

## Tuning (steps 17-20, models fitted on 1-16, 3 seeds, the three budgets)

- Filter variant, at the model level, for 6, 7, 8 (2 variants each): the variant with the highest mean within-group
  Spearman between the filter's score and the realised gain on the validation records (groups of at least 5 moves).
- Search configuration: phi in {0.01, 0.1, 0.4} x m in {4, 16, 64}: 9 configurations for each of 6, 7, 8. So 6, 7 and 8
  have the same maximum number of configurations: 11 (2 filter variants + 9). Others: 3: phi x chi0 (9, chi0 in
  {0.05, 0.3, 0.8}); 2: chi0 (3); 4: phi (3); 5: phi (4); 9: P x phi (9); 1: none.
- chi0 of methods 4-12 at each (objective, budget) = the chi0 chosen for method 3 there.
- Selection, per (method, objective, budget): B = 1,000 and 4,000 the lowest mean regret over windows and seeds;
  B = 16,000 the lowest median over windows of the median over seeds of the evaluations to the hit (ties: mean regret).
- S1's classical competitor: among 3, 4, 5 and 6, the lowest validation median evaluations to the hit at 16,000.
- The validation's best known: long SA, records and every tuning run on those windows.

## Success rules (written before any run on steps 22-41)

S1, efficiency. Holds if, for at least one objective, the LightGBM filter or the GraphSAGE filter meets both:
(i) median over the 20 windows of the median over seeds of its evaluations to the hit (censored at 16,000) <= half of
the same for the classical competitor chosen on validation; (ii) it is faster (fewer evaluations, per-window medians)
in enough windows that the sign test (src.diagnostics.sign_test, two-sided, ties dropped) gives p <= 0.05 after Holm
on the 4 comparisons (2 models x 2 objectives), with more faster than slower windows. Robustness: the same against the
best classical chosen on the test windows.

S2, value of the graph. GraphSAGE minus LightGBM, regret at B = 1,000, mean over seeds, window by window; paired
Wilcoxon (two-sided); direction = sign of the median difference. Holds if GraphSAGE is better (median < 0) with p <= 0.05
after Holm on the 2 objectives on at least one objective, and is not significantly worse (median > 0 with unadjusted
p <= 0.05) on the other.

S3, real time. For each (model, objective) where S1 holds: S1 holds "also in seconds" if the median over windows of
the median over seeds of the seconds to the hit (preparation and inference included, training excluded) does not
exceed the classical competitor's. nu costs tens of microseconds, so S1 may hold and S3 not: then it is written so.

## Controls

(a) Permutation: filter_perm against method 3; it must come back to method 3's level: not better than method 3 with
    p <= 0.05 on the regret at 1,000 (Wilcoxon) nor on the evaluations to the hit (sign test). If it stays better, the
    advantage does not come from learning, and it is written.
(b) Planted basket: src.simulate.planted_universe, K = 10 planted, T = 250 days, half-life 0.5 days, N = 30 (part one's
    N_ASSETS), 5 universes x 5 seeds, budget 16,000, the final models and configurations. Deviation from N = 345,
    decided on simulated panels only: the simulator's AR(1) has the volatility of its random walks, and at N = 345,
    K = 10, T = 250 combinations of random walks reach a lower spread than the planted basket (probe: 1.1e-4 against
    2.4e-4 at half-life 0.5) and, for half-lives >= 1, a lower nu: the planted basket is not the optimum, so "finding
    it" is not defined. At N = 30 and half-life 0.5 it is the optimum of nu (no lower value found in the probe;
    greedy + SA at 16,000 found it in 3 of 3 universes), not always of the spread (lower values in 2 of 3). Rule: every
    guided method (6, 7, 8) must return the planted support in every run for nu; for the spread, a value at most the
    planted one in every run (exact recovery reported). Every other method reported.
(c) Two identical runs, byte for byte, times excluded (md5 of the CSVs of runs, anytime curves and tuning). See the
    times: the second run is declared below.

## Out of sample (descriptive, no rule)

For the supports found at B = 4,000: the objective's measure on the next window (exp30's: phi2 of the basket for nu,
variance of the spread's daily changes for the spread); per method the Spearman of in-sample value and out-of-sample
measure over windows x seeds; the frozen rule (backtest.run: 20-day z, entry 2 < |z| <= 4, exit 0, stop 4, delay 1,
5 bp per side + $1 per leg) on each basket, the 5 seeds side by side with equal capital, the 20 windows joined: net
Sharpe, DSR (exp32's deflated_sharpe) with 24 declared trials (12 methods x 2 objectives), maximum drawdown, turnover.

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| Learned filters better than SA from random at B = 1,000 (both filters, both objectives, Wilcoxon p <= 0.05) | 90% | 85% |
| S1 for at least one objective (more likely on the spread than on nu) | 30% | 10% |
| S2 | 30% | 10% |
| S3, given S1 | 40% | 10% |
| Net Sharpe out of sample > 0.3 for some method | 10% | 20% |

Claude's numbers were written after the trial: on step 2 the analytical filter ranks the proposed moves almost as well
as a LightGBM trained on step 1 (within-group Spearman 0.81 against 0.81-0.83 for nu, 0.85 against 0.87 for the
spread), and it is one of S1's classical competitors; per move a learned filter costs 3 to 8 times the analytical one
(trial below), hence the low S3. The Sharpe: 24 series of 10 years, standard error of an annualised Sharpe about 0.3,
so the largest of 24 can pass 0.3 by chance even with a negative mean.

## Times (trial on steps 1-2) and the runs

- Machine: Intel Core Ultra 7 155H (16 cores, 22 threads), 15.5 GB. 14 worker processes, one BLAS thread each; the
  results do not depend on the number of workers (every task has its own random stream, results kept in task order).
- Trial (`--trial`, 14 workers): one evaluation inside the annealing about 190 us for nu and 100 us for the spread with
  14 processes busy (60 and 25 us alone); node features 2 s per window; the records 8-11 s per window and objective;
  one run of 16,000 evaluations: greedy + SA 1.6-3.1 s, analytical filter 6-19 s, LightGBM filter 18-89 s, GraphSAGE
  filter 16-44 s (m = 4 and m = 64). A GNN epoch on the 16 fitting windows 1-2 s (mini-batches of 16,384 moves, fixed
  here: exp18's batch counted queries, not moves).
- Estimates: training stage 2.3 h, test stage 1.5 h. The primary run (K = 10, two objectives, 20 windows, 5 seeds, all
  12 methods) is below the author's 8 hours: no reduction of seeds or windows.
- The complete double run (about 7.5 h) exceeds 4 hours, so the second run (tag repro) repeats the training stage in
  full (references, records, models, tuning, final models) and the test on the first 5 test windows only (steps 22-26,
  method 5's chain from step 21); compared byte for byte with the same rows of the first run (md5 of the CSVs of the
  runs, the anytime curves, the tuning and its runs; times excluded).
- Order: --train (commit), --test (commit with the second run), --planted, --secondary, --report (commit).
- `--smoke` (every stage at a small size on training steps 1-9 only) was run to test the code paths; its output is
  discarded.

## Checks

self_test (in every --train): local nu = fit_var1 on the subsystem + scipy (1e-9); spread = eigvalsh; the analytical
filter exact on an addition to one asset, equal to its definition (basis written out in asset space, fit_var1, scipy)
within 1e-7, an upper bound of lambda on swaps; Ben-Ameur's temperature; the move features equal to direct
regressions and correlations; the budget used exactly; the exact optimum found on N = 12 (every support enumerated);
two identical runs. In the run: the ELM port equal to exp24.elm_fit; the numpy GNN head equal to torch (1e-4).

## Outputs

experiments/exp38_guided_search.py, src/guided_search.py; results/exp38_runs, _anytime, _tuning, _tuning_runs,
_planted, _guided_search (csv), _times (csv, not compared), results/exp38_cache/ (not committed); figures
search_anytime, search_hits, search_times; LaTeX macros with the prefix Search (letters only), no existing macro
changed; commits of my files only; no push.

## Amendment 1 (2026-10-25 10:17, before the second run)

The first run took 60 min (training stage) and 40 min (test stage), not the 2.3 h and 1.5 h of the estimate, so the
complete double run is about 3.5 h, below the author's 4 hours. The second run (tag repro) is therefore complete:
training stage and all 20 test windows, compared byte for byte with the first (the reduction to the first 5 test
windows of the section on times applied only above 4 hours). Nothing else changes.

Note on the first run: during the references of the training stage (before the tuning) Windows parked 20 of the 22
logical processors with the PC unattended and the workers ran at about 10% of a core; a helper outside the experiment
(SetProcessInformation, ProcessPowerThrottling off for the python processes, and SetThreadExecutionState) restored full
speed from then on. It changes times only (of the long SA of the references, which no rule uses), not results.
