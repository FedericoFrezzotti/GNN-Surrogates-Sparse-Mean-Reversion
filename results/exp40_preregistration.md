# exp40, pilot - The surrogate for the sparse minimum-variance portfolio, at the same time: preregistration

Written on 2026-10-25 (Europe/Rome, CET), after exp39 (commit 93bd772) and before any run on the test steps; the
commit time is the authoritative one. Committed alone. Code: experiments/exp40_sparse_gmv.py (imports src/
guided_search.py, exp30, exp38, exp38b; no existing file changed). Seed SEED40 = SEED + 35 = 108, the first free
offset. Macros with the prefix Sparsegmv (none existed).

## Question

In exp30 (gmv, N = 345, K = 5) the learned pre-selection had regret 0.011 against 0.042 of the classical Ledoit-Wolf
pre-selection (not significant; SA with a little more time beat it). For an investor who wants K = 10 or 20 assets out
of the whole S&P 500, at the same seconds, does the surrogate find a portfolio of lower variance than the classical
heuristics and SA, and does it show in the realised volatility out of sample?

## What was seen before this file

exp30's results; the trial (results/exp40_trial_log.txt, training window 1): the times below. A smoke run of every
stage on training windows only (references of 20,000 moves, budgets 0.05 and 0.1 s, 1 seed, tuning on 17-18, "test" on
19-20), output discarded: on 17-20 the recall of the best known support in the P kept was 0.80-0.95 for L1 and
0.55-0.85 for C1 at K = 10; truncation (C2) had regret 0.22-0.39; at 0.05 s the learned methods returned no portfolio.

## Data, objective, budgets

- The 345 survivors, exp30's steps (decision day t = T_IN + (s - 1) T_OUT; the 250 days before, the 125 after):
  training 1-20 (models fitted on 1-16, tuning on 17-20, final models on 1-20), test 22-41. K = 10 primary, 20
  secondary.
- exp30's gmv: v(S) = 1 / (1' Sigma_S^-1 1), Sigma = np.cov of the 249 daily log returns of the window (exp30's
  estimate), the budget constraint only; SA's energy log v (exp30).
- Budgets of wall clock per run: 0.1, 0.3, 1, 3 s, from the start of the run, everything included (features, scores,
  ordering, search); training and loading of the models excluded and reported apart (the models are warmed by one
  untimed run before the timed ones). One process, every library on one thread, nothing else heavy on the PC, the
  anti-throttling and anti-standby helpers on. A run with no complete K-support at its deadline counts as regret 1
  (the median of random supports), and the number of such runs is reported.
- Best known f*: the long SA, 5 restarts (the first from the greedy, four from random supports, chi0 = 0.3) of the moves
  that 60 s of SA make on one thread with the top supports kept (trial: 1,342,000 for K = 10, 1,591,000 for K = 20;
  fixed in moves so that it is reproducible, run in parallel apart from the timed runs), and the minimum of every run on
  the window. Regret r = (f - f*) / (f_med - f*), f_med the median of 1,000 random supports; per window the mean over
  the seeds (exp38).

## Methods (each on the same skeleton: the group, the full greedy in it, SA in it until the deadline)

SA: one asset out, one in (in the group); Ben-Ameur's temperature on 50 proposals (counted) with target chi0; geometric
cooling to 0.002 of it over what is left of the budget; the best support ever evaluated is the result.
- C1: the P assets with the largest |w| of the Ledoit-Wolf minimum-variance portfolio of the whole universe (exp30's
  classical, its feature gmv_lw), then greedy + SA in them.
- C2: truncation, the K largest |w| of that portfolio, re-optimised (one evaluation). Its variant "the P largest, then
  greedy + SA" is exactly C1 (the same ordering), so C2 is the pure truncation.
- C3: the P assets of lowest volatility of the daily returns, then greedy + SA.
- C4: greedy forward selection on all N (every candidate at every addition); it stops when complete.
- C5r and C5g: SA on all N, from a random support and from the greedy (the two of the plan's C5).
- L1: exp30's LightGBM asset ranker (its fit_model: lambdarank, exp10's fixed parameters, relevance = quintile of the
  label inside the window, one query per window), retrained for each K. Labels: the share of the 1,000 best distinct
  supports of the long SA of the training window holding the asset, plus 1 in the best (exp38's label). Features: 16 of
  exp30's 18 node features, the Engle-Granger pair (eg_best and its rank) left out: on one thread it costs 1.41 of the
  1.48 s of the 18 at N = 345 (trial), more than the budgets of 0.1-1 s, and it measures cointegration, not variance;
  the 16 cost 0.07 s. Descriptive check of the cost of this choice: on 17-20 the recall in the P kept of the 16-feature
  ranker against exp30's 18-feature one (both fitted on 1-16).
- L2: exp38b's GraphSAGE asset ranker with the same 16 features as node inputs and the same labels: ListNet on the same
  grades, exp38's k-NN graph of |correlation| of the returns with k in {10, 30} chosen by the validation loss, fitted on
  1-16 with early stopping on 17-20, refitted on 1-20 for the best epoch count, one seed, per K.
- Tuning on 17-20 (models of 1-16), 3 seeds, separately for each K and budget, the lowest mean regret (ties: grid
  order): pre-selections P in {30, 60, 120} x chi0 in {0.05, 0.3, 0.8} (9, the maximum for every method); C5r, C5g
  chi0 (3); C2, C4 nothing. The best classical among C1-C5g, and the best learned among L1, L2, by the same validation
  regret, for each K and budget.
- Streams: [108, code, ...]; one run per window for the deterministic C2 and C4.

## The rule (preregistered)

For K = 10 at 1 s: L1 and L2 minus the best classical chosen on 17-20, per test window (mean over seeds), paired
Wilcoxon (two-sided) on the 20 windows, Holm on the 2 models. "The surrogate beats the classical methods at the same
time" if at least one has a median difference < 0 with Holm p <= 0.05; otherwise not.

## Also reported

- Every cell (K x budget) with the same test.
- The realised volatility (annualised, of the daily returns over the 125 days after the window; in-sample gmv weights,
  exp30's out-of-sample measure) of the portfolios found at 1 s, per method; Wilcoxon of the best learned against the
  best classical (both chosen on 17-20): descriptive, not the rule.
- Seconds and evaluations used per run, the runs without a portfolio, the training times.

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| The rule holds | 30% | 20% |
| C2 (truncation) is the best classical at 1 s | 50% | 3% |
| The best learned has a lower realised volatility than the best classical with p <= 0.05 | 10% | 5% |

The author's column was written before exp40; Claude's after the smoke run. Claude's reasons: (1) at 1 s an SA in a
group of 60-120 makes about 40,000 moves, so every good group converges near the best known and the orderings matter
less; the learned ranking keeps more of the best support (smoke), but the gaps in regret will be small against Holm
on 20 windows; (2) in the smoke truncation had regret 0.22-0.39, an order of magnitude above greedy and SA; (3) exp30:
lower in-sample variance carries over out of sample, but the differences between good methods are small.

## Times, amendment, double run

- Trial (helpers on, one thread): the 16 features 0.07 s, the 18 1.48 s, Ledoit-Wolf 0.02 s, the greedy on all N 4 ms
  (K = 10) and 11 ms (K = 20); SA about 44,000 moves per second in a group of 60, 22,000-27,000 on all N with the top
  supports kept. Estimate with 5 test seeds: references 57 min (14 workers), tuning 74, test 88, second run 23,
  models 3: 4.09 h.
- Amendment 1 (written here, before any test run), by the rule of the times (above 4 hours: first 3 seeds, then no
  K = 20): the test runs use 3 seeds instead of 5; the estimate becomes about 3.4 h, below 4 h, so K = 20 is kept.
- Double run on steps 22-24 (tag repro): the references (fixed moves) and the runs at a fixed number of evaluations
  (20,000, every method at its 1-s configuration, the same seeds) compared byte for byte with the main run (times
  excluded); the timed runs compared by the share of identical solutions. The timed runs stop on the clock and their
  cooling follows the clock, so the moves made and the solutions found depend on the machine's speed in that run; the
  runs at a fixed number of evaluations take the clock out, and there the two runs must coincide.

## Order, outputs

This commit; --references; --train; --test; --references --tag repro --first 3; --test --tag repro --first 3;
--compare; --report; helpers stopped; commit. Outputs: results/exp40_references.csv, exp40_tuning_runs.csv,
exp40_runs.csv, exp40_runs_evals.csv, exp40_sparse_gmv.csv, exp40_times.csv, exp40_tuning_times.csv, exp40_*_log.txt,
exp40_repro_md5.txt; results/exp40_cache/ (not committed); macros with the prefix Sparsegmv, letters only, no existing
macro changed; commits of my files only; no push.
