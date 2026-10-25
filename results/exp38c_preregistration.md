# exp38c - The learned pre-selection against classical pre-selections: preregistration

Written on 2026-10-25 (Europe/Rome, CET) after exp38b's results (commit 7e1867d) and before any run of this
experiment on the test steps 22-41; the commit time is the authoritative one. Committed alone. Code:
experiments/exp38c_classical_presel.py (imports exp38, exp38b, exp30 and src/guided_search.py, changes none of them).

## Why

In exp38b (part 4, not preregistered in exp38) exp38's LightGBM pre-selection beat all five classical search methods
on the spread at B = 1,000 (0.033 against 0.072-0.076, Holm p <= 0.0003), but no classical pre-selection was among
them, and in exp30 (test B, spread) the correlation rule was as good as the learned ranker. This check can refute the
claim that the advantage comes from learning; it is run before the claim is written to the supervisor.

## What was seen before this file

exp38's and exp38b's results. The trial (results/exp38c_trial_log.txt), on training windows only, output discarded:
tuning on 17-18 and a "test" on 19-20, one seed. It computed C3's version choice below (deterministic, the same in the
run): on steps 1-20 the recall of the best known support in the P kept is, spread, C3 raw 0.380, C3 normalised 0.148,
C1 0.298, C2 0.142; nu, C3 0.307, C1 0.210, C2 0.195. Trial validation regret (17-18, spread, 1,000): C1 0.034,
C3 0.040, C4 0.068, C2 0.135; on 19-20 (2 windows) L1 0.076, C1 0.068.

## Design

- exp38's data, steps (training 1-20, test 22-41), objectives (local nu, spread), K = 10, B = 1,000 and 4,000, 5 seeds
  on the test, exp38's chi0 of method 3. Best known f*: exp38's, lowered by any run of exp38b or exp38c on the window
  (the number reported). Regret r = (f - f*) / (f_med - f*), per window the mean over the seeds.
- Every pre-selection keeps P assets and runs exp38's greedy + SA among them (exp38's method 9 with another ordering),
  on method 9's grid P in {30, 60, 120} x phi in {0.01, 0.1, 0.4}:
  - L1: exp38's LightGBM pre-selection, as it is (final ranker, configurations chosen in exp38, its seeds: its test
    runs are repeated and checked identical to exp38's, which also measures its seconds under the same load);
  - L2: exp38b's GraphSAGE pre-selection (part 3), as it is, repeated the same way and checked against exp38b's runs;
  - C1: the P assets with the largest max |correlation| of the daily returns with another asset (exp30's rule,
    exp30's orderings());
  - C2: exp30's classical rule of the spread, the largest Ledoit-Wolf precision of the levels G_ii (G^-1)_ii (exp30's
    node features and orderings()); exp30 had no classical pre-selection for nu, so the spread's rule is used for both
    objectives;
  - C3: best companion, per asset the best objective over every pair (i, j), ascending: spread, the smallest
    eigenvalue of Gamma_0 of the pair (closed form, checked against exp38's evaluation); nu, the local nu of the pair
    (VAR(1) with drift of the two series). Not counted as evaluations, its time measured. Version for the spread, raw
    or divided by the asset's variance, chosen on steps 1-20 by the recall of the best known support (exp38's) in the
    P kept, mean over the 20 windows and the three P (a score-level choice, as exp38 chose its filter variants, so
    that C3 has the same 9 search configurations as L1); nu is scale-free, one version;
  - C4: P random assets, a new random set per window and seed (control).
- Tuning of C1-C4 as L1's in exp38: the 9 configurations on the validation steps 17-20, 3 seeds, lowest mean regret
  per objective and budget (ties: grid order); validation best known: exp38's, lowered by exp38b's and exp38c's runs.
  The best classical among C1, C2, C3: the lowest of these validation regrets, per objective and budget (ties: C1, C2,
  C3). The best search method without pre-selection: among exp38's methods 1-8 at their chosen configurations, the
  lowest validation mean regret (exp38's tuning runs), per objective and budget.
- Seeds: exp38's SEED38 = 106 and stream layout; method codes 14-17 for C1-C4, stream 21 for C4's random sets.

## The rule (preregistered)

L1 minus the best classical chosen on 1-20, per window, paired Wilcoxon (two-sided) on the 20 test windows, for the 4
(objective, budget) pairs, Holm on the 4. "The learned pre-selection beats the classical one" if on the spread at
B = 1,000 the median difference is < 0 with Holm p <= 0.05; otherwise "the advantage of the pre-selection is that of a
simple rule".

## Also reported (descriptive)

- L1 minus each of C1-C4 (Holm on the 16); L2 minus L1 (Holm on the 4); every pre-selection minus the best search
  method without pre-selection (Holm on the 24); C1 minus each of exp38's search methods without pre-selection
  (methods 1-8, GCN, GAT) on the spread at 1,000 (Holm on the 10).
- Seconds per run: the search, plus the score of the assets of the window (node features and model for L1, L2; the
  feature alone for C1, C2; every pair for C3); exp38's methods with exp38's preparation, as measured in exp38.
- The spread out of sample, as exp38: Spearman over windows x seeds of the in-sample value and the out-of-sample
  variance of the spread's daily changes of the baskets found, at 1,000 and 4,000.
- Double run: the whole run again (scores, tuning, test) with the test on steps 22-26 (tag repro); the CSVs of the
  tuning runs and of the test runs of 22-26 compared byte for byte (md5, times excluded).

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| L1 beats the best classical on the spread at 1,000 (the rule) | 30% | 10% |
| C1 (correlation) beats every method without pre-selection on the spread at 1,000 (each median < 0, Holm p <= 0.05 on the 10) | 80% | 50% |
| L1 beats the best classical on nu at some budget (median < 0, Holm p <= 0.05 on the rule's 4) | 5% | 3% |

The author's column was written before exp38c; Claude's after the trial. Claude's reasons: (1) exp30 and the trial put
C1 at L1's level on the spread, and Holm on 4 with 20 windows needs a clear gap; (2) L1 beat the five classical
methods by a factor of two, but GraphSAGE's filter (0.055) and GCN (0.065) are closer, and Holm on 10 needs every one
of the ten comparisons; (3) on nu L1 is among exp38's worst methods (exp38b: worse than all five classical methods at
4,000), and in the trial C3 had the lowest validation regret on nu of the classical rules (0.20 and 0.13).

## Order, outputs

- Order: this commit; the unattended-PC helpers of exp38 (SetThreadExecutionState; power throttling off for the python
  processes only; the power plan unchanged); --run; --run --tag repro --first 5; --compare; --report; helpers stopped;
  commit.
- Outputs: results/exp38c_tuning_runs.csv, exp38c_runs.csv, exp38c_times.csv, exp38c_classical_presel.csv,
  exp38c_*_log.txt, exp38c_repro_md5.txt; results/exp38c_cache/ (not committed); macros with the prefix Searchpresel
  (letters only), no existing macro changed; commits of my files only, explicit paths; no push.
