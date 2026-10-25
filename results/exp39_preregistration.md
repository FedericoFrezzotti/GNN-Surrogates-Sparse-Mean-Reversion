# exp39, pilot - The surrogate for an expensive objective (the bootstrap-robust nu): preregistration

Written on 2026-10-25 (Europe/Rome, CET), after exp38c (commit 9f48916) and before any computation on the test
windows; the commit time is the authoritative one. Committed alone. Code: experiments/exp39_robust_objective.py
(imports src, exp18 and exp38; no existing file changed). Seed SEED39 = SEED + 34 = 107, the first free offset (exp38:
SEED + 33). Macros with the prefix Robust (none existed).

## Why

exp38 lost in seconds because one exact evaluation (20-60 us) costs as much as a model's inference. The supervisor's
second road ("instead of computing the objective by brute force") makes sense when the objective is expensive. Here the
expensive objective is also the one that would be needed: a robust nu, which penalises supports whose nu is low only
by estimation noise. Lesson of exp30 and exp38c: the model must beat the best cheap classical filter; beating the exact
enumeration in seconds is trivial for any filter and does not count as a result.

## What was seen before this file

exp38, exp38b, exp38c. The trial (results/exp39_trial_log.txt), on training window (universe 1, step 2): the times
below. A smoke run of every stage (B = 10, 3 resamplings for P3, 2 GNN epochs, 1 seed) on training windows only
(steps 2, 4, 10 for training, 6, 8, 12 as "test"), output discarded: there the argmin of nu ranked 1,059, 5,548 and
29,541 in nu_boot (B = 10), and the methods hit the argmin in 0-1 of 3 windows.

## Windows (fixed rule)

exp04's universes (cfg.WF_SEED, its first five draws of N = 30 series) and steps (decision day t = T_IN + (s - 1) T_OUT,
the 250 days before, the 125 after). Training (universe, step) = (1 + i mod 5, 2(i + 1)), i = 0..9: steps 2, 4, ..., 20,
two per universe. Test (1 + i mod 5, 22 + i), i = 0..19: steps 22-41, four per universe. K = 5: 142,506 supports.

## The expensive objective and the truth

- Stationary bootstrap (Politis and Romano 1994) of the 249 daily changes of the 30 log prices, resampled together: a
  block starts at a uniform day, the next day continues it (circularly) with probability 0.9 (mean block 10 days);
  levels rebuilt from the first day (exp27's convention); B = 100 resamplings, stream [107, 0, universe, step].
- Per resampling part one's VAR(1) with drift of the whole 30-asset system (fit_var1) and Gamma_0 (covariance of the
  levels), fitted once; nu of a support by part one's support_nu (full numerator).
- nu_boot(S) = 80th percentile (numpy, linear interpolation) over the 100 resamplings of nu(S); an undefined nu counts
  as +inf. Truth: nu_boot on all 142,506 supports of every window; its argmin, its 10 best, its median.

## Methods

Each scores every support cheaply, computes nu_boot exactly on its b best (b = 713 and 2,850, 0.5% and 2%; the same 100
resamplings, checked equal to the truth) and returns the best of them.
- P0: nu (point estimate). P1: exp25's variance floor at the median (q = 0.5, its part B's floor; exp25 also ran 0.25 and
  0.75): supports whose in-sample variance (unit-norm minimum-nu weights) is below the median of the window get +inf,
  the others nu. P2: the larger of nu on the first and on the last 125 days (a VAR on each half). P3: nu_boot with 5
  resamplings of its own stream [107, 1, universe, step] (not the truth's). R: b random supports (control).
- L1: LightGBM regression (exp38's fixed parameters: 31 leaves, learning rate 0.05, min_child_samples 100, feature and
  bagging fraction 0.8, lambda_l2 1, 300 rounds, deterministic) of the percentile rank of nu_boot inside the window, on
  16 features of the support: nu and its rank, P1's value (missing below the floor), the variance and its rank, P2 and
  its rank, log10 of the condition number of Gamma_0[S, S], mean and max |correlation| of the returns inside the
  support, mean and max over the support of exp18's node features (volatility, beta, mean correlation). Trained on the
  1,425,060 supports of the 10 training windows.
- L2: exp18's GraphSAGE "+feat": nodes vol, beta, avg_corr; relations |corr|, |pcorr| and the logistic of the
  Engle-Granger statistic; 2 layers of 64; the support's 5 embeddings pooled by sum and max, L1's 16 features
  standardised, a 2-layer MLP; MSE on the same rank label standardised inside the window (exp18's "realized" loss);
  cfg.GNN_PARAMS; mini-batches of 16,384 supports of one window; exp18's protocol: early stopping (patience 10, at most
  100 epochs) on the last training universe's two windows (universe 5), 3 seeds, the score the mean of the seeds.
- The best classical among P0, P1, P2, P3, chosen on the 10 training windows, separately for each b: the most windows
  hit; ties: lower median regret, lower mean regret, the order P0-P3.

## Metrics per test window

Hit (the exact argmin recovered); normalised regret (nu_boot(found) - min) / (median - min), 0 = argmin, 1 = median of
the supports; recall of the 10 best (share of the true 10 best among the b evaluated); seconds: the score + the 100
resampled fits + the b exact evaluations, each method charged for every piece it needs (P0 nu; P1 nu, variance and
floor; P2 the halves; P3 its resamplings and enumerations; L1 nu, variance, halves, the other features and LightGBM's
inference; L2 the same features, the graph and the GNN's inference); the exact enumeration: the 100 fits and nu_boot on
all supports. Model training reported apart. One process, every library on one thread, nothing else heavy on the PC,
the power-throttling helper of exp38b on (in the trial, without it, one enumeration took 2.8 s, with it 1.2 s).

## Preregistered rules

- Gate: if the argmin of nu_boot equals the argmin of nu in more than 17 of the 20 test windows, the expensive objective
  adds nothing: written, and the experiment stops there (the truth is computed for every test window before any method).
- Main rule, at b = 713, for each learned model m in {L1, L2} against the best classical chosen in training: (i) more test
  windows hit; (ii) a lower median regret, with more windows better than worse and the sign test (src.diagnostics.
  sign_test, two-sided, ties dropped) on the 20 windows at p <= 0.05 after Holm on the 2 models. "The learned surrogate
  beats the classical filter" if (i) and (ii) hold for at least one model; otherwise "the saving comes from a classical
  filter".
- Out of sample, descriptive: per test window the argmin of nu_boot, the argmin of nu and 100 random supports (stream
  [107, 3, universe, step]), weights the in-sample minimum-nu eigenvector, part one's labels over the next 125 days (phi2
  and half-life). Prediction 4 is judged by the paired Wilcoxon on phi2 (argmin of nu_boot minus argmin of nu; windows
  where they coincide drop out): median < 0 with p <= 0.05.

## Predictions

| Outcome | Author | Claude |
|---|---|---|
| The gate passes (the argmins differ in at least 3 of 20 windows) | 70% | 97% |
| P0 hits the argmin of nu_boot at b = 2,850 in at least 16 of 20 windows | 50% | 5% |
| The main rule holds | 20% | 10% |
| The argmin of nu_boot is more persistent out of sample than the argmin of nu (p <= 0.05) | 10% | 5% |

The author's column was written before exp39; Claude's after the smoke run. Claude's reasons: (1) in the smoke run
(B = 10) nu's argmin ranked between 1,059th and 29,541st in nu_boot; (2) the same: if the two orders differ that much,
nu's best 2% rarely contains nu_boot's argmin; (3) P3 estimates the same quantity with 5 resamplings and will likely be
the classical to beat; a regression on the rank of all 142,506 supports weighs the whole order, not its top 0.5%;
(4) part one found in-sample nu a weak guide to the next window.

## Times

Trial (helpers on): 100 resampled fits 0.14 s; one enumeration of nu on 142,506 supports 1.2 s, so the exact nu_boot
about 125 s per window; scores: nu 1.2 s, halves 2.4 s, P3 5.8 s, the other features 0.3 s; the b exact evaluations
0.6 s (713) and 2.2 s (2,850); LightGBM 1 s per window of data, a GNN epoch 1.1 s per window. Estimate: training windows
22 min, models 19 min, test windows 54 min, second run 8 min: about 1.7 hours, below the 5 hours of the rule, so
B = 100 and every window are kept (no amendment). Double run: the test stage again on the first 3 test windows (tag
repro, the main run's models); the CSVs of the truth, the methods' runs and the out of sample compared byte for byte
with the same rows of the main run (times in their own CSVs).

## Order, outputs

This commit; --train; --test; --test --tag repro --first 3; --compare; --report; helpers stopped; commit. Outputs:
results/exp39_truth.csv, exp39_runs.csv, exp39_oos.csv, exp39_train_runs.csv, exp39_robust_objective.csv,
exp39_times.csv, exp39_truth_times.csv, exp39_*_log.txt, exp39_repro_md5.txt; results/exp39_cache/ (not committed);
macros with the prefix Robust, letters only, no existing macro changed; commits of my files only; no push.
