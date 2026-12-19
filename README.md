# Graph Neural Networks as Surrogate Models for Sparse Mean-Reverting Portfolio Selection

**Federico Frezzotti**, master's thesis, M.Sc. Quantitative Finance, Università di Bologna, Department of Statistical
Sciences "Paolo Fortunati", December 2026.
Supervisor: Prof. Maurizio Morini. Co-supervisor: Prof. Umberto Cherubini.

This repository contains the code and the aggregated results of the thesis. The price data are not included
(see [Data](#data)).

## Abstract

A mean-reverting basket of a few stocks is the basis of statistical arbitrage. The thesis asks whether a surrogate
model, tabular (LightGBM) or on a graph (GCN, GraphSAGE, GAT), chooses baskets that work better out of sample and net
of costs than the classical criterion, the Box–Tiao predictability with a cardinality constraint. It tests this
walk-forward, with noise controls, markets with a known structure and pre-registered experiments. On US stocks the
classical basket behaves out of sample like a random basket (Sharpe −0.21), and no surrogate does better. On
dual-class shares a surrogate finds the pair in 90% of the windows, against 30% for the classical criterion, but a
simple rule on the correlation does the same. In large universes the graph filter beats the LightGBM filter for the
same number of evaluations, but in seconds it remains slower than the classical methods. A replicated deep learning
network for statistical arbitrage beats the classical rule and the best simple rule (Sharpe 2.33 against 0.68 and
0.97). Executed at the next day's opening it keeps an advantage before costs (1.51 against 0.56). With costs and in
the years after 2016 the advantage shrinks until it cannot be told apart from residual reversal.

## Repository structure

| folder | contents |
|---|---|
| `src/` | the library: data loading, VAR(1) and Box–Tiao predictability, basket selection, market graph, candidate features, simulator, trading rules, guided search, reporting |
| `experiments/` | one script per experiment, `exp00`–`exp41` (Parts I–III of the thesis), plus the check scripts and post hoc analyses cited in the thesis |
| `extra/` | the separate experiments `exp42`–`exp49`, each folder with its README (in Italian), preregistration, scripts and results |
| `results/` | preregistrations (`expNN_preregistration.md`), run logs, md5 checks of the repeated runs, aggregated result tables (CSV) |
| `figures/` | the figures of the thesis (PDF) |
| `notebooks/` | `thesis_notebook.ipynb` and its HTML export, a guided tour of the results built from `notebooks/build/` |
| `manuscript/` | only `numbers.tex` and `numbers.json`: every number quoted in the thesis as a LaTeX macro, written by the experiments (the thesis source is not included) |
| `standalone_XY/` | two standalone scripts that rebuild the surrogate dataset of exp08 (X, Y) and its LightGBM cross-validation without the rest of the code |
| `data/` | empty: the input files go here (see [Data](#data)) |

Every parameter and seed is in `config.py` (master seed 73; each experiment draws from its own stream).
Commit messages up to the submission are in Italian.

## How to reproduce

Python 3.12.9 (64-bit), CPU only. `requirements.txt` pins the versions used for every result.

```bash
pip install -r requirements.txt   # torch: CPU wheel, see the comment in the file
# put the data files in data/ (see Data)
python experiments/exp00_prepare_data.py   # data/bloomberg_prices.xlsx -> data/prices.pkl, run once
python experiments/exp01_premise.py
python experiments/exp02_pure_noise.py
# ... and so on, in numeric order, up to exp41
```

- Run every script from the repository root, in numeric order from `exp01` to `exp41` (`exp33b` after `exp33`,
  `exp38b`–`exp38d` after `exp38`). Each script needs only the outputs of experiments with a lower number. It writes
  its tables to `results/`, its figures to `figures/` and its numbers to `manuscript/numbers.tex`.
- The docstring at the top of each script says what it reads, what it writes and which options it takes. Many scripts
  have `--trial`, a short timed run. The later ones run in stages.
- The check scripts (`experiments/check_*.py`, `posthoc_2026_10_26.py`, `trading_stats_33_34.py`) run after the
  experiments they read.
- `exp41_covnet.py --qpcheck` solves 20 test cases again with cvxpy 1.9.3 (Clarabel), installed in a separate
  environment whose interpreter is passed with `--cvxpy-python`.
- `extra/`: see the README of each folder. Several of these experiments read saved outputs of the main experiments
  (for example `results/exp04_walkforward.csv` and `results/exp34_weights.npz`), so those must run first.
- Notebook: `python notebooks/build/build.py`, then
  `jupyter nbconvert --to notebook --execute --inplace notebooks/thesis_notebook.ipynb`.

Large intermediate outputs (`*.pkl`, `*.parquet` and `*.npz` in `results/`, and the cache folders) are not included.
The experiments that write them create them again.

## Data

The Bloomberg prices are not included because their licence does not allow redistribution. The other sources are
public. They are not included either: download them as described below. The file names are those expected by
`config.py`.

| file | source | format | used by |
|---|---|---|---|
| `data/bloomberg_prices.xlsx` | Bloomberg, daily last price (PX_LAST), adjusted for splits, not for dividends | Excel workbook, one sheet per index: `SPX_last` (S&P 500), `SX5E_last` (Euro Stoxx 50) and the Euro Stoxx sector sheets `SX6E_last`, `SX7E_last`, `SX8E_last`, `SXEE_last`, `SXNE_last` (utilities, banks, technology, energy, industrials). The header is on row 4. The first column is the date, followed by one column per stock (Bloomberg short name). 5,449 daily rows, 2005-01-03 to 2025-11-20. The file used has md5 `97328b338753db26b8769455babba368` (21,923,995 bytes). | all equity experiments |
| `data/prices.pkl` | built by `exp00` from the workbook | pickle, dict sheet → DataFrame | all equity experiments |
| `data/treasury_yields.csv` | FRED, US Treasury constant-maturity yields `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30` | CSV as downloaded from FRED: column `observation_date`, then one column per series, daily, in percent | exp04, exp14, exp16, exp19, exp22, exp27; `DGS1MO` is the risk-free rate in exp33–exp34; exp46, exp48, exp49 |
| `data/PET_PRI_FUT_S1_D.xls`, `data/NG_PRI_FUT_S1_D.xls` | EIA, NYMEX futures prices, contracts 1–4: https://www.eia.gov/dnav/pet/xls/PET_PRI_FUT_S1_D.xls and https://www.eia.gov/dnav/ng/xls/NG_PRI_FUT_S1_D.xls | Excel workbooks as published by EIA. The sheets used are WTI (`Data 1`), RBOB (`Data 3`) and heating oil (`Data 4`) in the petroleum workbook, and natural gas (`Data 2`). EIA stopped publishing these futures after 2024-04-05. | exp23 |
| `data/eurofxref-hist.zip` | ECB euro foreign exchange reference rates, whole history: https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip | zip with one CSV: column `Date`, then one column per currency (units per euro), `N/A` for missing | exp26 |
| `data/dual_class/<ticker>.csv` | Yahoo Finance via yfinance: the 18 tickers of the 9 dual-class pairs in `config.DUAL_PAIRS` | one CSV per ticker: `Date`, then daily Adj Close, Close, Dividends, High, Low, Open, Stock Splits, Volume. `python experiments/exp28_dual_class.py --download` writes them. | exp28–exp29 |
| `extra/exp42_open_execution/data/yahoo_ohlc_2026-11-15.parquet` | Yahoo Finance via yfinance: the S&P 500 stocks of the panel, 2005-01-01 to 2025-11-21, downloaded on 2026-11-15 | parquet, long format: `date`, `bbg` (the Bloomberg name), `yahoo` (the ticker), then daily Open, High, Low, Close, Adj Close, Volume. `python extra/exp42_open_execution/exp42_open_execution.py --download` writes it. The file used has md5 `6c8fe42cad550ba3f37ab147eb415fa7`. | exp42, exp43, exp45, exp45b, exp48 |
| `results/check_2026-11-12_dividends_yahoo.csv` | Yahoo Finance via yfinance | CSV with date, ticker, close, adjusted close and dividend, written by `experiments/check_2026_11_12_dividends.py` | that check, exp48 |

Yahoo revises its history, so a new download will not reproduce the md5 of the files used, and the scripts that
check those md5s will report a mismatch.

## Pre-registration

Experiments exp28–exp41 and all the experiments in `extra/` were pre-registered. exp31 was not run, and the
descriptive addendum exp33b and the post hoc analyses are labelled as such. Each design (hypotheses, tests and decision
rules) was committed on its own, in `results/expNN_preregistration.md` or
`extra/expNN_*/preregistration.md`, before the commit with its results. Some examples:

| experiment | preregistration | results |
|---|---|---|
| exp33 | `f52cfea` 2026-10-23 22:17 | `c4b0951` 2026-10-24 04:19 |
| exp34 | `55b851c` 2026-10-24 09:52 (amendments `3eb241d` 10:45, `9dfc0ba` 11:54) | `b198371` 2026-10-24 19:55 |
| exp42 | `20c95c5` 2026-11-15 22:50 | `7a1e0bd` 2026-11-15 23:02 |
| exp49 | `139318f` 2026-11-20 14:37 | `afb6af3` 2026-11-21 01:50 |

`git log --date=iso --format='%h %ad %s' -- results/exp34_preregistration.md` lists the commits of one
preregistration. The version submitted on 2026-11-17 is the tag `consegna-17-11`.

**Old and new hashes.** Before publication the history was rewritten with git-filter-repo. The rewrite removed the
manuscript and the notes on it, a few files with per-stock returns or model weights, and editor settings. It replaced
the author address and the local paths (now `<repo>`, `<tmp>` and `python`). In exp48 it replaced the returns of the Bloomberg panel with
`[Bloomberg, not redistributed]`. The commit dates were kept, but the hashes changed. Commit messages were updated to
the new hashes. **The hashes quoted inside some files are still the old ones**: several preregistrations in `results/`
and `extra/`, the logs, `check_step0` files and READMEs in `extra/`, a few code comments and older versions of the
notebook. The table below maps the preregistration commits. The tag `consegna-17-11` was `b0c1c05` and is now `9c67d4f`. For any other old hash,
the commit with the same date and message is the same commit (apart from the hashes quoted in the message).

| old | new | date | commit |
|---|---|---|---|
| `1b33c7e` | `2fc6cfa` | 2026-10-20 00:54 | exp28 preregistration |
| `8ea67c4` | `e11036f` | 2026-10-20 12:35 | exp29 preregistration |
| `392e5fb` | `f97a28d` | 2026-10-23 14:19 | exp30 preregistration |
| `c728f60` | `66e5d61` | 2026-10-23 20:05 | exp32 preregistration |
| `0c133f2` | `f52cfea` | 2026-10-23 22:17 | exp33 preregistration |
| `aefcd96` | `55b851c` | 2026-10-24 09:52 | exp34 preregistration |
| `2c4dbe5` | `3eb241d` | 2026-10-24 10:45 | exp34 amendment 1 |
| `576b5c7` | `9dfc0ba` | 2026-10-24 11:54 | exp34 amendment 2 |
| `7ab36a2` | `2feb9f5` | 2026-10-24 11:55 | exp34 amendment 2, time corrected |
| `de04144` | `983e99f` | 2026-10-24 21:35 | exp35 preregistration |
| `770e909` | `3f6405b` | 2026-10-24 22:33 | exp36 preregistration |
| `10c307a` | `1696996` | 2026-10-25 02:55 | exp38 preregistration |
| `cbd095a` | `bceedc7` | 2026-10-25 10:17 | exp38 amendment 1 |
| `b5bc3d7` | `9f5b9e5` | 2026-10-25 14:22 | exp38b preregistration |
| `13b33d6` | `f8b4540` | 2026-10-25 15:01 | exp38c preregistration |
| `a79f3dd` | `a5bc0c8` | 2026-10-25 16:18 | exp39 preregistration |
| `c59e89f` | `0b2b4fa` | 2026-10-25 18:04 | exp40 preregistration |
| `fc0ca15` | `7a3cce0` | 2026-10-25 21:57 | exp41 preregistration |
| `e42c0e4` | `c2bcc45` | 2026-10-26 00:03 | exp41 amendment 1 |
| `6e3aa41` | `9055561` | 2026-11-01 20:53 | exp38d preregistration |
| `1cf9ef7` | `20c95c5` | 2026-11-15 22:50 | exp42 preregistration |
| `a4ab143` | `738788d` | 2026-11-16 03:58 | exp43 preregistration |
| `faeae98` | `962eea6` | 2026-11-18 20:07 | exp44 preregistration |
| `65ce050` | `6270ade` | 2026-11-18 23:26 | exp45 preregistration |
| `6fdab5d` | `5b3c233` | 2026-11-19 13:59 | exp45b preregistration |
| `c60aeae` | `7f54cdb` | 2026-11-19 18:51 | exp46 preregistration |
| `bba90c1` | `455d5fb` | 2026-11-20 05:04 | exp47 preregistration |
| `e1de237` | `49a51fc` | 2026-11-20 08:40 | exp48 preregistration |
| `fa14ba8` | `139318f` | 2026-11-20 14:37 | exp49 preregistration |

## Post-submission experiments

`extra/exp44`–`extra/exp49` were run after the thesis was submitted (tag `consegna-17-11`) and are not part of the
submitted thesis. Each one is pre-registered and changes no result, file or macro of the thesis.

- `exp44_max_nu`: the basket with the maximum ν (the choice of Rácz and Fogarasi) on the walk-forward of exp04.
- `exp45_moving_band`: moving-band sparse baskets (Johansson, Schmelzer and Boyd, 2025) on the thesis panel, against
  random supports built and traded in the same way.
- `exp45b_open_execution`: the baskets of exp45 executed at the next day's opening.
- `exp46_learned_sparse`: a learned model that builds sparse long-short baskets, trained on the net return (gradient
  on the net Sharpe ratio, and PPO).
- `exp47_tuned_thresholds`: the thresholds of the Part I trading rule tuned on a validation period, with the days on
  which the market was closed removed.
- `exp48_dividends`: Part III with dividends (the Bloomberg panel is not adjusted for dividends).
- `exp49_rl_agents`: deep RL agents (longer PPO, and SAC) on real data.

`extra/exp42`–`extra/exp43` (execution at the next day's opening) were pre-registered after the first draft and are
reported in the thesis (Appendix, experiments 42 and 43).
