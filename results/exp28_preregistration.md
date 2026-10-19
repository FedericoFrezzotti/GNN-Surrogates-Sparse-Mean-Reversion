# exp28 - Dual-class pairs as real planted baskets: preregistration

Written 2026-10-20 00:53 (Europe/Rome), before any computation on the pairs (the only operations done so far: downloading the
series, aligning their dates to the panel, replaying exp01's 40 windows and checking on which windows each
pair has data on all 375 days, to make the assignment below). Committed alone.

## Question

On the professor's data no selector beats chance, and in the simulator the graph could not see the basket.
Here a known structure is put into real data: the two share classes of the same company (equal or almost
equal economic rights, different votes), whose prices are tied by construction. Does the classical
criterion find them? Does a learned surrogate (LightGBM, GNN) find them where nu does not, on pairs never
seen in training? It is the first test in which the graph can matter.

## Pairs and data

| pair | classes (Yahoo tickers) | first day used |
|---|---|---|
| BRK | BRK-A / BRK-B | panel start |
| LEN | LEN / LEN-B | panel start |
| HEI | HEI / HEI-A | panel start |
| MOG | MOG-A / MOG-B | panel start |
| BF | BF-A / BF-B | panel start |
| GEF | GEF / GEF-B | panel start |
| GOOG | GOOGL / GOOG | 2014-04-03 (before it Yahoo back-fills GOOG with the same pre-split shares) |
| NWS | NWSA / NWS | 2013-06-19 |
| FOX | FOXA / FOX | 2019-03-13 |

- Source: Yahoo Finance through yfinance 1.7.0 (Stooq answered with a JavaScript challenge instead of the
  CSV on 2026-10-20). Price: "Adj Close", adjusted for splits AND dividends (so the different dividends of
  the two Greif classes enter as total return); "Close" (splits only) kept for the checks. Files in
  data/dual_class/ (not in git).
- Alignment: the days of the professor's file. On the 193 days of that file when the US market was closed
  (holidays, where the file repeats the previous price on every series) the last Yahoo price is repeated;
  a day missing from Yahoo while the market was open stays missing. A pair is available on a window if
  both classes have a positive price on all its 375 days.
- Checks to report (after this commit): days with |d log p| > 0.2 near a split ratio, missing days, and per
  pair the period, the correlation of returns, the sd of the spread in bp, its half-life over the period.
  Rule fixed now: a series with an uncorrected split or a data error is fixed if the fix is unambiguous,
  otherwise its pair is dropped and the windows are reassigned with the rule below.

## Design

- exp01's 40 windows (same dates, same 30 titles), T_IN = 250, T_OUT = 125, K = 5, N = 30 (142,506
  supports). In every window 2 of the 30 titles, drawn at random (seed SEED + 26 = 99), are replaced by the
  two classes of the assigned pair (log adjusted prices). If a class of the pair is already among the 30
  (e.g. ALPHABET INC-A), it is first replaced by another title of the panel drawn at random (never a class
  of a dual-class company).
- Windows sorted by date: the first 20 train, the last 20 test. Training pairs BRK, LEN, HEI, MOG; test
  pairs BF, GEF, GOOG, NWS, FOX: a test pair never appears in training (a single class of a test company,
  e.g. BROWN-FORMAN -B, can be one of the 30 titles of a training window, as in exp01).
- Assignment rule: windows in date order; among the pairs of the split available on the window, the one
  used least so far, ties broken by a random order drawn from the seed. Result: 5 windows per training pair,
  4 per test pair (table below).

## Measures

(a) Recovery over all 142,506 supports. Minimum nu (full numerator) and minimum variance (smallest
eigenvalue of Gamma_0 on the support, its unit-norm eigenvector): does the chosen support hold both classes
of the pair? Rank of the best support holding the pair, by nu and by minimum variance (a support holds the
pair by chance with probability C(28,3)/C(30,5) = 2.30%). Simple reference: the pair with the strongest
Engle-Granger cointegration of the universe in sample (the most negative t of the two directions, constant,
one lag, as src.graph); the minimum-nu support among those holding it; does it hold the dual-class pair?

(b) Persistence. phi2 and half-life out of sample of the spread of the pair (log P_A - log P_B) and of the
chosen baskets (minimum nu, minimum variance, simple reference, and in the test windows the first candidate
of LightGBM and of each GNN), against the random candidates of the window (median). Trading, descriptive:
backtest.run with the frozen rule and exp03's costs.

(c) Surrogate. Per window 10,000 random supports (no enrichment: about 2.3% hold the pair). Features: those
of exp08 (src.features, the 26 predictors of exp10) plus aggregates over the pairs inside the support:
the largest correlation of returns and the largest cointegration statistic (already corr_max and coint_max
among exp08's features) and the smallest variance of a pair spread s_i - s_j over the in-sample window
(new). Label: holds the pair. Models: LightGBM lambdarank (relevance 1/0, LGBM_PARAMS, LGBM_ROUNDS); GCN,
GraphSAGE and GAT "+feat" of exp18 on the graph of the window (edges |corr|, |pcorr|, cointegration as
exp18, nodes vol, beta, avg_corr), GNN_PARAMS, 3 seeds, loss = -log of the softmax mass on the positive
candidates (exp18's loss with several positives), early stopping on training windows 17-20; the best single
feature (with its sign) by mean ROC-AUC over the training windows as reference. Train on windows 1-20,
test on 21-40. Metrics on the test windows: share of windows whose first candidate holds the pair, median
rank of the first candidate holding it, precision in the first 10; against minimum nu and minimum variance
on the same candidates. Permutation test as exp18: LightGBM and GCN +feat trained with the labels permuted
inside each training window must fall to chance on the test windows.

## Predictions

1. Minimum variance finds the pair in most windows.
2. nu finds it only when the spread of the pair reverts within a few days (in-sample half-life below 3
   days), rarely otherwise.
3. LightGBM and the GNNs trained on "holds the pair" find it in the test windows at least as often as
   minimum variance, and the GNN does no better than LightGBM with the pair aggregates.
4. Out of sample the spread of the pair persists (phi2 below the median of the random candidates); after
   costs the trading does not earn.

## Assignment of the pairs to the windows

| # | exp01 window | first in-sample day | split | pair | titles replaced by the pair | class already in the universe, replaced first |
|---|---|---|---|---|---|---|
| 1 | 25 | 2005-02-03 | train | BRK | CISCO SYSTEMS, ESSEX PROPERTY |  |
| 2 | 24 | 2005-03-04 | train | LEN | HERSHEY CO/THE, CHEVRON CORP |  |
| 3 | 8 | 2005-11-16 | train | HEI | COSTCO WHOLESALE, STRYKER CORP |  |
| 4 | 20 | 2006-02-21 | train | MOG | CH ROBINSON, ARCH CAPITAL GRP |  |
| 5 | 1 | 2006-03-06 | train | MOG | SLB LTD, CLOROX CO |  |
| 6 | 40 | 2007-01-02 | train | BRK | ROYAL CARIBBEAN, GLOBE LIFE INC |  |
| 7 | 29 | 2007-03-29 | train | LEN | AMGEN INC, O'REILLY AUTOMOT |  |
| 8 | 17 | 2007-04-17 | train | HEI | PNC FINANCIAL SE, S&P GLOBAL INC |  |
| 9 | 9 | 2007-05-24 | train | MOG | CHEVRON CORP, MOLINA HEALTHCAR |  |
| 10 | 38 | 2008-05-01 | train | BRK | BROWN-FORMAN -B, MORGAN STANLEY | BERKSHIRE HATH-B -> VERISIGN INC |
| 11 | 35 | 2008-08-05 | train | HEI | GENERAL DYNAMICS, REGENERON PHARM |  |
| 12 | 2 | 2008-11-04 | train | LEN | EQUINIX INC, INTUITIVE SURGIC |  |
| 13 | 21 | 2009-01-27 | train | HEI | VERTEX PHARM, DANAHER CORP |  |
| 14 | 32 | 2009-12-18 | train | LEN | KLA CORP, BLACKROCK INC |  |
| 15 | 18 | 2010-01-18 | train | MOG | EXXON MOBIL CORP, COSTCO WHOLESALE |  |
| 16 | 22 | 2010-05-07 | train | BRK | REVVITY INC, UDR INC |  |
| 17 | 7 | 2010-05-12 | train | MOG | WR BERKLEY CORP, ERIE INDEMNITY-A |  |
| 18 | 15 | 2011-02-24 | train | BRK | EQUITY RESIDENTI, FRANKLIN RES INC |  |
| 19 | 5 | 2011-09-30 | train | HEI | MARSH & MCLENNAN, BROWN-FORMAN -B |  |
| 20 | 26 | 2011-11-30 | train | LEN | MASCO CORP, M&T BANK CORP |  |
| 21 | 39 | 2012-06-27 | test | GEF | TYLER TECHNOLOG, TRACTOR SUPPLY |  |
| 22 | 12 | 2012-12-28 | test | BF | SHERWIN-WILLIAMS, T ROWE PRICE GRP |  |
| 23 | 31 | 2013-01-10 | test | BF | QUANTA SERVICES, TRUIST FINANCIAL |  |
| 24 | 23 | 2013-08-12 | test | NWS | TEXAS PACIFIC LA, IDEXX LABS |  |
| 25 | 10 | 2014-02-03 | test | NWS | HUMANA INC, AKAMAI TECHNOLOG |  |
| 26 | 16 | 2014-02-03 | test | GEF | VENTAS INC, 3M CO |  |
| 27 | 34 | 2014-03-13 | test | BF | FRANKLIN RES INC, SALESFORCE INC |  |
| 28 | 6 | 2014-04-09 | test | GOOG | WEYERHAEUSER CO, ARCHER-DANIELS |  |
| 29 | 37 | 2015-08-06 | test | GOOG | LENNOX INTL INC, UDR INC |  |
| 30 | 19 | 2018-01-26 | test | NWS | COSTCO WHOLESALE, AON PLC-CLASS A |  |
| 31 | 3 | 2019-02-11 | test | GEF | AMEREN CORP, BLACKROCK INC |  |
| 32 | 28 | 2019-09-27 | test | FOX | COTERRA ENERGY I, FRANKLIN RES INC |  |
| 33 | 36 | 2019-10-17 | test | FOX | LAM RESEARCH, NRG ENERGY |  |
| 34 | 30 | 2020-03-06 | test | FOX | NETFLIX INC, WELLS FARGO & CO |  |
| 35 | 33 | 2020-05-12 | test | GOOG | SEMPRA, UNIVERSAL HLTH-B |  |
| 36 | 4 | 2020-06-03 | test | NWS | PRUDENTL FINL, DTE ENERGY CO |  |
| 37 | 14 | 2022-11-17 | test | GEF | GARTNER INC, LABCORP HOLDINGS |  |
| 38 | 11 | 2023-05-02 | test | BF | UNITEDHEALTH GRP, OCCIDENTAL PETE |  |
| 39 | 27 | 2023-07-10 | test | GOOG | MOSAIC CO/THE, ROSS STORES INC |  |
| 40 | 13 | 2024-03-11 | test | FOX | JOHNSON&JOHNSON, DUKE ENERGY CORP |  |
