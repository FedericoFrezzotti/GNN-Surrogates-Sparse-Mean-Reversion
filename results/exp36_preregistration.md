# exp36 - exp35's design on European stocks, and the two markets combined: preregistration

Written 2026-10-24 22:35 (Europe/Rome), before any computation of exp36 on the European data. Committed alone. From this
commit the design does not change; if something cannot be done as written, the run stops and the question goes back to
the author. Seed PAIRSEU_SEED = SEED + 32 = 105 (the first free stream).

## Question

exp35 (results/exp35_preregistration.md, commit a3f01e9) found on the S&P 500, 2006-12 to 2025-11, timing (b), 2 bp:
the learned filter (variant 5) +0.47 against the best simple filter (Engle-Granger) +0.32, a difference of +0.15;
variant 7 +0.52, +0.20 above it (Ledoit-Wolf p = 0.23). The authors know these numbers. Does the edge of the learned
filter over the simple filters come back on a market never used for pairs or residual strategies, and what is the
estimate combining the two markets?

What was seen of the European data before this file: the six sheets SX5E_last, SX6E_last, SX7E_last, SX8E_last,
SXEE_last and SXNE_last in data/prices.pkl share the calendar of the file (5,449 rows, 2005-01-03 to 2025-11-20, the
same dates as SPX_last); 180 columns, 155 distinct names; the 25 names in more than one sheet have identical prices in
each; no two distinct names have the same series; 116 stocks have a first price in 2005, the other 39 from 2006 to 2024;
no series has a gap after its first price, ends before 2025-11-20 or has a non-positive price. No return, holiday,
pair, signal or result was computed on these data. The code was run only on synthetic panels (the synthetic part of
self_test and a dry run of the analysis on two synthetic markets).

## What is exp35's and what is new

Unchanged (exp35's code imported, its parameters in config.py untouched): cohorts (formation 12 calendar months,
trading 6, a cohort a month), the stocks of a cohort (a price on every formation and trading day, no stretch of 10 or
more consecutive zero returns in that window), the 50 pairs with the smallest distance, opening at 2 formation
standard deviations, closing at the crossing or at the end of the period, timings (a) and (b), costs 0 / 1 / 2 / 5 bp
per side, borrowing fees of 0.5% and 2.5% a year, committed and fully invested capital, residuals (5 PCA factors,
252 / 60 days), the 11 features, the three-barrier label, the monthly walk-forward with an embargo of 5 trading days,
the threshold (the training share of profitable labels), LightGBM's parameters (seed 104 included) and the logistic
regression, the evaluation from the first month with at least 500 training labels, the sub-periods (before 2017 and
from 2017), variants 1-8. Variant 6's market leg: the equally weighted portfolio of the cohort's stocks, as in exp35.

New, for the European data:
- Stocks: the six sheets merged; a stock in more than one sheet kept once (prices checked equal). The number is
  reported (180 columns, 155 stocks).
- Closed days: the file repeats the last price when the exchanges are closed, on the file's single calendar. A day is
  dropped when at least 90% of the stocks with a price on it and on the day before have a zero return; the number is
  reported. The US holidays are not used (on them the European prices move).
- Residuals on simple returns: our data have no euro risk-free rate (exp35 subtracted the US 1-month Treasury). The
  risk-free is the same for every stock on a day, so it changes the residuals very little.
- The random pairs of variant 8 are drawn with seed (105, 8, cohort); exp35's code gained an optional seed argument
  for this, its default unchanged (exp35's numbers must come back: see the checks).
- The filter is retrained from scratch on the European openings only (variant 5, 7 and the logistic regression).

Two more variants (both filter the openings of the base rule, like variant 5: one dollar a leg, committed capital 50
a cohort, a skipped opening leaves the pair flat until the base position would have closed):
9. Base with a simple volatility filter: open only if, at the signal day t, the 20-day realised volatility of the
   equally weighted portfolio of the universe (exp35's market_vol feature: all stocks with a return each day) is above
   its median over the 252 trading days before t (the values available). It joins the simple filters.
10. Transfer (secondary): exp35's LightGBM, same parameters, trained on the US openings of exp35 whose label was
   resolved by the date of the European trading day R - 5 (R the first trading day of the European month), refitted
   every month, applied without any European label to the European openings signalled in that month; threshold = the
   share of profitable labels in that US training set.

## Measures and rule (fixed now)

- Main measure: D = net Sharpe (timing b, 2 bp, committed capital) of variant 5 minus the best net Sharpe among
  variants 2, 3, 4 and 9 (the best on the evaluation period: the strictest comparison), on Europe. Reported with exp32's
  Ledoit-Wolf HAC test of the difference of the two daily series: standard error, 95% interval (D +- 1.96 se), p.
- The same D on the US: exp35 recomputed by this script (same code and data; its Sharpe ratios must equal exp35's
  results), variant 9 added to the competitors, so the US best may change from Engle-Granger.
- Combined estimate: D_eu and D_us with weights 1/se^2; estimate, standard error 1/sqrt(sum of the weights), p
  two-sided (normal). The two estimates are treated as independent; the two periods overlap, so the correlation of the
  two daily difference series on the common dates is reported as a diagnostic (not used in the estimate).
- Secondary: the same D, the same combination, for variant 7; exp35's full rule on Europe (variant 7 net >= 0.5 and at
  least +0.3 above the best of variants 1-4 and 9); everything exp35 reports (Sharpe by year, before and from 2017,
  turnover, duration, share not converged, share profitable, break-even, borrowing fees of 0.5% and 2.5%, both
  timings, both capital measures, cost curve, AUC of LightGBM, logistic and transfer, share of openings skipped by
  each filter, market leg of variants 6-7), for all 10 variants and the logistic filter.

## Predictions (the author's, as written)

- Base, Europe, net (b, 2 bp): between -0.3 and 0.3.
- D on Europe positive: probability about 50%; value between -0.3 and +0.4.
- exp35's full rule on Europe: about 10%.
- Variant 9 is worth at least as much as the best simple filter of exp35 (checked on Europe: variant 9 >= the best of
  variants 2-4, net, b, 2 bp; the same comparison on the US is reported).
- Combined estimate significant at 5%: about 15%.

## Limits, declared

Current members of the indices (survivors; the bias favours convergence); prices not adjusted for dividends; a small
universe (155 stocks in all, fewer per cohort, against 346-496 in the US); the European sheets were used in part one of
the thesis, but only for the minimum-nu baskets, never for pairs or residuals; the entry rule looks at the trading
period, as in exp35; prices in the currencies of the file.

## self_test

1. exp35's self_test: its synthetic checks (cointegrated pairs gain, random walks near zero, a noise filter gives no
   gain, P&L trade by trade = vectorised, residuals = exp33's) and its look-ahead check on the US panel.
2. Removal of the European closed days on a synthetic panel of 20 stocks: a day with every return zero is dropped, a
   day with 50% zero returns is not (also at the threshold: 90% dropped, 85% not).
3. Look-ahead on the European panel (all its stocks up to mid-2009, 10 pairs a cohort) with a US source for the transfer
   (60 random US stocks, same period): the European prices after 2008-06-16 and the US prices after that date
   multiplied by unrelated random walks, the stocks of each cohort fixed; no decision at t changes (signal paths up to
   t; for the openings up to t the features, leg weights, the decisions of the learned filter, the logistic regression,
   the transfer and the volatility filter, within 1e-9 relative; labels resolved by t). A deliberate one-day error on
   the European signals must be detected.
4. In every full run: P&L trade by trade = vectorised on all European trades (1e-12); the US side gives back exp35's
   Sharpe ratios.

Synthetic part, already run: exp35's synthetic checks with exactly exp35's numbers; closed days: flags 1, 0, 1, 0 for
100%, 50%, 90%, 85%.

## Execution

- --trial first, for the times; if a full run exceeds 2 hours, stop and ask the author before launching it.
- Two full runs with identical numbers (md5 of the CSVs).
- Outputs: experiments/exp36_pairs_europe.py; results/exp36_summary, _years, _rules, _cohorts, _fits, _transfer (csv)
  and _trades, _events, _daily (parquet), not committed; LaTeX macros with the prefix Pairseu (letters only), no
  existing macro changed; a block in config.py; one commit (with exp35's optional seed argument); no push.
