# exp29 - Trading the dual-class pair on its own: preregistration

Written 2026-10-20 12:34 (Europe/Rome), before any computation of exp29. Committed alone. No new data:
exp28's data, windows and assignments are reused as they are.

## Question

In exp28 the spread of the dual-class pair persists out of sample (phi2 0.821 against 0.925 for the random
candidates, half-life 7 days), but it was traded inside 5-asset baskets, which dilute it and pay the costs on
10 legs. In sample, adding assets never raises the minimum nu, so the criterion always picks 5 assets even
when the structure is a pair. Here the pair is traded on its own.

## Design

- exp28's 40 windows (exp01's dates and titles, with the pair of results/exp28_preregistration.md in place of
  2 titles), T_IN = 250 in sample, T_OUT = 125 out of sample. Windows 1-20 by date are the training windows of
  exp28, 21-40 the test windows.
- The spread of the pair (classes A and B, log adjusted prices) with two sets of weights, both from the
  in-sample window only:
  (i) +1 and -1 on the log prices;
  (ii) the minimum-nu eigenvector of the 2-asset support (src.features.support_nu with the VAR and Gamma_0 of
  the whole 30-asset window, numerator "full", as in the rest of the thesis).
- Trading: backtest.run with the frozen rule (z-score on the 20 days up to t - 1, entry 2 < |z| <= 4, exit at
  0, stop at 4, execution on the next day) and exp03's costs (5 bp per side on the notional of every leg plus
  1 $ per leg per execution, 10,000 $ gross notional): 4 legs per round trip.
- Versions:
  1. the pair in all 40 windows;
  2. the pair only in the windows where exp28's minimum-variance support holds it (elsewhere no position, net 0);
  3. the same for exp28's minimum-nu support;
  4. in the 20 test windows only, the same for exp28's LightGBM first candidate and for the best GNN of exp28:
     GAT (GCN and GAT tie on the share of windows whose first candidate holds the pair, 90%; GAT has the
     higher precision in the first 10, 88% against 82%).
- References: 100 random pairs of titles of the same 30-asset universe per window (drawn without replacement
  among the C(30, 2) - 1 = 434 pairs other than the dual-class one; seed SEED + 27 = 100), same two weightings
  and same rule, summarised by their median per window; the 5-asset basket of exp28 of each selector (minimum
  nu, minimum variance, and in the test windows LightGBM and GAT), as traded in exp28.
- Robustness, in a separate table only: execution delay 0; proportional cost 1 bp per side.
- Dilution: per window, the in-sample nu of the 2-asset support (the pair) and of the best 5-asset support
  that holds the pair (minimum nu over the 3,276 supports with both classes), and the out-of-sample phi2 of
  both (in-sample minimum-nu weights).

## Measures

Per version, per weighting and per pair: net, gross and costs (totals over the windows, % of the gross
notional), Sharpe (daily net P&L over the out-of-sample days of the windows put together, flat days included,
annualised; and the median of the per-window Sharpe), number of round trips, share of windows with a positive
net. Wilcoxon per window, paired, on the net against the median of the 100 random pairs of the window
(versions 2-4 with 0 in the windows without a position). The windows are not contiguous (exp01's random
dates): "put together" is a pooled sample, not an equity curve.

## Predictions

1. The gross P&L of the pair is positive in most windows (version 1, both weightings).
2. The net is positive for the wide and slow spreads (LEN, HEI, BF, NWS, FOX) and negative for the tight and
   fast ones (BRK, MOG) (version 1, per pair, both weightings).
3. No prediction on the sign of the overall net.
