"""Trading layer. THIS IS THE PIECE STILL TO BUILD (M1).

Follow Racz & Fogarasi (2025), Computational Economics 66(3), section 4:

    R     = alpha * (p_max - p_min)          alpha = 0.05, set by eye in the paper
    b_max = p_max - R                        (eq. 20)
    b_min = p_min + R                        (eq. 21)

Two states, Cash and Portfolio. Enter when the value falls below b_min and the
one-step forecast confirms the turn; exit when it rises above b_max and the
forecast confirms. Band refreshed every 5 days. No stop loss in the paper.

What they do NOT do, and what you must: charge transaction costs. A round trip
on a K-asset basket is 2*K legs, so at COST_BPS_PER_LEG basis points one-way
the cost of a complete round trip is 2 * K * COST_BPS_PER_LEG basis points of
gross notional. Their reported edge is ~288 bps per 100-day test; with K=10
that is ~100 bps of cost against it.

Keep the trading rule IDENTICAL across selection methods - it is the controlled
variable. The only thing that changes between benchmark and surrogate is which
basket goes in.
"""
import numpy as np
import config as cfg


def thresholds(forecast_path, alpha=None):
    """Band edges from a forecast path. Racz & Fogarasi eq. 20-21."""
    alpha = cfg.ALPHA_BAND if alpha is None else alpha
    p_min, p_max = float(np.min(forecast_path)), float(np.max(forecast_path))
    R = alpha * (p_max - p_min)
    return p_min + R, p_max - R          # (b_min, b_max)


def round_trip_cost_bps(k=None, bps_per_leg=None):
    """Cost of one full round trip on a k-asset basket, in basis points."""
    k = k or cfg.K
    bps_per_leg = cfg.COST_BPS_PER_LEG if bps_per_leg is None else bps_per_leg
    return 2 * k * bps_per_leg


def run(prices_block, idx, weights, forecast_path=None, **kw):
    """Walk-forward execution of one basket over one evaluation window.

    Returns a dict with: net_pnl, gross_pnl, n_trades, turnover, max_drawdown.
    """
    raise NotImplementedError(
        "M1: implement the two-state rule above, then verify that a basket with "
        "zero mean reversion loses exactly the cost of its trades."
    )
