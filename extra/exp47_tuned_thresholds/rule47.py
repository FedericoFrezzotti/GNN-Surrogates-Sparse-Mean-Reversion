"""exp47: the z-score rule of src/backtest.py with three parameters.

    L   window of the rolling mean and std of the basket value (days t-L .. t-1, day t left out);
    e   entry threshold;
    s   stop (a number) or None.

With s a number: open when e < |z| <= s (long when z is low, short when high), stop when |z| > s against the
position, and after a stop no re-entry on the same side until |z| < e. With s None: open when |z| > e, no stop.
Exit always when z comes back to 0. Everything else as src/backtest.run: execution `delay` closes after the
signal, the legs sized so that their |dollar| amounts add up to the capital at each entry, cost_bps on the notional
of every leg plus cost_fixed per leg at each execution, marked to market daily, liquidation at the last close.

The z-score is backtest.zscore itself; the state machine and the accounting are written here and checked against
backtest.run (exp47_tuned_thresholds.py --check: every row of exp04 with (20, 2, 4), and the 24 rules against
backtest.run with the same overrides on simulated windows).
"""
import numpy as np

import config as cfg
from src.backtest import zscore

EXIT = 0.0
assert cfg.Z_EXIT == EXIT, "exp47 assumes the thesis exit at z = 0"


def states(z, e, s):
    """Desired state (+1, -1, 0) at each close and whether the change of that day was a stop. s = inf: no stop."""
    st, blocked = 0, 0
    out = np.zeros(len(z), int)
    stop = np.zeros(len(z), bool)
    for t, zt in enumerate(z.tolist()):
        if zt == zt:                               # NaN keeps the state
            if blocked and abs(zt) < e:
                blocked = 0
            if st == 0:
                if -s <= zt < -e and blocked != 1:
                    st = 1
                elif e < zt <= s and blocked != -1:
                    st = -1
            elif st == 1:
                if zt >= -EXIT:
                    st = 0
                elif zt < -s:
                    st, blocked, stop[t] = 0, 1, True
            else:
                if zt <= EXIT:
                    st = 0
                elif zt > s:
                    st, blocked, stop[t] = 0, -1, True
        out[t] = st
    return out, stop


def run_rule(S_in, S_out, idx, w, L, e, s, delay=None, cost_bps=None, cost_fixed=None, capital=None):
    """Trade one basket over S_out (log prices, days x assets) with the rule (L, e, s); the last L rows of S_in
    give the z of the first days. Returns net_pnl, gross_pnl, costs, net_return, n_trades, n_stops,
    days_in_market, daily_net_pnl, signal (desired state at each close), held (executed state), trades."""
    delay = cfg.EXEC_DELAY if delay is None else int(delay)
    cost_bps = cfg.COST_BPS if cost_bps is None else float(cost_bps)
    cost_fixed = cfg.COST_FIXED_LEG if cost_fixed is None else float(cost_fixed)
    capital = cfg.CAPITAL if capital is None else float(capital)
    s = np.inf if s is None else float(s)
    L = int(L)
    if not EXIT < e < s:
        raise ValueError("need 0 < e < s")
    S_in, S_out = np.asarray(S_in, float), np.asarray(S_out, float)
    if len(S_in) < L:
        raise ValueError(f"S_in has {len(S_in)} rows, L = {L}")
    idx = list(idx)
    w = np.asarray(w, float)
    n = len(S_out)

    block = np.vstack([S_in[-L:], S_out])[:, idx]
    z = zscore(block @ w, L)[L:]
    P = np.exp(block[L:])
    signal, stopped = states(z, e, s)
    held = np.zeros(n, int)
    stop_exec = np.zeros(n, bool)
    if delay < n:
        held[delay:] = signal[:n - delay]
        stop_exec[delay:] = stopped[:n - delay]
    if n:
        held[-1] = 0

    prev = np.r_[0, held[:-1]]
    assert not np.any((held != 0) & (prev != 0) & (held != prev)), "a direct flip of the position"
    opens = np.flatnonzero((held != 0) & (prev == 0))
    closes = np.flatnonzero((held == 0) & (prev != 0))
    assert len(opens) == len(closes)

    unit = capital * w / np.abs(w).sum()
    rate, legs = cost_bps / 1e4, np.count_nonzero(w)
    daily = np.zeros(n)
    cost_t = np.zeros(n)
    gross = 0.0
    trades = []
    for o, c in zip(opens.tolist(), closes.tolist()):
        sh = held[o] * unit / P[o]
        daily[o + 1:c + 1] = (P[o + 1:c + 1] - P[o:c]) @ sh
        cost_t[o] += rate * np.abs(sh * P[o]).sum() + legs * cost_fixed
        cost_t[c] += rate * np.abs(sh * P[c]).sum() + legs * cost_fixed
        gross += sh @ (P[c] - P[o])
        trades.append(dict(entry=o, exit=c, side=int(held[o]), stop=bool(stop_exec[c])))
    costs = float(cost_t.sum())
    return dict(net_pnl=float(gross - costs), gross_pnl=float(gross), costs=costs,
                net_return=float((gross - costs) / capital), n_trades=len(trades),
                n_stops=sum(t["stop"] for t in trades), days_in_market=int(sum(t["exit"] - t["entry"] for t in trades)),
                daily_net_pnl=daily - cost_t, signal=signal, held=held, trades=trades)
