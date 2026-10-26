"""Trading layer.

M1 trades every basket with a z-score rule (Bollinger bands on the basket
value). The rule makes no forecast, so a good or bad backtest is about the
basket and nothing else:

    z_t = (p_t - m_t) / sigma_t        m_t, sigma_t over p_{t-L}, ..., p_{t-1}

with L = Z_LOOKBACK and day t itself left out of the window. With t inside it,
|z_t| could never exceed sqrt(L - 1) (4.36 for L = 20) and a stop at Z_STOP = 4
would almost never fire; with t outside, z is unbounded.

From flat, long the basket when -Z_STOP <= z < -Z_ENTRY, short when
Z_ENTRY < z <= Z_STOP: no position is opened with |z| already beyond the stop,
where the stop would close it the next day. Close when z comes back to Z_EXIT,
or when it runs past Z_STOP against the position (stop loss). Execution at the
close EXEC_DELAY days after the signal.

The band rule of Racz & Fogarasi (2025), Computational Economics 66(3),
section 4, is kept (thresholds) only for the comparison in M4: its bands come
from an LSTM forecast, so a poor result there cannot be pinned on the basket.

Costs. Each execution pays a proportional cost on the notional traded on every
leg plus a fixed cost per leg:

    cost = (COST_BPS / 1e4) * sum_i |n_i P_i|  +  (legs) * COST_FIXED_LEG

so a round trip on k legs with gross notional G costs about
C = 2 (COST_BPS / 1e4) G + 2 k COST_FIXED_LEG (manuscript, eq:cost). The
proportional part does not grow with k; only the fixed part does. This replaces
the old "2K x bp" rule, which made the whole cost scale with the number of legs.

Keep the trading rule IDENTICAL across selection methods - it is the controlled
variable. The only thing that changes between benchmark and surrogate is which
basket goes in.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import config as cfg

# The config parameters run() reads; each can be overridden by its lower-case name.
_PARAMS = ("Z_LOOKBACK", "Z_ENTRY", "Z_EXIT", "Z_STOP", "EXEC_DELAY",
           "CAPITAL", "COST_BPS", "COST_FIXED_LEG", "USE_LOG_PRICES")


# Not used by run(): the band rule of Racz & Fogarasi, kept for the comparison (module docstring).
def thresholds(forecast_path, alpha=None):
    """Band edges from a forecast path. Racz & Fogarasi eq. 20-21."""
    alpha = cfg.ALPHA_BAND if alpha is None else alpha
    p_min, p_max = float(np.min(forecast_path)), float(np.max(forecast_path))
    R = alpha * (p_max - p_min)
    return p_min + R, p_max - R          # (b_min, b_max)


# The cost formula of the module docstring in closed form (eq:cost in the manuscript).
def round_trip_cost(k=None, capital=None):
    """Dollar cost of one full round trip (open + close) on k legs with gross
    notional `capital`: 2 (COST_BPS/1e4) capital + 2 k COST_FIXED_LEG.
    Exact at the entry notional; at the exit the notional has drifted with prices."""
    k = cfg.K if k is None else k
    capital = cfg.CAPITAL if capital is None else capital
    return 2 * (cfg.COST_BPS / 1e4) * capital + 2 * k * cfg.COST_FIXED_LEG


# z_t = (x_t - mean) / std over x_{t-L} .. x_{t-1}: day t is outside its own window, so |z| is unbounded.
def zscore(values, lookback=None):
    """Rolling z-score of x_t against the mean and (population) std of the
    `lookback` observations x_{t-lookback}, ..., x_{t-1}: day t is excluded,
    and nothing after it is used. NaN for the first `lookback` days (window not
    yet full) and where the std is zero."""
    lookback = cfg.Z_LOOKBACK if lookback is None else lookback
    x = np.asarray(values, float)
    z = np.full(len(x), np.nan)
    if len(x) <= lookback:
        return z
    # Window j ends at day j + lookback - 1: it is the one behind day j + lookback (x[-1] enters no window).
    win = sliding_window_view(x[:-1], lookback)    # row j: x[j], ..., x[j+lookback-1]
    m, s = win.mean(axis=1), win.std(axis=1)
    # A flat window (zero std relative to the level) gives no z: left NaN.
    ok = s > 1e-12 * np.maximum(1.0, np.abs(m))
    # tail is a view on z: filling it fills z from day `lookback` on.
    tail = z[lookback:]
    tail[ok] = (x[lookback:][ok] - m[ok]) / s[ok]
    return z


# Overrides merged with the config defaults; an unknown name raises instead of being ignored.
def _params(overrides):
    """Dict of the _PARAMS by lower-case name: the config value unless overridden; TypeError on an unknown name."""
    names = {n.lower() for n in _PARAMS}
    unknown = set(overrides) - names
    if unknown:
        raise TypeError(f"unknown override(s): {sorted(unknown)}")
    return {n.lower(): overrides.get(n.lower(), getattr(cfg, n)) for n in _PARAMS}


# The state machine of the rule: it sees z only, never prices or P&L.
def _signal_states(z, z_entry, z_exit, z_stop):
    """Desired state (+1 long, -1 short, 0 flat) at the close of each day, and
    whether the change on that day was a stop. Opens only if
    z_entry < |z| <= z_stop. At most one change per day; after a stop the same
    side stays blocked until |z| < z_entry."""
    state, blocked = 0, 0
    out = np.zeros(len(z), int)
    stop = np.zeros(len(z), bool)
    for t, zt in enumerate(z.tolist()):
        if zt != zt:                      # NaN: no information, keep the state
            out[t] = state
            continue
        # After a stop the same side waits until z is back inside the entry band: no re-entry into the move.
        if blocked and abs(zt) < z_entry:
            blocked = 0
        # Flat: long when the basket is cheap (z below -z_entry), short when rich, never beyond the stop.
        if state == 0:
            if -z_stop <= zt < -z_entry and blocked != 1:
                state = 1
            elif z_entry < zt <= z_stop and blocked != -1:
                state = -1
        # Long: close when z climbs back to -z_exit, stop when it falls past -z_stop.
        elif state == 1:
            if zt >= -z_exit:
                state = 0
            elif zt < -z_stop:
                state, blocked, stop[t] = 0, 1, True
        else:
            # Short: the mirror image.
            if zt <= z_exit:
                state = 0
            elif zt > z_stop:
                state, blocked, stop[t] = 0, -1, True
        out[t] = state
    return out, stop


# The one trading rule of the thesis: every selector's basket goes through this function.
def run(S_in, S_out, idx, weights, **overrides):
    """Trade one basket over one evaluation window with the z-score rule.

    S_in, S_out: (days, assets) blocks as returned by draw_window (log prices if
    cfg.USE_LOG_PRICES). The last Z_LOOKBACK days of S_in are exactly the
    window behind the first day of S_out, so z is defined from the first
    trading day; they are not traded themselves. Overrides take the
    lower-case name of a config parameter, e.g. run(..., z_entry=1.5).

    Returns gross_pnl, costs, net_pnl (dollars), net_return (net_pnl / CAPITAL),
    n_trades (round trips), n_stops, days_in_market, max_drawdown (dollars, on
    the daily marked-to-market cumulative net P&L), daily_net_pnl (len(S_out)),
    and trades: one dict per round trip (entry, exit, side, stop), days counted
    from the start of S_out.
    """
    p = _params(overrides)
    L, D = int(p["z_lookback"]), int(p["exec_delay"])
    if not p["z_exit"] < p["z_entry"] < p["z_stop"]:
        raise ValueError("need z_exit < z_entry < z_stop")
    if D < 0:
        raise ValueError("exec_delay must be >= 0")
    S_in, S_out = np.asarray(S_in, float), np.asarray(S_out, float)
    if len(S_in) < L:
        raise ValueError(f"S_in has {len(S_in)} rows, z_lookback needs {L}")
    idx = list(idx)
    w = np.asarray(weights, float)
    n = len(S_out)

    # The last L in-sample days prepended, so the z of the first out-of-sample day uses days up to t - 1.
    block = np.vstack([S_in[-L:], S_out])[:, idx]
    z = zscore(block @ w, L)[L:]
    # Signal on the basket of log prices, P&L on the prices themselves.
    P = np.exp(block[L:]) if p["use_log_prices"] else block[L:]

    # State wanted at each close, executed D = EXEC_DELAY closes later.
    signal, stopped = _signal_states(z, p["z_entry"], p["z_exit"], p["z_stop"])
    held = np.zeros(n, int)                       # state executed at each close
    stop_exec = np.zeros(n, bool)
    if D < n:
        held[D:] = signal[:n - D]
        stop_exec[D:] = stopped[:n - D]
    if n:
        held[-1] = 0                              # liquidate at the last close

    # Sizing: the |dollar| amounts of the legs add up to CAPITAL at entry; the signs come from w.
    unit = p["capital"] * w / np.abs(w).sum()     # dollars per asset, long side
    rate, fixed = p["cost_bps"] / 1e4, p["cost_fixed_leg"]
    legs = np.count_nonzero(w)

    daily = np.zeros(n)
    cost_t = np.zeros(n)
    shares = np.zeros(len(w))
    trades, gross, prev = [], 0.0, 0
    # Marked to market daily; on a change of state the old position is closed (cost on today's
    # notional) and/or the new one opened (shares fixed at today's prices).
    for t in range(n):
        if t > 0:
            daily[t] = shares @ (P[t] - P[t - 1])
        if held[t] == prev:
            continue
        if prev != 0:                             # close
            tr = trades[-1]
            gross += shares @ (P[t] - P[tr["entry"]])
            cost_t[t] += rate * np.abs(shares * P[t]).sum() + legs * fixed
            tr.update(exit=t, stop=bool(stop_exec[t]))
            shares = np.zeros(len(w))
        if held[t] != 0:                          # open
            shares = held[t] * unit / P[t]
            cost_t[t] += rate * np.abs(shares * P[t]).sum() + legs * fixed
            trades.append(dict(entry=t, side=int(held[t])))
        prev = held[t]

    # Drawdown on the cumulative daily net P&L, the peak starting from 0.
    daily_net = daily - cost_t
    cum = np.cumsum(daily_net)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    costs = float(cost_t.sum())
    net = gross - costs
    return dict(
        gross_pnl=float(gross),
        costs=costs,
        net_pnl=float(net),
        net_return=float(net / p["capital"]),
        n_trades=len(trades),
        n_stops=sum(tr["stop"] for tr in trades),
        days_in_market=sum(tr["exit"] - tr["entry"] for tr in trades),
        max_drawdown=float((peak - cum).max()) if n else 0.0,
        daily_net_pnl=daily_net,
        trades=trades,
    )


# Used by self_test: an independent recomputation, so a bookkeeping bug in run() cannot hide.
def _accounting_error(S_out, w, res):
    """Recompute every execution from the trade log, independently of run().
    Returns the largest discrepancy in dollars."""
    P = np.exp(S_out)
    unit = cfg.CAPITAL * w / np.abs(w).sum()
    rate, legs = cfg.COST_BPS / 1e4, np.count_nonzero(w)
    cost = gross = 0.0
    for tr in res["trades"]:
        sh = tr["side"] * unit / P[tr["entry"]]
        gross += sh @ (P[tr["exit"]] - P[tr["entry"]])
        for day in (tr["entry"], tr["exit"]):
            cost += rate * np.abs(sh * P[day]).sum() + legs * cfg.COST_FIXED_LEG
    return max(abs((res["gross_pnl"] - res["net_pnl"]) - cost),
               abs(res["gross_pnl"] - gross),
               abs(res["daily_net_pnl"].sum() - res["net_pnl"]))


# Run after any change to run(): accounting, a null with no signal, a planted signal, the stop cap.
def self_test(seed=73, n_sims=2000, k=5, vol=0.015, phi=0.8):
    """Four checks on simulated log prices (L = Z_LOOKBACK warm-up days,
    then T_OUT trading days). Returns the numbers and a pass flag per check:

    accounting_ok  gross - net equals the cost of the executions, recomputed
                   from the trade log, on every simulated basket (within 1e-9)
    noise_ok       k independent random walks, random weights: the mean gross
                   P&L is within 3 standard errors of zero
    signal_ok      w's_t is an AR(1) with coefficient phi (k-1 random walks,
                   the k-th asset built to make it so): the mean gross P&L is
                   positive and more than 3 standard errors from zero
    jump_ok        a basket whose z jumps from 0 to 5 in one day opens no
                   position, while the same series with no cap (z_stop = inf)
                   does: the test would catch an entry rule without the cap
    """
    # One stream for every check: the noise windows first, then the signal windows.
    rng = np.random.default_rng(seed)
    L, T = cfg.Z_LOOKBACK, cfg.T_OUT
    idx = list(range(k))
    base = np.log(100.0)
    err = 0.0
    out = {}

    # noise: random weights on independent walks; signal: the last asset solved so that w's_t
    # is exactly the AR(1) u_t plus a constant.
    def simulate(kind):
        """One window of L + T days: log prices (L + T, k) and unit-norm weights (k,), kind "noise" or "signal"."""
        S = base + np.cumsum(rng.normal(0, vol, (L + T, k)), axis=0)
        if kind == "noise":
            w = rng.normal(size=k)
        else:
            w = np.append(rng.normal(0, 0.5, k - 1), 1.0)
            u = np.empty(L + T)
            u[0] = rng.normal(0, vol / np.sqrt(1 - phi ** 2))
            for t in range(1, L + T):
                u[t] = phi * u[t - 1] + rng.normal(0, vol)
            target = base * w.sum() + u          # w's_t, mean-reverting
            S[:, -1] = (target - S[:, :-1] @ w[:-1]) / w[-1]
        w = w / np.linalg.norm(w)
        return S, w

    # n_sims windows per kind: the mean gross P&L against its standard error.
    for kind in ("noise", "signal"):
        gross, net, costs, trades = (np.empty(n_sims) for _ in range(4))
        for i in range(n_sims):
            S, w = simulate(kind)
            res = run(S[:L], S[L:], idx, w, use_log_prices=True)
            err = max(err, _accounting_error(S[L:], w, res))
            gross[i], net[i], costs[i] = res["gross_pnl"], res["net_pnl"], res["costs"]
            trades[i] = res["n_trades"]
        se = gross.std(ddof=1) / np.sqrt(n_sims)
        out.update({f"{kind}_mean_gross": gross.mean(), f"{kind}_se_gross": se,
                    f"{kind}_mean_net": net.mean(), f"{kind}_mean_costs": costs.mean(),
                    f"{kind}_mean_trades": trades.mean()})
    out["noise_ok"] = bool(abs(out["noise_mean_gross"]) <= 3 * out["noise_se_gross"])
    out["signal_ok"] = bool(out["signal_mean_gross"] > 3 * out["signal_se_gross"])
    out["accounting_max_error"] = err
    out["accounting_ok"] = bool(err < 1e-9)

    # jump: a quiet periodic basket (0, a, 0, -a, ...), |z| <= 1.5, with one day
    # set to mean + 5 std of its window. z goes from 0 to 5 and back.
    a = 0.01
    p = a * np.tile([0.0, 1.0, 0.0, -1.0], (L + T) // 4 + 1)[:L + T]
    t0 = 4 * ((L + 30) // 4) + 1                 # out of sample; p[t0 - 1] = 0
    p[t0] = p[t0 - L:t0].mean() + 5 * p[t0 - L:t0].std()
    w = np.ones(k) / np.sqrt(k)
    S = base + np.outer(p, w)                    # w's_t = constant + p_t
    z = zscore(S @ w, L)
    capped = run(S[:L], S[L:], idx, w, use_log_prices=True)
    uncapped = run(S[:L], S[L:], idx, w, use_log_prices=True, z_stop=np.inf)
    out.update(jump_z_before=z[t0 - 1], jump_z=z[t0],
               jump_trades=capped["n_trades"], jump_trades_uncapped=uncapped["n_trades"])
    out["jump_ok"] = bool(capped["n_trades"] == 0 and uncapped["n_trades"] > 0)
    return out
