"""Trading a basket of yields: the frozen z-score rule of src.backtest, with
the P&L in rates.

The data are constant-maturity yields in percent. The basket value is
b_t = sum_i w_i y_i, in basis points (BP x percent). Positions are sized in
DV01: one unit of position gains RATES_DV01 dollars for every basis point
that b rises, so leg i carries a DV01 of RATES_DV01 * w_i (signed). Every
execution costs RATES_COST_BP basis points of yield on every leg,
|RATES_DV01 * w_i| * RATES_COST_BP dollars. No carry, roll-down or financing.

The signal is backtest's, unchanged: backtest.zscore on the last Z_LOOKBACK
days before the traded block and the block itself (window ending at t - 1),
backtest._signal_states, execution EXEC_DELAY closes later, liquidation at the
last close. backtest.run builds the executed state inside its P&L loop, on
prices of shares, so the few lines that delay it are repeated in positions();
self_test checks that they give the same positions as backtest.run on the same
series. Only the P&L differs.
"""
import numpy as np
import config as cfg
from src import backtest

# The rule's parameters (same names as in backtest) plus the DV01 and the cost in basis points.
_PARAMS = ("Z_LOOKBACK", "Z_ENTRY", "Z_EXIT", "Z_STOP", "EXEC_DELAY", "RATES_DV01", "RATES_COST_BP")
BP = 100.0                                         # basis points per percentage point


# Same override mechanism as backtest._params.
def _params(overrides):
    """Dict of the _PARAMS by lower-case name: the config value unless overridden; TypeError on an unknown name."""
    names = {n.lower() for n in _PARAMS}
    unknown = set(overrides) - names
    if unknown:
        raise TypeError(f"unknown override(s): {sorted(unknown)}")
    return {n.lower(): overrides.get(n.lower(), getattr(cfg, n)) for n in _PARAMS}


# The signal half of backtest.run, unchanged; self_test checks it against backtest.run.
def positions(Y_in, Y_out, idx, weights, **overrides):
    """Executed state (+1 long, -1 short, 0 flat) at each close of Y_out, the
    stop flag of each execution, and the basket value w'y on the days of Y_out
    (percent), built exactly as backtest.run builds them."""
    p = _params(overrides)
    L, D = int(p["z_lookback"]), int(p["exec_delay"])
    if not p["z_exit"] < p["z_entry"] < p["z_stop"]:
        raise ValueError("need z_exit < z_entry < z_stop")
    if D < 0:
        raise ValueError("exec_delay must be >= 0")
    Y_in, Y_out = np.asarray(Y_in, float), np.asarray(Y_out, float)
    if len(Y_in) < L:
        raise ValueError(f"Y_in has {len(Y_in)} rows, z_lookback needs {L}")
    w = np.asarray(weights, float)
    n = len(Y_out)
    # Basket value over the L warm-up days and the traded block: the z of day t uses days up to t - 1.
    v = np.vstack([Y_in[-L:], Y_out])[:, list(idx)] @ w
    z = backtest.zscore(v, L)[L:]
    signal, stopped = backtest._signal_states(z, p["z_entry"], p["z_exit"], p["z_stop"])
    # Execution D closes after the signal and liquidation at the last close, as in backtest.run.
    held, stop_exec = np.zeros(n, int), np.zeros(n, bool)
    if D < n:
        held[D:] = signal[:n - D]
        stop_exec[D:] = stopped[:n - D]
    if n:
        held[-1] = 0                                # liquidate at the last close
    return held, stop_exec, v[L:]


# The P&L half: DV01 x change of the basket in basis points; no carry, roll-down or financing.
def run(Y_in, Y_out, idx, weights, **overrides):
    """Trade one basket of yields over Y_out (Y_in only warms up z).

    Returns gross_pnl, costs, net_pnl (dollars), gross_bp, net_bp (dollars /
    RATES_DV01: basis points of basket value), n_trades, n_stops,
    days_in_market, max_drawdown (dollars, daily cumulative net P&L),
    daily_net_pnl (len(Y_out)), held, and trades: one dict per round trip
    (entry, exit, side, stop, gross, net; days from the start of Y_out).
    """
    p = _params(overrides)
    w = np.asarray(weights, float)
    held, stop_exec, v = positions(Y_in, Y_out, idx, w, **overrides)
    # Basket value in basis points; one execution costs RATES_COST_BP bp on the DV01 of every leg.
    b = BP * v
    dv01 = float(p["rates_dv01"])
    per_exec = float(p["rates_cost_bp"]) * dv01 * np.abs(w).sum()   # every leg, one execution
    n = len(b)
    daily = np.zeros(n)
    # The position held at close t - 1 earns DV01 x (b_t - b_{t-1}) on day t.
    if n > 1:
        daily[1:] = held[:-1] * dv01 * np.diff(b)
    cost_t = np.abs(np.diff(np.concatenate([[0], held]))) * per_exec  # open or close: 1, flip: 2
    # Round trips rebuilt from the changes of state, with their gross and net P&L.
    trades, prev = [], 0
    for t in np.flatnonzero(np.diff(np.concatenate([[0], held])) != 0).tolist():
        if prev != 0:
            tr = trades[-1]
            tr.update(exit=t, stop=bool(stop_exec[t]), gross=tr["side"] * dv01 * (b[t] - b[tr["entry"]]))
            # A round trip pays two executions, the opening and the closing.
            tr["net"] = tr["gross"] - 2 * per_exec
        if held[t] != 0:
            trades.append(dict(entry=t, side=int(held[t])))
        prev = held[t]
    gross = float(sum(tr["gross"] for tr in trades))
    costs = float(cost_t.sum())
    daily_net = daily - cost_t
    cum = np.cumsum(daily_net)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return dict(gross_pnl=gross, costs=costs, net_pnl=gross - costs,
                gross_bp=gross / dv01, net_bp=(gross - costs) / dv01,
                n_trades=len(trades), n_stops=sum(tr["stop"] for tr in trades),
                days_in_market=sum(tr["exit"] - tr["entry"] for tr in trades),
                max_drawdown=float((peak - cum).max()) if n else 0.0,
                daily_net_pnl=daily_net, held=held, trades=trades)


# The reference for self_test: what backtest.run would hold on the same yields.
def backtest_positions(Y_in, Y_out, idx, weights, **overrides):
    """The executed state of backtest.run on the same series (levels, no
    logarithm), read back from its trade log. Prices of zero only spoil its
    P&L, not its positions."""
    with np.errstate(all="ignore"):
        r = backtest.run(Y_in, Y_out, idx, weights, use_log_prices=False, **overrides)
    held, stops = np.zeros(len(Y_out), int), []
    # A trade holds its side from the entry close up to, not including, the exit close.
    for tr in r["trades"]:
        held[tr["entry"]:tr["exit"]] = tr["side"]
        stops.append(tr["stop"])
    return held, stops


# Three identities that must hold to rounding: cost per round trip, daily sums, gross - costs.
def _accounting_error(r, w):
    """Recompute the P&L from the trade log, independently of run()."""
    per_exec = cfg.RATES_COST_BP * cfg.RATES_DV01 * np.abs(w).sum()
    gross = sum(tr["gross"] for tr in r["trades"])
    return max(abs((r["gross_pnl"] - r["net_pnl"]) - 2 * per_exec * len(r["trades"])),
               abs(r["daily_net_pnl"].sum() - r["net_pnl"]),
               abs(r["daily_net_pnl"].sum() + r["costs"] - gross))


# Run after any change to this module or to the signal code of backtest.
def self_test(seed=73, n_sims=2000, k=5, vol_bp=5.0, phi=0.8, level=3.0):
    """Checks on simulated yields (percent; Z_LOOKBACK warm-up days, then T_OUT
    trading days). Returns the numbers and a pass flag per check:

    positions_ok   the executed state equals backtest.run's on every simulated
                   series, day by day, and so do the stop flags
    accounting_ok  gross - net = 2 x the cost of an execution per round trip,
                   and the daily net P&L adds up to the net and to gross - costs
                   (within 1e-9 dollars), on every simulated basket
    signal_ok      one series, an AR(1) in basis points with coefficient phi:
                   the mean gross P&L is positive, more than 3 standard errors
    noise_ok       k independent random walks, random unit weights: the mean
                   gross is within 3 standard errors of zero, so the mean net is
                   about minus the mean costs
    """
    rng = np.random.default_rng(seed)
    L, T = cfg.Z_LOOKBACK, cfg.T_OUT
    out, err, mismatch = {}, 0.0, 0
    for kind in ("signal", "noise"):
        gross, net, costs, trades = (np.empty(n_sims) for _ in range(4))
        for i in range(n_sims):
            # signal: one AR(1) yield in bp around `level` percent; noise: k random walks, random weights.
            if kind == "signal":
                u = np.empty(L + T)
                u[0] = rng.normal(0, vol_bp / np.sqrt(1 - phi ** 2))
                for t in range(1, L + T):
                    u[t] = phi * u[t - 1] + rng.normal(0, vol_bp)
                Y, w = (level + u / BP)[:, None], np.ones(1)
            else:
                Y = level + np.cumsum(rng.normal(0, vol_bp / BP, (L + T, k)), axis=0)
                w = rng.normal(size=k)
                w /= np.linalg.norm(w)
            idx = list(range(Y.shape[1]))
            r = run(Y[:L], Y[L:], idx, w)
            # Day-by-day comparison with backtest.run: positions and stop flags must coincide.
            held_bt, stops_bt = backtest_positions(Y[:L], Y[L:], idx, w)
            mismatch += int(np.sum(held_bt != r["held"])) + int(stops_bt != [tr["stop"] for tr in r["trades"]])
            err = max(err, _accounting_error(r, w))
            gross[i], net[i], costs[i], trades[i] = r["gross_pnl"], r["net_pnl"], r["costs"], r["n_trades"]
        se = gross.std(ddof=1) / np.sqrt(n_sims)
        out.update({f"{kind}_mean_gross": gross.mean(), f"{kind}_se_gross": se, f"{kind}_mean_net": net.mean(),
                    f"{kind}_mean_costs": costs.mean(), f"{kind}_mean_trades": trades.mean()})
    out["signal_ok"] = bool(out["signal_mean_gross"] > 3 * out["signal_se_gross"])
    out["noise_ok"] = bool(abs(out["noise_mean_gross"]) <= 3 * out["noise_se_gross"])
    out["noise_net_plus_costs"] = out["noise_mean_net"] + out["noise_mean_costs"]
    out["accounting_max_error"] = err
    out["accounting_ok"] = bool(err < 1e-9)
    out["positions_mismatch"] = mismatch
    out["positions_ok"] = mismatch == 0
    return out
