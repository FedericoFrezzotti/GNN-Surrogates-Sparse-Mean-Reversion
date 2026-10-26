"""Simulated price panels with a known answer.

random_walks       independent random walks in log prices: the pure-noise null
                   of exp02, with nothing to find.
planted_universe   the same walks, except that k of them hide one mean-reverting
                   basket: w's_S is an AR(1) with a chosen half-life, every
                   other direction inside S is still a random walk.
planted_regimes    the planted basket changes from one regime to the next
                   (support, weights, AR path), built by increments so that
                   prices stay continuous at the changes.

Increments are N(SIM_DRIFT, SIM_VOL^2) and every series starts from
log(SIM_PRICE0), as in config.
"""
import numpy as np
from scipy.signal import lfilter
import config as cfg


# The null: no basket of these series is predictable.
def random_walks(t, n, rng, vol=None, drift=None, level=None):
    """t x n log prices: n independent random walks, daily increments
    N(drift, vol^2), shifted by `level` (default log(SIM_PRICE0))."""
    vol = cfg.SIM_VOL if vol is None else vol
    drift = cfg.SIM_DRIFT if drift is None else drift
    level = np.log(cfg.SIM_PRICE0) if level is None else level
    return np.cumsum(rng.normal(drift, vol, (t, n)), axis=0) + level


# Started stationary, so the first days are not a transient.
def ar1(t, phi, rng, vol=None):
    """AR(1) z_t = phi z_{t-1} + e_t, e_t ~ N(0, vol^2), started from its
    stationary distribution N(0, vol^2 / (1 - phi^2))."""
    vol = cfg.SIM_VOL if vol is None else vol
    z0 = rng.normal(0.0, vol / np.sqrt(1 - phi ** 2))
    e = np.concatenate([[z0], rng.normal(0.0, vol, t - 1)])
    # lfilter([1], [1, -phi]) runs the recursion z_t = phi z_{t-1} + e_t, with z_0 = e_0.
    return lfilter([1.0], [1.0, -phi], e)


# A universe with a known answer (S, w): does a selector recover the planted basket?
def planted_universe(n, k, t, half_life, rng):
    """n log-price series over t days, k of which hide a mean-reverting basket.

    S: k assets drawn at random (sorted). w: on S, random signs times moduli
    uniform in [0.5, 1], then unit norm; zero elsewhere. The moduli are kept
    away from zero on purpose: with Gaussian weights one of the k is often
    near zero, the planted basket is then really k - 1 assets, and its
    neighbours (S without that asset, plus any other) are almost the same
    basket, so "ranked first" would stop measuring recovery. The assets in S are

        s_S = w z_t + (I - w w') u_t + level

    with z an AR(1), phi = 2^(-1/half_life), and u k random walks (drift
    included, level not). So w's_S = z + constant exactly, and the k - 1
    directions of S orthogonal to w are random walks. The n - k assets outside
    S are random walks with the same parameters.

    Draw order: S, signs of w, moduli of w, the walks outside S, z, u.
    Returns (log prices t x n, S, w).
    """
    # The draw order is part of the contract (docstring): reordering changes every seeded result.
    S = np.sort(rng.choice(n, k, replace=False))
    g = rng.choice([-1.0, 1.0], k) * rng.uniform(0.5, 1.0, k)
    wS = g / np.linalg.norm(g)
    others = np.setdiff1d(np.arange(n), S)

    X = np.empty((t, n))
    X[:, others] = random_walks(t, n - k, rng)
    z = ar1(t, 2.0 ** (-1.0 / half_life), rng)
    u = random_walks(t, k, rng, level=0.0)
    # Along w the AR(1) z; the random walks u, projected off w, fill the other k - 1 directions.
    X[:, S] = np.outer(z, wS) + u @ (np.eye(k) - np.outer(wS, wS)) + np.log(cfg.SIM_PRICE0)

    w = np.zeros(n)
    w[S] = wS
    return X, S, w


# Non-stationary version: the right answer changes from one regime to the next.
def planted_regimes(n, k, t, half_life, regime_len, rng):
    """n log-price series over t days whose planted basket changes by regime.

    The t days are cut into regimes of regime_len days with a random phase
    (the first lasts a uniform 1..regime_len days); regime_len=None is one
    regime for the whole period. Regime r has its own support S_r (k assets),
    weights w_r (random signs, moduli uniform in [0.5, 1], unit norm, zero
    outside S_r) and AR(1) z_r with phi = 2^(-1/half_life). Increments

        ds_t = (I - w_r w_r') e_t + w_r dz_t

    with e_t the random-walk increments (SIM_VOL, SIM_DRIFT), so prices are
    continuous at the changes and w_r's_t = constant + z_t inside regime r.

    Draw order: all e_t, the first regime's length, then per regime S, signs,
    moduli, z. Returns (log prices t x n, regime index per day (t,), active
    support per day (t x k), active weights per day (t x n)).
    """
    eps = rng.normal(cfg.SIM_DRIFT, cfg.SIM_VOL, (t, n))
    # Random phase: the regime changes do not fall on the same days in every simulation.
    if regime_len is None:
        bounds = [0, t]
    else:
        first = int(rng.integers(1, regime_len + 1))
        bounds = [0] + list(range(first, t, regime_len)) + [t]
    # phi^half_life = 1/2: the AR(1) coefficient implied by the half-life in days.
    phi = 2.0 ** (-1.0 / half_life)
    R = len(bounds) - 1
    supports, weights = np.empty((R, k), int), np.zeros((R, n))
    regime, dS = np.empty(t, int), np.empty((t, n))
    for r in range(R):
        a, b = bounds[r], bounds[r + 1]
        S = np.sort(rng.choice(n, k, replace=False))
        g = rng.choice([-1.0, 1.0], k) * rng.uniform(0.5, 1.0, k)
        w = np.zeros(n)
        w[S] = g / np.linalg.norm(g)
        z = ar1(b - a + 1, phi, rng)          # one extra point: the first increment has no jump
        # Random-walk increments with the w_r direction removed, plus the AR increments along w_r.
        dS[a:b] = eps[a:b] @ (np.eye(n) - np.outer(w, w)) + np.outer(np.diff(z), w)
        supports[r], weights[r], regime[a:b] = S, w, r
    X = np.log(cfg.SIM_PRICE0) + np.cumsum(dS, axis=0)
    return X, regime, supports[regime], weights[regime]


# Run after any change to the simulators.
def self_test(seed=None, t=200_000, half_lives=(1, 5, 20), tol=0.01):
    """On long series: the lag-1 autocorrelation of w's_S is phi within `tol`
    for each half-life, and the increments of the assets outside S have std
    SIM_VOL (within 1%). Returns the numbers and a pass flag per check."""
    # One stream for all the checks, drawn in a fixed order: the same seed gives the same numbers.
    rng = np.random.default_rng(cfg.SEED if seed is None else seed)
    out, vol_err = {}, 0.0
    for h in half_lives:
        # planted_universe: autocorrelation of the planted basket against phi = 2^(-1/h); vol outside S.
        X, S, w = planted_universe(cfg.N_ASSETS, cfg.K, t, h, rng)
        p = X @ w
        a, b = p[:-1] - p.mean(), p[1:] - p.mean()
        acf, phi = float(a @ b / (a @ a)), 2.0 ** (-1.0 / h)
        out[f"acf_h{h}"], out[f"phi_h{h}"] = acf, phi
        out[f"acf_h{h}_ok"] = bool(abs(acf - phi) < tol)
        others = np.setdiff1d(np.arange(cfg.N_ASSETS), S)
        vol = np.diff(X[:, others], axis=0).std(axis=0)
        vol_err = max(vol_err, float(np.max(np.abs(vol / cfg.SIM_VOL - 1))))
    out["vol_max_rel_error"] = vol_err
    out["vol_ok"] = bool(vol_err < 0.01)

    # planted_regimes: one regime reproduces the AR(1); finite regimes have no jumps
    for h in half_lives:
        X, _, _, W = planted_regimes(cfg.N_ASSETS, cfg.K, t, h, None, rng)
        p = X @ W[0]
        a, b = p[:-1] - p.mean(), p[1:] - p.mean()
        acf = float(a @ b / (a @ a))
        out[f"regime_acf_h{h}"] = acf
        out[f"regime_acf_h{h}_ok"] = bool(abs(acf - 2.0 ** (-1.0 / h)) < tol)
    # Finite regimes: the increments into the first day of a regime look like any other (no jumps).
    X, regime, _, _ = planted_regimes(cfg.N_ASSETS, cfg.K, t, 5, 250, rng)
    d = np.abs(np.diff(X, axis=0))
    at = np.flatnonzero(np.diff(regime) != 0)         # increment into the first day of a regime
    rest = np.delete(d, at, axis=0)
    out["regime_jump_ratio"] = float(d[at].mean() / rest.mean())
    out["regime_max_boundary"], out["regime_max_other"] = float(d[at].max()), float(rest.max())
    out["regime_jumps_ok"] = bool(0.8 < out["regime_jump_ratio"] < 1.25 and d[at].max() <= rest.max())
    return out
