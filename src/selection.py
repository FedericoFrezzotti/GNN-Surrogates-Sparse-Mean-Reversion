"""Choosing the basket: the inner problem (weights) and the outer one (subset)."""
from itertools import combinations
import numpy as np
from scipy.linalg import eigh
import config as cfg
from src.estimation import predictability_matrix


# cfg.NU_NUMERATOR checked at each call: a typo must not fall back silently to one mode.
def _numerator_mode():
    """The numerator mode cfg.NU_NUMERATOR, "full" or "block"; ValueError for anything else."""
    mode = cfg.NU_NUMERATOR
    if mode not in ("full", "block"):
        raise ValueError(f"NU_NUMERATOR must be 'full' or 'block', got {mode!r}")
    return mode


# The numerator x' M x of nu restricted to the support; see the docstring for the two modes.
def _numerator(A, G, idx, M=None):
    """Numerator of nu on the support idx (K x K).

    "full":  (A G A')[S,S], the block of the N x N matrix of the whole universe,
             as in d'Aspremont (2011) and Racz & Fogarasi (2025, eq. 16). Pass M
             to reuse it across supports; it is computed here if None.
    "block": A_SS G_SS A_SS', the old behaviour. The two coincide only when
             A[S, outside S] = 0.
    """
    ix = np.ix_(idx, idx)
    if _numerator_mode() == "full":
        M = predictability_matrix(A, G) if M is None else M
        return M[ix]
    return predictability_matrix(A[ix], G[ix])


# nu(x) = x' M x / x' Gamma_0 x on the support; its minimum is the smallest generalised eigenvalue.
def nu_weights(A, G, idx, M=None):
    """Plain Box-Tiao: minimise the Rayleigh quotient on the given support.
    Returns (nu, weights) with ||weights||_2 = 1. One generalised eigenproblem.
    M: optional N x N matrix A G A', see _numerator."""
    Gs = G[np.ix_(idx, idx)]
    M = _numerator(A, G, idx, M)
    Gs = (Gs + Gs.T) / 2
    # Generalised symmetric problem M x = nu Gamma_0 x, smallest eigenpair only; scipy returns x with
    # x' Gamma_0 x = 1, rescaled here to unit L2 norm (nu does not depend on the scale).
    w, V = eigh(M, Gs, subset_by_index=[0, 0])
    x = V[:, 0]
    return float(w[0]), x / np.linalg.norm(x)


# The variance floor rules out baskets that are predictable only because they barely move.
def nu_weights_floored(A, G, idx, floor, n_bisect=30, M=None):
    """Cuturi & d'Aspremont (P1): minimise x'Mx with ||x||_2 = 1 and
    x'Gamma_0 x >= floor. Falls back to the cheap path when the floor is slack.

    Returns (objective, weights, binding) - 'binding' says whether the floor
    was active, which is itself a useful diagnostic of how degenerate the
    problem is on these data. M: optional N x N matrix A G A', see _numerator.
    """
    Gs = G[np.ix_(idx, idx)]
    M = _numerator(A, G, idx, M)
    Gs = (Gs + Gs.T) / 2

    # Unconstrained minimum of x'Mx on the unit sphere: if its variance clears the floor, done.
    w, V = eigh(M, subset_by_index=[0, 0])          # ordinary: ||x||_2 = 1
    x = V[:, 0]
    if x @ Gs @ x >= floor:
        return float(x @ M @ x), x, False

    # Otherwise the floor binds: minimise x'(M - lam Gamma_0)x on the sphere (a larger lam favours
    # higher variance); double hi until x'Gamma_0 x >= floor, then bisect lam in [lo, hi].
    lo, hi = 0.0, 1.0
    while eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0] @ Gs @ \
          eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0] < floor:
        hi *= 2
        # Safety stop on the doubling: the bisection below then runs on [0, hi] as it is.
        if hi > 1e12:
            break
    for _ in range(n_bisect):
        mid = (lo + hi) / 2
        x = eigh(M - mid * Gs, subset_by_index=[0, 0])[1][:, 0]
        if x @ Gs @ x < floor:
            lo = mid
        else:
            hi = mid
    # hi is the feasible end of the bracket: its minimiser meets the floor.
    x = eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0]
    return float(x @ M @ x), x, True


# C(N, K) supports: 142,506 for N = 30, K = 5 (the exhaustive search).
def all_subsets(n_assets=None, k=None):
    """Every k-subset of range(n_assets), as a list of lists."""
    n_assets = n_assets or cfg.N_ASSETS
    k = k or cfg.K
    return [list(c) for c in combinations(range(n_assets), k)]


# The exhaustive benchmark: every support scored, the caller takes the minimum.
def enumerate_subsets(A, G, subsets=None, floor=None):
    """Score every candidate. Returns (objective, weights, binding_mask).

    floor=None or 0 uses the plain Rayleigh quotient; a positive floor uses the
    (P1) formulation and the objective is then x'Mx, NOT a ratio - the two are
    not comparable across formulations, only within one.

    The numerator follows cfg.NU_NUMERATOR; with "full", A G A' is computed
    once here and shared by every support.
    """
    subsets = subsets if subsets is not None else all_subsets()
    M = predictability_matrix(A, G) if _numerator_mode() == "full" else None
    floor = cfg.NU_FLOOR if floor is None else floor
    # The floor is relative: a multiple of the median asset variance (diagonal of Gamma_0).
    if floor > 0:
        floor = floor * np.median(np.diag(G))

    k = len(subsets[0])
    obj = np.full(len(subsets), np.nan)
    W = np.zeros((len(subsets), k))
    binding = np.zeros(len(subsets), dtype=bool)
    # A support whose eigenproblem fails (e.g. a singular Gamma_0 block) stays NaN.
    for i, idx in enumerate(subsets):
        try:
            if floor > 0:
                obj[i], W[i], binding[i] = nu_weights_floored(A, G, idx, floor, M=M)
            else:
                obj[i], W[i] = nu_weights(A, G, idx, M=M)
        except Exception:
            continue
    return obj, W, binding
