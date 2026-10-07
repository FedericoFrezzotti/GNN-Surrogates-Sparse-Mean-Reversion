"""Choosing the basket: the inner problem (weights) and the outer one (subset)."""
from itertools import combinations
import numpy as np
from scipy.linalg import eigh
import config as cfg
from src.estimation import predictability_matrix


def nu_weights(A, G, idx):
    """Plain Box-Tiao: minimise the Rayleigh quotient on the given support.
    Returns (nu, weights) with ||weights||_2 = 1. One generalised eigenproblem."""
    As, Gs = A[np.ix_(idx, idx)], G[np.ix_(idx, idx)]
    M = predictability_matrix(As, Gs)
    Gs = (Gs + Gs.T) / 2
    w, V = eigh(M, Gs, subset_by_index=[0, 0])
    x = V[:, 0]
    return float(w[0]), x / np.linalg.norm(x)


def nu_weights_floored(A, G, idx, floor, n_bisect=30):
    """Cuturi & d'Aspremont (P1): minimise x'Mx with ||x||_2 = 1 and
    x'Gamma_0 x >= floor. Falls back to the cheap path when the floor is slack.

    Returns (objective, weights, binding) - 'binding' says whether the floor
    was active, which is itself a useful diagnostic of how degenerate the
    problem is on these data.
    """
    As, Gs = A[np.ix_(idx, idx)], G[np.ix_(idx, idx)]
    M = predictability_matrix(As, Gs)
    Gs = (Gs + Gs.T) / 2

    w, V = eigh(M, subset_by_index=[0, 0])          # ordinary: ||x||_2 = 1
    x = V[:, 0]
    if x @ Gs @ x >= floor:
        return float(x @ M @ x), x, False

    lo, hi = 0.0, 1.0
    while eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0] @ Gs @ \
          eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0] < floor:
        hi *= 2
        if hi > 1e12:
            break
    for _ in range(n_bisect):
        mid = (lo + hi) / 2
        x = eigh(M - mid * Gs, subset_by_index=[0, 0])[1][:, 0]
        if x @ Gs @ x < floor:
            lo = mid
        else:
            hi = mid
    x = eigh(M - hi * Gs, subset_by_index=[0, 0])[1][:, 0]
    return float(x @ M @ x), x, True


def all_subsets(n_assets=None, k=None):
    """Every k-subset of range(n_assets), as a list of lists."""
    n_assets = n_assets or cfg.N_ASSETS
    k = k or cfg.K
    return [list(c) for c in combinations(range(n_assets), k)]


def enumerate_subsets(A, G, subsets=None, floor=None):
    """Score every candidate. Returns (objective, weights, binding_mask).

    floor=None or 0 uses the plain Rayleigh quotient; a positive floor uses the
    (P1) formulation and the objective is then x'Mx, NOT a ratio - the two are
    not comparable across formulations, only within one.
    """
    subsets = subsets if subsets is not None else all_subsets()
    floor = cfg.NU_FLOOR if floor is None else floor
    if floor > 0:
        floor = floor * np.median(np.diag(G))

    k = len(subsets[0])
    obj = np.full(len(subsets), np.nan)
    W = np.zeros((len(subsets), k))
    binding = np.zeros(len(subsets), dtype=bool)
    for i, idx in enumerate(subsets):
        try:
            if floor > 0:
                obj[i], W[i], binding[i] = nu_weights_floored(A, G, idx, floor)
            else:
                obj[i], W[i] = nu_weights(A, G, idx)
        except Exception:
            continue
    return obj, W, binding
