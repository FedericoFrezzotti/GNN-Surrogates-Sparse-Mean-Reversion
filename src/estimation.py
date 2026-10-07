"""VAR(1) estimation and covariance.

Convention, fixed once and relied on everywhere else:

    s_{t+1} = c + A s_t + w_t          (s_t a COLUMN vector of log prices)

so the forecast of a portfolio x is  x' A s_t,  and therefore

    var(forecast) = x' A Gamma_0 A' x      <-- note the transpose ORDER

Getting that order wrong (A' Gamma_0 A) runs silently and optimises the wrong
object. There is a unit test for it in test_convention() below.
"""
import numpy as np
import config as cfg


def fit_var1(S, include_constant=None):
    """OLS estimate of A in s_{t+1} = c + A s_t + w_t. S is (T, N)."""
    include_constant = cfg.INCLUDE_CONSTANT if include_constant is None else include_constant
    X, Y = S[:-1], S[1:]
    if include_constant:
        X = np.column_stack([np.ones(len(X)), X])
        B = np.linalg.lstsq(X, Y, rcond=None)[0]
        return B[1:].T
    return np.linalg.lstsq(X, Y, rcond=None)[0].T


def covariance(S):
    """Sample covariance of the levels, (N, N)."""
    return np.cov(S.T)


def predictability_matrix(A, G):
    """M = A Gamma_0 A', the numerator of nu. Symmetrised for safety."""
    M = A @ G @ A.T
    return (M + M.T) / 2


def test_convention(seed=0, n=4, t=200_000, tol=0.02):
    """Simulate a known VAR(1) and confirm the transpose order empirically.
    Run this once after any change to this module."""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, 0.4, (n, n))
    A /= abs(np.linalg.eigvals(A)).max() * 1.2
    s = np.zeros((t, n))
    for i in range(t - 1):
        s[i + 1] = A @ s[i] + rng.normal(0, 1, n)
    s = s[1000:]
    x = rng.normal(size=n)
    G = np.cov(s.T)
    empirical = ((s[:-1] @ A.T) @ x).var()
    assert abs(x @ A @ G @ A.T @ x / empirical - 1) < tol, "transpose order is wrong"
    return True
