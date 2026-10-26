# Quadratic-inverse shrinkage (QIS) of Ledoit and Wolf (2022, Bernoulli 28(3)), a numpy port of QIS.py from
# https://github.com/pald22/covShrinkage (the repository is under the MIT license, the file under the BSD 2-clause
# license of Ledoit and Wolf; both notices follow). Changes from the original: numpy in place of pandas, eigh for the
# symmetric sample covariance (eig in the original), eigenvalues sorted by argsort (the original sorts DataFrame
# columns named by the eigenvalues), the example script at the bottom of the original file removed. The formulas are
# the original's, line by line.
#
# ---------------------------------------------------------------------------------------------------------------
# MIT License
#
# Copyright (c) 2022 Anonymous Panda
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---------------------------------------------------------------------------------------------------------------
# This file is released under the BSD 2-clause license.
#
# Copyright (c) 2021, Olivier Ledoit and Michael Wolf
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# ---------------------------------------------------------------------------------------------------------------
"""Quadratic-inverse shrinkage (QIS) of the covariance matrix, Ledoit and Wolf (2022, Bernoulli 28(3)).

A numpy port of QIS.py of github.com/pald22/covShrinkage (see the notices above), used by exp41 for its classical
estimators C2 (QIS of the sample covariance) and C4 (QIS of the correlation of the EWMA-devolatilised returns). The
eigenvalues of the sample covariance are replaced by a nonlinear, smoothed function of them; the eigenvectors are kept
and the trace is preserved. exp41's trial checks it against the original function (the gaps are in
results/exp41_preregistration.md).
"""
import math
import numpy as np


def qis(Y, k=None):
    """QIS covariance of the rows of Y (N observations x p variables). k: None demeans and takes one degree of
    freedom; 0 no demeaning; 1 the data are already demeaned. Returns the (p, p) estimate, its eigenvalues
    (ascending, the shrunk ones) and eigenvectors."""
    Y = np.asarray(Y, dtype=np.float64)
    N, p = Y.shape
    if k is None or (isinstance(k, float) and math.isnan(k)):
        Y = Y - Y.mean(axis=0)
        k = 1
    n = N - k                                            # effective sample size
    c = p / n                                            # concentration ratio
    sample = Y.T @ Y / n
    sample = (sample + sample.T) / 2
    lambda1, u = np.linalg.eigh(sample)
    lambda1 = lambda1.clip(min=0)                        # negative eigenvalues from rounding set to 0
    order = np.argsort(lambda1, kind="stable")
    lambda1, u = lambda1[order], u[:, order]
    h = (min(c ** 2, 1 / c ** 2) ** 0.35) / p ** 0.35    # smoothing parameter
    invlambda = 1 / lambda1[max(1, p - n + 1) - 1:p]     # inverse of the non-null eigenvalues
    Lj = np.repeat(invlambda[:, None], min(p, n), axis=1)   # like 1/lambda_j (constant along a row)
    Lj_i = Lj - Lj.T                                     # like (1/lambda_j) - (1/lambda_i)
    theta = (Lj * Lj_i / (Lj_i * Lj_i + Lj * Lj * h ** 2)).mean(axis=0)    # smoothed Stein shrinker
    Htheta = (Lj * (Lj * h) / (Lj_i * Lj_i + Lj * Lj * h ** 2)).mean(axis=0)   # its conjugate
    Atheta2 = theta ** 2 + Htheta ** 2                   # its squared amplitude
    # p <= n: every eigenvalue shrunk by the same formula; p > n: the p - n null eigenvalues share one value delta0
    if p <= n:
        delta = 1 / ((1 - c) ** 2 * invlambda + 2 * c * (1 - c) * invlambda * theta + c ** 2 * invlambda * Atheta2)
    else:
        delta0 = 1 / ((c - 1) * np.mean(invlambda))      # shrinkage of the null eigenvalues
        delta = np.concatenate((np.repeat(delta0, p - n), 1 / (invlambda * Atheta2)))
    deltaQIS = delta * (lambda1.sum() / delta.sum())     # trace preserved
    return (u * deltaQIS) @ u.T, deltaQIS, u
