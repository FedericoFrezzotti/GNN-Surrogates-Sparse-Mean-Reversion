"""Sanity check: run the classical criterion on data with nothing in it.

N independent random walks. No cointegration, no structure, no basket to find.
Whatever the criterion reports is manufactured entirely out of estimation noise.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg
from src.estimation import fit_var1, covariance
from src.selection import all_subsets, enumerate_subsets
from src.simulate import random_walks
from src.diagnostics import half_life, expected_best_by_chance
from src.reporting import Numbers

N_REPS = 5


def main():
    """Exhaustive nu search on N_REPS panels of independent random walks (T_IN days x N_ASSETS series).

    Writes results/exp02_pure_noise.csv (best and median nu, half-life of the best, per rep) and the
    noise_* macros, with sqrt(2 ln C(N_ASSETS, K)) as the selection-bias yardstick.
    """
    # A generator of its own on cfg.SEED: the N_REPS noise panels are the same on every run
    rng = np.random.default_rng(cfg.SEED)
    subsets = all_subsets()
    rows = []
    # Each rep is composed by fresh independent random walks, with the size of an exp01 in-sample window
    for rep in range(N_REPS):
        S = random_walks(cfg.T_IN, cfg.N_ASSETS, rng)
        A, G = fit_var1(S), covariance(S)
        nu, _, _ = enumerate_subsets(A, G, subsets)
        ok = np.isfinite(nu)
        # The best nu found here is pure selection bias: there is nothing to find
        rows.append(dict(rep=rep + 1, nu_best=nu[ok].min(), nu_median=np.median(nu[ok]),
                         half_life_best=half_life(nu[ok].min())))
        print(f"  rep {rep+1}/{N_REPS}  nu_best={rows[-1]['nu_best']:.4f}  "
              f"half-life={rows[-1]['half_life_best']:.2f} d", flush=True)

    df = pd.DataFrame(rows)
    cfg.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.RESULTS / "exp02_pure_noise.csv", index=False)
    print("\n" + df.to_string(index=False))

    # LaTeX macros: medians across reps
    med = df.median(numeric_only=True)
    (Numbers()
     .set("noise_nu_best", med.nu_best, 4)
     .set("noise_nu_median", med.nu_median, 3)
     .set("noise_half_life", med.half_life_best, 2)
     .set("noise_reps", N_REPS, 0)
     .set("noise_best_by_chance", expected_best_by_chance(len(subsets)), 1)
     .write())
    print("numbers:", cfg.NUMBERS_TEX)


if __name__ == "__main__":
    main()
