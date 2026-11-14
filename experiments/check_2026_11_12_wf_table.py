"""Read-only check of 2026-11-12: the cells of Table tab:wf (Chapter ch:classical).

The half-lives of the random supports in that table (4.7 in sample, 17.3 out of
sample) were written by hand and are not in numbers.json. This script recomputes
every cell of the table from results/exp04_walkforward.csv, with exp04's own
definition (medians over universes x steps; random: over every random basket),
and checks the four Sharpe cells and the two half-lives of the minimum-nu basket
against the macros of numbers.json, so that the two new values come from the
same run.

Nothing is re-run and nothing existing is changed: the only output is
results/check_2026-11-12_wf_table.csv.
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config as cfg

SRC = cfg.RESULTS / "exp04_walkforward.csv"
OUT = cfg.RESULTS / "check_2026-11-12_wf_table.csv"
# Cell -> (column of exp04, basket, macro in numbers.json or None, decimals)
CELLS = {"Sharpe, nu minima, in sample": ("is_sharpe", "best", "WfSharpeIsBest", 2),
         "Sharpe, nu minima, out of sample": ("oos_sharpe", "best", "WfSharpeOosBest", 2),
         "Sharpe, random, in sample": ("is_sharpe", "random", "WfSharpeIsRandom", 2),
         "Sharpe, random, out of sample": ("oos_sharpe", "random", "WfSharpeOosRandom", 2),
         "Half-life, nu minima, in sample": ("is_half_life", "best", "WfHalfLifeIsBest", 1),
         "Half-life, nu minima, out of sample": ("oos_half_life", "best", "WfHalfLifeOosBest", 1),
         "Half-life, random, in sample": ("is_half_life", "random", None, 1),
         "Half-life, random, out of sample": ("oos_half_life", "random", None, 1)}
IN_TABLE = {"Half-life, random, in sample": 4.7, "Half-life, random, out of sample": 17.3}


def macro(numbers, name):
    """Value of macro name in numbers.json, whatever the layout of the file."""
    d = numbers.get("numbers", numbers)
    v = d.get(name)
    if isinstance(v, dict):
        v = v.get("value", v.get("text"))
    return v


def main():
    assert not OUT.exists(), f"{OUT} exists: this check writes only new files"
    W = pd.read_csv(SRC)
    best, rnd = W[W.basket == "best"], W[W.basket != "best"]
    numbers = json.loads((cfg.MANUSCRIPT / "numbers.json").read_text(encoding="utf-8"))
    rows = []
    for cell, (col, who, name, dec) in CELLS.items():
        x = (best if who == "best" else rnd)[col]
        v = x.median()
        ref = macro(numbers, name) if name else IN_TABLE.get(cell)
        rows.append(dict(cell=cell, column=col, basket=who, rows=int(x.notna().sum()), median=v,
                         rounded=round(v, dec), reference=ref,
                         reference_source=f"numbers.json {name}" if name else "Table tab:wf, by hand",
                         matches=(str(ref).replace(",", ".") == f"{v:.{dec}f}")))
    R = pd.DataFrame(rows)
    R.to_csv(OUT, index=False)
    print(f"{SRC.name}: {W.universe.nunique()} universes, {W.step.nunique()} steps, "
          f"{(W.basket != 'best').groupby([W.universe, W.step]).sum().median():.0f} random baskets per step")
    print(R[["cell", "rows", "median", "rounded", "reference", "reference_source", "matches"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
