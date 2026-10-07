# Sparse mean-reverting portfolio selection

Thesis code and manuscript. Seed is fixed at **73** everywhere (`config.py`).

## Getting started

```bash
pip install -r requirements.txt
# put bloomberg_prices.xlsx in data/
python experiments/exp00_prepare_data.py     # builds data/prices.pkl, run once
python experiments/exp02_pure_noise.py       # ~1 min
python experiments/exp01_premise.py          # ~4 min
cd manuscript && pdflatex main.tex
```

Run scripts from the project root, not from inside `experiments/`.

## Layout

| folder | what goes in it |
|---|---|
| `data/` | raw and prepared inputs. Never edited by hand, never committed. |
| `src/` | reusable modules. No script here prints or plots. |
| `experiments/` | one numbered script per experiment. Each writes to `results/`. |
| `results/` | csv / json output. Never written by hand. |
| `figures/` | pdf figures, generated. Never a screenshot. |
| `manuscript/` | the LaTeX. `numbers.tex` is generated, everything else is yours. |
| `notebooks/` | exploration only. Never a source of truth for a thesis number. |

## The two rules

**1. Every number in the thesis comes from a macro.** Scripts call
`Numbers().set("premise_spearman", 0.05).write()`, which produces
`\newcommand{\numPremiseSpearman}{0,050}` in `manuscript/numbers.tex`. You type
`\numPremiseSpearman` in the prose. When a number changes, re-run and recompile:
it updates everywhere, including the places you forgot about.

**2. One experiment = one script = one results file.** If a number is not in a
`results/*.csv` produced by a named script, it does not go in the thesis.

## Conventions worth not breaking

- VAR(1) is `s_{t+1} = c + A s_t + w_t` with `s_t` a **column** vector, so the
  predictability numerator is `x' A Gamma_0 A' x`. The other transpose order runs
  silently and optimises the wrong thing. `estimation.test_convention()` checks it
  against a simulation; `exp01` asserts it on every run.
- Log prices, not raw. Raw prices put an $800 and a $20 stock in the same
  covariance matrix and distort `Gamma_0` badly.
- `NU_FLOOR = 0` keeps the plain Rayleigh quotient. Setting it positive switches
  to the Cuturi & d'Aspremont (P1) formulation, where the objective is `x'Mx` and
  is **not comparable** to the ratio across formulations.

## State of play

Done: data pipeline, VAR(1) with intercept, Rayleigh solver, variance-floor
solver, exhaustive enumeration, the premise experiment, the pure-noise check.

Next (M1): `src/backtest.py` — the trading layer with costs on 2K legs. It is the
only stub in the codebase and the only substantial piece M1 still needs.

Then (M2): `src/graph.py` and the cointegrated simulator.
