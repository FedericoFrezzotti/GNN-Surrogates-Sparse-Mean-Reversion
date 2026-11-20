# exp47 (extra, dopo la tesi): le soglie della regola della Parte I tarate in validazione, e i giorni a mercato chiuso

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`). Sul
walk-forward di exp04 (5 universi di 30 titoli, 41 passi dal 19/12/2005 all'8/8/2025, 250 giorni di stima e 125 di
prova, il paniere a ν minima e 100 supporti casuali per passo) fa due cose:
- toglie dal pannello i 193 giorni a mercato chiuso, in cui ogni prezzo è uguale a quello del giorno prima;
- tara la regola z-score su un periodo di validazione, scegliendo fra 24 versioni: finestra L ∈ {10, 20, 60}, entrata
  e ∈ {1,0; 1,5; 2,0; 2,5}, stop s ∈ {4, nessuno}.

La regola scelta sui passi di validazione (prova entro il 31/12/2013) si congela sui passi del test. Il disegno è in
`preregistration.md`, committata da sola prima di qualunque risultato sul pannello pulito o con le regole nuove.

Dalla radice del repo, con `python` e i thread BLAS predefiniti:

```
python -I -B extra/exp47_tuned_thresholds/exp47_tuned_thresholds.py --check   # passo 0: controlli e tempi
python -I -B extra/exp47_tuned_thresholds/exp47_tuned_thresholds.py --run     # passo 2: l'esperimento
```

`--run` si ferma se `preregistration.md` non è committata o è cambiata dopo il commit, e se la riproduzione di exp04,
rifatta, non torna.

## File

- `rule47.py`: la regola con i tre parametri. Lo z-score è `backtest.zscore`; la macchina a stati e la contabilità
  sono scritte qui. Con (20; 2,0; 4) coincide con `src/backtest.py` su tutte le righe di exp04.
- `lib47.py`: costanti, finestre dei due pannelli e i processi di lavoro, cioè l'enumerazione, il trading della tesi
  e la griglia delle regole sul pannello pulito.
- `exp47_tuned_thresholds.py`: il passo 0 (`--check`) e il passo 2 (`--run`).

## Funzioni riusate (caricate o importate, nessuna copiata)

| file | funzioni | uso |
|---|---|---|
| `experiments/exp04_walkforward.py` (per percorso, `main` mai chiamato) | `trade`, `sharpe` | backtest della tesi, Sharpe annualizzato, φ̂² e half-life |
| `experiments/exp32_residual_ltr.py` (per percorso) | `trading_panel`, `deflated_sharpe` | i giorni chiusi; il Deflated Sharpe Ratio |
| `extra/exp44_max_nu/exp44_max_nu.py` (per percorso) | `compare_exp04` | confronto riga per riga con `results/exp04_walkforward.csv` |
| `src/data_io.py` | `load_prices` | pannello dei log-prezzi |
| `src/estimation.py` | `fit_var1`, `covariance`, `predictability_matrix`, `test_convention` | VAR(1), Γ₀, M = A Γ₀ Aᵀ |
| `src/selection.py` | `all_subsets`, `enumerate_subsets`, `nu_weights` | i 142.506 supporti, il minimo, i pesi |
| `src/backtest.py` | `run`, `zscore`, `self_test` | la regola della tesi, lo z-score, il suo autocontrollo |
| `src/diagnostics.py` | `percentile_of` | percentile fra i casuali |

Universi e supporti casuali vengono dal flusso di exp04 (`np.random.default_rng(cfg.WF_SEED)`: prima i 5 universi,
poi a ogni passo `rng.choice` fra i supporti validi), rigenerato nello stesso ordine sul pannello della tesi. Sul
pannello pulito si usano gli stessi supporti casuali, con i pesi della finestra pulita; il paniere a ν minima si
ricalcola sulla finestra pulita.

## Controlli del passo 0 (`results/check_*.csv`)

- `check_repro.csv`, `check_table41.csv`: exp04 riprodotto riga per riga, con la Tabella 4.1 e i numeri sotto di essa
  alle cifre stampate.
- `check_step0.csv`:
  - la regola con parametri contro `src/backtest.py`;
  - la macchina del passo 2 senza giorni chiusi contro exp04;
  - le 24 regole contro `backtest.run` con gli stessi parametri e la prova del futuro, su finestre simulate;
  - l'inizializzazione della prova dalla coda della stima;
  - i tempi.
- `check_closed_steps.csv`, `check_closed_exec.csv`, `check_closed_scripts.csv`: i giorni chiusi per passo, le
  esecuzioni di exp04 nei giorni chiusi e gli script delle Parti I e II che leggono il pannello.
- `check_split.csv`, `check_mindiff.csv`: la divisione e la differenza minima che il test può vedere.
- `check_times.csv`: i tempi.

## Uscite del passo 2 (`results/`)

`closed_days.csv`, `table41_clean.csv`, `validation_grid.csv`, `steps.csv`, `strategies_test.csv`, `summary.csv`,
`tests.csv`, `log.txt`; il contenuto è descritto nella sezione 10 della preregistrazione.

## Risultati (passo 2, `results/`)

- **Giorni chiusi** (`closed_days.csv`, `table41_clean.csv`). exp04 li usa: 187 dei 193 cadono nelle finestre di stima
  (8,9 per passo) e 185 in quelle di prova (4,5 per passo). Il 2,8% delle esecuzioni di exp04 avviene in un giorno
  chiuso, cioè al prezzo del segnale: 64 su 2.396 per la ν minima fuori campione.

  Sul pannello pulito, con la regola della tesi:

  | | pannello della tesi | pannello pulito |
  |---|---|---|
  | Sharpe ν minima, in campione / fuori | 1,81 / −0,21 | 1,83 / −0,26 |
  | Sharpe casuali, in campione / fuori | 1,35 / −0,13 | 1,40 / −0,13 |
  | half-life fuori campione, ν minima / casuali | 16,9 / 17,2 | 15,8 / 16,6 |
  | passi in cui la ν minima batte la mediana | 46% | 46% |
  | intero periodo: Sharpe mediano | −0,14 | −0,22 |
  | intero periodo: percentile mediano | 54 | 38 |
  | percentili per universo | 0, 54, 5, 98, 93 | 0, 38, 4, 95, 90 |
- **Validazione** (`validation_grid.csv`). Per la ν minima vince (L, e, s) = (60; 2,0; nessuno), con Sharpe medio
  +0,26 contro −0,05 della regola della tesi. Per i casuali vince (60; 2,5; nessuno).
- **Test principale** (`tests.csv`). T = −0,17 contro una mediana dei T_j di −0,05: percentile 14, p = 0,30. Non è un
  successo: anche con soglie tarate il paniere a ν minima non si distingue dal caso fuori campione.
- **Descrittive** (`summary.csv`, `tests.csv`):

  | | T | mediana T_j | percentile |
  |---|---|---|---|
  | regola della tesi sul pulito | −0,35 | −0,21 | 12 |
  | regola dei casuali, che è anche la migliore a posteriori per entrambi | −0,10 | −0,02 | 29 |
  | regola scelta, senza ritardo | −0,15 | | 14 |
  | regola scelta, 0 bp | −0,03 | | 20 |
  | regola scelta, 2 bp | −0,06 | | 18 |

  Wilcoxon per passo con la regola scelta: differenza mediana −0,9%, p 0,055. Deflated Sharpe Ratio del libro dei
  cinque universi: 0,0001.
