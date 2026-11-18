# exp44 (extra, dopo la tesi): il paniere a ν massima sul walk-forward

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`). Sullo
stesso walk-forward di exp04 (5 universi di 30 titoli, 41 passi dal 19/12/2005 all'8/8/2025, 250 giorni di stima,
125 di prova) e con la stessa regola, si negozia il supporto con l'autovalore generalizzato **massimo** di
M_SS v = ν (Γ₀)_SS v fra i 142.506 supporti (la scelta di Rácz e Fogarasi), accanto al paniere a ν minima della tesi e
ai suoi 100 supporti casuali. Il disegno è in `preregistration.md`, committata da sola prima di qualunque risultato
del paniere a ν massima.

Dalla radice del repo, con `python`:

```
python -I -B extra/exp44_max_nu/exp44_max_nu.py --check   # passo 0: controlli, riproduzione della Tabella 4.1, tempi
python -I -B extra/exp44_max_nu/exp44_max_nu.py --run     # passo 2: il walk-forward con il paniere a ν massima
```

`--run` si ferma se `preregistration.md` non è committata o è cambiata dopo il commit.

Thread BLAS: lasciare quelli predefiniti, come quando girava exp04 (non impostare `OMP_NUM_THREADS` o
`MKL_NUM_THREADS`). Con un solo thread `fit_var1` e `covariance` differiscono da exp04 di circa 1e-13, e sulle
half-life con φ̂ vicino a 1 lo scarto arriva a 1e-9 in relativo: il primo `--check` si è fermato per questo (in
`results/log.txt`).

`results/check_repro.csv` ha una sola riga a `False`, quella dei titoli in comune del paniere a ν minima: 0,97 nel
testo della tesi, 0,89 nei dati di exp04 (178 / 200). È un errore di trascrizione del testo, confermato da Fede e
dichiarato nella preregistrazione. Come riferimento si usa 0,89.

## Funzioni riusate (nessuna copiata o riscritta)

| file | funzioni | uso |
|---|---|---|
| `experiments/exp04_walkforward.py` (caricato per percorso, `main` mai chiamato) | `trade`, `sharpe`, `DAYS_PER_YEAR` | backtest in campione e fuori, Sharpe annualizzato, φ̂² e half-life del paniere |
| `src/data_io.py` | `load_prices` | pannello dei log-prezzi |
| `src/estimation.py` | `fit_var1`, `covariance`, `predictability_matrix`, `test_convention` | VAR(1) con intercetta, Γ₀, M = A Γ₀ Aᵀ, controllo della convenzione |
| `src/selection.py` | `all_subsets`, `enumerate_subsets`, `nu_weights`, `_numerator` | i 142.506 supporti, il minimo della tesi, il blocco M_SS |
| `src/backtest.py` | `run`, `self_test` | la regola z-score con costi ed esecuzione al giorno dopo, il suo autocontrollo |
| `src/diagnostics.py` | `percentile_of` (e, tramite `exp04.trade`, `phi2`, `half_life`, `basket_series`) | percentile fra i casuali, persistenza |
| `src/features.py` | `support_nu` | solo come secondo riferimento del minimo nel controllo |
| `config.py` | `WF_SEED`, `WF_UNIVERSES`, `WF_RANDOM`, `T_IN`, `T_OUT`, `Z_*`, `COST_*`, `CAPITAL`, ... | tutti i parametri |

Universi e supporti casuali vengono dallo stesso flusso di exp04 (`np.random.default_rng(cfg.WF_SEED)`: prima i 5
universi, poi a ogni passo `rng.choice` fra i supporti validi), rigenerato nello stesso ordine.

Nuovo, in `exp44_max_nu.py`:

- `nu_extremes`: lo stesso problema di `selection.nu_weights` (stesso `_numerator`, M dell'intero universo, blocco di
  Γ₀ simmetrizzato) risolto con `scipy.linalg.eigh` su tutti gli autovalori; restituisce minimo e massimo con i loro
  autovettori, di norma L2 unitaria.
- `run_inverted`: la regola a segni invertiti. Prende i giorni di entrata e di uscita dal registro dei trade di
  `backtest.run` e inverte le posizioni a parità di costi (che dipendono da |azioni|). I costi giorno per giorno sono
  ricostruiti dal registro come in `backtest._accounting_error` e confrontati con il totale di `run`. Cambiare segno ai
  pesi non basterebbe: la regola è simmetrica in z e `run(-w)` dà gli stessi trade di `run(w)`.
- `extremes_cholesky`: un secondo calcolo, indipendente, degli autovalori estremi (riduzione di Cholesky in numpy),
  usato solo nei controlli.

## Controlli (passo 0, `--check`)

- `test_convention` e `self_test` della tesi, come all'inizio di exp04.
- Su tutti i 142.506 supporti della finestra del passo 1 dell'universo 1: il minimo di `nu_extremes` contro
  `enumerate_subsets` e `features.support_nu` (scarto < 1e-10), stessi NaN, stesso argmin; il massimo contro la
  riduzione di Cholesky in numpy (< 1e-10); i residui dell'equazione agli autovalori; il quoziente di Rayleigh di
  direzioni casuali compreso fra minimo e massimo.
- Il VAR simulato con A nota di `estimation.test_convention` (seme 0, n = 4, 200.000 giorni): con A e Γ₀ veri (Γ₀
  dall'equazione di Lyapunov) il massimo coincide con quello vero; la varianza empirica della previsione dei pesi del
  massimo diviso la varianza del paniere torna a ν massima entro il 2%; il massimo stimato dal campione torna a quello
  vero entro il 2%. Sull'intero universo e su ogni supporto di 3 titoli.
- Tempi su un passo di un universo; stop se il totale previsto supera 2 ore.
- exp04 rieseguito con le funzioni della tesi (solo minimo e casuali) e confrontato riga per riga con
  `results/exp04_walkforward.csv`: stesse righe, stessi supporti, ogni numero entro |a − b| ≤ 1e-10 · max(1, |b|),
  NaN negli stessi posti. Poi la Tabella 4.1 e i numeri sotto di essa, alle cifre stampate.

In `--run` gli stessi confronti si ripetono: il minimo di `nu_extremes` contro quello della tesi su tutti i supporti
di tutti i 205 passi, e le righe del paniere a ν minima e dei casuali contro exp04.

## Uscite (`results/`)

- `steps.csv`: una riga per universo e passo. Prefissi `max_` (ν massima), `min_` (ν minima), `rnd_med_` (mediana dei
  100 casuali del passo), `inv_` (regola a segni invertiti sul paniere a ν massima). Per ciascuno: supporto, ν in
  campione, titoli in comune con il passo prima, rendimento netto, Sharpe, trade, quota di stop, φ̂² e half-life, in
  campione (`is_`) e fuori (`oos_`). `max_max_gap` è lo scarto fra il primo e il secondo ν massimo del passo.
- `random_rows.parquet`: le 20.500 righe dei supporti casuali, con le colonne di exp04 (servono per le mediane "su
  tutte le righe" della Tabella 4.1).
- `summary.csv`, `summary_per_universe.csv`: le misure descrittive; `test_input.csv`: le 41 differenze del test;
  `tests.csv`: test principale, regola di lettura, previsioni.
- `check_eigen.csv`, `check_repro.csv` (passo 0), `check_repro_run.csv` (passo 2), `log.txt` (tempi, md5 dei file
  letti, hash di HEAD, versioni).
