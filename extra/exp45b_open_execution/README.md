# exp45b (extra, dopo la tesi): i panieri di exp45 eseguiti all'apertura del giorno dopo

Analisi **separata dalla tesi** (tag `consegna-17-11`) e da exp45, di cui non cambia nessun risultato. Nasce da
un'osservazione **post hoc**, non preregistrata. Con la tempistica (a), alla stessa chiusura del segnale, il libro
trovato di exp45 batte quello casuale (t = 2,40, `extra/exp45_moving_band/results/posthoc_diff.csv`); con la (b) no.
La (a) non si può eseguire. exp45b prende gli stessi panieri, trovati e casuali, e li esegue all'apertura del giorno
dopo il segnale, la tempistica (c), come exp42 ed exp43 per la Parte III. Il disegno è in `preregistration.md`,
committata da sola prima di calcolare qualunque rendimento in (c).

Dalla radice del repo, con `python` e i thread BLAS predefiniti:

```
python -I -B extra/exp45b_open_execution/exp45b_open_execution.py --check   # passo 0: controlli e tempi
python -I -B extra/exp45b_open_execution/exp45b_open_execution.py --run     # passo 2: (c), tabelle, test
```

`--run` si ferma se `preregistration.md` non è committata o è cambiata dopo il commit.

## Che cosa fa

- **Panieri:** quelli di exp45 (`baskets.csv`, `random_baskets.parquet`), con le quantità salvate. Non si cerca
  niente di nuovo.
- **Decisioni:** q_t = μ_t − p_t di exp45, dalle chiusure Bloomberg.
- **Tempistica (c):**
  - la decisione della chiusura di t − 1 si esegue all'apertura di t;
  - l'apertura è O = P × Open/Close di Yahoo dello stesso giorno, dal parquet di exp42;
  - nei giorni a mercato chiuso non si scambia; la decisione si esegue al primo giorno di borsa;
  - i 26 titoli non accettati dal controllo delle chiusure si eseguono alla chiusura (O = P).
- **Varianti descrittive:**
  - `c_yahoo16`: aperture Yahoo anche per i 16 titoli NASDAQ non accettati;
  - `b_closed`: la (b) di exp45 senza scambi nei giorni chiusi.

## Funzioni riusate

| file | funzioni | uso |
|---|---|---|
| `extra/exp45_moving_band/exp45_moving_band.py` (caricato per percorso, senza `main()`) | `oos_arrays`, `legs`, `simulate`, `sharpe`, `newey_west`, costanti | decisioni, profitti, costi, prestito, statistiche |
| `src/data_io.py` | `load_prices` | chiusure e log-prezzi |
| `src/diagnostics.py` | `percentile_of` | percentile fra i 20 libri a posto |

Letti soltanto:
- i risultati di exp45 (`baskets.csv`, `random_baskets.parquet`, `book_daily.parquet`, `tests.csv`,
  `posthoc_diff.csv`);
- il parquet di Yahoo e `results/data_check.csv` di exp42, per la corrispondenza fra colonne e nomi Bloomberg;
- `results/summary.csv` di exp42, per il riferimento;
- `data/prices.pkl`.

Nuovo, in `exp45b_open_execution.py`:
- `build_opens`: regola dei titoli sui giorni di borsa, aperture, diagnostica;
- `simulate_hold`: `simulate` di exp45 con la posizione ferma nei giorni chiusi e la liquidazione eseguita al primo
  giorno di borsa;
- `basket_trade`, `all_baskets`, `book_returns`: un paniere in ogni variante e i libri;
- `loop_hold`: il ciclo indipendente del passo 0.

## Uscite (`results/`)

- **Controllo dei dati:**
  - `data_check.csv`: un titolo per riga (nome Bloomberg, ticker Yahoo, giorni, quota entro 0,001, accettato,
    aperture sostituite);
  - `data_check_years.csv`: diagnostica per anno;
  - `data_check_mismatch.csv`: dove i titoli non accettati non coincidono;
  - `data_check_exchange_years.csv`: scarti per anno, NASDAQ e NYSE.
- **Per paniere:** `baskets_c.csv`, `random_baskets_c.parquet`, con le misure di ogni variante e le chiavi di exp45
  (`date_i`, `tau`, `basket` / `ref_basket`, `slot`).
- **Libri:** `book_daily.parquet`, rendimenti giornalieri `variante|libro`, con libro `found`, `random` e `place_1` …
  `place_20`.
- **Risultati:** `summary.csv`, `tests.csv`.
- **Passo 0:** `check_md5.csv`, `check_misc.csv`, `check_exposure.csv`, `check_reproduction.csv`, `check_loop.csv`.
- **Registro:** `log.txt` (tempi, md5, hash di HEAD, versioni).
