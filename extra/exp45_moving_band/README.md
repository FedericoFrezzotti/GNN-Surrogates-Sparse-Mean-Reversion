# exp45 (extra, dopo la tesi): panieri sparsi a banda mobile sui dati della tesi

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`). Riproduce
il metodo di Johansson, Schmelzer e Boyd, *Finding Moving-Band Statistical Arbitrages via Convex-Concave
Optimization* (Optimization and Engineering 26, 2025; arXiv 2402.08108), sul pannello della tesi in livelli (345
titoli S&P 500, 5.449 giorni), e lo confronta con supporti casuali della stessa dimensione costruiti con lo stesso
problema e negoziati con la stessa regola. Il codice ufficiale (`cvxstatarb`) non è stato scaricato: il metodo è
quello descritto nella preregistrazione. Il disegno è in `preregistration.md`, committata da sola prima di qualunque
risultato fuori campione.

Dalla radice del repo, con `python` e i thread BLAS predefiniti:

```
python -I -B extra/exp45_moving_band/exp45_moving_band.py --check          # passo 0: controlli, simulazione, tempi
python -I -B extra/exp45_moving_band/exp45_moving_band.py --diagnose-sim   # dopo lo stop: diagnosi della simulazione
python -I -B extra/exp45_moving_band/exp45_moving_band.py --band-sim       # dopo lo stop: il conto di Fede, simulato
python -I -B extra/exp45_moving_band/exp45_moving_band.py --run            # passo 2: tutte le date, fuori campione
```

`--run` si ferma se `preregistration.md` non è committata o è cambiata dopo il commit. Lavora con 20 processi, una
data per processo.

## Funzioni riusate

| file | funzioni | uso |
|---|---|---|
| `src/data_io.py` | `load_prices(log=False)` | pannello dei prezzi in livelli |
| `src/features.py` | `variance_ratio` | VR a 5, 10, 20 giorni del valore del paniere fuori campione |
| `src/diagnostics.py` | `phi2`, `half_life`, `percentile_of` | persistenza fuori campione; percentile fra i 20 libri a posto |
| `config.py` | `PRICES_PKL`, `RESULTS` | percorsi (lettura) |

Letti soltanto: `data/prices.pkl` (md5 controllato), `results/exp34_summary.csv` (riferimento), il parquet di Yahoo di
exp42 (solo per il controllo dei dividendi del passo 0).

Nuovo, in `exp45_moving_band.py`:

- `Window`: la finestra di 521 giorni, prezzi divisi per la media della finestra, banda D = A − MA, pesi della leva.
- `ccp`: la procedura convesso-concava, al massimo 5 programmi lineari (`scipy.optimize.linprog`, HiGHS) con
  s = s⁺ − s⁻; si ferma se il valore ottimo, calcolato col gradiente non riscalato, cambia meno di 1e-3 in relativo.
- `search`: un'inizializzazione con la pulizia del codice ufficiale; `random_basket`: il supporto casuale.
- `oos_arrays`, `simulate`, `evaluate`: la regola (posizione μ_t − p_t, riduzione nei giorni 124–144, tempistiche
  (a) e (b)), costi, prestito titoli, liquidazione al 25% del capitale iniziale, misure in campione e fuori.
- `newey_west`: media, errore standard di Newey–West (Bartlett, 21 ritardi), t e p.

## Controlli (passo 0, `--check`)

- Dati: md5, dimensioni, livelli uguali all'esponenziale dei log-prezzi, 228 date.
- Prima data reale, 10 inizializzazioni: banda e leva di ogni soluzione entro 1e-6, f non decrescente fra le
  iterazioni, pulizia come descritta, titoli per paniere, secondi per inizializzazione.
- Simulazione: 100 passeggiate aleatorie con un paniere di 4 titoli piantato (AR(1) con half-life di 5 e di 20 giorni).
  **Fallita**: il piantato non è mai stato trovato, e `check_misc.csv` ha quella riga a `False`. Il passo 0 si è
  fermato lì e Fede ha deciso di andare avanti dichiarandolo nella preregistrazione, come limite del metodo e non come
  errore del codice.
  - `--diagnose-sim` (`check_sim_diagnosis.csv`): con half-life di 5 e 20 giorni il piantato ha f più basso dei
    panieri trovati, quindi non è il massimo del problema. Con 1 giorno è sopra tutti i trovati, ma dalle partenze
    uniformi la procedura si ferma in ottimi locali.
  - `--band-sim` (`check_band_sim.csv`, solo serie simulate): la distanza massima dalla media mobile in movimenti
    giornalieri, per una passeggiata aleatoria e per AR(1) con half-life di 1, 2, 5 e 20 giorni, accanto al conto di
    Fede.
  - Controllo sostitutivo, che vale: con 5 e 20 giorni i panieri trovati hanno f non inferiore a quello del piantato.
- `cvxpy`/`clarabel`: non installati, confronto saltato.
- Yahoo di exp42: se `Adj Close` incorpora i dividendi (solo riportato).
- Newey–West contro `statsmodels`; trading contro un ciclo giorno per giorno indipendente, su prezzi sintetici.
- Tempi su 3 date (inizio, metà, fine); stop sopra le 4 ore.

## Uscite (`results/`)

- `baskets.csv`: un paniere trovato per riga (data, titoli, nomi, quantità ai prezzi originali, n, leva, f, misure in
  campione `is_*` e fuori, per ogni variante di costi e tempistica, persistenza `oos_*`).
- `random_baskets.parquet`: i panieri casuali, stesse colonne, con `ref_basket` (il paniere trovato di riferimento),
  `slot` (1–20) e `redraws`.
- `book_daily.parquet`: rendimenti giornalieri dei libri, colonne `variante|libro` con libro `found`, `random` e
  `place_1` … `place_20`; varianti `b_2bp_0.5` (principale), `b_gross`, `b_0bp_0.5`, `b_5bp_0.5`, `b_2bp_2.5` e le
  stesse in (a).
- `summary.csv`, `tests.csv`, `inits.csv`, `check_*.csv`, `log.txt`.

## Conti post hoc (non preregistrati)

`posthoc.py`, scritto il 2026-11-19 dopo il run: due conti **descrittivi, post hoc, non preregistrati**, sui file già
scritti. Non cerca panieri; `exp45_moving_band.py` e i risultati del run sono soltanto letti.

```
python -I -B extra/exp45_moving_band/posthoc.py
```

- `results/posthoc_diff.csv`: per ognuna delle 10 varianti e per i tre periodi (tutto, 2007–2016, 2017–2025), la
  differenza di rendimento medio giornaliero fra libro trovato e libro casuale, con errore standard, t e p di
  Newey–West a 21 ritardi (la `newey_west` del test principale, caricata da `exp45_moving_band.py`), e la correlazione
  giornaliera fra i due libri. Da `results/book_daily.parquet` (md5 controllato); la riga principale riproduce
  `tests.csv`.
- `results/posthoc_vr_reference.csv`: VR(5), VR(10) e VR(20) di `src.features.variance_ratio`, chiamata come in
  `evaluate` (125 valori), su 100.000 passeggiate aleatorie: gaussiane in livelli aritmetici e geometriche
  (volatilità giornaliera 1,5%, da 100, deriva nulla del log-prezzo), con le stesse innovazioni. Seme:
  `SeedSequence(45).spawn(1)[0]`, il primo figlio di `default_rng(45)`, mai usato nel run. Su 1.000 cammini la
  funzione è confrontata con la formula scritta per esteso.
