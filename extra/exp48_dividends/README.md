# exp48 (extra, dopo la tesi): la Parte III con i dividendi

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`).

**Il problema.** Il pannello di Bloomberg (PX_LAST) è rettificato per gli split ma non per i dividendi: nel giorno di
stacco il prezzo cala del dividendo e il rendimento del pannello lo segna come una perdita. Nei conti di exp34 manca
quindi il dividendo, che incassa chi è lungo e paga chi è corto. In più il calo entra nei residui, e le regole di
reversione lo comprano.

**Che cosa si fa.** Si rifanno le cinque configurazioni di exp34 sul test 2017-01-03 … 2025-11-20, nelle tempistiche
(a), (b) di exp34 e (c) di exp42 (esecuzione all'apertura), con il rendimento totale R + δ:

| | rete con i costi, rete senza costi | rev20, rev5, OU |
|---|---|---|
| livello A (principale) | stesse posizioni di exp34, rendimenti totali | stesse posizioni di exp34, rendimenti totali |
| livello B (descrittivo) | come al livello A | segnali e bande ricalcolati sui residui dei rendimenti totali |
| livello C | non si fa: exp34 non ha salvato i parametri delle reti | |

δ è il rendimento da dividendo implicito in `Close` e `Adj Close` di Yahoo (dati di exp42). Il disegno è in
`preregistration.md`, committata da sola prima di qualunque rendimento di strategia con i dividendi. Nella sezione 2
c'è la regola sugli stacchi straordinari e su quelli già contenuti nel pannello, decisa da Fede dopo il passo 0.

Dalla radice del repo, con `python` e i thread BLAS predefiniti:

```
python -I -B extra/exp48_dividends/exp48_dividends.py --check   # passo 0: controlli e tempi
python -I -B extra/exp48_dividends/exp48_dividends.py --run     # passo 2: l'esperimento
```

`--run` si ferma senza scrivere risultati in questi casi:
- `preregistration.md` non è committata o è cambiata dopo il commit;
- il tag manca o l'md5 di Yahoo è diverso;
- la ricostruzione di exp34, rifatta, non torna;
- le righe di riferimento (exp34 ed exp42) non tornano ai loro file entro 1e-10.

## File

- `lib48.py`:
  - i dividendi (`dividends`);
  - le posizioni di exp34 da un pannello di rendimenti passato come argomento (`positions`);
  - le serie e le statistiche (`series_all`, `contribution`, `stat_rows`, `lw`).
- `exp48_dividends.py`: il passo 0 (`--check`) e l'avvio del passo 2.
- `run48.py`: il passo 2 (livelli A e B, test, descrittive, uscite).

## Funzioni riusate (caricate o importate, nessuna copiata)

| file | funzioni | uso |
|---|---|---|
| `extra/exp42_open_execution/exp42_open_execution.py` (per percorso) | `rebuild`, `check_exp34`, `data_check` (`write=False`), `load_yahoo` | ricostruzione e controllo di exp34; rendimenti apertura-apertura della tempistica (c) |
| `experiments/exp34_cost_aware.py` (tramite exp42) | `series`, `banded`, `smoothed`, `net`, `RULES`, `CONFIGS`, `load_prices` | posizioni, serie, costi |
| `experiments/exp33_gpz_replication.py` (tramite exp34) | `Spec`, `residual_pass`, `signal_inputs`, `ou_weights`, `stock_weights`, `perf`, `risk_free` | residui, ingressi, regola OU, pesi dei titoli, Sharpe |
| `experiments/exp33b_addendum.py` (tramite exp34) | `reversal_weights` | rev20 e rev5 |
| `experiments/exp32_residual_ltr.py` (tramite exp33) | `trading_panel`, `lw_sharpe_test` | pannello senza i 193 giorni chiusi; Ledoit–Wolf |

`lib48.positions` mette in fila queste funzioni nello stesso ordine di `rebuild` di exp42, con X come argomento.
Con δ = 0 ridà exp34 bit per bit: residui, posizioni, bande e serie identici.

## Controlli del passo 0 (`results/check_*.csv`)

- `check_step0.csv`:
  - la riproduzione di exp34 ((a), (b)) ed exp42 ((c));
  - il pannello contro Yahoo nei giorni di stacco (0.3);
  - la plausibilità dei dividendi (0.4);
  - la pipeline con δ = 0 (0.5);
  - la potenza (0.6) e i tempi (0.7).
- `check_files.csv`: md5 dei file letti.
- `check_dividends_stocks.csv`, `check_dividends_events.csv`, `check_dividends_years.csv`: i dividendi per titolo, per
  evento (con il confronto pannello / `Close` / `Adj Close` e l'esito delle due regole) e per anno.

## Uscite del passo 2 (`results/`)

`dividends_check.csv`, `summary.csv`, `tests.csv`, `years.csv`, `daily.parquet`, `bands_B.csv`, `log.txt`; il
contenuto è descritto nella sezione 12 della preregistrazione.

## Risultati (passo 2, `results/`)

- **Controlli.**
  - Riproduzione di exp34 ((a), (b)) ed exp42 ((c)) con scarto ≤ 4,4e-16.
  - Il pannello non ha i dividendi: nei 19.780 giorni di stacco con δ > 0,2%, R_pannello − R_Close ha mediana −5e-16
    e R_pannello − R_AdjClose ha mediana −0,589%, cioè −δ.
  - Dividendi plausibili: mediana 1,91% annuo, 3,94 stacchi l'anno per chi paga, nessuna anomalia.
  - La pipeline con δ = 0 è identica a exp34.
  - Livello C non fatto.
  - 7,8 minuti.
- **Sharpe netto a 2 bp** (`summary.csv`; reti come media dei 3 semi). Riferimento è exp34 per (a) e (b), exp42 per (c):

  | | (a) rif. | (a) A | (a) B | (b) rif. | (b) A | (b) B | (c) rif. | (c) A | (c) B |
  |---|---|---|---|---|---|---|---|---|---|
  | CNN con costi | 0,473 | 0,464 | | 0,394 | 0,389 | | 0,384 | 0,379 | |
  | CNN senza costi | −2,274 | −2,302 | | −3,000 | −3,007 | | −2,503 | −2,512 | |
  | rev20 | 0,288 | 0,269 | 0,218 | 0,039 | 0,015 | −0,007 | 0,179 | 0,155 | 0,117 |
  | rev5 | 0,202 | 0,184 | 0,258 | 0,022 | −0,000 | 0,319 | 0,218 | 0,196 | 0,327 |
  | OU | −0,532 | −0,541 | −0,344 | −0,518 | −0,534 | −0,369 | −0,551 | −0,568 | −0,360 |

  Al livello B le bande riscelte sono k = 1 (rev20), 20 (rev5, era 10) e 20 (OU).
- **Contributo dei dividendi** al livello A, Σ H δ in rendimento annuo e in punti di Sharpe: è negativo per tutte le
  configurazioni, perché il lato corto paga un rendimento da dividendo un po' più alto di quello che incassa il lato
  lungo.
  - CNN con costi: −0,02% l'anno e −0,009 di Sharpe in (a), −0,01% e −0,005 in (b) e (c). Il lato lungo rende 1,88%
    per unità di esposizione, il corto 2,03%.
  - rev20: −0,08% e −0,020 in (a), −0,10% e −0,024 in (b) e (c). Lungo 1,86%, corto 1,99%.
- **Test principale** (`tests.csv`): Ledoit–Wolf, CNN con costi contro rev20, (a), livello A.
  - Differenza +0,224 contro +0,214 di exp34, quindi +0,010; p = 0,417. La differenza minima visibile è ±0,540.
  - Non significativo, come nella tesi.
- **Previsioni:**
  - valgono la 1, 2, 3 (spostamento massimo 0,027, della CNN senza costi in (a)), 4 (+0,010) e 5;
  - non vale la 6: al livello B rev20 in (a) perde 0,050 rispetto al livello A.
- **Descrittive:**
  - **Contro la regola migliore del livello B** (rev5 in tutte e tre le tempistiche): la CNN con costi fa +0,234 in (a)
    (p 0,56), +0,094 in (b) (p 0,81), +0,073 in (c) (p 0,86).
  - **Livello B, i 20 giorni dopo uno stacco:** le posizioni delle regole che spariscono o cambiano verso sono il 7,4%
    (rev20), 7,3% (rev5) e 19,0% (OU), contro 2,7%, 2,0% e 8,9% negli altri giorni. Quasi sempre spariscono: i cambi
    di verso sono ≤ 0,05%.
  - **Il libro:**
    - l'1,2–1,4% dei giorni-titolo in posizione cade su uno stacco;
    - il 2,9–3,2% dell'esposizione lorda è sui 10 titoli senza δ.
  - **Per anno** (`years.csv`), in (a), lo Sharpe netto della CNN con costi e di rev20 cambia al massimo di 0,08 e 0,10.
