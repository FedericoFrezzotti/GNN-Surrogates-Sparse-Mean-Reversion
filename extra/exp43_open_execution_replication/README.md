# exp43 (extra): replica GPZ 2010–2016 con esecuzione all'apertura

Analisi **separata dal resto della tesi**: non modifica nessun risultato, file o macro della tesi. È il seguito di
exp42 (`extra/exp42_open_execution/`). Riprende la replica di Guijarro-Ordonez, Pelger e Zanotti di exp33 sul
2010–2016, senza costi, e aggiunge alle tempistiche (a) e (b) la tempistica (c) di exp42: pesi decisi alla chiusura di
d−1, eseguiti all'apertura di d e tenuti fino all'apertura di d+1. exp33 non aveva salvato i pesi delle reti, quindi la
CNN+Transformer (3 semi) viene riaddestrata come in exp33, in circa 2–3 ore. OU e i reversal a 5 e 20 giorni si
ricalcolano con le funzioni di exp33 ed exp33b. Il disegno è in `preregistration.md`, committata da sola prima
dell'addestramento.

Nessun download: i dati di Yahoo sono quelli di exp42 (`extra/exp42_open_execution/data/yahoo_ohlc_2026-11-15.parquet`,
md5 verificato), letti soltanto e tagliati al 2016-12-31 appena caricati. Tutto ciò che lo script scrive sta in
`results/` di questa cartella.

Controllo dei titoli: la regola di exp42 con tolleranza 0,002 invece di 0,001. Con 0,001 i titoli non accettati sul
2010–2016 erano 38, oltre il limite di 17: sono differenze di pochi centesimi nelle chiusure dei titoli Nasdaq del
2010–2013. Con 0,002 sono 13. La scelta e la diagnostica sono in `preregistration.md`. Come controllo descrittivo, la
tempistica (c) è ricalcolata anche con 0,001 (`timing = open_tol0.001`).

Dalla radice del repo, con `python` (PC collegato alla corrente; lo script tiene il
sistema sveglio finché gira):

```
python -I -B extra/exp43_open_execution_replication/exp43_open_execution_replication.py --check  # passo 0: regole, dati Yahoo, stima dei tempi
python -I -B extra/exp43_open_execution_replication/exp43_open_execution_replication.py --run    # passo 2: addestramento della CNN e le tre tempistiche
```

Uscite in `results/`: `summary.csv`, `tests.csv` (test principale, descrittivi, previsioni, controllo di
riproducibilità), `daily.parquet` (serie giornaliere di tutte le configurazioni e tempistiche), `cnn_weights.npz`
(pesi sui titoli della CNN nei giorni di decisione, per seme), `fits.csv`, `data_check.csv`,
`data_check_years.csv`, `data_check_tol0.001.csv`, `log.txt`. Nelle tabelle `timing` vale `paper` (a), `delay` (b),
`open` (c) oppure `open_tol0.001` (la (c) con la tolleranza 0,001, descrittiva).

Il log contiene anche la prima esecuzione di `--check`, quella con tolleranza 0,001 fermata dalla regola di stop.
