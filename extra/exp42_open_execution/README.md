# exp42 (extra): esecuzione all'apertura del giorno dopo

Analisi **separata dal resto della tesi**: non modifica nessun risultato, file o macro della tesi. Aggiunge alle due
tempistiche di exp34 (Parte III) una terza, (c): i pesi decisi alla chiusura di d−1, eseguiti all'apertura di d e
tenuti fino all'apertura di d+1, con le aperture di Yahoo Finance. Nessuna rete viene riaddestrata: i pesi delle reti
sono quelli salvati da exp34 in `results/exp34_weights.npz`; le regole a banda si ricalcolano con le funzioni di exp34.
Il disegno è in `preregistration.md`, committata da sola prima di scaricare i dati.

Tutto ciò che lo script scrive sta in questa cartella: `data/` (dati Yahoo, mai nel commit) e `results/`.

Dalla radice del repo, con `python`:

```
python -I -B extra/exp42_open_execution/exp42_open_execution.py --check     # passo 0: ricostruisce (a), (b) e li confronta con exp34
python -I -B extra/exp42_open_execution/exp42_open_execution.py --download  # passo 2: scarica i dati Yahoo e fa il controllo dei titoli
python -I -B extra/exp42_open_execution/exp42_open_execution.py --run       # passo 3: tempistica (c), tabelle, test
```

Uscite in `results/`: `summary.csv`, `tests.csv`, `daily.parquet` (serie giornaliere di (c)), `data_check.csv`,
`data_check_years.csv`, `log.txt`. Nelle tabelle `timing` vale `paper` (a), `delay` (b), `open` (c).
