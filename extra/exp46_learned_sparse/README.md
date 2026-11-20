# exp46 (extra, dopo la tesi): un modello appreso che costruisce panieri sparsi, addestrato sul netto

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`). Ogni
giorno, dopo la chiusura, un modello dà un punteggio ai 345 titoli; il libro va lungo sui 5 migliori e corto sui 5
peggiori, a beta zero, con una banda sui ranghi, ed è eseguito con un giorno di ritardo (tempistica (b)). Due bracci:

- **A:** una rete condivisa fra i titoli (media dei vicini nel grafo delle correlazioni, poi un MLP 64-64), addestrata
  col gradiente sullo Sharpe del rendimento netto di un top-K morbido tenuto H giorni;
- **B:** PPO con la stessa rete come tronco, una testa che decide se tenere ogni titolo in portafoglio e i posti liberi
  riempiti con Plackett–Luce.

Il disegno è in `preregistration.md`, committata da sola prima di qualunque addestramento.

Dalla radice del repo, con `python`, i thread BLAS predefiniti e, per torch, le
impostazioni di exp33 (`cfg.REPL_WORKERS` processi da `cfg.REPL_THREADS` thread, algoritmi deterministici):

```
python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --check       # passo 0: controlli e tempi
python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --lookahead   # passo 0: il controllo del futuro, rifatto
python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --sim         # passo 2: mercato simulato (cancello)
python -I -B extra/exp46_learned_sparse/exp46_learned_sparse.py --run         # passo 3: dati veri
```

`--sim` e `--run` si fermano se `preregistration.md` non è committata o è cambiata dopo il commit. Gli array grandi
(caratteristiche, punteggi, checkpoint di PPO, circa 3 GB) stanno in `%TEMP%\exp46_cache`, fuori dal repo, e non vanno
nel commit.

## File

- `lib46.py`: dati, caratteristiche dello stato, simulatore, firma del percorso, libro, statistiche (niente torch).
- `nets46.py`: le reti, il top-K morbido e l'addestramento di A, Plackett–Luce, l'ambiente e PPO.
- `run46.py`: l'orchestrazione dei passi 2 e 3.
- `exp46_learned_sparse.py`: il passo 0 e i punti di ingresso.

## Funzioni riusate (caricate per percorso, senza chiamare `main()` né funzioni che scrivono)

| file | funzioni | uso |
|---|---|---|
| `experiments/exp34_cost_aware.py` | `full_data`, `series`, `banded`, `net`, `load_prices` | pannello di exp34; riproduzione del reversal denso |
| `experiments/exp33_gpz_replication.py` | `residual_pass`, `factor_day`, `signal_inputs`, `stock_weights`, `risk_free`, `perf`, `Spec` | residui PCA a 5 fattori, tasso privo di rischio, Sharpe |
| `experiments/exp33b_addendum.py` | `reversal_weights` | reversal denso (riproduzione) |
| `experiments/exp32_residual_ltr.py` | `trading_panel`, `lw_sharpe_test`, `deflated_sharpe` | giorni chiusi, Ledoit–Wolf, Deflated Sharpe Ratio |
| `extra/exp42_open_execution/exp42_open_execution.py` | `data_check` (con `write=False`) | rendimenti apertura-apertura della tempistica (c) e regola dei titoli |
| `src/features.py` | `variance_ratio` | variance ratio dei residui |

Letti soltanto: `data/prices.pkl`, `data/treasury_yields.csv`, il parquet di Yahoo di exp42 (md5
`6c8fe42cad550ba3f37ab147eb415fa7`), `extra/exp42_open_execution/results/data_check.csv` (corrispondenza fra nomi e
ticker Bloomberg), `results/exp34_daily.parquet` e `results/exp34_bands.csv` (riproduzione).

## Due scelte del disegno (decise prima della preregistrazione)

- **Il cancello simulato.** Un braccio va sui dati veri solo se, sugli anni simulati di prova, il suo netto (b) ha
  t > 3, batte il reversal a 20 giorni sparso col test di Ledoit–Wolf (differenza positiva, p bilaterale < 0,01) e
  tiene i titoli almeno 5 giorni in mediana. Il prompt di partenza chiedeva invece metà dello Sharpe dell'oracolo; il
  cambio e il motivo sono nella sezione 9 della preregistrazione. La quota dell'oracolo resta come descrittiva.
- **L'epoca di A.** La schedula di T va da 1 a 0,05 in 100 epoche; i pesi si salvano alle epoche 25, 50, 75 e 100 e
  l'epoca si sceglie in validazione insieme a H e alla banda (4 × 4 × 5 = 80 candidate, il numero usato nel Deflated
  Sharpe Ratio). Nei riaddestramenti annuali e nelle ablazioni l'addestramento si ferma all'epoca scelta, con la
  stessa schedula.

## Risultati

Prova di fumo e controlli del passo 0: `check_*.csv`. Passo 2 (mercato simulato): `sim_validation.csv`,
`sim_summary.csv`, `sim_daily.parquet`, `sim_gate.csv`, `sim_weeks.csv`, `sim_decay.csv`, `sim_A_fits.csv`,
`sim_A_loss.csv`, `sim_ppo_train.csv`. Passo 3 (dati veri): `validation.csv`, `summary.csv`, `daily.parquet`,
`holdings.parquet`, `tests.csv`, `weeks.csv`, `decay.csv`, `regimes.csv`, `years.csv`, `fits_A.csv`, `A_loss.csv`.
Tempi, md5, hash di HEAD e versioni in `log.txt`.

### Passo 2: il cancello (anni simulati di prova, netto (b), da `sim_gate.csv`)

| braccio | Sharpe netto (b) | t | reversal sparso | differenza | p LW | tenuta mediana | passa | quota oracolo |
|---|---|---|---|---|---|---|---|---|
| A | 2,74 | 8,6 | 0,57 | +2,17 | 2,8·10⁻⁷ | 9 | sì | 0,21 |
| B | 1,04 | 3,3 | 0,57 | +0,47 | 0,24 | 13 | no | 0,08 |

Sui dati veri va solo A; B entra nella correzione di Holm con p = 1 ("non supera la prova simulata").

**B alla fine del budget simulato** (descrittivo, chiesto da Fede dopo il passo 2; da `sim_ppo_train.csv`). Ricompensa
media per aggiornamento (rendimento netto giornaliero × 100, media sui 16 ambienti × 250 giorni del rollout), ultimi
48 aggiornamenti (433–480) contro i 48 precedenti (385–432). Il seme 0 del file è `seed1` nelle candidate, e così via:

| seme | 385–432 | 433–480 | differenza |
|---|---|---|---|
| seed1 | 0,0216 | 0,0368 | +0,0151 |
| seed2 | 0,0467 | 0,0549 | +0,0082 |
| seed3 | 0,0390 | 0,0539 | +0,0149 |

In tutti e tre i semi la ricompensa in campione stava ancora salendo alla fine del budget preregistrato.

### Passo 3: dati veri (2017-01-03 .. 2025-11-20, 2235 giorni; netto 2 bp + prestito 0,5%)

Solo A (B non ha passato il cancello: `ppo_train.csv` è vuoto). Il controllo dei titoli di exp42, rifatto, dà gli
stessi 335 titoli accettati.

**Validazione** (netto (b), 2014–2016, da `validation.csv`). Reversal sparso +0,02 con la banda migliore (50). A
+1,17 con H = 20, epoca 25, banda 25: supera il reversal e apre il test. Tutte le 16 coppie (H, epoca) superano il
reversal con la loro banda migliore. Firma +0,84 (H = 20, α = 0,01, banda 50).

**Test** (da `summary.csv`):

| | A | firma | reversal sparso |
|---|---|---|---|
| netto (b) | 0,11 | −0,08 | 0,04 |
| netto (a) | 0,17 | 0,04 | 0,04 |
| netto (c), all'apertura | 0,03 | −0,11 | −0,02 |
| lordo (b) | 0,27 | 0,03 | 0,12 |
| turnover | 0,223 | 0,185 | 0,165 |
| Deflated Sharpe Ratio (b) | 0,003 (80 prove) | 0,038 (25) | 0,089 (5) |

Libri casuali (100, L = 10,7 giorni), netto (b): media −0,15, mediana −0,14, 95° percentile 0,35; A al percentile 83.

**Test principale** (da `tests.csv`): differenza A − reversal sparso in (b) +0,06, p di Ledoit–Wolf 0,90, p di Holm
1,00: nessun successo. B: non aperto (p = 1 in Holm). Descrittive fuori da Holm: (a) +0,13, p 0,80; (c) +0,04,
p 0,93.

**Settimane** (da `weeks.csv`). Tenuta di A: mediana 8 giorni, media 10,7, quartili 5–14; reversal sparso mediana 15.
F di A = 0,95 con intervallo al 95% [−1,17; 3,62]; G5 0,008%, G20 0,165%.

**Regimi, ablazioni, anni:** `regimes.csv`, le righe `A_K*`, `A_nograph`, `A_nomicro` di `summary.csv`, `years.csv`.
