# exp42 (extra): esecuzione all'apertura del giorno dopo, preregistrazione

Scritta il 2026-11-15 alle 22:50 (Europe/Rome), prima di scaricare qualunque dato di Yahoo Finance. Committata da sola.
È un'analisi separata dalla tesi: non modifica nessun risultato, file o macro già presente. Da questo commit il disegno
non cambia; se qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede.

## Stato al momento della scrittura

- Gli autori conoscono i risultati di exp34 nelle tempistiche (a) e (b), test 2017-01-03 .. 2025-11-20, netto a 2 bp
  per lato: CNN con costi 0,47 contro reversal a 20 giorni 0,29 (Ledoit–Wolf p = 0,44) in (a); 0,39 contro 0,04 in
  (b). Nessun rendimento all'apertura è stato calcolato o guardato.
- Passo 0 già eseguito, senza dati nuovi (`exp42_open_execution.py --check`, log in `results/log.txt`): le serie
  giornaliere `gross`, `turnover` e `short` delle 18 serie di exp34 (5 configurazioni, 3 semi per le reti, tempistiche
  (a) e (b)), ricostruite da `results/exp34_weights.npz` e dalle funzioni di exp34, coincidono con
  `results/exp34_daily.parquet` (scarto massimo assoluto 0); le k scelte su 2010–2016 (rev20 1, rev5 10, OU 20) e il
  lambda (0,2) coincidono con `results/exp34_bands.csv`; il test di Ledoit–Wolf di exp34 è riprodotto (CNN con costi,
  media dei semi, contro rev20: +0,2136, p = 0,4382; scarto di valore e p 7e-17). Durata del passo 0: 4,9 minuti.

## Domanda

Con l'esecuzione all'apertura del giorno dopo, il confronto fra la CNN con costi e la regola reversal a 20 giorni sul
2017–2025, netto a 2 bp, cambia rispetto alle tempistiche (a) e (b)?

## Dati

- Dati giornalieri da Yahoo Finance con `yfinance` (versione installata 1.7.0), `auto_adjust=False`: Open, High, Low,
  Close rettificati solo per gli split, non per i dividendi, come PX_LAST. Per i 345 titoli del pannello, dal
  2005-01-01 al 2025-11-21 compreso, scaricati una volta, a blocchi di 50 ticker con una pausa di 5 secondi fra i
  blocchi. Un solo nuovo tentativo, nella stessa esecuzione, per i ticker che non restituiscono nulla (errori di rete);
  nient'altro viene riscaricato.
- Si salvano tutte le colonne che `yfinance` restituisce (Open, High, Low, Close, Adj Close, Volume), anche se
  l'esperimento usa solo Open e Close, in `data/yahoo_ohlc_2026-11-15.parquet` (tabella lunga: data, ticker Bloomberg,
  ticker Yahoo, i sei campi), più una copia leggibile in Excel `data/yahoo_ohlc_2026-11-15.xlsx` con un foglio per
  colonna (righe = date, colonne = ticker Bloomberg del pannello, nell'ordine del pannello) e un foglio `tickers`
  (ticker Bloomberg, nome, ticker Yahoo). md5 del parquet (e dell'xlsx) nel log. `data/` non va mai nel commit.
- Ticker: le colonne del pannello sono i nomi delle società (riga 4 del foglio `SPX_last` del file Bloomberg); il ticker
  Bloomberg di ciascuna è nella riga 3 dello stesso foglio (es. "AAPL UW Equity"). Dal ticker Bloomberg si toglie
  " Equity" e il codice di borsa (" UN", " UW", ecc.) e si sostituisce "/" con "-" (BRK/B → BRK-B).
- Date: quelle del pannello (festività già tolte da `trading_panel`); i dati Yahoo si allineano a quelle date. Tasso
  privo di rischio: `EXP33.risk_free` (DGS1MO del giorno di borsa precedente / 100 / 252), come in exp34.

## Controllo dei titoli (sulle chiusure, prima di guardare qualunque rendimento di strategia)

- Per ogni titolo, sui giorni del pannello da 2016-12-01 a 2025-11-20, si confronta il rendimento chiusura-chiusura di
  Yahoo (chiusura del giorno di pannello / chiusura del giorno di pannello precedente − 1) con quello del pannello
  Bloomberg (`R` di `trading_panel`, prima di togliere il tasso privo di rischio). Il titolo è accettato se almeno il
  98% di quei giorni ha uno scarto assoluto minore di 0,001; un giorno senza dato Yahoo conta come fuori tolleranza.
- Per un titolo mancante o non accettato, in (c) si usa il rendimento della tempistica (b) (scelta prudente: chiusura d
  → chiusura d+1), e il titolo si conta.
- Aperture, sui giorni in cui servono (d da 2016-12-30, ultima decisione prima del test, a 2025-11-20), per i titoli
  accettati: apertura mancante, nulla o non positiva → si usa la chiusura Yahoo del giorno di pannello precedente
  (nessun salto notturno), e si conta. Se manca anche quella chiusura, quel titolo-giorno prende il rendimento della
  tempistica (b), e si conta.
- **Regola di stop: se i titoli non accettati sono più di 17 (5%), o le aperture mancanti, nulle o non positive sono più
  dello 0,5% dei titolo-giorno (titoli accettati × giorni in cui servono le aperture), ci si ferma prima di calcolare i
  rendimenti delle strategie e si riferisce.**
- Diagnostica (descrittiva), per anno, sui titoli accettati: mediana del salto notturno assoluto |O[d] / C[d−1] − 1|,
  quota di titolo-giorno con apertura uguale alla chiusura precedente, quota con salto notturno oltre il 20%.
  Uscite: `results/data_check.csv` (una riga per titolo: ticker Bloomberg, nome, ticker Yahoo, giorni, giorni con dato
  Yahoo, quota di giorni entro 0,001, accettato sì/no, aperture sostituite) e `results/data_check_years.csv`.

## Tempistica (c)

Per le posizioni H[j] decise per il giorno d = days[j] (informazione fino alla chiusura di d−1), eseguite all'apertura
di d e tenute fino all'apertura di d+1:

  r_j = Σ_i H[j, i] · (O[d+1, i] / O[d, i] − 1 − rf[d+1]),  datato d+1,

sugli stessi j della tempistica (b) (test_lo ≤ d+1 ≤ test_hi, cioè 2017-01-03 .. 2025-11-20, 2.235 giorni). Turnover
e lato short di H[j] come in (b). O sono le aperture Yahoo allineate alle date del pannello.

Nota sul tasso privo di rischio. Il rendimento in eccesso si toglie titolo per titolo, come la X di exp34 (X = R − rf
per ogni titolo, quindi in (a) e (b) il portafoglio guadagna Σ_i H_i (R_i − rf)). Nel testo di partenza la formula era
scritta come Σ_i H_i (O[d+1]/O[d] − 1) − rf[d+1]; le due forme coincidono solo se Σ_i H_i = 1. I pesi sono long-short,
con Σ_i H_i vicino a zero (passo 0: media di |Σ_i H_i| sulle decisioni di test fra 0,02 e 0,05 per le cinque
configurazioni), quindi la forma letterale toglierebbe in (c) un rf intero che in (a) e (b) non c'è. Si usa la forma
coerente con (a) e (b), così le tre tempistiche differiscono solo per gli istanti di esecuzione.

Nel codice: `EXP34.series(H, Xo, days, test_lo, test_hi)["delay"]`, con Xo[d+1, i] = O[d+1, i] / O[d, i] − 1 −
rf[d+1] al posto di X: gli stessi j, turnover e lato short di (b) per costruzione (verificati con un'asserzione).

## Configurazioni e misure

- Le 5 configurazioni di exp34 con le stesse bande e lo stesso lambda: CNN con costi (pesi smussati con lambda 0,2,
  dal npz), CNN senza costi (dal npz), rev20 (k = 1), rev5 (k = 10), OU (k = 20). Tempistiche (a), (b), (c).
- Sharpe annualizzato come `EXP33.perf` (252 × media / (√252 × deviazione standard di popolazione)): lordo, netto a
  2 bp per lato (lordo − 0,0002 × turnover), netto a 2 bp più il costo degli short di exp34 (− 0,0001 × lato short).
  Anche mu e sigma (lordi e netti a 2 bp), turnover e lato short medi.
- Reti: per seme e come media sui 3 semi delle statistiche per seme, come in exp34.

## Test principale (uno solo)

Ledoit–Wolf come in exp34 (`EXP32.lw_sharpe_test`: metodo delta, HAC quadratic-spectral con prewhitening): CNN con
costi (media giornaliera dei rendimenti netti dei 3 semi) contro la miglior regola a banda, netto a 2 bp, tempistica
(c), bilaterale, α = 0,05. La miglior regola a banda è definita come in exp34 nella tempistica del test: quella, fra
rev20, rev5 e OU, con lo Sharpe netto a 2 bp più alto sul periodo di test, qui in (c) (il confronto più severo).
Descrittivi, senza correzioni: lo stesso test per seme; lo stesso test in (a) (riproduce exp34) e in (b); in (c) contro
rev20 se rev20 non è la migliore in (c).

## Previsioni (scritte prima)

- Per ogni configurazione lo Sharpe netto a 2 bp in (c) sta fra quelli di (b) e (a) (reti: media dei semi).
- CNN con costi in (c) fra 0,39 e 0,47; reversal a 20 giorni fra 0,04 e 0,29 (estremi come scritti, arrotondati).
- Il test principale non è significativo (p > 0,05).

## Uscite (in `results/` di questa cartella)

`summary.csv` (configurazione, tempistica, seme o "mean", Sharpe lordo, netto 2 bp, netto 2 bp + short, mu, sigma,
turnover), `tests.csv` (test principale, per seme, descrittivi, previsioni, conteggi dei dati, controlli che (a) e (b)
riproducano exp34), `daily.parquet` (serie giornaliere di (c)), `data_check.csv`, `data_check_years.csv`, `log.txt`
(tutto l'output, con tempi e md5 dei dati).

## Limiti noti in anticipo

L'apertura di Yahoo è il primo prezzo del giorno riportato dal fornitore, non necessariamente il prezzo dell'asta di
apertura a cui si eseguirebbe davvero; il costo resta 2 bp per lato anche all'apertura, dove gli spread sono di solito
più larghi. L'analisi isola l'effetto della tempistica, non quello del costo di esecuzione all'apertura.

## Che cosa non cambia

È un'analisi separata: non modifica nessun risultato già nella tesi. Le tempistiche (a) e (b) restano quelle di exp34;
la scelta delle bande e del lambda resta quella di exp34 (fatta in timing (a) su 2010–2016). Nessuna rete viene
riaddestrata.
