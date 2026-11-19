# exp45b (extra, dopo la tesi): i panieri di exp45 eseguiti all'apertura del giorno dopo, preregistrazione

Scritta il 2026-11-19 (Europe/Rome), dopo il passo 0 e prima di calcolare qualunque rendimento con la tempistica (c)
o con le due varianti descrittive (`c_yahoo16`, `b_closed`). Committata da sola. È un'analisi separata dalla tesi
(tag `consegna-17-11`) e da exp45: non cambia nessun loro risultato, e il test principale di exp45 resta quello. Da
questo commit il disegno non cambia; se qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede.

## Motivazione: un'osservazione post hoc, dichiarata

- exp45, test principale preregistrato, tempistica (b) (un giorno di ritardo), costi principali: libro trovato meno
  libro casuale +1,6e-6 al giorno, p = 0,986. Sharpe netto 0,06 contro 0,08.
- Con la tempistica (a) (eseguito alla stessa chiusura del segnale, come nell'articolo) lo Sharpe netto è 0,64
  contro 0,44.
- Conto post hoc, **non preregistrato** (`extra/exp45_moving_band/results/posthoc_diff.csv`). In (a) la differenza
  ha t = 2,40, p = 0,017 su tutto il periodo; t = 2,13 nel 2007–2016 e 1,33 nel 2017–2025.
- La tempistica (a) non si può eseguire, perché il segnale usa la chiusura a cui si esegue. exp45b chiede se il
  vantaggio resta con l'esecuzione realistica all'apertura del giorno dopo, come exp42 ed exp43 per la Parte III.
  L'esperimento nasce da quell'osservazione post hoc.

## Stato al momento della scrittura (passo 0)

Tutto in `results/log.txt` e nei file `results/check_*.csv` e `results/data_check*.csv`. Il passo 0 è girato tre
volte.
- **12:50, stop.** È scattata la regola dei titoli: 26 non accettati, oltre il limite di 17. Non era stato calcolato
  nessun rendimento. Fede ha scelto di andare avanti con quattro precisazioni (sotto).
- **13:55, stop.** Il codice era stato aggiornato con le precisazioni. Il controllo contro il ciclo indipendente è
  fallito per arrotondamento:
  - scarto massimo 7,0e-10 contro il limite di 1e-10, con scarto relativo massimo 2,7e-13;
  - i panieri sintetici avevano profitti e perdite fino a 2,5e5 al giorno, mentre il C0 dei panieri veri va da 1,4
    a 39,4.

  I panieri sintetici sono stati riportati alla scala di quelli veri (C0 estratto fra 1 e 40); la tolleranza è
  rimasta 1e-10.
- **13:56, passato.**

Dati dell'ambiente:
- HEAD `4679992414e44922240323d30f309758c4ebd1c3` (il commit dei conti post hoc di exp45); il tag `consegna-17-11`
  esiste (`b0c1c051…`).
- Python 3.12.9, numpy 2.0.1, pandas 2.2.3, scipy 1.15.3; thread BLAS predefiniti, 22 core.
- md5 come attesi (`check_md5.csv`):
  - `data/prices.pkl` `2fb87fd1…`;
  - `baskets.csv` `e8fc6839…`, `random_baskets.parquet` `4990bba9…`, `book_daily.parquet` `782fed6f…` (exp45);
  - parquet di Yahoo di exp42 `6c8fe42c…`.

### Calendario

- Il pannello ha tutti i giorni feriali. Nella finestra di controllo (29/12/2006–30/10/2025) ci sono 4.739 giorni di
  borsa e 176 giorni a mercato chiuso: festivi e chiusure come il 2/1/2007. In tutto il pannello i giorni chiusi sono
  193.
- Nei giorni chiusi ogni prezzo è uguale a quello del giorno prima. Sono esattamente i giorni senza nessuna riga di
  Yahoo, e sono i giorni che `trading_panel` di exp32 toglie. È il pannello su cui exp42 ha definito la sua regola.
- La regola dei titoli si applica quindi ai soli giorni di borsa (Fede, 2026-11-19).

### Titoli

- Il codice riproduce la tabella di exp42 sulla sua finestra: stessi 2.256 giorni, quote entro 1,1e-16, stessi
  titoli accettati.
- Sulla finestra di exp45b sono **accettati 319 titoli e 26 no**. Il limite di 17 di exp42 non si applica, per
  scelta di Fede.

I 26 titoli non accettati (`data_check.csv`, `data_check_mismatch.csv`):
- **9 assenti in Yahoo**, gli stessi di exp42: AVB, BK, CTRA, EA, EQR, HOLX, IPG, K, MMC.
- **TPL**: quota 0,685, con scarti fino al 2019 e mediana 0,52%.
- **16 titoli NASDAQ** (AMAT, AXON, CMCSA, CSCO, FITB, GEN, HBAN, INTC, MSFT, NFLX, NVDA, ON, QCOM, STLD, TTWO, VRTX).
  Quote da 0,921 a 0,979, mentre nella finestra di exp42 avevano 0,999–1,000.

**Diagnosi** (`data_check_mismatch.csv`, `data_check_exchange_years.csv`):
- **Periodo.** Gli scarti dei 16 titoli stanno fra il 2007 e il 2013: lì sono fuori soglia dal 5,6% al 20,5% dei
  giorni. Nel 2014–2025 lo sono al più lo 0,37%.
- **Mercato.** Sono quasi solo titoli NASDAQ. Nel 2007–2013 la quota annua di titolo-giorno fuori soglia va dal
  2,2% al 7,1% per i titoli NASDAQ (UW) e dallo 0,2% all'1,9% per quelli NYSE (UN). Per i titoli NASDAQ scende allo
  0,35% nel 2014 e circa a zero dal 2015; per quelli NYSE resta allo 0,2% o meno dal 2014.
- **Dimensione.** Gli scarti sono piccoli: la mediana di |scarto| nei giorni fuori soglia va da 0,14% (MSFT) a
  0,22% per titolo.
- **Coppie.** Spesso vengono in coppie di segno opposto in giorni di borsa consecutivi: 1.282 coppie su 2.771 giorni
  fuori soglia. Sembra una chiusura sbagliata un giorno che rientra il giorno dopo.
- **Ipotesi, non verificata.** Prima del 2014 le due fonti registrano chiusure diverse per i titoli NASDAQ, una
  l'ultimo scambio e l'altra la chiusura ufficiale.

**Peso nei panieri** (`check_exposure.csv`; composizione a τ − 1, nessun rendimento):

| | panieri con almeno un titolo non accettato | quota del nozionale lordo |
|---|---|---|
| trovati | **43,6%** (2007–2013: 30,8%; 2014–2025: 49,0%) | **11,0%** (7,4%; 12,3%) |
| casuali | **28,5%** (25,0%; 29,9%) | **6,7%** (6,1%; 6,9%) |

**Questa scelta va contro il libro trovato.** Le gambe nei titoli non accettati si eseguono alla chiusura del
giorno dopo il segnale, come in (b), dove la differenza fra trovato e casuale è circa zero. Quelle gambe pesano di
più nel libro trovato, quindi il libro trovato è eseguito "come in (b)" per una quota maggiore del casuale.

### Aperture e altri controlli

- **Aperture sostituite** con la chiusura del giorno prima: 0 su 1.511.741 titolo-giorno (titoli accettati, giorni
  di borsa). Limite 0,5%.
- **Diagnostica per anno** (`data_check_years.csv`, titoli accettati):
  - nel 2007–2025, salto notturno assoluto mediano dallo 0,23% (2017) allo 0,64% (2008, 2020);
  - nel 2007–2025, quota di aperture uguali alla chiusura precedente dall'1,5% al 6,3% (2007); il solo 29/12/2006
    ha il 13,5%.
- **Riproduzione di exp45** (`check_reproduction.csv`, 33 controlli su 33). Dalle quantità salvate, (a) e (b) a
  costi principali e lordi, per i libri trovato, casuale e i 20 a posto (88 colonne):
  - scarto massimo 4,5e-9 deviazioni standard della colonna (limite 1e-6);
  - C0 dei libri entro 1,1e-10 deviazioni standard; stessi 4.913 giorni;
  - per paniere: Sharpe entro 2,9e-9, nessuna liquidazione diversa;
  - test principale di exp45: t 0,017099, p 0,986358, uguali;
  - riga (a) di `posthoc_diff.csv`: t 2,395015, 2,130318 e 1,333926, uguali.
- **Ciclo indipendente** (`check_loop.csv`; tempistica (c) e `b_closed`, scritte giorno per giorno e titolo per
  titolo):
  - 300 panieri sintetici × 6 varianti, con giorni chiusi: a caso, il giorno 145, i giorni 144–145, i giorni
    145–146;
  - scarto massimo 1,6e-12 (limite 1e-10);
  - sulle 1.800 esecuzioni: 776 liquidazioni, di cui 35 seguite da un giorno chiuso, e 1.098 vite allungate; stessa
    lunghezza e stesso giorno di liquidazione ovunque;
  - senza giorni chiusi, `b_closed` coincide esattamente con la (b) di exp45.
- **Vite allungate:** in 9 date su 227 con panieri, il giorno 145 è chiuso; la vita si allunga di 1 giorno.
- **Tempi:** (a) e (b) su tutti i 23.352 panieri in 9 s; `--run` previsto in 0,04 ore (limite 2).
- **Nessun rendimento** in (c), `c_yahoo16` o `b_closed` è stato calcolato su dati veri.

## Dati

- **Panieri** di exp45:
  - `baskets.csv`: 1.112 trovati;
  - `random_baskets.parquet`: 22.240 casuali, 20 per paniere, con `ref_basket` e `slot`;
  - chiavi `date_i`, `tau`, `basket` / `ref_basket`, `slot`; titoli e quantità ai prezzi originali (10 cifre
    significative).
- **Chiusure:** `load_prices(log=False)`.
- **Aperture:** il parquet di Yahoo di exp42 (`auto_adjust=False`), allineato per nome Bloomberg e data del
  pannello. La corrispondenza fra colonne del pannello e nomi Bloomberg viene dalla tabella dei titoli di exp42
  (`extra/exp42_open_execution/results/data_check.csv`). Si controlla che l'ordine sia quello del pannello e che le
  coppie Bloomberg–Yahoo siano quelle del parquet.

## Regola delle aperture

- **Livello di apertura:** O_{j,d} = P_{j,d} × Open^Y_{j,d} / Close^Y_{j,d}.
- **Titolo accettato:** almeno il 98% dei giorni di borsa fra il 29/12/2006 e il 30/10/2025 ha
  |rendimento chiusura-chiusura di Yahoo − quello del pannello| < 0,001.
  - Entrambi i rendimenti sono calcolati dal giorno di borsa precedente; un dato mancante conta come fuori.
  - Il primo rendimento è quello del 29/12/2006, dal 28/12/2006 (regola di exp42).
- **Titolo non accettato o assente:** O = P. Quella gamba si esegue alla chiusura del giorno in cui si esegue il
  resto, cioè come in (b).
- **Dato Yahoo non valido:** per un titolo accettato, in un giorno di borsa con apertura o chiusura Yahoo mancante,
  nulla o non positiva, O_{j,d} = P_{j,d−1}, e si conta. Il limite resta lo 0,5% dei titolo-giorno (titoli accettati
  × giorni di borsa della finestra). I casi sono 0.
- **Giorni a mercato chiuso:** O_{j,d} = P_{j,d−1} = P_{j,d}. Serve solo a valutare la posizione, perché in quei
  giorni non si scambia.

## Tempistica (c)

**Decisioni.** q_t = μ_t − p_t esattamente come in exp45: chiusure Bloomberg, media mobile a 21 giorni, riduzione
nei giorni 124–144, q_t = 0 dal giorno 144.

**Posizione.**
- x_0 = 0.
- In un giorno di borsa t: x_t = q_{t−1}, cioè la decisione della chiusura precedente, eseguita all'apertura di t e
  tenuta fino all'apertura del giorno dopo.
- **In un giorno a mercato chiuso non si scambia:** x_t = x_{t−1}. La decisione presa nel giorno chiuso si esegue
  all'apertura del primo giorno di borsa successivo; resta valida l'ultima decisione presa (Fede, 2026-11-19).

**Profitti e costi.**
- Valore del paniere all'apertura: p^O_t = Σ_j s_j O_{j,t}.
- Profitto lordo x_{t−1}(p^O_t − p^O_{t−1}), datato t, il giorno in cui si realizza.
- Costi: c Σ_j |Δx_t s_j| O_{j,t}.
- Prestito titoli: (fee/252) Σ_j max(−x_t s_j, 0) O_{j,t}. Il prestito matura anche nei giorni chiusi, sulla
  posizione tenuta, alla chiusura precedente.

**Liquidazione.** Se il valore netto C0 + Σ net scende sotto il 25% di C0 nel giorno L (L prima dell'ultimo giorno
della vita), la decisione è zero da L + 1. Si esegue al primo giorno di borsa da L + 1 in poi.

**Fine della vita.** Se il giorno 145 è chiuso, la posizione (decisione zero dal giorno 144) si chiude all'apertura
del primo giorno di borsa successivo, e la vita si allunga di quei giorni: 9 date, 1 giorno.

**C0 e libro.**
- C0 = 0,5 Σ_j |s_j| P_{j,τ−1}, come in exp45.
- Un paniere entra nel libro (profitti e C0) nei giorni della sua vita: 0–145, più l'eventuale giorno aggiunto.
- Il libro è attivo negli stessi 4.913 giorni di exp45; gli allungamenti cadono dentro questi giorni, e lo si
  controlla.
- Rendimento del libro = somma dei net / somma dei C0 dei panieri attivi.

**Implementazione.** Profitti, costi e prestito sono quelli di `simulate` di exp45, con la liquidazione disattivata.
La funzione nuova `simulate_hold` della sottocartella aggiunge due cose: la posizione ferma nei giorni chiusi e la
liquidazione eseguita al primo giorno di borsa. Con tutti i giorni di borsa coincide con `simulate`. È controllata al
passo 0 contro il ciclo indipendente.

## Varianti

**Preregistrate:**

| variante | tempistica | costi |
|---|---|---|
| `c_2bp_0.5` (principale) | (c) | 2 punti base per lato, prestito 0,5% |
| `c_gross` | (c) | lordo, senza costi né prestito |
| `c_5bp_0.5` | (c) | 5 punti base, prestito 0,5% |
| `c_2bp_2.5` | (c) | 2 punti base, prestito 2,5% |
| `a_2bp_0.5`, `a_gross` | (a), ricalcolata | come exp45 |
| `b_2bp_0.5`, `b_gross` | (b), ricalcolata | come exp45 |

**Descrittive, nessun test.** Chieste da Fede dopo lo stop del passo 0 e prima di qualunque rendimento in (c):
- **`c_yahoo16`.** La (c) a costi principali, ma con le aperture Yahoo anche per i 16 titoli NASDAQ non accettati
  con quota ≥ 0,90: stessa formula e stessa regola giorno per giorno, 0 sostituzioni. TPL e i 9 titoli assenti
  restano alla chiusura.
- **`b_closed_2bp_0.5` e `b_closed_gross`.** La (b) di exp45 con la stessa regola dei giorni chiusi (nessuno scambio,
  stesso allungamento della vita), sulle chiusure.
  - Nella (b) di exp45, nei giorni chiusi la posizione decisa alla chiusura precedente si esegue a quello stesso
    prezzo, cioè con la tempistica (a).
  - Questa variante misura quanto pesava. Il test principale di exp45 non cambia.

## Test principale (uno solo)

- **Grandezza:** differenza fra il rendimento medio giornaliero netto del libro trovato e quello del libro casuale
  complessivo, con la tempistica (c), a costi principali (`c_2bp_0.5`), su tutti i 4.913 giorni fuori campione.
- **Test:** t-test con errore standard di Newey–West a 21 ritardi (la funzione `newey_west` di exp45), a due code,
  α = 0,05.

## Misure descrittive (nessun test)

- **Libri:** Sharpe netto e lordo dei libri trovato e casuale in (a), (b) e (c), su tutto il periodo, nel 2007–2016 e
  nel 2017–2025.
- **Percentile** dello Sharpe del libro trovato fra i 20 libri a posto, in (c). È calcolato per tutte le varianti.
- **Divario recuperato:** quanto del divario fra (a) e (b) si recupera in (c), (X_c − X_b) / (X_a − X_b).
  - Per lo Sharpe del libro trovato, per quello del libro casuale e per la differenza di rendimento medio fra i due.
  - A costi principali e lordo, nei tre periodi.
- **Per paniere,** in (c): quota con profitto netto positivo e Sharpe medio, trovati e casuali.
- **Le varianti di costo.**
- **Diagnostica delle aperture per anno** (sopra, `data_check_years.csv`).
- **`c_yahoo16` e `b_closed`:** differenza trovato − casuale, con t e p di Newey–West, nei tre periodi.
- **Riferimento di exp42**, senza test: 2017–2025, all'apertura, al netto di 2 punti base, da
  `extra/exp42_open_execution/results/summary.csv`.
  - Rete con i costi, media dei semi: **0,384**.
  - Reversal a 20 giorni sui residui: **0,179**.
  - Nel prompt di Fede il reversal era 0,22. Nel file 0,218 è il reversal a 5 giorni, quindi si riportano tutti e
    due, dal file.

## Previsioni (di Fede)

1. Lo Sharpe netto del libro trovato in (c) sta fra quello in (b) e quello in (a) (0,06 e 0,64). Lo stesso per il
   libro casuale (0,08 e 0,44). Si valuta su tutto il periodo, con (a) e (b) ricalcolate, estremi compresi; vale se
   valgono entrambe.
2. La differenza media in (c) sta fra 0 e quella in (a) (2,77e-4 al giorno).
3. Test principale: p > 0,05.

**Nota.** Fede stima al 25% la probabilità che il test principale sia positivo e significativo. Questa stima è stata
fatta prima di conoscere il peso dei titoli non accettati nei panieri.

## Regola di lettura

- p < 0,05 e differenza positiva: il vantaggio della scelta dei titoli resta con l'esecuzione all'apertura.
- p < 0,05 e differenza negativa: all'apertura la scelta dei titoli fa peggio del caso.
- Altrimenti: all'apertura la scelta dei titoli non si distingue dal caso, e il vantaggio visto in (a) non si può
  eseguire.

## Regola di stop

- Ci si ferma al passo 0 se un controllo fallisce, se scatta la regola delle aperture (sostituzioni oltre lo 0,5%;
  il limite di 17 titoli non si applica) o se i tempi superano 2 ore.
- `--run` si ferma se questa preregistrazione non è committata o è cambiata dopo il commit, o se il controllo delle
  aperture non dà lo stesso risultato del passo 0.
- Dopo i risultati non si aggiungono configurazioni.

## Scelte dichiarate

1. **Calendario.** La regola dei titoli si applica ai giorni di borsa. I giorni chiusi sono quelli in cui ogni prezzo
   è uguale al giorno prima, come in `trading_panel` di exp32, e coincidono con i giorni senza dati Yahoo.
2. **Limite di 17 titoli:** non si applica (Fede). I 26 titoli non accettati si eseguono alla chiusura.
3. **Denominatore delle sostituzioni:** titoli accettati × giorni di borsa della finestra (4.739).
4. **Diagnostica per anno:** apertura Yahoo contro la chiusura Yahoo del giorno di borsa precedente, come in exp42;
   così l'uguaglianza esatta ha senso.
5. **Nei giorni chiusi:** nessuno scambio; la posizione si valuta alla chiusura precedente; il prestito matura.
6. **Liquidazione e fine della vita:** eseguite al primo giorno di borsa, con l'allungamento della vita descritto
   sopra. Lo Sharpe per paniere è calcolato su tutta la vita, giorno aggiunto compreso.
7. **Riferimento di exp42:** valori dal file, rev20 e rev5 entrambi.
8. **Divario recuperato:** per la differenza si usa la differenza media giornaliera.
9. **Ciclo indipendente:** panieri sintetici con C0 fra 1 e 40, come i panieri veri; il primo tentativo è fallito
   per arrotondamento (sopra).
