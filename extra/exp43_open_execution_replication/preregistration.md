# exp43 (extra): replica GPZ 2010–2016 con esecuzione all'apertura, preregistrazione

Scritta il 2026-11-16 alle 04:00 (Europe/Rome), prima di addestrare la CNN+Transformer. Committata da sola. È
un'analisi separata dalla tesi: non modifica nessun risultato, file o macro già presente, e non modifica exp42
(`extra/exp42_open_execution/`, letta soltanto). Da questo commit il disegno non cambia; se qualcosa non si può fare
come scritto, ci si ferma e si chiede a Fede.

## Stato al momento della scrittura

- Sono noti i risultati di exp33 ed exp33b sul test 2010-02-09 .. 2016-12-30 (1.737 giorni), senza costi, Sharpe lordo
  in (a) e (b):
  - CNN+Transformer (media degli Sharpe dei 3 semi): 2,33 e 0,84;
  - OU: 0,68 e 0,18;
  - reversal a 5 giorni: 0,93 e −0,09;
  - reversal a 20 giorni: 0,97 e 0,51.
  - Ledoit–Wolf, CNN (media dei rendimenti giornalieri dei semi) contro rev20: +1,62 (p = 0,0004) in (a) e +0,43
    (p = 0,36) in (b).
- Sono noti i risultati di exp42 in (c) sul 2017–2025. Netto a 2 bp: CNN con costi 0,38, rev20 0,18. Test principale
  contro rev5: p = 0,645.
- **Passo 0 eseguito** (`exp43_open_execution_replication.py --check`, log in `results/log.txt`):
  - OU e i reversal a 5 e 20 giorni, ricalcolati con le funzioni di exp33 ed exp33b, riproducono
    `results/exp33_daily.parquet` (OU, giornaliero) e `results/exp33b_rules.csv` (Sharpe, mu, sigma, turnover,
    break-even) con scarto massimo 1,1e-16.
  - L'md5 del parquet di Yahoo di exp42 coincide (`6c8fe42cad550ba3f37ab147eb415fa7`).
  - Il controllo dei titoli con la regola di exp42 (tolleranza 0,001) **ha fatto scattare la regola di stop**: 38 titoli
    non accettati, contro un limite di 17. Ne seguono la diagnostica e la scelta della tolleranza descritte sotto.
  - Stima dei tempi con `EXP33.trial()`: 0,96 s per passo della CNN (3 worker × 5 thread), 14 riaddestramenti × 800
    passi, circa 3,0 ore per la sola CNN più circa 3 minuti di residui, sotto il limite di 4 ore.
- **Incidente prima di questo commit, dichiarato.** Alle 03:55, per provare il codice dei risultati prima delle 3 ore di
  addestramento, ho eseguito la funzione dei risultati con pesi casuali al posto della CNN, scrivendo in una cartella
  temporanea fuori dal repo. Le serie delle regole non dipendono dalla rete: la prova le ha calcolate anche in (c) e le
  ha stampate. Sono quindi noti questi valori sul 2010–2016:

  | Regola | Sharpe lordo in (c), tolleranza 0,002 | Sharpe lordo in (c), tolleranza 0,001 | Netto a 2 bp in (c), tolleranza 0,002 |
  |---|---|---|---|
  | OU | +0,147 | +0,039 | −1,933 |
  | rev5 | +0,114 | +0,024 | −1,191 |
  | rev20 | +0,560 | +0,583 | −0,188 |

  Di conseguenza:
  - si sa che il miglior reversal in (c) è rev20;
  - si sa che la previsione su OU (fra 0,18 e 0,68) non è rispettata e che quella su rev20 (fra 0,51 e 0,97) lo è.

  Disegno, previsioni e test sono quelli scritti da Fede nel prompt di exp43 e nella risposta sulla tolleranza, entrambi
  prima di questa prova; qui sono riportati senza modifiche. Nessun rendimento della CNN in (c) è noto, perché nella
  prova la rete era sostituita da pesi casuali.

## Domanda

Con l'esecuzione all'apertura del giorno dopo, che cosa resta del risultato della replica di GPZ sul 2010–2016, cioè
della CNN+Transformer contro il miglior reversal, rispetto alle tempistiche (a) e (b)?

## Dati

- Nessun download nuovo. I dati sono quelli di exp42, `extra/exp42_open_execution/data/yahoo_ohlc_2026-11-15.parquet`:
  - letti soltanto, con md5 verificato all'avvio (`6c8fe42cad550ba3f37ab147eb415fa7`);
  - tagliati al 2016-12-31 appena caricati. Come in exp33, niente dopo il 2016-12-31 entra in nessun calcolo.
- Pannello, residui e ingressi della rete sono quelli di exp33 (`stage1_data`, `residual_pass`, `signal_inputs`).
  Ticker Bloomberg → Yahoo come in exp42. Tasso privo di rischio `EXP33.risk_free`: DGS1MO del giorno di borsa
  precedente / 100 / 252.

## Controllo dei titoli (sulle chiusure, prima di qualunque rendimento di strategia)

- Regola di exp42 con una sola modifica, la tolleranza:
  - Per ogni titolo, sui giorni del pannello dal 2010-01-01 al 2016-12-30 (1.762 giorni), si confronta il rendimento
    chiusura-chiusura di Yahoo con quello del pannello Bloomberg (`R` di `trading_panel`, prima di togliere il tasso
    privo di rischio).
  - Il titolo è accettato se almeno il 98% dei giorni ha uno scarto assoluto **minore di 0,002**. Un giorno senza dato
    Yahoo conta come fuori tolleranza.
- **Perché 0,002 e non 0,001 (scelta fatta dopo la diagnostica dei dati, prima di qualunque rendimento di strategia).**
  Con 0,001 i titoli non accettati sono 38. La diagnostica è descrittiva, sui soli prezzi:
  - 9 titoli non hanno dati Yahoo (come in exp42: AVB, BK, CTRA, EA, EQR, HOLX, IPG, K, MMC).
  - Quasi tutti gli altri sono titoli Nasdaq (UW), fra cui AAPL, MSFT, NVDA, CSCO e INTC, con quote fra 0,83 e 0,98.
  - Gli scarti sono differenze di pochi centesimi nella chiusura di un singolo giorno (es. MSFT 2010-01-25: 29,29
    Bloomberg, 29,32 Yahoo). Si annullano il giorno dopo: la correlazione fra scarti consecutivi è circa −0,5.
  - Fra i titoli Nasdaq i titolo-giorno fuori tolleranza sono il 6,5% nel 2010, il 3,5% nel 2011–12, il 2,2% nel 2013,
    lo 0,35% nel 2014 e zero nel 2015–16. Fra i titoli NYSE (UN) restano sotto lo 0,75%.
  - È una differenza di definizione della chiusura fra i due fornitori, non un errore di titolo o di split. Con 0,001
    sul 2017–2025, in exp42, gli stessi titoli erano accettati.

  Titoli non accettati sul 2010–2016, con la quota del 98% e varie tolleranze:

  | Tolleranza | Titoli non accettati |
  |---|---|
  | 0,001 (regola di exp42) | 38 |
  | **0,002 (scelta)** | **13** |
  | 0,003 | 11 |
  | 0,005 | 10 |

  Con 0,002 i 13 non accettati sono:
  - i 9 titoli senza dati Yahoo;
  - TPL (quota 0,573);
  - AXON (0,957), HBAN (0,955) e ON (0,976).
- Per un titolo mancante o non accettato, in (c) si usa il rendimento della tempistica (b) (chiusura d → chiusura d+1),
  e il titolo si conta.
- Aperture, sui giorni in cui servono (da 2010-02-08 a 2016-12-30), per i titoli accettati:
  - un'apertura mancante, nulla o non positiva si sostituisce con la chiusura Yahoo del giorno di pannello precedente, e
    si conta;
  - se manca anche quella chiusura, quel titolo-giorno prende il rendimento della tempistica (b), e si conta.
- **Regola di stop invariata: ci si ferma prima di calcolare i rendimenti delle strategie e si riferisce se**
  - **i titoli non accettati sono più di 17 (5%), oppure**
  - **le aperture mancanti, nulle o non positive sono più dello 0,5% dei titolo-giorno (titoli accettati × giorni in
    cui servono le aperture).**
- Diagnostica per anno (descrittiva, sui titoli accettati), come in exp42.
- Uscite: `results/data_check.csv` (una riga per titolo) e `results/data_check_years.csv`. In più
  `results/data_check_tol0.001.csv`, la stessa tabella per titolo con la tolleranza 0,001.

## Tempistica (c)

Esattamente come in exp42. Le posizioni sono decise per il giorno d con l'informazione fino alla chiusura di d−1,
eseguite all'apertura di d e tenute fino all'apertura di d+1:

  r(d+1) = Σ_i H[d, i] · (O[d+1, i] / O[d, i] − 1 − rf[d+1])

Il tasso privo di rischio si toglie titolo per titolo, come nella X di (a) e (b), per la ragione spiegata nella
preregistrazione di exp42. O sono le aperture Yahoo allineate alle date del pannello.

I giorni sono gli stessi di (a) e (b) di exp33: rendimenti dal 2010-02-09 al 2016-12-30, 1.737 giorni, con le
decisioni dal 2010-02-08 al 2016-12-29.

Nel codice:
- per le regole, `EXP33B.rule_returns(w, Q, B, Xo, days)["delay"]`, con Xo al posto di X;
- per la CNN, i pesi sui titoli di `EXP33.evaluate` della decisione d applicati a Xo[d+1].

Turnover:
- in (c) è quello di (b): stesse posizioni, stesse date;
- per la CNN la prima decisione di test entra da cassa, perché non c'è posizione prima del 2010-02-08;
- per le regole è quello di `rule_returns` di exp33b.

## Rete

- CNN+Transformer (non la Fourier+FFN), 3 semi, riaddestrata esattamente come in exp33, perché exp33 non ha salvato i
  pesi:
  - `EXP33.run_network("cnn", s, ...)` con `Spec()` del paper e `net_seed`;
  - 3 worker × 5 thread (`REPL_WORKERS`, `REPL_THREADS`), array float32, `torch.use_deterministic_algorithms(True)`;
  - 3 job "cnn" come in `run_all_networks`, con funzioni di worker definite nello script.
- Pesi sui titoli salvati in `results/cnn_weights.npz` (giorni di decisione, per seme).
- **Controllo di riproducibilità**: rendimenti giornalieri (a) e (b) di ogni seme contro `results/exp33_daily.parquet`.
  Se lo scarto massimo supera 1e-8 non ci si ferma: si riporta tutto dal nuovo addestramento e si dichiara lo scarto.
  Come descrittivo si riporta anche lo Sharpe in-sample dopo l'addestramento contro `results/exp33_fits.csv`.

## Configurazioni e misure

- CNN+Transformer (3 semi), OU, rev5 e rev20, nelle tempistiche (a), (b) e (c).
- Misura principale: Sharpe lordo annualizzato (`EXP33.perf`: 252 × media / (√252 × deviazione standard di
  popolazione)). Per la CNN, per seme e come media degli Sharpe dei 3 semi.
- Descrittivi: mu, sigma, turnover, break-even, e il netto a 2 bp per lato (lordo − 0,0002 × turnover).

## Test principale (uno solo)

Ledoit–Wolf (`EXP32.lw_sharpe_test`: metodo delta, HAC quadratic-spectral con prewhitening), annualizzato con √252, in
tempistica (c), lordo, bilaterale, α = 0,05.
- Si confronta la CNN (media dei rendimenti giornalieri dei 3 semi) con il miglior reversal per Sharpe lordo in (c),
  cioè quello dei due, rev5 e rev20, con lo Sharpe lordo più alto in (c).
- Descrittivi, senza correzioni:
  - lo stesso test per seme;
  - lo stesso test in (a) e in (b), contro il miglior reversal in quella tempistica, confrontato con
    `results/exp33b_lw.csv`.

## Previsioni

Scritte da Fede nel prompt, prima: tempistica (c), Sharpe lordo, CNN come media degli Sharpe dei 3 semi.

- CNN fra 0,84 e 2,33 (fra (b) e (a) di exp33), e sotto 1,6.
- OU fra 0,18 e 0,68.
- rev20 fra 0,51 e 0,97.
- Il test principale non è significativo (p > 0,05).

## Un solo controllo descrittivo in più

La tempistica (c) ricalcolata con la regola di exp42 (tolleranza 0,001), in cui 38 titoli prendono il rendimento di
(b). Si calcola per tutte le configurazioni, lordo e netto a 2 bp, senza test. In `summary.csv` e `daily.parquet`
compare come `timing = open_tol0.001`; in `tests.csv` come differenza rispetto a (c) con 0,002.

## Uscite (in `results/` di questa cartella)

- `summary.csv`: configurazione, tempistica, seme o "mean", Sharpe lordo e netto 2 bp, mu, sigma, turnover,
  break-even.
- `tests.csv`: test principale, per seme, descrittivi, previsioni, conteggi dei dati, controlli di riproduzione delle
  regole e della rete.
- `daily.parquet`: serie giornaliere lorde e turnover di tutte le configurazioni e tempistiche.
- `cnn_weights.npz`.
- `fits.csv`.
- `data_check.csv`, `data_check_years.csv`, `data_check_tol0.001.csv`.
- `log.txt`: tempi, md5 dei dati e del npz, versioni di numpy, pandas e torch.

Il npz va nel commit solo se non supera 100 MB.

## Limiti noti in anticipo

- Quelli di exp42: l'apertura di Yahoo è il primo prezzo riportato dal fornitore, non necessariamente l'asta di
  apertura; nessun costo all'apertura diverso dagli altri.
- I 13 titoli non accettati prendono in (c) il rendimento di (b), quindi spostano un po' la (c) verso la (b).
- La tolleranza è stata allargata dopo aver visto i dati dei prezzi, non quelli delle strategie. Il controllo
  descrittivo con 0,001 serve a mostrare quanto conta questa scelta.
- La riproduzione bit a bit della CNN di exp33 non è garantita, perché dipende dalle versioni delle librerie e dalla
  macchina. Il controllo di riproducibilità dice quanto ci si discosta.

## Che cosa non cambia

È un'analisi separata: non modifica nessun risultato già nella tesi, né exp33, exp33b o exp42. Le tempistiche (a) e
(b) restano quelle di exp33 ed exp33b.
