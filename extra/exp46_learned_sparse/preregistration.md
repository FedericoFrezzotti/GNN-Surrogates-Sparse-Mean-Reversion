# exp46 (extra, dopo la tesi): panieri sparsi appresi, rete sul netto e PPO, preregistrazione

Scritta il 2026-11-19 (Europe/Rome), dopo il passo 0 e dopo il "procedi" di Fede con le sue decisioni, prima di
qualunque addestramento sul simulatore o sui dati veri. Committata da sola. È un'analisi separata dalla tesi (tag
`consegna-17-11`): non entra nella tesi e non cambia nessun suo risultato. Da questo commit il disegno non cambia; se
qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede. Dopo i risultati non si aggiungono
configurazioni.

## 1. Stato al momento della scrittura (passo 0)

Tutto in `results/log.txt` e nei file `results/check_*.csv`.

**Ambiente.**
- HEAD `7bef5d8fb1139886e199e52f0169f081e97994ed`; il tag `consegna-17-11` esiste (`b0c1c051607c853e9b70dbb48fd61c7bf5bd5a36`).
- Python 3.12.9, numpy 2.0.1, pandas 2.2.3, scipy 1.15.3, torch 2.5.1+cpu; 22 core, nessuna GPU.
- numpy con i thread BLAS predefiniti. torch: 3 processi (`cfg.REPL_WORKERS`) da 5 thread (`cfg.REPL_THREADS`),
  algoritmi deterministici, semi fissi (ogni flusso: `SeedSequence([cfg.SEED, 46, ...])`).
- md5 dei 16 file letti in `check_step0.csv`; il parquet di Yahoo ha l'md5 atteso (`6c8fe42c…`).

**Controlli 1–11: passano tutti.**
1. File, HEAD e tag: come sopra.
2. **Pannello:** 345 titoli, 5256 giorni (2005-01-03 … 2025-11-20). `trading_panel` di exp32 toglie i 193 giorni a
   mercato chiuso; non ne resta nessuno.
3. **Riproduzione** del reversal a 20 giorni denso di exp34 (banda k = 1, 2017–2025), contro
   `results/exp34_daily.parquet`: scarto 0,0 su lordo, turnover e corto, in (a) e in (b), sia con la serie di exp34
   sia con `lib46.book_series` senza drift. Sharpe netto 2 bp: (a) +0,2884, (b) +0,0388.
4. **Nessuno sguardo al futuro** (20 giorni a caso, tutto ricalcolato su un pannello troncato a quel giorno).
   - Prima esecuzione: diverso, scarto massimo 4,8e-14, per arrotondamento. La funzione dei residui usava una vista
     trasposta della matrice dei beta, mentre exp33 la tiene in ordine C, e MKL ordina le somme in un altro modo.
   - Corretta la funzione e rifatto il controllo sugli stessi 20 giorni: tutti esatti, scarto 0,0. La prima tabella
     resta in `check_lookahead_run1.csv`.
   - Microstruttura mancante sul 2,64% dei giorni-titolo (9 titoli assenti da Yahoo); pendenza Treasury mancante 0%;
     primo giorno con tutte le caratteristiche 2006-12-29 (indice T0 = 502).
5. **Libro contro un ciclo giorno per giorno scritto a parte** (punteggi sintetici, 5 bande, (a) e (b), con drift):
   pesi 4,2e-17, serie 4,4e-16, stesse posizioni; beta del libro nei giorni non dollar-neutral 2,9e-16. La prima
   tabella (con un errore della sola colonna diagnostica del beta) resta in `check_book_run1.csv`.
6. **Top-K morbido:** scarto con il top-K esatto 9,6e-2 a T = 0,1 e 5,6e-17 a T = 1e-6.
7. **Plackett–Luce con tieni/vendi** (6 titoli, K = 2): somme 1 entro 1e-15, log-probabilità 1,8e-15, campionatore
   su 100.000 estrazioni con scarto massimo 0,0020. Gli stati enumerati sono i 6 possibili: con 3–4 titoli tenuti
   non ci sono abbastanza candidati, perché i venduti non rientrano lo stesso giorno.
8. **Firma:** shuffle 2,9e-15; Chen contro calcolo diretto 1,8e-15; Chen contro Riemann 2,3e-2 / 2,3e-3 con 200 /
   2.000 sottopassi.
9. **Simulatore:** quota di titoli che tornano alla media 0,2 in tutti i 22 tratti; φ vero mediano 0,954, stimato
   con AR(1) 0,935; incrementi standardizzati medi al cambio 0,81 contro 0,80 negli altri giorni.
10. **Dati:** Yahoo con Open, High, Low, Close, Adj Close, Volume (1.766.352 righe, 336 ticker); Treasury
    `data/treasury_yields.csv`, DGS2 e DGS10 con 5226 valori dal 2005-01-03 al 2025-11-20, quindi il blocco macro
    resta.
11. **Tempi** (`check_times.csv`, `check_times_phases.csv`): residui veri 3,7 min; un addestramento di A (H = 5,
    1507 giorni, 100 epoche) 1,0 min; PPO 310 giorni-ambiente/s in un processo, 235 per processo con 3 in parallelo.
    Stima: passo 2 2,57 h, passo 3 6,24 h, totale 8,81 h (sotto le 14 h, nessun taglio).

**Errori trovati rileggendo il codice, corretti prima di questa preregistrazione.**
- Su Windows i nomi dei file non distinguono le maiuscole: nella cache `real_C20.npy` (rendimento futuro a 20
  giorni) sovrascriveva `real_c20.npy` (il segnale del reversal). Ai passi 2–3 il reversal avrebbe letto il futuro.
  I rendimenti futuri ora si chiamano `fwd{H}.npy`, e un controllo sui nomi ferma il programma se due coincidono. Il
  passo 0 non leggeva quel file.
- Il seme della catena di rifinitura di B era −1, un valore che avrebbe fatto fallire il passo 3; ora è il seme del
  checkpoint scelto.

**Prova di fumo dei passi 2 e 3**, con budget minimi (poche epoche, 5 aggiornamenti PPO), per verificare il codice:
- il passo 2 su un mercato simulato con un altro seme;
- il passo 3 con date, nomi, tasso privo di rischio, Yahoo e Treasury veri, ma con rendimenti simulati: nessun
  rendimento vero è stato calcolato;
- validazione forzata aperta, così sono passati tutti i rami.

Nessun errore. Risultati e cache sono rimasti fuori da `results/`.

Dopo le decisioni di Fede la prova è stata rifatta sul codice aggiornato (4 epoche, modelli salvati a 1, 2, 3, 4),
di nuovo senza errori:
- 80 candidate di A in validazione;
- i riaddestramenti annuali e le ablazioni si fermano all'epoca scelta;
- un addestramento fermato all'epoca 2 dà esattamente i punteggi dell'istantanea all'epoca 2 del run completo.

Nella prima prova l'oracolo faceva Sharpe netto (b) +13,4 (t 41,9, tenuta mediana
2 giorni): da qui il cambio del cancello (sezione 9).

## 2. La domanda e la ricompensa

Un modello appreso che sceglie ogni giorno K = 5 titoli lunghi e 5 corti fra i 345, addestrato sul rendimento netto
con un giorno di ritardo, rende più del reversal a 20 giorni sui residui negoziato nello stesso modo? E tiene i
titoli per settimane?

Due bracci:
- **A**, una rete addestrata col gradiente sul netto;
- **B**, PPO, che impara anche quando tenere e quando cambiare i titoli.

È il percorso 1 della mail del Prof. Morini, Deep RL per la selezione sparsa di portafoglio, più la sua richiesta
dopo la tesi di panieri che tornino alla media in settimane e di modelli non lineari.

**Perché la ricompensa è il netto e non la velocità di ritorno alla media.** Nella Parte I della tesi la
persistenza della velocità di ritorno alla media fuori campione non si ripete fra un periodo e l'altro. Usata come
ricompensa, insegnerebbe rumore. Il netto con un giorno di ritardo è invece la grandezza del test.

## 3. Dati, divisione e riaddestramenti

**Pannello e residui.**
- `EXP34.full_data()`: il pannello di exp34 (chiusure Bloomberg, 345 sopravvissuti), con i 193 giorni a mercato
  chiuso tolti da `trading_panel` di exp32.
- Rendimenti in eccesso X = R − rf, con rf da `EXP33.risk_free`.
- Residui di `EXP33.residual_pass` con `EXP33.Spec()`: 5 fattori PCA su 252 giorni, come nella Parte III.
- Profitti con le stesse convenzioni di exp34 (verificate al punto 3).

**Altri dati.**
- Yahoo (`extra/exp42_open_execution/data/yahoo_ohlc_2026-11-15.parquet`): solo per la microstruttura e per la
  tempistica (c), che è descrittiva.
- Treasury `data/treasury_yields.csv` (DGS10, DGS2): solo per la pendenza.

**Convenzione dei giorni.**
- La decisione alla chiusura di t usa solo dati fino a t.
- (a): le posizioni H_t guadagnano X[t+1].
- **(b): eseguite alla chiusura di t+1, guadagnano X[t+2].** È la tempistica del test.
- (c): guadagnano il rendimento apertura-apertura da t+1 a t+2 (funzioni e tabella dei titoli di exp42).

**Divisione nel tempo.**
- **Addestramento:** dalle decisioni del primo giorno con tutte le caratteristiche (2006-12-29) al 31/12/2013. Ai
  confini si tolgono gli ultimi H + 2 giorni di decisione, perché il loro bersaglio guarda nel periodo dopo: per A le
  decisioni T0 … cut − H − 2, per B T0 … cut − 2.
- **Validazione:** decisioni dal 2014-01-02; rendimenti (b) dal terzo giorno di borsa del 2014 al 30/12/2016.
- **Test:** rendimenti dal 2017-01-03 al 2025-11-20, aperto una volta sola. Il 2017–2025 è già stato usato da
  exp34, exp42 ed exp45: per il progetto non è un periodo nuovo.
- I libri del test partono dalle decisioni del 2014 (prese con i modelli della validazione). Così il primo giorno di
  test non parte da cassa.

**Riaddestramento nel test.** Per ogni anno y dal 2017 al 2025, i modelli si riaddestrano su tutti i giorni fino al
31/12 dell'anno y − 1, con gli iperparametri fissati in validazione, e si applicano alle decisioni dell'anno y:
- A: 3 semi, H, epoca e banda scelti in validazione (sezione 6);
- B: rifinitura in catena (sezione 7);
- firma: la ridge si ristima con la stessa regola.

## 4. Lo stato (per titolo i, dopo la chiusura di t; solo dati fino a t)

93 ingressi per titolo.

**Proprie del titolo (43).**
1. Residui recenti: il percorso dei residui cumulati degli ultimi 30 giorni, come in `signal_inputs`, diviso per la
   volatilità residua a 60 giorni (30 colonne).
2. Residui lunghi:
   - c5, c20, c60: rendimenti residui cumulati a 5, 20 e 60 giorni, divisi per la volatilità residua;
   - AR(1) del livello dei residui cumulati su 60 e su 250 giorni;
   - variance ratio dei rendimenti residui a 5 e a 20 giorni su 250 giorni (`src.features.variance_ratio`);
   - volatilità residua a 60 giorni relativa alla mediana fra i titoli.
3. Microstruttura (Yahoo):
   - salto notturno Open_t / Close_{t−1} − 1 e rendimento apertura-chiusura;
   - (High − Low) / Close, media a 5 giorni;
   - ldv = log del controvalore scambiato di oggi meno il log della sua media a 60 giorni;
   - indicatore di microstruttura mancante. I 9 titoli assenti da Yahoo hanno zeri e l'indicatore.

**Grafo delle correlazioni (44).**
- Per ogni titolo, i 10 titoli con la correlazione più alta dei rendimenti residui sugli ultimi 250 giorni.
- Il grafo si ricalcola ogni 21 giorni di borsa da T0, con i soli dati passati.
- La rete riceve la media delle 43 caratteristiche proprie dei 10 vicini (aggregazione media di GraphSAGE) e la
  correlazione media con loro.

**Comuni a tutti i titoli (6).**
- vol20: volatilità a 20 giorni del portafoglio equipesato;
- disp20: dispersione a 20 giorni, media di (media dei |r_i| − |media degli r_i|);
- pc1share60: quota della varianza spiegata dal primo fattore della correlazione su 60 giorni;
- pendenza 10 anni − 2 anni del giorno di borsa precedente e sua variazione a 20 giorni;
- indicatore di macro mancante.

**Standardizzazione e mancanti.**
- Caratteristiche dei titoli: z-score fra i titoli giorno per giorno, tagliati a ±5.
- Caratteristiche comuni: media e deviazione standard dei soli giorni di addestramento di ogni modello.
- Mancanti: zero più un indicatore.

**Solo per B, la posizione (blocco 6), per ogni titolo in portafoglio:**
- lato (+1 / −1);
- giorni in portafoglio / 20;
- lato × rendimento dall'ingresso / volatilità residua a 60 giorni;
- rango attuale del titolo sul suo lato / N.

**Nel simulatore** le caratteristiche si calcolano con la stessa pipeline, residui compresi. Microstruttura e macro
mancano (zeri e indicatore).

## 5. La rete, il libro e l'esecuzione

**La rete (uguale per i due bracci).** Rete condivisa fra i titoli: ingresso [proprie, media sui vicini,
correlazione media, comuni] → 2 strati da 64 con GELU → un punteggio s_i. È uno strato GraphSAGE con aggregazione
media seguito da un MLP. Il braccio B ha in più:
- una testa "tieni" su [uscita del tronco, blocco 6] (64, GELU, 1);
- una rete del valore: codifica [ingressi, blocco 6] dei titoli in portafoglio, media per lato, più le comuni e il
  numero di titoli per lato (64, GELU, 1).

**Composizione del libro (uguale per tutte le strategie).**
- Ogni giorno t, dopo la chiusura, la strategia dà un punteggio per titolo: long i K = 5 con il punteggio più alto,
  short i 5 con il più basso.
- **Banda sui ranghi B ∈ {0, 5, 10, 25, 50}**, scelta in validazione per ogni strategia, reversal compreso. Un
  titolo già long resta finché il suo rango fra i punteggi decrescenti è entro K + B, altrimenti si vende; lo stesso
  per i corti con i punteggi crescenti. I posti liberi si riempiono con i migliori non ancora in portafoglio.

**Pesi.**
- Pesi uguali dentro ogni lato, lordo totale 1, beta di mercato zero: g_L + g_S = 1 e g_L β̄_L = g_S β̄_S.
- I beta si stimano su 250 giorni contro il portafoglio equipesato.
- Se un lato ha β̄ < 0,2, quel giorno il libro è neutrale in dollari; si contano i casi.

**Costi ed esecuzione.**
- Tempistica principale (b).
- 2 bp per lato sul turnover giornaliero, compreso il drift: i pesi del giorno prima crescono con il loro
  rendimento e si riscalano sul valore del libro. La prima decisione parte da cassa.
- Prestito titoli 0,5% annuo sul lato corto (0,5% / 252 al giorno).

**Che cosa si riporta.** Per ogni strategia la serie giornaliera di lordo, turnover, corto e netto, più la durata di
ogni posizione dall'ingresso all'uscita, in giorni di borsa.

## 6. Braccio A: rete addestrata col gradiente sul netto

**Pesi morbidi.**
- Lato lungo: pesi proporzionali a σ((s_i − τ_K) / (T · sd)). τ_K è la media fra il K-esimo e il (K+1)-esimo
  punteggio più alto, sd la deviazione standard dei punteggi del giorno, entrambi senza gradiente.
- Lato corto: lo stesso con −s.
- I lati si scalano a lordo 1 e beta zero come nel libro (neutrale in dollari se un lato ha β̄ < 0,2).

**Obiettivo.**
- R_t(H) = rendimento del paniere eseguito alla chiusura di t + 1 e tenuto fino alla chiusura di t + 1 + H, meno 2
  bp di entrata e 2 bp di uscita sul lordo, meno il prestito per H giorni sul lato corto.
- Si minimizza −media / deviazione standard di R_t(H) sui giorni del lotto, annualizzata: lo Sharpe, come nella
  Parte III.

**Addestramento.**
- Adam, learning rate 1e-3, **100 epoche** (fissate al passo 0).
- Ogni epoca, lotti di circa 125 giorni di addestramento presi a caso.
- La temperatura T scende in modo geometrico da 1 (prima epoca) a 0,05 (centesima epoca), in unità della deviazione
  standard dei punteggi.

**Epoca scelta in validazione (decisione di Fede, presa prima di questa preregistrazione).**
- Il modello si salva alle epoche **25, 50, 75 e 100** del run da 100 epoche. La schedula di T è sempre quella da
  100 epoche: T vale 0,484, 0,227, 0,107 e 0,05.
- L'epoca si sceglie in validazione insieme a H e B, con lo stesso criterio.
- Nei riaddestramenti annuali e nelle ablazioni l'addestramento si ferma all'epoca scelta, con la stessa schedula.
- **Motivo.** Nella prova dei tempi del passo 0 la perdita in campione scende fino a −20,1 all'epoca 50 (T ≈ 0,2) e
  risale a −8,5 all'epoca 100, mentre il paniere morbido diventa un vero 5 + 5 (`check_timing_A_loss.csv`). Non
  sappiamo se nel frattempo la qualità dell'ordinamento migliora o peggiora.

**Griglia, semi e scelta.**
- H ∈ {1, 5, 10, 20}; epoca ∈ {25, 50, 75, 100}; B ∈ {0, 5, 10, 25, 50}: **80 candidate**. Il numero entra nel
  Deflated Sharpe Ratio.
- H = 1 è il controllo: se vince, le settimane non servono.
- Tre semi per ogni H; il punteggio del libro è la media dei punteggi dei tre semi, standardizzati fra i titoli
  giorno per giorno.
- Si sceglie la candidata con il miglior netto (b) in validazione (2 bp, prestito 0,5%). A parità vince la prima
  nell'ordine: H crescente, poi epoca crescente, poi banda crescente.
- Nel test si usa il top-K esatto con la banda.

## 7. Braccio B: PPO

**Azione.** Ogni giorno:
- per ogni titolo in portafoglio la testa "tieni" decide se tenerlo (Bernoulli);
- i posti liberi si riempiono estraendo senza ripetizione con Plackett–Luce (estrazione Gumbel-top-k), fra i titoli
  non in portafoglio: lunghi con logit s_i/τ, corti con −s_i/τ, τ = 1;
- i titoli venduti quel giorno non sono candidati per riempire i posti lo stesso giorno;
- K resta esattamente 5 per lato: la sparsità è un vincolo, non una penalità;
- non c'è banda sui ranghi, perché tenere o vendere lo decide la testa.

La log-probabilità dell'azione è la somma dei termini di Bernoulli e di Plackett–Luce. L'entropia è quella delle
Bernoulli più la somma delle entropie dei passi di Plackett–Luce.

**Ricompensa.** Il netto (b) del giorno del libro, per unità di lordo, con la stessa esecuzione e gli stessi costi
del libro (drift compreso), moltiplicato per 100.

**Addestramento.**
- PPO con GAE: γ = 0,99, λ = 0,95, clip 0,2, bonus di entropia 0,01, Adam 3e-4, 4 epoche per aggiornamento.
- Minibatch di 250, coefficiente della perdita del valore 0,5, clip della norma del gradiente 0,5, vantaggi
  normalizzati.
- 16 ambienti in parallelo, episodi di 250 giorni con inizio casuale; al taglio dell'episodio il valore si stima
  con la rete del valore (bootstrap).
- **Budget: 1.920.000 giorni-ambiente per seme** (480 aggiornamenti da 16 × 250), fissato al passo 0.
- Prima il preaddestramento sul simulatore (anni simulati 1–8), con lo stesso budget. Poi l'addestramento sui dati
  veri fino al 2013, con lo stesso budget: ogni seme riparte dal suo ultimo checkpoint simulato.
- Tre semi; un checkpoint ogni 10% del budget.

**Scelta.** Le candidate sono 30 (3 semi × 10 checkpoint). Ognuna si gioca in modo greedy sulla validazione e si
tiene quella con il miglior netto (b). A parità vince il primo seme, poi il checkpoint precedente.

**Greedy:** si tiene un titolo se la probabilità supera 0,5, e i posti liberi si riempiono con i punteggi migliori.

**Nel test:** ogni anno y si rifinisce il modello dell'anno prima con il 20% del budget (384.000 giorni-ambiente),
sulle decisioni fino al 31/12 dell'anno y − 1. La catena parte dal checkpoint scelto in validazione.

## 8. Configurazione descrittiva: modello lineare nella firma del percorso

Ispirata a *Sig-Trading* (Futter, Horvath e Wiese, 2023).
- **Firma:** troncata al livello 3, sul percorso a due dimensioni (tempo normalizzato, residuo cumulato diviso per
  la volatilità), sugli ultimi 30 e sugli ultimi 60 giorni: 14 + 14 termini. Calcolata in numpy con l'identità di
  Chen.
- **Punteggio:** funzione lineare della firma. Ridge in forma chiusa, senza intercetta, su tutti i titoli e i
  giorni di addestramento.
- **Bersaglio:** la parte del titolo di R_t(H), cioè il rendimento a H giorni dalla chiusura di t + 1, meno β per
  quello del portafoglio equipesato, demediato fra i titoli. H è quello scelto per A. Se A non va sui dati veri, la
  firma sceglie il suo H fra i 4.
- **Scelte:** α ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1} e banda in validazione, con lo stesso libro.
- Nel test la ridge si ristima ogni anno come i modelli.
- Descrittiva, nessun test.

## 9. Prova simulata (cancello per i due bracci, prima dei dati veri)

**Mercato simulato.**
- 345 titoli e 5256 giorni, quanti il pannello vero. r_{i,t} = β_i m_t + Δe_{i,t}:
  - m_t gaussiano con deviazione standard 1% al giorno;
  - β_i uniforme fra 0,5 e 1,5;
  - e_{i,t} passeggiata aleatoria con passo σ_i uniforme fra 1% e 2%.
- Ogni 250 giorni si estrae a caso il 20% dei titoli, che in quel tratto tornano alla media:
  e_t − μ_i = φ (e_{t−1} − μ_i) + ε_t, con φ = 2^(−1/h) e h log-uniforme fra 5 e 40 giorni. μ_i è il livello al
  momento del cambio, così non ci sono salti.
- Seme fisso; il mercato si ricostruisce e si confronta con quello salvato al passo 0.

**Caratteristiche:** la stessa pipeline (residui, grafo, firma); microstruttura e macro mancanti.

**Divisione** (anni da 252 giorni):
- anni 1–8 per l'addestramento;
- 9–11 per le scelte (H, epoca, banda, α, seme e checkpoint), con le stesse candidate e lo stesso criterio dei dati
  veri;
- 12–20 più i giorni restanti per la prova.

Nel simulatore non si riaddestra.

**Oracolo.** Conosce quali titoli tornano alla media e la loro deviazione vera z = (e − μ) / deviazione stazionaria,
con μ e φ veri. Il suo punteggio è −z per quei titoli e zero per gli altri; stesso libro, banda scelta in
validazione.

**Un braccio passa se, sugli anni simulati di prova, valgono tutte e tre le condizioni:**
1. netto (b) con t > 3 (t semplice della media giornaliera);
2. **Sharpe netto (b) sopra quello del reversal a 20 giorni sparso**, che ha la sua banda scelta negli anni 9–11:
   test di Ledoit–Wolf sulle due serie giornaliere nette (b), con la stessa implementazione e la stessa p bilaterale
   del test principale, differenza positiva e p < 0,01;
3. durata mediana di tenuta di almeno 5 giorni.

La quota dell'oracolo (Sharpe netto (b) del braccio / Sharpe netto (b) dell'oracolo) si riporta come descrittiva.

**Cambio del cancello, dichiarato.**
- Il prompt di partenza chiedeva, al posto della condizione 2, "almeno metà dello Sharpe netto dell'oracolo".
- Il cambio è stato deciso da Fede dopo aver visto l'oracolo nella prova di fumo (mercato con un altro seme, budget
  minimi), e prima di questa preregistrazione.
- **Motivo.** L'oracolo conosce lo stato vero, cioè quali titoli tornano alla media, a che livello e con che φ: è
  uno stato che nessun modello può ricavare dai prezzi. Con +13,4 nella prova di fumo, la metà fermerebbe qualunque
  metodo, e il cancello non separerebbe più il limite del metodo da quello dei dati. Il confronto con il reversal
  sparso sugli stessi dati simulati chiede invece che il braccio impari qualcosa che un segnale fisso non coglie.

**Regole.**
- Un braccio che non passa non va sui dati veri.
- Si riportano anche il reversal sparso, l'oracolo, il casuale e il modello sulla firma.

## 10. Termini di confronto e test principale

**Termini di confronto.**
- **Reversal a 20 giorni sparso:** punteggio = −(somma dei residui degli ultimi 20 giorni); stesso libro, banda
  scelta in validazione. È il termine del test principale.
- **Casuale:**
  - 100 libri con 5 + 5 titoli a caso, dalle decisioni del 2014;
  - ogni titolo in portafoglio si sostituisce con probabilità 1/L al giorno, con L la durata media di tenuta del
    braccio confrontato nel test;
  - stesso libro (pesi a beta zero) e stessi costi;
  - si riportano media, mediana e 95° percentile dello Sharpe netto (b), e il percentile del braccio fra i 100.
- **Riferimenti già calcolati, non rifatti** (2017–2025, netto 2 bp):
  - rete con i costi di exp34: 0,47 in (a), 0,39 in (b), 0,38 all'apertura (exp42);
  - reversal a 20 giorni denso: 0,29 in (a), 0,04 in (b), 0,18 all'apertura;
  - libro trovato di exp45: 0,10 in (b), 0,36 all'apertura (exp45b).

**Test principale (uno per braccio).**
- **Grandezza:** Sharpe netto del braccio meno Sharpe netto del reversal a 20 giorni sparso, tempistica (b), 2 bp e
  prestito 0,5%, sui giorni di test dal 2017-01-03 al 2025-11-20.
- **Test:** Ledoit–Wolf (2008), con `lw_sharpe_test` di exp32, la stessa implementazione della Parte III; p
  bilaterale.
- **Correzione:** Holm con m = 2 (i due bracci). Un braccio che non apre il test entra nella famiglia con p = 1.
- **Successo:** differenza positiva e p corretta < 0,05.

## 11. Regole di stop

- Un braccio che non passa la prova simulata non va sui dati veri.
- Un braccio che in validazione non supera il netto (b) del reversal sparso con la sua banda migliore non apre il
  test. Il suo esito è "non supera la validazione", e non si calcola nessun numero del test per quel braccio, nemmeno
  i descrittivi.
- **Tempi:** se una fase supera il doppio della sua stima del passo 0, il programma si ferma da solo e si chiede a
  Fede. I limiti:
  - addestramento simulato: 4,72 h;
  - validazione vera: 4,75 h;
  - riaddestramenti annuali e ablazioni: 6,59 h.
- **RAM:** prima di lanciare il passo 2 o il passo 3 si scrive nel log la RAM libera; sotto 2 GiB ci si ferma e lo
  si dice a Fede.
- Dopo i risultati non si aggiungono configurazioni.

## 12. Le settimane (descrittive)

- **Durata di tenuta** delle posizioni entrate nel test (se un braccio non ne apre nessuna, quelle aperte nel test):
  mediana, media, quartili e numero di posizioni ancora aperte alla fine. Per i bracci, il reversal, la firma e
  l'oracolo (nel simulatore).
- **Curva di decadimento.**
  - Per ogni giorno di test t si prende il paniere scelto quel giorno (dopo la banda) e lo si congela.
  - Si calcola il rendimento netto cumulato dalla chiusura di t + 1 a quella di t + 1 + h, per h = 1, …, 40: costi di
    entrata e di uscita una volta sola, prestito per h giorni.
  - Si fa la media sui giorni.
- **Quota F** = (G20 − G5) / G20 del guadagno a 20 giorni che arriva dopo il quinto giorno, con intervallo al 95% da
  bootstrap a blocchi mobili (blocchi di 21 giorni, 2.000 ripetizioni). Per i bracci, il reversal, la firma e il
  casuale (media dei 100 libri giorno per giorno).
- **Regimi** (la domanda di Morini sui cambi di regime): Sharpe netto (b) dei bracci e del reversal per terzili della
  volatilità di mercato (vol20) e della dispersione (disp20) del giorno di decisione. Le soglie si fissano sui giorni
  di addestramento, fino al 2013.

## 13. Misure descrittive

- **Tempistiche:**
  - (a);
  - (c), all'apertura del giorno dopo, con le funzioni e la tabella dei titoli di exp42, così i numeri si confrontano
    con quelli di exp42. Per i 10 titoli che exp42 non accetta (i 9 assenti da Yahoo e TPL) e fuori dal test si usa
    il rendimento chiusura-chiusura.
  - Al passo 3 il controllo dei titoli di exp42 si ricalcola, senza scrivere niente. Deve passare la sua regola di
    stop e dare gli stessi titoli di `extra/exp42_open_execution/results/data_check.csv` (335 accettati); altrimenti
    ci si ferma. Provato sui dati veri prima di questa preregistrazione: 335 accettati, gli stessi, regola passata.
  - Per (a) e (c) anche la differenza con il reversal sparso, con la sua p di Ledoit–Wolf (descrittiva, fuori dalla
    famiglia di Holm).
- **Costi:** 0 e 5 bp; prestito al 2,5%.
- **Solo per A, senza riaddestrare** (stessi punteggi, stessa banda): K = 3, 10, 15 e 20 per lato.
- **Ablazioni per A:**
  - senza il blocco del grafo (media sui vicini e correlazione media);
  - senza il blocco di microstruttura (proprio e dei vicini).

  Con l'H e l'epoca scelti, addestrate una volta sola sui dati fino al 2016 e provate sul 2017–2025 senza
  riaddestramenti annuali; il libro parte dalla prima decisione del 2017.
- **Rischio e statistiche di trading:** Sharpe per anno, rendimento cumulato, drawdown massimo, drawdown più lungo,
  turnover medio, lato corto medio.
- **Deflated Sharpe Ratio** (`deflated_sharpe` di exp32), con gli Sharpe di validazione di tutte le configurazioni
  provate per quella strategia:
  - A: 80;
  - B: 30;
  - reversal: 5;
  - firma: 25 (100 se A non va sui dati veri).
- **Posizioni:** le posizioni dei bracci nel test (`holdings.parquet`, `positions_{A,B}.csv`).

## 14. Previsioni (dichiarate da Fede prima dei risultati)

1. **Prova simulata, con il cancello della sezione 9:** passa A (75%); passa B (40%). Le previsioni 80% e 50% del
   prompt valevano per la condizione sulla metà dell'oracolo e sono sostituite.
2. **Validazione:** A supera il reversal sparso (40%); B lo supera (20%).
3. **Test:** netto (b) di A fra 0 e 0,4; reversal sparso fra −0,2 e 0,2.
4. **Test principale:** successo per A 15%, per B 5%.
5. **Settimane:** la quota F di A è sopra 0,5 con intervallo sopra zero (25%).

## 15. Costanti fissate al passo 0 ed esecuzione

**Costanti.**
- **Budget PPO:** 1.920.000 giorni-ambiente per seme (simulatore e dati veri), 384.000 per ogni rifinitura annuale.
- **Epoche di A:** 100 (la lunghezza della schedula di T), con i modelli salvati a 25, 50, 75 e 100.
- K = 5; bande {0, 5, 10, 25, 50}; H {1, 5, 10, 20}; 3 semi per braccio.

**Comandi** (cartella `extra/exp46_learned_sparse/`, interprete `python -I -B`):
- passo 2: `exp46_learned_sparse.py --sim`, in background; risultati in `results/sim_*.csv`, `sim_daily.parquet`
  e `sim_gate.csv`;
- passo 3: `exp46_learned_sparse.py --run`, in background, che legge `results/sim_gate.csv`.

Entrambi i comandi si fermano se questo file non è committato o è cambiato dopo il commit.

**Risultati del passo 3** (`results/`): `validation.csv`, `summary.csv`, `daily.parquet`, `holdings.parquet`,
`tests.csv`, `weeks.csv`, `decay.csv`, `regimes.csv`, `years.csv`, `fits_A.csv`, `A_loss.csv`, `ppo_train.csv`,
`log.txt`.

**Cache.** La cache dei calcoli intermedi sta in `%TEMP%\exp46_cache`, fuori dal repo, e non si committa.
