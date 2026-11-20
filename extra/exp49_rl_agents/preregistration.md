# exp49 (extra, dopo la tesi): agenti di Deep RL sui dati veri (PPO più a lungo e SAC con pesi continui), preregistrazione

Scritta il 2026-11-20 (Europe/Rome), dopo il passo 0 e dopo il "procedi" di Fede con le sue decisioni, prima di
qualunque addestramento di exp49 sul simulatore o sui dati veri. Committata da sola. È un'analisi separata dalla tesi
(tag `consegna-17-11`): non entra nella tesi e non cambia nessun suo risultato. Da questo commit il disegno non
cambia; se qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede. Dopo i risultati non si aggiungono
configurazioni.

## 1. Stato al momento della scrittura (passo 0)

Tutto in `results/log.txt` e nei file `results/check_*.csv`.

**Ambiente.**
- HEAD `99af29f4394d5efd194f21685120703ffa3ffd97`; il tag `consegna-17-11` esiste (`b0c1c051607c853e9b70dbb48fd61c7bf5bd5a36`).
- Python 3.12.9, numpy 2.0.1, pandas 2.2.3, scipy 1.15.3, torch 2.5.1+cpu; 22 core, nessuna GPU, RAM 15,5 GiB.
- numpy con i thread BLAS predefiniti. torch come in exp46: 3 processi (`cfg.REPL_WORKERS`) da 5 thread
  (`cfg.REPL_THREADS`), algoritmi deterministici, semi fissi. I flussi nuovi di exp49 sono
  `SeedSequence([cfg.SEED, 49, ...])`; A1 usa i flussi di exp46, così i suoi modelli sono quelli di exp46.
- md5 dei 98 file letti (codice, dati, risultati e cache di exp46) in `check_step0.csv`; il parquet di Yahoo ha
  l'md5 atteso.
- **RAM libera** 2,20 GiB all'inizio e 2,55 GiB prima della misura dei tempi, sotto la soglia di 3 GiB. Il passo 0
  è stato lanciato lo stesso perché non è una fase lunga (22 minuti), e lo si è detto a Fede; le velocità sono
  misurate in queste condizioni.

**Controlli: passano tutti.**
1. **File, HEAD, tag, RAM:** come sopra.
2. **exp46 riprodotto** (`check_reproduction.csv`). La cache di exp46 (`%TEMP%\exp46_cache`) c'è: X e X + rf
   coincidono con il pannello ricostruito adesso (scarto 0,0). Le serie del test 2017–2025 del reversal sparso
   (banda 50), del braccio A (banda 25, riaddestrato ora: 30 addestramenti con i semi di exp46) e della firma
   (banda 50), in (a), (b) e (c), hanno scarto 0,0 su lordo, turnover, corto e netto contro `daily.parquet` di exp46.
   Sharpe netto (b): reversal +0,0441, A +0,1064, firma −0,0808. Il controllo dei titoli di exp42 per la tempistica
   (c), rifatto senza scrivere niente, dà gli stessi 335 titoli accettati.
3. **Modelli di exp46.** Ci sono i 30 checkpoint di B nel simulatore (3 semi × 10), in
   `%TEMP%\exp46_cache\ppo_sim_seed*_ck*.pt`, con i soli pesi di politica e valore: **senza lo stato
   dell'ottimizzatore**. Sui dati veri non ce n'è nessuno (B non ci era mai andato). Il B scelto da exp46 (seme 1,
   checkpoint 10), ricaricato: validazione simulata (b) 2,2749, prova simulata (b) **1,0393** e (a) 1,0942, scarto
   0,0 con exp46 anche sulle serie giornaliere.
4. **SAC, correttezza.**
   - Log-probabilità con la tanh contro tre calcoli diretti in float64 (log cosh, cambio di variabile con atanh,
     `torch.distributions`): scarto massimo 6,5e-13.
   - Libro da a_i contro un ciclo scritto a parte (scelta, softmax, beta zero, costi, prestito, drift): pesi 8,3e-17,
     pesi in torch contro numpy 6,9e-17, ricompensa dell'ambiente contro la serie del libro 4,3e-19 e contro il ciclo
     di exp46 3,5e-18; giorni di tenuta esatti.
   - Replay buffer: stato, stato dopo, azione e ricompensa ricostruiti esattamente (scarto 0,0). 200.000 transizioni
     occupano circa 180 MiB.
   - **Giocattolo** con soluzione nota (8 titoli AR(1) con φ = 0,5, K = 1, senza costi, 160.000 giorni-ambiente,
     9.751 aggiornamenti; `check_step0.csv`, `check_toy_curve.csv`): **col critico del prompt SAC fa 0,11
     dell'oracolo** (stesso libro dell'oracolo nel 5,9% dei giorni) e non impara. Con la modifica della sezione 5.3
     fa **0,93** (71,7%). Vedi la sezione 5.3.
5. **Nessuno sguardo al futuro** (`check_lookahead.csv`): su 20 giorni a caso, ricalcolando tutto sul pannello
   troncato a quel giorno, residui, caratteristiche, grafo, i 93 ingressi, beta, segnali, i punteggi di una politica
   PPO e l'azione media di un attore SAC a caso sono esatti (scarto 0,0).
6. **Tempi** (`check_times.csv`; 3 processi da 5 thread).
   - P: 341 giorni-ambiente/s in un processo, 222 per processo con 3 in parallelo.
   - S: 117 giorni-ambiente/s in un processo, 81 per processo con 3 in parallelo (circa 0,2 s per passo dei 16
     ambienti, con un aggiornamento).
   - Un addestramento di A1 (fino al 2016, 25 epoche): 0,75 min.
   - Stima (ore): S nel simulatore 0,82; P col triplo del budget nel simulatore, da zero, 7,22; valutazione nel
     simulatore 0,15; P sui dati veri 7,22; S sui dati veri 3,29; validazione 0,15; rifiniture e A1 1,44; test e
     descrittive 0,50. **Totale 20,8 ore, sopra il limite di 16**: si applica il taglio 1 (sezione 8) e si scende a
     **13,6 ore**.
7. **Budget di S:** 960.000 giorni-ambiente per seme (sezione 5.4). S in tutto circa 4,8 ore.

**Prova di fumo del passo 2** (`EXP49_SMOKE=1`), per verificare il codice:
- i dati veri sostituiti dal mercato simulato di exp46, che ha le stesse dimensioni (345 titoli × 5256 giorni). Date,
  nomi, tasso privo di rischio e Yahoo veri servono solo per le date e per il controllo dei titoli di exp42.
  **Nessun rendimento degli agenti sui dati veri è stato calcolato**;
- budget di 40.000 giorni-ambiente per P e per S (simulatore 10.000, rifiniture 8.000), A1 con i suoi 6
  addestramenti completi (sul mercato simulato), nessun limite di tempo;
- risultati e cache nella cartella temporanea della sessione, fuori dal repo e fuori da `%TEMP%\exp49_cache`.

Tutte le fasi e tutti i file dei risultati sono usciti senza errori, in 0,32 ore. Le parti che girano nel processo
principale hanno nella prova le stesse dimensioni del run vero e stanno sotto le stime: valutazione nel simulatore
0,4 min, validazione 0,8 min, test e descrittive 4,0 min. Nella prova i confronti con exp46 (reversal, A1, soglie
dei regimi) non coincidono, come atteso con dati simulati, e non fermano il programma; nel run vero lo fermano.

**Errori trovati, corretti prima di questa preregistrazione.**
- Con un budget che non è un multiplo di 10 passi, SAC salvava 11 checkpoint invece di 10 (trovato nella prova di
  fumo). Ora il j-esimo checkpoint è al primo passo oltre j/10 del budget e l'ultimo è la fine. Con i budget del run
  vero, multipli esatti, i checkpoint cadono negli stessi passi di prima.
- I punteggi di A1 con i modelli del 2017: exp46 li calcolava solo sul 2017, a pezzi di 100 giorni. Calcolati in un
  pezzo unico fino al 2025, l'ultimo pezzo del 2017 avrebbe avuto un'altra forma e poteva arrotondare in modo
  diverso. Ora il 2017
  si calcola come in exp46 e il 2018–2025 a parte (sezione 6).

## 2. La domanda, la ricompensa, niente cancello, niente A2C

**La domanda** (percorso 1 della mail del Prof. Morini). Un agente di Deep RL, con stato fatto di microstruttura,
correlazioni, volatilità e macro, che sceglie quali K titoli tenere e con che pesi, ricompensato sul netto dei costi,
impara sui dati veri una politica che rende più della regola semplice (il reversal a 20 giorni sparso) e si adatta
ai cambi di regime?

**Da dove si parte (exp46).** Il braccio A di exp46 (rete addestrata col gradiente sullo Sharpe netto) fa 2,74 nel
simulatore e 0,11 sui dati veri 2017–2025 (reversal sparso 0,04, Ledoit–Wolf p = 0,90). Il braccio B (PPO) fa 1,04
nel simulatore (p = 0,24 contro il reversal): fermato dal cancello, non è mai andato sui dati veri, e la sua
ricompensa media era ancora in salita alla fine del budget in tutti e tre i semi.

**Perché la ricompensa è il netto.** Come in exp46: nella Parte I della tesi la persistenza della velocità di
ritorno alla media fuori campione non si ripete fra un periodo e l'altro, quindi come ricompensa insegnerebbe
rumore. Il netto con un giorno di ritardo è invece la grandezza del test.

**Perché nessun cancello.** Non c'è nessun cancello e nessuna regola di stop sulla validazione: P e S vanno sul test
comunque. È una scelta presa dopo exp46, che aveva concluso di non rifare PPO: lo scopo adesso è rispondere sul
percorso 1 con i dati veri, senza buchi. Il simulatore è solo descrittivo.

**Perché niente A2C.** A2C non si fa: è PPO senza il taglio del passo, e nella letteratura recente su dati americani
i due si comportano allo stesso modo.

## 3. Dati, divisione e tempistiche (quelli di exp46)

Pannello, residui, stato, rete, libro, costi e tempistiche sono quelli di exp46 (preregistrazione di exp46, sezioni
3–5), riusati dal suo codice e dalla sua cache, che si legge e non si scrive.
- 345 titoli, 5256 giorni (2005-01-03 … 2025-11-20); residui di 5 fattori PCA su 252 giorni.
- Stato per titolo: le 93 caratteristiche di exp46 (43 proprie, 43 medie sui 10 vicini del grafo delle correlazioni
  più la correlazione media, 6 comuni). Le comuni si standardizzano sui soli giorni di addestramento di ogni modello.
- Libro 5 + 5 a lordo 1 e beta zero (neutrale in dollari se un lato ha β̄ < 0,2); 2 bp per lato sul turnover con il
  drift; prestito 0,5% annuo sul lato corto.
- Tempistica principale **(b)**: decisione alla chiusura di t, eseguita alla chiusura di t + 1, guadagna X[t+2].
  Descrittive: (a) e (c) (apertura del giorno dopo, con le funzioni e la tabella dei titoli di exp42; il controllo
  dei titoli si rifà al passo 2 senza scrivere niente e deve dare gli stessi 335 accettati, altrimenti ci si ferma).

**Divisione nel tempo.**
- **Addestramento:** decisioni dal 2006-12-29 (primo giorno con tutte le caratteristiche) al 2013-12-27 (gli ultimi
  2 giorni di decisione del 2013 tolti, come per B in exp46).
- **Validazione:** decisioni dal 2014-01-02 al 2016-12-28; rendimenti (b) dal 2014-01-06 al 2016-12-30.
- **Rifinitura:** decisioni dal 2006-12-29 al 2016-12-28.
- **Test:** rendimenti (b) dal 2017-01-03 al 2025-11-20 (2.235 giorni), aperto una volta sola. Il periodo è già stato
  usato da exp34, exp42, exp45 ed exp46: per il progetto non è un periodo nuovo.
- I libri del test partono dalle decisioni del 2014-01-02, prese con i modelli scelti in validazione; dalle decisioni
  del 2017-01-03 si usano i modelli rifiniti fino al 2016. Così il primo giorno del test non parte da cassa, come in
  exp46. Nel test le politiche sono congelate: nessun riaddestramento.

## 4. Agente P (PPO)

- **Ambiente, azione, ricompensa e iperparametri del braccio B di exp46** (`nets46.PPOTrainer`): testa "tieni"
  Bernoulli per ogni titolo in portafoglio; i posti liberi si riempiono con Plackett–Luce (τ = 1) fra i titoli non in
  portafoglio, e i venduti non rientrano lo stesso giorno; K = 5 per lato; nessuna banda. Ricompensa: il netto (b)
  del giorno per unità di lordo, × 100. PPO con GAE: γ 0,99, λ 0,95, taglio 0,2, bonus di entropia 0,01, Adam 3e-4,
  4 epoche per aggiornamento, minibatch di 250, coefficiente del valore 0,5, norma del gradiente 0,5, vantaggi
  normalizzati; 16 ambienti, episodi di 250 giorni con inizio casuale, bootstrap al taglio.
- **Budget: 5.760.000 giorni-ambiente per seme**, tre volte quello di exp46 (1.440 aggiornamenti da 4.000), sulle
  decisioni di addestramento fino al 2013; 3 semi; un checkpoint ogni 10% (144 aggiornamenti).
- **Partenza:** ogni seme s parte dal checkpoint 10 di exp46 nel simulatore dello stesso seme
  (`ppo_sim_seed{s}_ck10.pt`, l'ultimo del preaddestramento di exp46 con 1.920.000 giorni-ambiente). Il
  preaddestramento sul simulatore quindi non si rifà: è quello di exp46.
- **Rifinitura:** il modello scelto in validazione si rifinisce sulle decisioni fino al 2016-12-28 con il 20% del
  budget, 1.152.000 giorni-ambiente (288 aggiornamenti).
- **Greedy** (validazione e test): si tiene un titolo se la probabilità supera 0,5, e i posti liberi si riempiono con
  i punteggi migliori (`run46.greedy_val`, `nets46.run_greedy`).

## 5. Agente S (SAC con pesi continui)

### 5.1 Azione, libro, stato, ricompensa

- **Azione:** un punteggio a_i = 3 · tanh(u_i) per ogni titolo, con u_i ~ N(μ_i, σ_i). μ_i e log σ_i vengono da una
  rete condivisa fra i titoli, la stessa di exp46 (ingresso → 2 strati da 64 con GELU) con due uscite; log σ tagliato
  a [−20, 2].
- **Dal punteggio al libro:** lunghi i 5 titoli con a_i più alto, corti i 5 con a_i più basso (a parità, l'ordine
  stabile dei titoli). Dentro ogni lato i pesi sono la softmax di a_i (lunghi) e di −a_i (corti) sui titoli scelti;
  poi la scala a beta zero e lordo 1 di exp46, con i beta pesati con questi pesi. K resta 5 per lato: la sparsità è un
  vincolo. Nessuna banda: il turnover lo controllano i costi nella ricompensa.
- **Stato per titolo (95 ingressi):** le 93 caratteristiche di exp46 più due di posizione: il peso attuale del titolo
  nel libro × 2K (±1 per un lato a pesi uguali; 0 se il titolo non è in portafoglio) e i giorni in portafoglio / 20.
  Un titolo che resta sullo stesso lato conserva i suoi giorni; altrimenti riparte da 1.
- **Ricompensa:** quella di P (netto (b) del giorno per unità di lordo, × 100), con la stessa esecuzione: turnover
  contro i pesi del giorno prima fatti crescere col loro rendimento, prima decisione da cassa.
- **Greedy** (validazione e test): l'azione media, a_i = 3 · tanh(μ_i).

### 5.2 Critico e addestramento

- **Critico:** due reti Q con le loro reti bersaglio. Q(s, a) è una rete condivisa per titolo su [stato del titolo
  (95), a_i / 3] (2 strati da 64, GELU), aggregata con la media su tutti i titoli e con la somma pesata con i pesi
  (con segno) del libro che l'azione costruisce, più le 6 caratteristiche comuni, seguita da un MLP 2 × 64 che dà un
  numero. **Q si calcola sempre sul libro vero** (top-K rigido).
- **SAC standard** (Haarnoja e altri, 2018): γ 0,99, aggiornamento morbido delle reti bersaglio 0,005, Adam 3e-4 per
  attore, critici e temperatura; temperatura automatica (α iniziale 1 nel simulatore) con entropia bersaglio −345
  (il numero di titoli); lotti di 64 giorni dal buffer; minimo dei due critici nel bersaglio e nell'obiettivo
  dell'attore.
- **Un aggiornamento ogni volta che i 16 ambienti avanzano di un giorno**, cioè ogni 16 giorni-ambiente (decisione
  di Fede). Episodi di 250 giorni con inizio casuale; al taglio dell'episodio si fa sempre il bootstrap.
- **Replay buffer:** capacità 200.000 transizioni. Salva l'indice del giorno, le posizioni (indici, pesi in float64,
  giorni in portafoglio), l'azione in float16, la ricompensa e lo stesso per il giorno dopo; lo stato si ricostruisce
  dalla cache.
- Un checkpoint ogni 10% del budget (reti, temperatura e stato degli ottimizzatori).

### 5.3 Modifica al gradiente dell'attore (straight-through), decisa al passo 0

- **Il critico come scritto nel prompt non passava il controllo sul giocattolo: 0,11 dell'oracolo.** La scelta dei
  titoli è un top-K rigido, e all'attore non arriva gradiente su quali titoli entrano: il critico stima Q dalla somma
  pesata sul libro, e la derivata di Q rispetto ai punteggi è nulla proprio dove si decide chi entra. Con K = 1 i pesi
  non dipendono affatto dai punteggi.
- **La modifica (straight-through):** nell'obiettivo dell'attore il valore del libro resta quello vero (top-K rigido,
  softmax, beta zero), ma la derivata rispetto ai punteggi è quella di un libro morbido: appartenenza
  σ((a_i − τ_K) / (T · sd)) per lato, con τ_K la media fra il K-esimo e il (K+1)-esimo punteggio e sd la deviazione
  standard dei punteggi del giorno (entrambi senza gradiente), per exp(a_i) (exp(−a_i) per i corti), normalizzata per
  lato e poi scalata a beta zero come il libro. **T = 0,3.** Q resta calcolato sul libro vero, nel critico e
  nell'attore; cambia solo la derivata che arriva all'attore.
- **Decisa al passo 0, prima di qualunque addestramento sui dati veri**, e approvata da Fede. T è scelto sul
  giocattolo.
- **Risultati delle varianti sul giocattolo** (stesso giocattolo, stesso budget): straight-through a T = 0,3
  **0,93** dell'oracolo (`check_step0.csv`); le due varianti morbide (critico e attore sul libro morbido, T = 0,1 e
  T = 0,3) **0,92** e **0,92** (`check_toy_variants.csv`: prove fatte al passo 0 prima del controllo ufficiale, con
  uno script a parte; la stessa prova straight-through ripetuta con quello script dà 0,92).

### 5.4 Budget e semi

- **960.000 giorni-ambiente per seme sui dati veri** (60.000 aggiornamenti), sulle decisioni di addestramento fino al
  2013; 3 semi.
- **Preaddestramento sul simulatore con il 25%:** 240.000 giorni-ambiente per seme (15.000 aggiornamenti), anni
  simulati 1–8, reti nuove. Ogni seme sui dati veri parte dall'ultimo checkpoint simulato dello stesso seme.
- **Rifinitura:** il modello scelto in validazione si rifinisce sulle decisioni fino al 2016-12-28 con il 20% del
  budget, 192.000 giorni-ambiente (12.000 aggiornamenti).

### 5.5 Dichiarazioni (decise al passo 0, approvate da Fede così come sono)

1. P parte dai checkpoint 10 di exp46 nel simulatore.
2. Nei passaggi dal simulatore ai dati veri e dalla validazione alla rifinitura si usa un Adam nuovo, come la catena
   di exp46; SAC tiene temperatura e reti bersaglio e riparte con il buffer vuoto.
3. SAC comincia ad aggiornare dopo 4.000 transizioni (riscaldamento).
4. L'entropia è misurata sull'uscita della tanh, con bersaglio −345.
5. Il critico riceve anche i giorni di tenuta.
6. L'azione eseguita è quella arrotondata a float16.

Sul punto 3: nelle prime 4.000 transizioni di ogni addestramento (i primi 250 passi dei 16 ambienti) agisce la
politica corrente, senza aggiornamenti. Sul punto 4: la log-probabilità è quella di y = tanh(u) in (−1, 1)^345; la
scala fissa × 3 sta fuori.

## 6. A1: il braccio A di exp46 addestrato una volta sola e congelato

- Il braccio A di exp46 con gli iperparametri scelti in exp46: H = 20, epoca 25, banda 25; punteggio = media dei
  punteggi dei 3 semi standardizzati fra i titoli giorno per giorno; libro con top-K esatto e banda 25.
- **Decisioni 2014-01-02 … 2016-12-30:** i modelli di validazione di exp46 (addestrati fino al 2013).
- **Decisioni dal 2017-01-03 in poi:** i modelli di exp46 dell'anno 2017 (addestrati fino al 2016), congelati fino
  alla fine del 2025, senza riaddestramenti annuali. Così il libro parte dal 2014 come per P, S e il reversal, e il test ha
  gli stessi 2.235 giorni (decisione di Fede).
- I 6 modelli si riaddestrano al passo 2 con i semi di exp46 (al passo 0 i riaddestramenti hanno dato esattamente le
  serie di exp46). Con i modelli del 2017 i punteggi del 2017 si calcolano a pezzi come in exp46 e quelli del
  2018–2025 a parte: cambia solo l'ordine delle somme, e così il 2017 è esattamente quello di exp46.
- **Controllo:** sui rendimenti (b) delle decisioni del 2017 A1 coincide con A di exp46 (scarto < 1e-10), altrimenti
  ci si ferma.
- A1 è il termine di confronto giusto per gli agenti, che sono congelati come lui. Il braccio A di exp46
  riaddestrato ogni anno resta come riferimento, dai suoi file.

## 7. Validazione e scelta

- Per P e per S: 30 candidate ciascuno (3 semi × 10 checkpoint). Ognuna si gioca in modo greedy sulle decisioni di
  validazione, partendo da cassa il 2014-01-02, e si tiene quella con il netto (b) più alto (2 bp, prestito 0,5%). A
  parità vince il primo seme, poi il checkpoint precedente.
- Il reversal sparso sceglie la sua banda fra {0, 5, 10, 25, 50} come in exp46 (`run46.select_bands`).
- **Nessun cancello:** qualunque sia la validazione, P e S vanno sul test.

## 8. Simulatore (descrittivo) e taglio 1

- Lo stesso mercato simulato di exp46, dalla sua cache: anni 1–8 per l'addestramento, 9–11 per la scelta di seme e
  checkpoint (stessa scelta dei dati veri), 12–20 più i giorni restanti per la prova. Nel simulatore non si
  riaddestra.
- **Si prova solo S**, con il budget del simulatore (sezione 5.4), e lo si riporta accanto ai numeri di exp46 (A
  2,74, B 1,04, reversal 0,57, oracolo 12,75, firma), con la differenza di Ledoit–Wolf contro il reversal sparso di
  exp46 (stessa serie) e la quota dell'oracolo. Non è un cancello.
- **Taglio 1 (decisione di Fede): niente P col triplo del budget nel simulatore.** Il totale stimato era 20,8 ore,
  sopra il limite di 16 ore del prompt; il taglio 1 è il primo dell'ordine dato nel prompt e porta la stima a 13,6
  ore. Continuare dal B di exp46 non si poteva comunque alla condizione del prompt, perché i suoi checkpoint non hanno
  lo stato dell'ottimizzatore. **La previsione 1 non è verificabile.**

## 9. Test principale (uno per agente)

- **Grandezza:** Sharpe netto (b) dell'agente meno Sharpe netto (b) del reversal a 20 giorni sparso di exp46 (stessa
  serie, riprodotta: al passo 2 la si confronta con `daily.parquet` di exp46 e ci si ferma se lo scarto supera
  1e-10), 2 bp e prestito 0,5%, sui 2.235 giorni del test.
- **Test:** Ledoit–Wolf (2008), con la funzione di exp46 (`lib46.lw_test`, la stessa della Parte III); p bilaterale.
- **Correzione:** Holm con m = 2 (P e S).
- **Successo:** differenza positiva e p corretta < 0,05.
- **Differenza minima visibile, scritta prima:** l'errore standard atteso della differenza è circa 0,5 (0,51 fra due
  libri 5 + 5 sul 2017–2025 in exp46). Il test vede solo differenze di circa 1 punto di Sharpe: 1,96 × 0,51 ≈ 1,0
  per p < 0,05, e 2,24 × 0,51 ≈ 1,1 per la prima della famiglia di Holm (p < 0,025).

## 10. Misure descrittive

- **Tabella** (`summary.csv`): P, S, A1, A di exp46, reversal sparso, firma di exp46, in (b), (a) e (c): Sharpe netto
  e lordo, t, rendimento e volatilità, turnover, lato corto, costi 0 e 5 bp, prestito al 2,5%, rendimento cumulato,
  drawdown massimo e più lungo, Deflated Sharpe Ratio (`run46.deflated`) con gli Sharpe di validazione delle
  configurazioni provate: P 30, S 30, reversal 5, A1 e A di exp46 80 (le candidate di A in exp46), firma 25. A di
  exp46 e la firma vengono dai file di exp46 (riprodotti al passo 0).
- **Casuali:** per P, S e A1, 100 libri 5 + 5 a caso dalle decisioni del 2014 (`run46.random_set`), con ogni titolo
  sostituito con probabilità 1/L al giorno, L la durata media di tenuta dell'agente nel test; media, mediana e 95°
  percentile dello Sharpe netto (b) e il percentile dell'agente fra i 100.
- **Confronti** (`tests.csv`, fuori dalla famiglia di Holm): Ledoit–Wolf (b) di P e S contro A1; P e S contro il
  reversal in (a) e in (c); A1 contro il reversal in (b).
- **Sharpe per anno** (`years.csv`), in (a), (b), (c).
- **Le settimane** (`weeks.csv`, `decay.csv`), come in exp46: durata di tenuta delle posizioni entrate nel test
  (mediana, media, quartili, aperte alla fine); curva di decadimento del paniere congelato per h = 1 … 40 giorni; quota
  F = (G20 − G5) / G20 con intervallo al 95% da bootstrap a blocchi mobili (21 giorni, 2.000 ripetizioni). Per P, S,
  A1, il reversal e i casuali.
- **I regimi** (`regimes.csv`): Sharpe netto (b) per terzili di vol20 e di disp20 del giorno di decisione, con le
  soglie di exp46 (giorni di addestramento fino al 2013; al passo 2 si controlla che coincidano), per P, S, A1 e il
  reversal.
- **Pesi di S** (`weights_S.csv`): dentro ogni lato, peso massimo e numero effettivo di titoli 1 / Σw² (media,
  mediana, 10° e 90° percentile sui giorni del test); gli stessi titoli tenuti a pesi uguali (beta zero), con Sharpe
  netto in (a), (b), (c), turnover, e la differenza di Ledoit–Wolf (b) fra S e la variante a pesi uguali.
- **Curve di addestramento** (`training_curves.csv`, `training_trend.csv`): ricompensa media per blocco di 4.000
  giorni-ambiente (un aggiornamento di P), per agente, dati, fase e seme, nel simulatore e sui dati veri, più la curva
  di B nel simulatore di exp46; per ogni seme, la media dell'ultimo 10% dei blocchi contro il 10% prima.
- **Posizioni:** `holdings.parquet` (P, S, A1; per S anche il punteggio).

## 11. Previsioni (dichiarate da Fede prima dei risultati)

1. **Non verificabile** (taglio 1). Nel prompt: P col triplo del budget fa meglio di 1,04 nel simulatore (60%) e
   supera il reversal con p < 0,01 (35%).
2. Simulatore: S ha netto (b) con t > 3 (30%). Il t è quello semplice della media giornaliera del netto (b) sugli
   anni simulati di prova.
3. Dati veri: Sharpe netto (b) nel test fra −0,3 e +0,3: P 75%, S 70%.
4. Test principale: successo per P 3%, per S 3%.
5. P e S hanno tutti e due uno Sharpe netto (b) nel test più basso di A1 (65%).
6. La ricompensa di P sui dati veri sale ancora nell'ultimo 10% del budget (50%). Si giudica su
   `training_trend.csv`: vale se la ricompensa media dell'ultimo 10% degli aggiornamenti supera quella del 10% prima
   in almeno due semi su tre; si riportano tutti e tre.

## 12. Regole di stop

- **Tempi:** se una fase supera il doppio della sua stima del passo 0, il programma si ferma da solo e si chiede a
  Fede. I limiti (ore): addestramento di S nel simulatore 1,65; valutazione nel simulatore 0,30; P sui dati veri
  14,44; S sui dati veri 6,59; validazione 0,30; rifiniture e A1 2,89; test e descrittive 1,00.
- **RAM:** prima di ogni fase lunga (addestramento nel simulatore, P e S sui dati veri, rifiniture) si scrive nel log
  la RAM libera e che cosa la occupa; sotto 3 GiB il programma non lancia la fase, si ferma e lo si dice a Fede.
- **Controlli al passo 2** (se uno fallisce ci si ferma): questo file committato e non cambiato dopo il commit; i
  titoli di exp42 per la tempistica (c); il reversal sparso uguale a quello di exp46; A1 uguale ad A di exp46 sul
  2017; le soglie dei regimi uguali a quelle di exp46.
- Le fasi lunghe salvano i loro risultati nella cache; dopo uno stop, e solo dopo il "procedi" di Fede, il programma
  riparte dalla prima fase non finita, con lo stesso codice e questa preregistrazione.
- Il PC resta sveglio durante il passo 2 (`SetThreadExecutionState`).
- Dopo i risultati non si aggiungono configurazioni.

## 13. Costanti, comandi, risultati

**Costanti** (lette al passo 2 da `results/check_times.csv` e controllate): P 5.760.000 giorni-ambiente per seme,
rifinitura 1.152.000; S 960.000, simulatore 240.000, rifinitura 192.000; T dello straight-through 0,3; taglio 1.
K = 5; 3 semi; checkpoint ogni 10%.

**Comando** (dalla radice del repo, interprete `python -I -B`), in background, con
l'avanzamento in `results/log.txt`:
`extra/exp49_rl_agents/exp49_rl_agents.py --run`

**Risultati** (`results/`): `sim.csv`, `validation.csv`, `training_curves.csv`, `training_trend.csv`,
`daily.parquet`, `holdings.parquet`, `summary.csv`, `tests.csv`, `years.csv`, `weeks.csv`, `decay.csv`,
`regimes.csv`, `weights_S.csv`, `log.txt` (tempi, md5, HEAD, versioni). Un file oltre 50 MB resta fuori dal commit
e lo si dice.

**Cache.** I modelli e i risultati delle fasi stanno in `%TEMP%\exp49_cache`, fuori dal repo, e non si committano.
La cache di exp46 si legge e non si scrive.
