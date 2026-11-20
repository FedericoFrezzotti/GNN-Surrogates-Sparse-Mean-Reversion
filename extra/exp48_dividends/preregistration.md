# exp48 (extra, dopo la tesi): la Parte III con i dividendi — preregistrazione

Scritta il 2026-11-20 (Europe/Rome), dopo il passo 0 e prima di calcolare qualunque rendimento di strategia con i
dividendi. Committata da sola. È un'analisi separata dalla tesi (tag `consegna-17-11`) e non cambia nessun suo
risultato, file o macro. Da questo commit il disegno non cambia; se qualcosa non si può fare come scritto, ci si ferma
e si chiede a Fede.

## 1. Stato al passo 0

`exp48_dividends.py --check`, 8,4 minuti, tutti i controlli superati (`results/log.txt`, `results/check_step0.csv`,
`results/check_files.csv`, `results/check_dividends_*.csv`).

- **Ambiente.** HEAD `2118ec2ebe9ae41383ebdbd819620fc54e7e5609`; il tag `consegna-17-11` esiste
  (`b0c1c051607c853e9b70dbb48fd61c7bf5bd5a36`). Python 3.12.9, numpy 2.0.1, pandas 2.2.3, torch 2.5.1+cpu, thread BLAS
  predefiniti. md5 di tutti i file letti in `results/check_files.csv`; tra questi `data/prices.pkl`
  `2fb87fd16ef464d635b294966ded15e4`, `results/exp34_weights.npz` `0e19ca84861d14f91161240bafeb6062`,
  `results/exp34_daily.parquet` `0ffd1948f079aab88cf511b32daa58da`, Yahoo `6c8fe42cad550ba3f37ab147eb415fa7` (come nel
  prompt), `data_check.csv` di exp42 `eb589f489878f1b50c577797ef01dc07`.
- **0.1 File.**
  - `exp34_weights.npz`:
    - `days`, `dates` (2.237);
    - `hat_days` (3.973);
    - `cnncost_lambda` = 0,2;
    - `cnncost_seed1..3` e `cnn_seed1..3`, (2.237 × 345), cioè i pesi negoziati delle decisioni del test (quelli
      della CNN con costi già lisciati);
    - `cnncost_hat_seed1..3`, (3.973 × 345), i pesi non lisciati dal 2010.
  - `exp34_daily.parquet`: 40.230 righe (date, configurazione, tempistica, seme, `gross`, `turnover`, `short`), solo
    (a) e (b).
  - **Parametri delle reti: non ci sono.** Nessun file `.pt`, `.pth`, `.ckpt`, `.safetensors` o `state_dict` nel
    repo, e né exp33 né exp34 contengono `torch.save`, `state_dict` o `pickle.dump`. exp34 creava una cartella
    temporanea per gli array dei processi e la cancellava; ne è rimasta una vuota, `%TEMP%\exp34_ynzdizhg`. Le cartelle
    di cache in `results/` sono di exp24, exp27 e da exp38 a exp41.
  - **Il livello C non si fa.**
- **0.2 Riproduzione.** exp34 ricostruito con `rebuild` di exp42 (residui, ingressi, regole con le bande, reti dal
  npz) e confrontato con `check_exp34` di exp42:
  - le 18 serie × 3 colonne (`gross`, `turnover`, `short`) contro `exp34_daily.parquet`: scarto massimo 0;
  - bande k = 1 (rev20), 10 (rev5), 20 (OU) e λ = 0,2, come in `exp34_bands.csv`, con scarto degli Sharpe di scelta
    6,3e-17;
  - Sharpe di (a) e (b) contro `exp34_summary.csv` (lordo, netto 2 bp, 2 bp + short): 4,4e-16;
  - Ledoit–Wolf contro `exp34_rules.csv`, scarto 6,9e-17:
    - media dei semi: +0,2136, p 0,4382;
    - semi: +0,1745 (p 0,5322), +0,0746 (p 0,8113), +0,3053 (p 0,2591).

  Tempistica (c): i rendimenti apertura-apertura vengono da `data_check` di exp42 (`write=False`), con 335 titoli
  accettati, gli stessi di `data_check.csv`. Contro i risultati di exp42:
  - `daily.parquet`: scarto 0;
  - `summary.csv`: 4,4e-16;
  - `tests.csv` (Ledoit–Wolf (c) contro rev5 e rev20, (a) e (b) contro rev20): 6,9e-17.
- **0.3 Il pannello non ha i dividendi.** Sui 19.780 giorni di stacco con δ > 0,2% (titoli accettati, 2005–2025;
  δ medio 0,689%, mediano 0,589%):

  | | media | mediana |
  |---|---|---|
  | R_pannello − R_Close | +1,8e-4 | −5e-16 |
  | R_pannello − R_AdjClose | −0,673% | −0,589% |

  Il 99,5% dei giorni è entro 1e-3 da `Close`, lo 0,05% entro 1e-3 da `Adj Close`. Il pannello segue `Close`, cioè
  non ha i dividendi, e si va avanti. La media di R_pannello − R_Close sopra lo zero viene dagli straordinari già
  rettificati da Bloomberg (sezione 2).
  - Controllo del 12/11 (`results/check_2026-11-12_dividends.csv`): sui 7 titoli (XOM, CVX, VZ, KO, SO, O, JNJ) il
    verdetto è sempre "Close (no dividends)", con |r_file − r_Close| mediano sugli stacchi ≤ 5,3e-7 e |r_file − r_Adj|
    ≥ 0,0042.
  - Per periodo:
    - 2005–2016: 12.222 stacchi, 12.120 entro 1e-3 da `Close`, 31 più vicini ad `Adj Close`;
    - 2017–2025: 9.997 stacchi, tutti entro 1e-3 da `Close`.
- **0.4 I dividendi sono plausibili** (titoli accettati, 2017-01-03 … 2025-11-20, cioè 8,88 anni):
  - **Chi paga:** 295 titoli su 335; senza dividendi 40 (11,9%).
  - **Stacchi per titolo e anno, fra chi paga:** mediana 3,94, media 3,82, mediana 4 negli anni interi 2017–2024. Per
    anno fra 3,70 e 3,88 per chi paga; 3,42 nel 2025, che si ferma al 20/11.
  - **Rendimento da dividendo annuo** (somma dei δ / anni):
    - fra tutti gli accettati: mediana 1,91%, quartili 0,91% e 3,00%, massimo 7,21% (T);
    - fra chi paga: mediana 2,18%.

    La mediana sta in [0,5%; 3,5%].
  - **Rumore di |g − 1| fuori dagli stacchi** (2005–2025): 99,99° percentile 1,2e-6, massimo 9,6e-5. Fra 1e-5 e 3e-5
    non c'è nessun giorno. Fra 3e-5 e 1e-4 ci sono 26 giorni, che restano sotto la soglia e valgono 0. La soglia di
    1 punto base resta, perché il rumore è almeno 80 volte più piccolo.
  - **Anomalie** (δ ≤ −1e-4): 0.
  - **Straordinari** (δ > 0,10): 14, di cui 1 nel 2017–2025 (sezione 2).
  - **Giorno di Yahoo non nel pannello:** il 21/11/2025, dopo l'ultimo giorno del pannello. I suoi 6 dividendi (AMGN,
    CMI, MCO, NEE, RTX, SNA) cadono fuori dal campione; nessun dividendo è stato spostato.
  - **Titoli senza δ:** i 10 non accettati da exp42 (9 assenti da Yahoo più TPL) hanno δ = 0.
- **0.5 La pipeline con δ = 0.** `lib48.positions(pc, X)` rifà, con i rendimenti in eccesso X passati come argomento,
  quello che `rebuild` di exp42 (cioè `analyze` di exp34) fa leggendo i dati:
  - residui (`residual_pass`) e ingressi (`signal_inputs`);
  - pesi delle tre regole (`reversal_weights`, `ou_weights`) e dei titoli (`stock_weights`);
  - bande scelte sul 2010–2016 con `series`, `banded` e `net`;
  - reti dal npz, con λ riscelto su X.

  Con X = (R + 0) − rf:
  - X è identico bit per bit a quello di exp34;
  - i residui (md5 di Q, B, ε) sono identici a quelli di `rebuild` di exp42;
  - `check_exp34` di exp42 passa sulla nuova pipeline;
  - posizioni, serie (a), (b) e (c) e contributo dei dividendi hanno scarto 0.

  Prova a vuoto di tutto il passo 2 con δ = 0 ovunque (nello scratchpad, nessun rendimento con dividendi), 8,2
  minuti: livello A e livello B ridanno exp34 ed exp42 con scarto 0 su ogni Sharpe, e nessuna posizione delle regole
  cambia.
- **0.6 Potenza.** Dal test di exp34 ricostruito al punto 0.2 (CNN con costi, media dei semi, contro rev20, netto
  2 bp, (a)):
  - differenza +0,214, errore standard 0,276, p 0,438;
  - la differenza che dà p = 0,05 è ±0,540: per un successo la differenza deve salire di +0,326, oppure scendere di
    −0,754 per un successo nel verso opposto.
- **0.7 Tempi.** `rebuild` 3,9 min, `positions` 3,7 min, tempistica (c) 0,6 min, dividendi 0,1 min. Il passo 2 è
  stimato in 0,17 h (limite 2 h); la prova a vuoto ha impiegato 8,2 min.

## 2. La regola dei dividendi (deviazione dal prompt, decisa da Fede dopo il passo 0)

Per ogni titolo accettato j e giorno t, sui giorni consecutivi di Yahoo del titolo:
- g = (AdjClose_t / AdjClose_{t−1}) / (Close_t / Close_{t−1});
- δ = 1 − 1/g.

Si applicano queste regole:
- |δ| < 1e-4 vale 0;
- δ ≤ −1e-4 è un'anomalia e vale 0 (nessuna trovata);
- un giorno di Yahoo che non è nel pannello passa il suo δ al giorno di pannello successivo, oppure fuori campione se
  non ce n'è uno;
- i titoli non accettati hanno δ = 0.

Il prompt diceva "δ > 0,10: dividendo straordinario, si elenca e si tiene". Al passo 0 è risultato che quasi tutti gli
straordinari prima del 2017 sono scorpori o distribuzioni in azioni che il pannello di Bloomberg contiene già, oppure
dati incoerenti di Yahoo. Tenerli conterebbe due volte la distribuzione. Fede ha scelto la **regola corretta**:

1. **Distribuzione già nel pannello.** Uno stacco vale 0 se nel giorno di stacco il rendimento del pannello è più
   vicino a quello di `Adj Close` che a quello di `Close`.
2. **Straordinari.** Uno straordinario (δ > 0,10) si tiene solo se il pannello mostra il calo, cioè
   R_pannello ≤ −δ/2.

Effetto della regola:
- **Sul totale:** toglie 32 stacchi su 22.219, tutti prima del 2017. La somma dei δ del 2005–2016 passa da 79,13 a
  75,51; 12 dei 32 cadono nel periodo di scelta delle bande (2010-02-09 … 2016-12-30).
- **Sugli straordinari:** ne toglie 11 su 14.
- **Sugli stacchi piccoli:** ne toglie 21, nei quali il pannello segue già `Adj Close`. Per esempio A 2006 (scorporo
  di Verigy, 5,8%), COR 2007 (3,0%), UDR 2008 (dividendo in azioni, 8,9%).
- **Sul 2017–2025:** non toglie niente (9.997 stacchi su 9.997, somma dei δ 60,13 con l'una e l'altra regola). Livello
  A, test principale e rendimenti da dividendo del test sono quindi gli stessi della regola letterale. Cambia solo il
  livello B, attraverso le bande scelte sul 2010–2016 e le finestre dei residui.

| data di stacco | titolo | δ | pannello | Yahoo Close | Yahoo Adj Close | regola corretta |
|---|---|---|---|---|---|---|
| 2007-04-02 | MO | 0,250 | [Bloomberg, not redistributed] | −22,31% | +3,52% | 0 (già nel pannello) |
| 2007-07-02 | JCI | 0,152 | [Bloomberg, not redistributed] | −60,52% | −53,45% | 0 (già nel pannello) |
| 2007-07-02 | MS | 0,170 | [Bloomberg, not redistributed] | −14,96% | +2,44% | 0 (già nel pannello) |
| 2008-03-31 | MO | 0,692 | [Bloomberg, not redistributed] | −69,93% | −2,50% | 0 (già nel pannello) |
| 2008-07-03 | FIS | 0,443 | [Bloomberg, not redistributed] | −45,93% | −2,94% | 0 (già nel pannello) |
| 2009-09-01 | CAH | 0,282 | [Bloomberg, not redistributed] | −27,39% | +1,13% | 0 (già nel pannello) |
| 2010-07-20 | WY | 0,632 | [Bloomberg, not redistributed] | −61,89% | +3,44% | 0 (già nel pannello) |
| 2011-01-20 | AIG | 0,171 | [Bloomberg, not redistributed] | −15,37% | +2,03% | 0 (già nel pannello) |
| 2012-10-18 | IRM | 0,108 | [Bloomberg, not redistributed] | −10,37% | +0,48% | 0 (già nel pannello) |
| 2014-11-26 | KLAC | 0,196 | [Bloomberg, not redistributed] | −20,02% | −0,52% | si tiene |
| 2016-03-04 | GEN | 0,195 | [Bloomberg, not redistributed] | −19,01% | +0,61% | si tiene |
| 2016-07-05 | DHR | 0,357 | [Bloomberg, not redistributed] | +3,64% | +61,22% | 0 (nessun calo: Yahoo incoerente) |
| 2016-10-31 | JCI | 0,107 | [Bloomberg, not redistributed] | −7,86% | +3,23% | 0 (già nel pannello) |
| 2020-02-03 | GEN | 0,422 | [Bloomberg, not redistributed] | −39,66% | +4,45% | si tiene |

## 3. Domanda

Contando i dividendi, il confronto della Parte III sul 2017–2025 fra la rete con i costi e le regole semplici
cambia?

## 4. Livello A (principale): stesse posizioni, rendimenti totali

- **Configurazioni e posizioni.** Le 5 configurazioni di exp34 hanno le stesse posizioni di exp34, ricostruite e
  controllate di nuovo all'inizio del passo 2:
  - CNN con costi: i pesi negoziati del npz, lisciati con λ = 0,2;
  - CNN senza costi: i pesi del npz;
  - rev20 con k = 1, rev5 con k = 10, OU con k = 20.
- **Test e tempistiche.** Il test va dal 2017-01-03 al 2025-11-20 (2.235 giorni), nelle tempistiche (a), (b) e (c).
- **Unica differenza: R_tot = R + δ al posto di R**, con il tasso privo di rischio tolto dopo, come in exp34:
  X_tot = (R + δ) − rf.
  - (a): il rendimento del giorno d include δ_d.
  - (b): il rendimento del giorno d+1 include δ_{d+1}.
  - (c): al rendimento apertura-apertura di exp42 del giorno d+1 si aggiunge δ_{d+1}. Per i titoli senza apertura
    exp42 usa il rendimento di (b); per i non accettati δ = 0.
- **Misure** (`EXP33.perf`: μ = 252 · media, σ = √252 · deviazione standard di popolazione, Sharpe = μ/σ; reti come
  media dei 3 semi delle statistiche per seme, e per seme):
  - Sharpe lordo (0 bp), netto a 2 bp per lato, netto a 2 bp + short (1 bp al giorno su ‖min(H, 0)‖₁, il costo degli
    short di exp34), netto a 5 bp;
  - μ e σ, lordi e netti a 2 bp; turnover; lato corto.

  Il prestito titoli e i costi sono quelli di exp34; i dividendi sui corti si pagano, perché H < 0.
- **Contributo dei dividendi**, per configurazione e tempistica:
  - Σ_i H_i δ_i giorno per giorno, in rendimento annuo (252 · media);
  - in punti di Sharpe: Sharpe del livello A meno Sharpe di exp34 (o di exp42 per (c)), netto a 2 bp;
  - separato per lato lungo (H > 0) e corto (H < 0), con il rendimento da dividendo di ciascun lato per unità di
    esposizione lorda (252 · media di Σ H⁺δ / media di Σ H⁺, e lo stesso per il lato corto).

  In (c) il contributo è quello di (b): stesse posizioni, stesso δ_{d+1}.
- **Accanto, le righe di riferimento** riprodotte: exp34 per (a) e (b), exp42 per (c).

## 5. Test principale (uno solo)

- **Test:** Ledoit–Wolf (`lw_sharpe_test` di exp32, come in exp34) fra la CNN con costi (media dei rendimenti
  giornalieri netti dei 3 semi) e rev20, netto a 2 bp, tempistica (a), livello A. α = 0,05, a due code.
- **Statistica:** la differenza annualizzata degli Sharpe.
- **Differenza minima visibile** (punto 0.6): ±0,540, contro +0,214 in exp34.
- **Successo** (la conclusione della tesi cambia): p < 0,05. Altrimenti il confronto resta non significativo come
  nella tesi, e si riporta di quanto si è mossa la differenza (livello A meno exp34).

## 6. Livello B (descrittivo): anche i segnali delle regole con i dividendi

- **Residui:** `residual_pass` su X_tot, con la stessa `Spec` di exp34 e le stesse date: 5 fattori PCA sulla
  correlazione degli ultimi 252 giorni, beta sugli ultimi 60, ingressi sugli ultimi 30.
- **Regole:** segnali di rev20, rev5 e OU sui residui nuovi.
- **Bande:** riscelte come in exp34, sui giorni di rendimento dal 2010-02-09 al 2016-12-30, tempistica (a), netto a
  2 bp, con X_tot; a parità vince la k più piccola.
- **Rendimenti:** totali in (a), (b) e (c), con le stesse misure del livello A.
- **Confronto con la CNN del livello A, dichiarato sfavorevole alla rete:** i suoi ingressi sono ancora senza
  dividendi. Ledoit–Wolf descrittivo della CNN con costi contro la regola migliore del livello B in ciascuna
  tempistica (la migliore per Sharpe netto a 2 bp sul test, come in exp34).
- **Il λ riscelto sui rendimenti totali** si scrive in `bands_B.csv` ma non si usa: la CNN resta quella del
  livello A.

## 7. Livello C

Non si fa: exp34 ha salvato i pesi negoziati, non i parametri delle reti (punto 0.1).

## 8. Altre misure descrittive (nessun test)

- **Ledoit–Wolf descrittivi:**
  - per seme;
  - (b) e (c) contro rev20 al livello A;
  - le stesse righe ricalcolate senza dividendi (exp34 ed exp42), per il confronto;
  - livello B (sezione 6).
- **Sharpe per anno**, lordo e netto a 2 bp: di tutte le configurazioni, livello A contro exp34/exp42 e livello B per
  le regole (`years.csv`).
- **Costi:** 0 e 5 bp per lato (`summary.csv`).
- **Gli stacchi nel libro**, per configurazione e per (a) e (b); (c) ha le posizioni di (b):
  - la quota dei giorni-titolo in posizione lunga (corta) il cui giorno di rendimento è uno stacco, per numero e per
    |H|;
  - la quota dell'esposizione lorda sui 10 titoli senza δ (non accettati).
- **Livello B, posizioni dopo gli stacchi.**
  - **Quali stacchi:** quelli del test con la regola corretta.
  - **Quali decisioni:** quelle dei giorni da e+1 a e+20, i cui ingressi contengono il residuo del giorno di stacco
    fra gli ultimi 20.
  - **Che cosa si conta:** le posizioni delle regole sul residuo del titolo (+1, −1 o 0, senza banda), dai residui
    senza dividendi contro quelli con, cioè quante cambiano verso, spariscono o compaiono.
  - **Confronto:** gli stessi tassi sugli altri giorni-titolo del test.

## 9. Previsioni (dichiarate da Fede prima dei risultati)

1. Il pannello non ha i dividendi (sui giorni di stacco segue `Close`): 95%.
   - Vale se, sui giorni con δ > 0,2%, |mediana(R_pannello − R_Close)| < 1e-4 e
     |mediana(R_pannello − R_Adj) + mediana δ| < 0,1 · mediana δ.
   - Già valutata al passo 0: vale.
2. Rendimento da dividendo annuo mediano fra i titoli accettati (compresi quelli che non pagano) fra l'1% e il 2,5%:
   80%.
   - Sul 2017–2025, regola corretta.
   - Già noto al passo 0: 1,91%.
3. Livello A: per ogni configurazione e tempistica (15 casi; reti come media dei semi) lo Sharpe netto a 2 bp cambia
   meno di 0,05 in valore assoluto rispetto a exp34/exp42: 70%.
4. Livello A: la differenza CNN con costi − rev20 in (a) cambia meno di 0,05: 75%.
   - La differenza è quella del test principale, cioè lo Sharpe della media dei semi meno quello di rev20.
   - Si riporta anche la variazione della differenza fra la media degli Sharpe dei semi e rev20.
5. Test principale: p > 0,05: 95%.
6. Livello B: rev20 in (a), netto a 2 bp, migliora rispetto al livello A: 65%; di più di 0,10: 20%.

## 10. Regola di lettura

- p < 0,05 e differenza positiva: con i dividendi la rete batte il reversal a 20 giorni in modo significativo.
- p < 0,05 e differenza negativa: lo batte il reversal.
- Altrimenti: il confronto resta non significativo come nella tesi; si riporta di quanto si muovono gli Sharpe e la
  differenza.

## 11. Regole di stop

- **Il passo 2 si ferma senza scrivere risultati se:**
  - `preregistration.md` non è committata o è cambiata dopo il commit;
  - il tag manca, oppure l'md5 di Yahoo è diverso;
  - la ricostruzione di exp34 (`check_exp34`) non torna;
  - le righe di riferimento (exp34 (a), (b) ed exp42 (c), Sharpe netto a 2 bp) differiscono dai loro file per più di
    1e-10;
  - il controllo dei dati di exp42 dà titoli accettati diversi.
- **Dopo i risultati** non si aggiungono configurazioni.

## 12. Esecuzione e file

Dalla radice del repo, in background:

```
python -I -B extra/exp48_dividends/exp48_dividends.py --run
```

In `results/`:
- `dividends_check.csv`: per titolo stacchi, rendimento annuo (con entrambe le regole), anomalie, straordinari,
  eventi tolti, accettato o no; più le righe dei controlli 0.3 e 0.4 e la lista degli straordinari;
- `summary.csv`:
  - livello (`baseline`, cioè exp34/exp42 riprodotti, `A`, `B`), configurazione, tempistica, seme (o `mean`);
  - Sharpe lordo, netto 2 bp, netto 2 bp + short, 0 e 5 bp, μ, σ, turnover, lato corto;
  - contributo e rendimenti da dividendo dei due lati;
  - differenze di Sharpe dalla riga di riferimento;
- `tests.csv`:
  - il test principale e i Ledoit–Wolf descrittivi;
  - le previsioni;
  - gli stacchi nel libro e l'esposizione senza δ;
  - le posizioni del livello B dopo gli stacchi;
  - le bande del livello B;
  - il livello C non fatto;
- `years.csv`, `daily.parquet` (serie giornaliere dei livelli A e B: lordo, turnover, lato corto, contributo dei
  dividendi), `bands_B.csv`, `log.txt`.

Poi si committano script, `README.md` e `results/` della sottocartella con il messaggio "exp48 (extra, post-thesis):
Part III with dividends (preregistered)". Nessun push.
