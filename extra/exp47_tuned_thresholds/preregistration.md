# exp47 (extra, dopo la tesi): le soglie della regola della Parte I tarate in validazione, e i giorni a mercato chiuso — preregistrazione

Scritta il 2026-11-20 (Europe/Rome), dopo il passo 0 e prima di calcolare qualunque risultato sul pannello senza giorni
chiusi o con regole diverse da quella della tesi sui dati veri. Committata da sola. È un'analisi separata dalla tesi
(tag `consegna-17-11`) e non cambia nessun suo risultato, file o macro. Da questo commit il disegno non cambia; se
qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede.

## 1. Stato al passo 0

`exp47_tuned_thresholds.py --check`, un solo tentativo, 7,9 minuti, tutti i controlli superati (`results/log.txt`,
`results/check_step0.csv`).

- **Ambiente.** HEAD `2def51c3fe7f4f417fde4a29bca1d984dd89c7d3`; il tag `consegna-17-11` esiste
  (`b0c1c051607c853e9b70dbb48fd61c7bf5bd5a36`). Python 3.12.9, numpy 2.0.1, pandas 2.2.3, scipy 1.15.3, thread BLAS
  predefiniti, 5 processi (uno per universo). md5 di `data/prices.pkl` `2fb87fd16ef464d635b294966ded15e4`, di
  `results/exp04_walkforward.csv` `deb4be8135495d77fa5ed9c24a9b4046`. `estimation.test_convention` e
  `backtest.self_test` superati, come all'inizio di exp04.
- **Riproduzione** (`results/check_repro.csv`, `results/check_table41.csv`).
  - exp04 rieseguito con le sue funzioni (`exp04.trade`, `selection.enumerate_subsets`, `selection.nu_weights`, lo
    stesso flusso di `cfg.WF_SEED`) e confrontato riga per riga, con `compare_exp04` di exp44: 20.705 righe, stessi
    supporti, 18 colonne su 18 entro 1e-10 in relativo, NaN negli stessi posti. Lo scarto relativo massimo è 4,4e-11
    su `oos_half_life`; in assoluto 2,0e-6 su half-life di migliaia di giorni.
  - La Tabella 4.1 e i numeri sotto di essa tornano alle cifre stampate, 22 su 22:
    - Sharpe 1,81 / −0,21 / 1,35 / −0,13;
    - half-life 1,6 / 16,9 / 4,7 / 17,2;
    - 46% dei passi;
    - Sharpe sull'intero periodo −0,14 in mediana, −0,78 / −0,14 / −0,39 / +0,25 / +0,14 per universo;
    - percentili 0 / 54 / 5 / 98 / 93, con mediana 54;
    - 0,89 titoli in comune in media.
  - **Definizione delle strategie a supporto casuale**, verificata nel codice di exp04: la strategia j concatena, passo
    dopo passo, il j-esimo supporto casuale (`oos_rand[u, j − 1, giorni del passo]`). Il percentile è
    `diagnostics.percentile_of`, cioè la quota delle 100 strategie con Sharpe strettamente sotto quello della ν minima.
- **Regola con parametri** (`rule47.py`). Lo z-score è `backtest.zscore`; la macchina a stati e la contabilità sono
  scritte qui.
  - **Con (20; 2,0; 4) contro `src/backtest.py`.** Su tutte le righe di exp04, in campione e fuori (41.410
    backtest), lo scarto massimo sul P&L giornaliero è 4,6e-13 dollari e quello sul netto è 0, con registri dei trade
    identici.
  - **La macchina del passo 2** (`lib47.grid_worker`), lanciata senza giorni chiusi e con la sola regola della tesi,
    ridà i numeri di exp04 entro 1,3e-15: per passo, sull'intero periodo e nelle colonne della Tabella 4.1.
  - **Le 24 regole contro `backtest.run`** con gli stessi parametri (`z_lookback`, `z_entry`, `z_stop`, con
    `z_stop = inf` per "nessuno"). Su 60 finestre simulate (random walk e panieri AR(1)), con 11.470 giri: scarto
    massimo 5,7e-14 e registri identici.
  - **Prova del futuro**, per le 24 regole su 20 finestre simulate: troncando i prezzi dopo il giorno t (ogni 7
    giorni), il segnale fino a t e le posizioni e il P&L fino a t − 1 non cambiano (8.160 confronti). Il giorno t è la
    liquidazione forzata della finestra troncata.
  - Le 23 regole diverse da quella della tesi sono state provate **solo su dati simulati**.
- **Inizializzazione nella prova.**
  - exp04 passa a `trade` l'intera finestra di stima, e `backtest.run` antepone le ultime `Z_LOOKBACK` righe: lo
    z-score dei primi giorni di prova usa la coda della finestra di stima. Non c'è riscaldamento dentro la prova, quindi
    si va avanti.
  - Controllo numerico: `backtest.run` dà lo stesso risultato con l'intera finestra di stima e con le sue ultime 20
    righe, fallisce con 19, e lo z del primo giorno di prova è definito. `rule47` fa lo stesso con L = 10, 20, 60:
    con L = 60 usa gli ultimi 60 giorni della stima.
  - In campione (solo per la Tabella 4.1) la regola della tesi si riscalda sui primi 20 giorni della finestra di stima,
    come in exp04.
- **Giorni chiusi** (`results/check_closed_steps.csv`, `check_closed_exec.csv`, `check_closed_scripts.csv`).
  - `trading_panel` di exp32 trova **193 giorni chiusi**.
  - **exp04 li usa.** 187 dei 193 cadono in almeno una finestra di stima (da 7 a 11 per passo, 8,9 in media); 185
    cadono nelle finestre di prova (da 3 a 8 per passo, 4,5 in media; ogni giorno di prova è in una finestra sola).
  - **Esecuzioni di exp04 in un giorno chiuso**, cioè al prezzo del giorno del segnale: 19.982 su 716.512 (2,8%).

    | | ν minima | casuali |
    |---|---|---|
    | fuori campione | 64 su 2.396 (2,7%) | 6.677 su 233.282 (2,9%) |
    | in campione | 136 su 5.080 (2,7%) | 13.105 su 475.754 (2,8%) |

    Per tipo, fuori campione:
    - ν minima: aperture 37 su 1.198, uscite a z = 0 26 su 962, stop 1 su 124;
    - casuali: aperture 3.449 su 116.641, uscite 2.901 su 93.203, stop 327 su 12.457.

    Nessuna delle chiusure finali di fine finestra cade in un giorno chiuso.
  - **Script delle Parti I e II che leggono il pannello** (`load_prices`, `PRICES_PKL`) **senza togliere i giorni
    chiusi:**
    - exp00, exp01, exp03, exp04, exp06, exp07, exp08, exp15, exp20, exp22, exp24, exp25, exp28, exp29, exp30;
    - `check_2026_11_12_dividends.py`.

    Nessuno script fino a exp31 li toglie. La tabella segna anche gli script che leggono file prodotti da questi
    (exp09, exp10, exp13, exp19, exp21, exp27, `check_2026_11_12_wf_table.py`). Per quelli che ne caricano solo le
    funzioni (exp11, exp12, exp14, exp16, exp23, exp26, `check_leakage_exp08.py`) la lettura del testo non basta a
    dirlo; non sono stati rieseguiti.
- **Pannello pulito.** Stessi universi, passi e date di inizio e fine della tesi; da ogni finestra si tolgono solo i
  giorni chiusi:
  - finestre di stima da 239 a 243 giorni (241,1 in media);
  - finestre di prova da 117 a 122 giorni (120,5 in media).

  La finestra della media mobile conta giorni di borsa.
- **Divisione** (`results/check_split.csv`). Validazione = i passi la cui finestra di prova finisce entro il
  31/12/2013; test = gli altri.

  | parte | passi | finestre di prova | giorni (tesi) | giorni (pulito) |
  |---|---|---|---|---|
  | validazione | 1–16 | 2005-12-19 … 2013-08-16 | 2.000 | 1.928 |
  | test | 17–41 | 2013-08-19 … 2025-08-08 | 3.125 | 3.012 |
- **La differenza minima che il test può vedere** (`results/check_mindiff.csv`). Calcolata solo per i supporti casuali,
  sul pannello e con la regola della tesi, quindi su numeri già pubblicati; niente della ν minima sul test. T_j è la
  media sui 5 universi dello Sharpe netto della strategia casuale j sui giorni del test:
  - mediana −0,21;
  - 2,5° percentile −0,39, 97,5° percentile −0,02;
  - il secondo T_j più alto è −0,014, il più alto −0,005.

  Con la p della sezione 5, p < 0,05 richiede che al massimo uno dei T_j sia ≥ T: con uno, p = 2 · 2/101 = 0,040; con
  due, 0,059. La soglia esatta è quindi il secondo T_j più alto, circa −0,01, un po' sopra il 97,5° percentile.
  **Con 5 universi e 100 strategie casuali, il test vede solo uno Sharpe medio sopra circa −0,02** (−0,01 con la p
  esatta). Tutte le 100 strategie casuali hanno Sharpe medio negativo sul test, quindi un T sopra la soglia può essere
  ancora ≤ 0: è il caso "batte il caso ma non si negozia" della regola di lettura.
- **Tempi.**
  - Enumerazione: 7,1 minuti con 5 processi, 10,3 s per finestra.
  - Trading della tesi: 0,4 minuti.
  - Griglia: 0,8 s per passo per le 24 regole × 101 panieri.
  - Totale previsto del passo 2: **0,29 ore**, sotto il limite di 2.
- **Nessun risultato sul pannello pulito né delle nuove regole sui dati veri è noto.** Del pannello pulito si sono
  contati solo i giorni delle finestre.

## 2. Domande

1. **Giorni chiusi** (descrittiva): senza i giorni a mercato chiuso, i numeri della Tabella 4.1 cambiano?
2. **Principale:** con le soglie della regola tarate in validazione, il paniere a ν minima fuori campione batte i
   supporti casuali e guadagna al netto?

## 3. Configurazioni

**Pannello pulito.** Stessi 5 universi e 41 passi. Da ogni finestra di stima (250 righe prima di t) e di prova (125
righe da t) si tolgono i giorni chiusi di `trading_panel`. Il resto:
- VAR(1), Γ₀ e l'enumerazione dei 142.506 supporti si rifanno sulla finestra di stima pulita;
- **il paniere a ν minima** è il minimo di quella finestra, con il suo autovettore;
- **i 100 supporti casuali sono quelli della tesi**, estratti dal flusso di exp04 sul pannello della tesi (stessi
  semi), con i pesi ricalcolati sulla finestra pulita (`selection.nu_weights`, M dell'intero universo);
- se un supporto casuale della tesi non ha pesi sulla finestra pulita (problema agli autovalori fallito o NaN), la sua
  strategia è esclusa e il numero si riporta;
- il log riporta anche se i supporti validi sono gli stessi nei due pannelli: in quel caso estrarli di nuovo sul
  pannello pulito darebbe gli stessi supporti.

**24 regole** (`rule47.run_rule`):
- L ∈ {10, 20, 60} giorni di borsa;
- e ∈ {1,0; 1,5; 2,0; 2,5};
- s ∈ {4, nessuno}.

Con s = 4: entrata se e < |z| ≤ 4, stop se |z| > 4, e niente rientro nella stessa posizione finché |z| non torna sotto
e. Senza stop: entrata se |z| > e. L'uscita è sempre a z = 0. La regola della tesi è (20; 2,0; 4).

Il resto come nella tesi:
- esecuzione alla chiusura del giorno dopo il segnale;
- capitale 10.000 dollari, riscalato a ogni apertura;
- 5 punti base per lato più 1 dollaro per gamba;
- chiusura all'ultimo giorno della finestra;
- z dei primi giorni di prova dalle ultime L righe della finestra di stima pulita.

**Sharpe** come in exp04: media / deviazione standard (ddof 1) dei profitti netti giornalieri, giorni senza posizione
compresi, × √252; NaN se la serie è costante.

## 4. Scelta della regola in validazione

- **Sharpe di validazione** di una strategia in un universo: lo Sharpe dei suoi profitti netti giornalieri sui passi di
  validazione (1–16) concatenati, cioè 1.928 giorni sul pannello pulito.
- **Regola della ν minima:** la regola con la media sui 5 universi dello Sharpe di validazione più alta. A parità si
  prende la regola della tesi, se è fra quelle pari; altrimenti la prima nell'ordine (L, e, s) crescente, con
  "nessuno" dopo 4.
- **Regola dei casuali** (descrittiva): la regola con la media sui 5 universi della mediana, fra le 100 strategie,
  dello Sharpe di validazione più alta, con la stessa regola per le parità.

## 5. Test principale (uno solo)

- La regola scelta per la ν minima, congelata, si applica alla ν minima e alle 100 strategie casuali sui passi del
  test (17–41, 3.012 giorni).
- **T** = media sui 5 universi dello Sharpe netto della ν minima sui giorni del test concatenati. **T_j** = la stessa
  media per la strategia casuale j (il j-esimo supporto casuale in ogni universo).
- p_alto = (1 + #{j : T_j ≥ T}) / 101; p_basso = (1 + #{j : T_j ≤ T}) / 101; **p = min(1, 2 · min(p_alto, p_basso))**.
- Se qualche T_j non è definito, si esclude e il 101 diventa (numero di T_j definiti + 1); il numero si riporta.
- **Successo:** T sopra la mediana dei T_j, p < 0,05 **e** T > 0.
- **Percentile** della ν minima: quota dei T_j strettamente sotto T.
- Differenza minima visibile (sezione 1): con 5 universi e 100 strategie casuali, il test vede solo uno Sharpe medio
  sopra circa −0,02.

## 6. Misure descrittive (nessun test)

- **Giorni chiusi, Tabella 4.1.** La tabella e i numeri sotto di essa (46%, −0,14, Sharpe e percentili per universo,
  0,89) con la regola della tesi, sul pannello della tesi (ricalcolata) e su quello pulito, affiancati. Le definizioni
  sono quelle di exp04:
  - mediane su universi × passi;
  - casuali su tutte le righe;
  - quota dei passi con lo Sharpe del passo della ν minima sopra la mediana dei casuali;
  - intero periodo = tutte le finestre di prova concatenate;
  - in campione dopo i 20 giorni di riscaldamento.

  La half-life fuori campione non dipende dalla regola e si riporta una volta, nella colonna del pannello pulito.
- **Giorni chiusi, esecuzioni.** Le tabelle del passo 0 si rifanno e vanno in `closed_days.csv`.
- **Griglia di validazione:** le 24 regole, con lo Sharpe di validazione della ν minima per universo e in media, e
  la mediana dei casuali per universo e la media delle mediane.
- **Sul test**, ciascuno con T, mediana dei T_j, percentile e p calcolati come nel test principale ma solo
  descrittivi:
  - la regola della tesi sul pannello pulito (effetto della sola taratura);
  - la regola scelta sui casuali;
  - **la migliore a posteriori sul test**, dichiarata non negoziabile perché guarda il test, in due versioni: per la ν
    minima (la regola con il T più alto, con il percentile della ν minima con quella regola) e per la mediana dei
    casuali (la regola con la mediana dei T_j più alta). Dicono fin dove potrebbe arrivare la taratura nel caso più
    favorevole.
- **Per universo:** lo Sharpe del test della ν minima e il suo percentile fra le 100 strategie dello stesso universo,
  per ogni regola riportata.
- **Per passo** (passi del test):
  - la quota delle coppie (universo, passo) in cui lo Sharpe del passo della ν minima supera la mediana dei casuali
    (un NaN non supera), come il 46% della tesi;
  - il test di Wilcoxon a due code (`scipy.stats.wilcoxon`, impostazioni predefinite) sulle 25 differenze per passo:
    rendimento netto della ν minima meno la mediana dei casuali, mediate sui 5 universi, come in exp44.
- **Costi:** 0 e 2 punti base per lato, senza il dollaro fisso, con la regola scelta.
- **Esecuzione alla chiusura del segnale**, senza ritardo, con la regola scelta.
- **Giri e tempo in posizione**, per ogni regola riportata:
  - numero di giri sul test (media sui 5 universi; per i casuali la mediana sulle 100 strategie, poi la media sugli
    universi);
  - durata media di una posizione = giorni in posizione / giri;
  - quota dei giorni del test in posizione.
- **Deflated Sharpe Ratio** della ν minima sul test, con `deflated_sharpe` di exp32.
  - Il prompt non fissa la serie. Si usa il **libro dei 5 universi**: la somma dei loro profitti netti giornalieri
    della ν minima. Il suo Sharpe giornaliero sui giorni del test, con la regola scelta, è quello da sgonfiare.
  - Le prove sono le 24 regole; la varianza è quella dei loro Sharpe di validazione dello stesso libro (giornalieri,
    passi 1–16).
  - T è il numero dei giorni del test; asimmetria e curtosi (non in eccesso) sono quelle del libro sul test.
  - Si riportano il DSR, lo Sharpe annualizzato del libro e sr0 annualizzato.

## 7. Previsioni (dichiarate da Fede prima dei risultati)

1. exp04 usa i giorni chiusi: 85%. *Già noto al passo 0: li usa.*
2. Sul pannello pulito, con la regola della tesi, la mediana fuori campione dello Sharpe della ν minima resta fra
   −0,26 e −0,16 e il suo percentile mediano (intero periodo, mediana sugli universi) fra 30 e 70: 80%.
3. La regola scelta in validazione per la ν minima è diversa da quella della tesi: 75%.
4. Test: T fra −0,5 e +0,1: 75%.
5. Successo del test principale: 5%.

## 8. Regola di lettura

- **Successo:** con soglie tarate in validazione il paniere a ν minima batte il caso e guadagna al netto.
- **T sopra la mediana con p < 0,05 ma T ≤ 0:** batte il caso ma non si negozia.
- **Altrimenti:** anche con soglie tarate il paniere a ν minima non si distingue dal caso fuori campione.

## 9. Regole di stop

- Al passo 2 la riproduzione di exp04 si rifà. Se non torna, o se `rule47` differisce da `backtest.run`, il programma
  si ferma.
- `--run` si ferma se questo file non è committato o è cambiato dopo il commit.
- Se il passo 2 supera il doppio della stima (0,6 ore), ci si ferma e si chiede.
- Dopo i risultati non si aggiungono configurazioni.

## 10. Esecuzione e file

Dalla radice del repo, con `python -I -B` e i thread BLAS predefiniti:
- `extra/exp47_tuned_thresholds/exp47_tuned_thresholds.py --run`, in background.

Il programma rifà l'enumerazione e il trading della tesi (per la colonna della tesi e per le esecuzioni nei giorni
chiusi), poi l'enumerazione sulle finestre pulite, la griglia delle 24 regole, la scelta, il test e le varianti della
regola scelta.

In `results/`:
- `closed_days.csv`, `table41_clean.csv`, `validation_grid.csv`;
- `steps.csv`: una riga per universo, passo e regola riportata (scelta per la ν minima, tesi, scelta per i casuali,
  migliore a posteriori per la ν minima e per i casuali), con netto, Sharpe, giri, stop e giorni in posizione della ν
  minima e la mediana dei casuali;
- `strategies_test.csv`: lo Sharpe sul test e in validazione di ogni strategia, per universo e regola riportata;
- `summary.csv`, `tests.csv` (test principale, descrittive, previsioni);
- `log.txt`: tempi, md5 dei file letti, hash di HEAD, versioni.
