# exp44 (extra, dopo la tesi): il paniere a ν massima sul walk-forward, preregistrazione

Scritta il 2026-11-18 (Europe/Rome), dopo il passo 0 e prima di calcolare qualunque risultato del paniere a ν massima.
Committata da sola. È un'analisi separata dalla tesi (tag `consegna-17-11`): non cambia nessun suo risultato, file o
macro. Da questo commit il disegno non cambia; se qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede.

## Stato al momento della scrittura

- **Passo 0 eseguito** (`exp44_max_nu.py --check`, due tentativi, entrambi in `results/log.txt`). HEAD
  `b0c1c051607c853e9b70dbb48fd61c7bf5bd5a36`, uguale al tag `consegna-17-11`. Python 3.12.9, numpy 2.0.1, pandas
  2.2.3, scipy 1.15.3. md5 di `data/prices.pkl` `2fb87fd16ef464d635b294966ded15e4`, di
  `results/exp04_walkforward.csv` `deb4be8135495d77fa5ed9c24a9b4046`.
  - `estimation.test_convention` e `backtest.self_test` superati, come all'inizio di exp04.
  - **Controlli sugli autovalori** (`results/check_eigen.csv`), su tutti i 142.506 supporti della finestra del passo 1
    dell'universo 1:
    - il minimo di `nu_extremes` coincide con quello di `selection.enumerate_subsets` entro 6,7e-16 e con quello di
      `features.support_nu` entro 8,0e-15; stessi NaN (nessuno), stesso argmin; pesi uguali a meno del segno
      (1 − |cos| ≤ 4,4e-16);
    - il massimo coincide con un calcolo indipendente (riduzione di Cholesky in numpy) entro 2,7e-15;
    - i residui relativi dell'equazione agli autovalori sono ≤ 1,8e-15 per il massimo e ≤ 4,7e-14 per il minimo;
    - il quoziente di Rayleigh di 200 direzioni casuali su 2.000 supporti resta fra minimo e massimo.

    Sul VAR simulato con A nota di `test_convention` (seme 0, n = 4, 200.000 giorni), sull'intero universo e sui 4
    supporti di 3 titoli:
    - con A e Γ₀ veri il massimo coincide con quello vero entro 1e-10;
    - la varianza empirica della previsione dei pesi del massimo, divisa per la varianza del paniere, torna a ν
      massima entro il 2% (scarto relativo massimo 3e-6);
    - il massimo stimato con `fit_var1` e `covariance` torna a quello vero entro il 2% (scarto massimo 0,21%).
  - **Tempi** su un passo di un universo: 7,0 s per `enumerate_subsets`, 6,9 s per `nu_extremes`, 0,14 s per il
    trading. Il totale previsto per `--run` è di 0,17 ore con 5 processi e di 0,80 ore in un processo solo, sotto il
    limite di 2 ore.
  - **Riproduzione di exp04** (`results/check_repro.csv`): exp04 è stato rieseguito con le funzioni della tesi (solo
    ν minima e casuali, stesso flusso di `cfg.WF_SEED`) e confrontato riga per riga con
    `results/exp04_walkforward.csv`:
    - le 20.705 righe coincidono, con gli stessi supporti e gli stessi `oos_start`;
    - lo scarto massimo su ogni colonna numerica è ≤ 2,5e-16 in relativo, con i NaN negli stessi posti; in assoluto
      è ≤ 1,8e-15 ovunque tranne `oos_half_life` (1,8e-12, su half-life di migliaia di giorni);
    - la Tabella 4.1 torna alle cifre stampate: Sharpe 1,81 / −0,21 / 1,35 / −0,13, half-life 1,6 / 16,9 / 4,7 / 17,2;
    - tornano anche i numeri sotto di essa: 46% dei passi, Sharpe sull'intero periodo −0,14, 54° percentile (da 0 a
      98 fra gli universi), 0,83 titoli in comune attesi per due supporti casuali.
  - **Primo tentativo fallito** (19:18). Lo script fissava a 1 i thread BLAS (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
    `OPENBLAS_NUM_THREADS`), mentre exp04 aveva girato con quelli predefiniti.
    - Causa: con un thread `fit_var1` e `covariance` differiscono da exp04 di circa 1e-13, e le half-life con φ̂ vicino
      a 1 amplificano lo scarto (dHL/HL ≈ dφ̂² / (φ̂² |ln φ̂²|)). Sulla colonna `oos_half_life` lo scarto relativo era
      1,03e-9, sopra la soglia di 1e-10; tutte le altre colonne erano entro 6e-11.
    - Correzione: un controllo a parte su 609 righe ha dato con un thread uno scarto massimo di 1,1e-13 su ν; con i
      thread predefiniti 5,6e-17, con 431 righe identiche bit per bit. Lo script ora lascia i thread predefiniti.
      Il secondo tentativo (19:28) dà la riproduzione descritta sopra.
  - **L'unica riga non riprodotta.** La tesi dice che il paniere a ν minima di un passo ha «in media 0,97 titoli in
    comune» con quello del passo prima (Capitolo 3, paragrafo «The best portfolio changes at every step»).
    - Nei dati il valore è 0,89: la media di `common_prev` sulle 200 righe `best` di `results/exp04_walkforward.csv`
      fa 178 / 200. La rimessa in esecuzione dà lo stesso valore riga per riga (scarto 0).
    - Origine trovata: lo 0,97 non viene da nessuna macro né da nessun file dei risultati. È scritto a mano nel testo
      già nella versione del 12/11 (`manuscript/originali_2026-11-12/`) e nel commit `94c8f28` del 14/11.
    - La macro di exp04, `\numWfCommonAssets` = 1, è la mediana. La media dello stesso disegno (30 titoli, un anno di
      stima) calcolata da exp15 è `\numLongSpxthirtyOneyearCommonMean` = 0,89.
    - È un errore di trascrizione del testo della tesi, non del codice. Fede l'ha confermato prima di questo commit.
      Come riferimento per la ν minima si usa **0,89** (accanto agli 0,83 attesi per due supporti casuali). Il
      controllo non è stato rilanciato e `results/check_repro.csv` resta com'è, con quella riga a `False`.
- **Nessun risultato del paniere a ν massima è noto.** Nel passo 0 l'autovalore massimo è stato calcolato solo nei
  controlli: sulla finestra del passo 1 dell'universo 1, dove nel log compaiono solo gli scarti fra due calcoli, e sul
  VAR simulato. Nessun supporto a ν massima è stato scelto, negoziato o guardato.

## Domanda

Sullo stesso walk-forward e con la stessa regola, il paniere a ν massima si comporta fuori campione in modo diverso
dai supporti casuali e dal paniere a ν minima?

## Criterio

ν(x) = xᵀ A Γ₀ Aᵀ x / xᵀ Γ₀ x. Il VAR(1) è stimato per minimi quadrati, con intercetta, sui log-prezzi dei 250 giorni
di stima, una volta per finestra su tutti i 30 titoli dell'universo (`estimation.fit_var1`); Γ₀ è la covarianza
campionaria dei log-prezzi sulla stessa finestra (`estimation.covariance`). Per un supporto S di K = 5 titoli i pesi
vengono da M_SS v = λ (Γ₀)_SS v, con M = A Γ₀ Aᵀ calcolata sull'intero universo (`selection._numerator`, modo
`"full"`). La tesi prende l'autovalore minimo; qui si prende il **massimo dello stesso problema**, con il suo
autovettore (norma L2 unitaria), da `nu_extremes` (`scipy.linalg.eigh` su tutti gli autovalori).

## Configurazioni

A ogni passo e in ogni universo:

- **ν massima**: il supporto con l'autovalore generalizzato massimo fra i 142.506 supporti validi, con i pesi del suo
  autovettore;
- **ν minima**: il paniere della tesi (`selection.enumerate_subsets`, argmin);
- **casuali**: i 100 supporti casuali della tesi, identici (stesso flusso `np.random.default_rng(cfg.WF_SEED)`, stesso
  ordine di exp04), con i pesi a ν minima come in exp04.

Walk-forward di exp04: 5 universi fissi di 30 titoli, 41 passi dal 19/12/2005 all'8/8/2025, 250 giorni di stima e 125
di prova; supporto e pesi fissati a fine stima e tenuti per tutta la prova. Regola, costi ed esecuzione di
`backtest.run` (z-score sugli ultimi 20 giorni, giorno corrente escluso; entrata con 2 < |z| ≤ 4, uscita a z = 0, stop
oltre |z| = 4 e niente rientro dalla stessa parte finché |z| non torna sotto 2; ordini alla chiusura del giorno dopo il
segnale; 10.000 dollari lordi a ogni apertura; 5 punti base per lato più 1 dollaro per gamba). Sharpe, φ̂² e half-life
di `exp04.trade`. In campione la regola usa i primi 20 giorni per media e deviazione standard e negozia sui restanti
230. **Nessun parametro nuovo.**

## Test principale (uno solo)

Per ogni passo s = 1, …, 41:

d_s = media sui 5 universi di [rendimento netto fuori campione del paniere a ν massima − mediana dei rendimenti netti
fuori campione dei 100 casuali dello stesso universo e passo].

Il rendimento netto è `net_return` di `backtest.run`: P&L netto dei 125 giorni diviso 10.000 dollari. Test dei ranghi
con segno di Wilcoxon a due code sulle 41 d_s, α = 0,05 (`scipy.stats.wilcoxon` con le impostazioni predefinite:
`zero_method="wilcox"`, `method="auto"`, quindi distribuzione esatta con 41 osservazioni senza zeri né pareggi). Il
segno della differenza è quello della mediana delle 41 d_s.

## Misure descrittive (nessun test)

Definizioni di exp04: mediane sulle 205 righe (5 universi × 41 passi) per ν massima e ν minima; per i casuali,
mediana su tutte le 20.500 righe, come nella Tabella 4.1.

- Sharpe e half-life, in campione e fuori; φ̂² mediano fuori campione.
- Quota di passi in cui la ν massima batte la mediana dei casuali (Sharpe fuori campione maggiore della mediana degli
  Sharpe dei casuali dello stesso passo, la regola di exp04 per il 46% della ν minima).
- Sharpe sull'intero periodo fuori campione per universo (P&L giornaliero concatenato dei 41 passi) e suo percentile
  fra le 100 strategie a supporto casuale (`diagnostics.percentile_of`), come per la ν minima; mediana sui 5 universi.
- Titoli in comune fra il supporto di un passo e quello del passo prima, media sui 200 confronti (0,83 = K²/N attesi
  per due supporti casuali).
- Quota di righe con φ̂² fuori campione maggiore di 1.
- Confronto diretto ν massima contro ν minima sulle stesse misure.
- **Regola a segni invertiti** sul paniere a ν massima: stessi istanti di entrata e di uscita della regola, posizioni
  opposte, stessi costi (`run_inverted`), in campione e fuori. La logica di Rácz e Fogarasi è la prevedibilità, non il
  ritorno alla media, e questa è la versione più semplice di quell'idea senza aggiungere un modello di previsione.

## Previsioni

1. Fuori campione la ν massima ha half-life mediana fra 15 e 20 giorni.
2. Fuori campione la ν massima ha Sharpe mediano fra −0,40 e +0,10.
3. Test principale: p > 0,05.
4. In campione la ν massima ha half-life mediana sopra 4,7 giorni (il valore dei casuali nella Tabella 4.1).
5. In campione la ν massima ha Sharpe mediano sotto 1,35 (il valore dei casuali nella Tabella 4.1).
6. Titoli in comune con il passo prima: meno di 1,5 su 5 (media).
7. La regola a segni invertiti perde al netto: rendimento netto fuori campione medio per passo negativo, sulle 205
   righe (equivale a un P&L netto fuori campione negativo sommando i 41 passi e i 5 universi).

## Regola di lettura

- p < 0,05 e differenza positiva: la ν massima è più vicina a un paniere negoziabile dei casuali.
- p < 0,05 e differenza negativa: è più lontana.
- Altrimenti: nessuno dei due estremi dello spettro si distingue dal caso fuori campione.

## Regola di stop

Ci si ferma al passo 0 se la Tabella 4.1 non si riproduce o se i tempi superano 2 ore. In `--run` ci si ferma anche
se il minimo di `nu_extremes` non coincide con quello della tesi (scarto ≥ 1e-10 su qualche supporto di qualche
passo) o se le righe del paniere a ν minima e dei casuali non coincidono con `results/exp04_walkforward.csv`. Dopo
aver visto i risultati non si aggiungono configurazioni.

È un'analisi separata dalla tesi e non cambia nessun suo risultato.
