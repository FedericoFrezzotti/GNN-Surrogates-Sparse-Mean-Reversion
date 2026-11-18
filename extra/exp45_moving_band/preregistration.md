# exp45 (extra, dopo la tesi): panieri sparsi a banda mobile sui dati della tesi, preregistrazione

Scritta il 2026-11-18 (Europe/Rome), dopo il passo 0 e prima di calcolare qualunque risultato fuori campione.
Committata da sola. È un'analisi separata dalla tesi (tag `consegna-17-11`): non cambia nessun suo risultato, file o
macro. Da questo commit il disegno non cambia; se qualcosa non si può fare come scritto, ci si ferma e si chiede a Fede.

Il metodo è quello di Johansson, Schmelzer e Boyd, *Finding Moving-Band Statistical Arbitrages via Convex-Concave
Optimization* (Optimization and Engineering 26, 2025; arXiv 2402.08108). Sui dati CRSP 2010–2023 riportano 712
panieri, il 70% in profitto e uno Sharpe medio di 0,84 per paniere. Il codice ufficiale (`github.com/cvxgrp/cvxstatarb`)
non è stato scaricato: il metodo è quello descritto qui, preso dal prompt di Fede.

## Stato al momento della scrittura

Il passo 0 è in `results/log.txt`: `exp45_moving_band.py --check` (20:55), poi `--diagnose-sim` (20:58) e `--band-sim`
(23:20), aggiunti dopo lo stop.
- HEAD `d36ed505df0a3a32ab820dc0c907fcf74d98345e` (il commit di exp44); il tag `consegna-17-11` esiste
  (`b0c1c051…`).
- Python 3.12.9, numpy 2.0.1, pandas 2.2.3, scipy 1.15.3; thread BLAS predefiniti, 22 core.
- md5 di `data/prices.pkl` `2fb87fd16ef464d635b294966ded15e4` (quello atteso); md5 di `results/exp34_summary.csv`
  `abc3b491396d6dd05e93bc28bffa7925`.

### Controlli del codice: tutti passati

- **Dati** (`results/check_data.csv`):
  - `load_prices(log=False)` è 5.449 × 345, con le stesse colonne di `load_prices()`;
  - i livelli sono l'esponenziale dei log-prezzi entro 1,0e-15 in relativo, e tutti i prezzi sono positivi;
  - 228 date di ricerca (τ da 521 a 5.288), giorni fuori campione dal 2/1/2007 al 30/10/2025.
- **Prima data reale** (τ = 521, 10 inizializzazioni; `check_misc.csv`, `check_lp.csv`, `check_inits.csv`):
  - 108 programmi lineari risolti, nessun fallimento;
  - massimo di |p_t − μ_t| sulle soluzioni 1 + 3,6e-14; leva massima 100 + 2,4e-13 (entrambi entro 1e-6);
  - f non scende mai fra due programmi lineari consecutivi della stessa procedura (variazione relativa minima 0);
  - pulizia: ogni giro lavora sui titoli tenuti dal giro prima, e ogni paniere finale ha tutti i titoli sopra il 5%;
  - le 10 inizializzazioni danno tutte lo stesso paniere di 5 titoli (1 paniere unico);
  - 2–3 giri di pulizia e 9–11 programmi lineari per inizializzazione, 6,5 s per inizializzazione (da 5,2 a 7,5).
- **Tre date** (inizio, metà, fine: τ = 521, 2.915, 5.288; solo ricerca):
  - 1, 4 e 5 panieri unici, da 4 a 7 titoli;
  - 20, 80 e 100 supporti casuali, nessuno da riestrarre; nessun programma lineare fallito;
  - 65, 53 e 58 s per data. Tempo previsto per `--run` con 20 processi: **0,22 ore**, sotto il limite di 4.
- **cvxpy / clarabel**: non installati, confronto saltato. Non è stato installato niente.
- **Newey–West** contro `statsmodels` (HAC, Bartlett, 21 ritardi, senza correzione per piccoli campioni): scarto
  relativo 4,4e-16 su errore standard e t.
- **Trading** contro un ciclo giorno per giorno scritto a parte, su prezzi sintetici: posizioni, riduzione finale,
  ritardo di (b), costi e prestito titolo per titolo, liquidazione. Scarto massimo 2,4e-13 dollari al giorno; la
  liquidazione forzata cade nello stesso giorno.
- **Yahoo di exp42** (md5 `6c8fe42cad550ba3f37ab147eb415fa7`): `Adj Close` incorpora i dividendi. Il rapporto
  `Adj Close` / `Close` ha mediana 0,6464 il primo giorno e 0,9833 l'ultimo, e varia più dell'1% per l'87,5% dei 336
  ticker. In questo esperimento non si usa.
- **Riferimento di exp34** (`results/exp34_summary.csv`, trovato con certezza): Sharpe netto a 2 punti base nel
  2017–2025.
  - Con la tempistica (b), quella principale di exp45 (`delay` in exp34): reversal a 20 giorni sui residui **0,04**
    (0,0388), rete con i costi **0,39** (0,3942, media dei semi).
  - Con la (a) (`paper`): **0,29** (0,2884) e **0,47** (0,4732), i valori della tesi.

### Prova sui dati simulati: fallita

Il pannello (`results/check_sim.csv`):
- 100 passeggiate aleatorie geometriche in livelli, 521 giorni, partenza 100, volatilità giornaliera 1,5%;
- il quarto titolo è costruito in modo che (P₀ + P₁ + P₂)/3 + P₃ = 200 + u_t, con u un AR(1) le cui innovazioni hanno
  deviazione standard 1,5 (il movimento giornaliero di un titolo a 100).

Il paniere piantato non è mai stato trovato:
- con half-life di 5 giorni, in nessuna delle 10 inizializzazioni; con 20 giorni, nemmeno;
- i panieri trovati hanno da 4 a 9 titoli e contengono al massimo 1 dei 4 piantati.

Per la regola del prompt ci si è fermati e si è chiesto a Fede. `results/check_misc.csv` resta com'è, con quella riga
a `False`.

**Diagnosi** (`--diagnose-sim`, `results/check_sim_diagnosis.csv`). I pannelli di 5 e 20 giorni sono quelli della
prova; 1 e 2 giorni sono aggiunti come controllo positivo, con nuovi figli dello stesso seme. Colonne:
- *pesi esatti*: (1/3, 1/3, 1/3, 1) riscalati fino al primo vincolo che si tocca (in tutti e quattro i casi è la banda);
- *procedura sul piantato*: la procedura convesso-concava sui soli 4 titoli piantati, da una partenza uniforme;
- *partenza dal piantato*: la procedura completa, con la pulizia, su tutti i 100 titoli, partendo dai pesi esatti;
- *trovati*: i panieri delle 10 partenze uniformi su tutti i 100 titoli.

| half-life | f, pesi esatti | f, procedura sul piantato | partenza dal piantato: titoli finali, f | f dei trovati: min – mediana – max | inizializzazioni con il piantato |
|---|---|---|---|---|---|
| 1 | 48,6 | 67,6 | {0, 2, 3}, 64,8 | 21,6 – 28,1 – 48,7 | 0 su 10 |
| 2 | 38,3 | 15,7 | {1, 3, 67}, 37,3 | 25,9 – 35,3 – 42,2 | 0 su 10 |
| 5 | 15,2 | 19,8 | {1, 2, 3, 20}, 28,5 | 25,1 – 37,0 – 42,4 | 0 su 10 |
| 20 | 17,3 | 22,2 | {1, 2, 3, 57, 58, 59}, 34,1 | 27,4 – 34,4 – 43,3 | 0 su 10 |

**Spiegazione: è un limite del metodo, non un errore del codice.**
- **Il vincolo che conta è la banda.** Riscalando il paniere finché la distanza massima dalla media mobile vale 1,
  f = 499 / R², con R la distanza massima |p_t − μ_t| misurata in movimenti giornalieri (radice della media dei
  quadrati delle 499 variazioni). f quindi non dipende dall'ampiezza di u: un segnale più forte non cambierebbe niente.
- **Con 5 e 20 giorni il piantato non è il massimo del problema.**
  - I panieri trovati hanno f fra 25 e 43, sopra il piantato (15–22).
  - Partendo proprio dal piantato, la procedura se ne allontana verso combinazioni con f più alto.
  - Su 500 giorni, combinazioni di passeggiate aleatorie scelte in campione fra 100 titoli restano nella banda meglio
    di un vero AR(1) con half-life di 5 o 20 giorni. Con f fra 25 e 43, R vale fra 3,4 e 4,5 movimenti giornalieri: in
    campione si comportano come un AR(1) con half-life fra 1 e 5 giorni.
- **Con 1 giorno il piantato è il massimo, ma non viene raggiunto.**
  - Ha f 67,6 contro al massimo 48,7 dei trovati.
  - Dalle 10 partenze uniformi, la procedura si ferma in ottimi locali: al massimo 5 iterazioni per giro e 10
    partenze, come nel codice ufficiale.
  - Partendo dal piantato invece resta lì: tiene 3 dei 4 titoli, nessun altro, con f 64,8.
- **Con 2 giorni il piantato sta in mezzo ai trovati** (38,3 contro 25,9–42,2). Mostra anche un ottimo locale su 4
  soli titoli: la procedura sul piantato, da una partenza uniforme, si ferma a 15,7 contro 38,3 dei pesi esatti.

**Il conto di Fede.** È stato fatto da Fede su una simulazione a parte, non qui. Su 500 giorni la distanza massima
dalla media mobile a 21 giorni, in movimenti giornalieri, vale:
- 7,4 per una passeggiata aleatoria;
- 3,1, 3,9, 5,3 e 6,7 per un AR(1) con half-life di 1, 2, 5 e 20 giorni.

Quindi, in f, un paniere vero vale 5,7, 3,6, 2,0 e 1,2 volte una passeggiata aleatoria.

**La verifica qui** (`--band-sim`, `results/check_band_sim.csv`), su soli dati simulati:
- 20.000 finestre di 521 giorni per processo, ritagliate da una serie lunga (gli AR(1) partono dalla loro legge
  stazionaria), con le stesse innovazioni N(0, 1) per tutti i processi;
- la distanza è misurata sulle 500 righe della banda, divisa per la radice della media dei quadrati delle 499
  variazioni giornaliere delle stesse righe (la quantità che f somma);
- il seme è il quinto figlio del seme della simulazione.

| processo | distanza massima, Fede | distanza massima qui: mediana (media; 5°–95° percentile) | f rispetto a una passeggiata aleatoria, Fede | qui |
|---|---|---|---|---|
| passeggiata aleatoria | 7,4 | 7,42 (7,53; 6,04–9,39) | 1 | 1 |
| AR(1), half-life 1 | 3,1 | 3,09 (3,13; 2,65–3,76) | 5,7 | 5,78 |
| AR(1), half-life 2 | 3,9 | 3,92 (3,98; 3,32–4,80) | 3,6 | 3,59 |
| AR(1), half-life 5 | 5,3 | 5,27 (5,33; 4,37–6,55) | 2,0 | 2,00 |
| AR(1), half-life 20 | 6,7 | 6,72 (6,81; 5,51–8,45) | 1,2 | 1,22 |

- Il rapporto in f qui è (distanza media della passeggiata / distanza media dell'AR(1))². Come rapporto fra le medie di
  f per finestra viene 5,66, 3,53, 1,98 e 1,22.
- Dividendo invece per la deviazione standard teorica della variazione, √(2 / (1 + φ)), le medie cambiano meno di 0,01.

Il conto torna. Un paniere vero con half-life di 5 giorni vale in f solo il doppio di una singola passeggiata
aleatoria, e con 20 giorni 1,2 volte. La ricerca fra 100 titoli trova combinazioni di passeggiate che valgono di più:
nella prova f è fra 25 e 43, contro circa 9 di media per una passeggiata singola.

**Il controllo sostitutivo del codice, che vale.** Con half-life di 5 e 20 giorni i panieri trovati hanno f non
inferiore a quello del piantato:
- 5 giorni: minimo 25,1 contro 19,8 (15,2 con i pesi esatti);
- 20 giorni: minimo 27,4 contro 22,2 (17,3).

La procedura trova ciò che il problema chiede; è il problema che non premia il paniere piantato.

**Decisione di Fede, dopo lo stop.** Si va avanti, dichiarando la prova fallita come limite del metodo e non come
errore del codice. Il disegno qui sotto è quello del prompt, scritto prima del passo 0.

### Nessun risultato fuori campione è noto

Nel passo 0 la ricerca è stata fatta su tre date reali, solo sulla finestra di stima: composizione dei panieri, valori
di f e tempi. Nessun paniere, trovato o casuale, è stato negoziato o valutato dopo τ, né con la regola in campione. Il
trading è stato controllato solo su prezzi sintetici.

## Domanda

Sui nostri dati, i panieri trovati dal metodo guadagnano fuori campione più di panieri casuali della stessa
dimensione, costruiti con lo stesso problema e negoziati con la stessa regola?

La distanza dalla media mobile, p_t − μ_t, torna a zero per costruzione anche per una passeggiata aleatoria, quindi il
ritorno alla media non si misura su di essa. Il test è sul profitto; le "settimane" si misurano sul valore p_t del
paniere con i variance ratio.

## Metodo

**Dati.** `src.data_io.load_prices(log=False)`: il pannello della tesi in livelli, 5.449 giorni × 345 titoli S&P 500
(Bloomberg, solo serie complete, rettificate per gli split ma non per i dividendi).

**Date e finestre.** τ = 521, 542, …, 5.288: ogni 21 giorni finché τ ≤ 5.449 − 146, cioè 228 date. A ogni data la
finestra di stima sono i 521 giorni τ − 521, …, τ − 1, con le righe numerate da 0 a 520.
- **Scala.** Ogni prezzo si divide per la sua media sui 521 giorni (m_j).
- **Pesi della leva.** P̄'_j è la media del prezzo scalato sulle righe 21–520.

**Il problema.** s ∈ R^345 in unità scalate, p_t = P'_t s, μ_t = (1/21) Σ_{k=0..20} p_{t−k} per t = 21, …, 520.

  massimizzare f(s) = Σ_{t=22..520} (p_t − p_{t−1})²
  con |p_t − μ_t| ≤ 1 per t = 21, …, 520 e Σ_j |s_j| P̄'_j ≤ 100.

**Procedura convesso-concava.** A ogni iterazione si linearizza f nel punto corrente e si risolve un programma lineare
con gli stessi vincoli.
- Il gradiente rispetto a p è 2(p_21 − p_22) sulla prima riga, 2(2p_t − p_{t−1} − p_{t+1}) all'interno e
  2(p_520 − p_519) sull'ultima. L'obiettivo del programma è c_kᵀ s, con c_k = P'ᵀ ∇_p f; lo si divide per max |c_k|,
  che non cambia la soluzione.
- **Solutore:** `scipy.optimize.linprog(method="highs")` con le opzioni predefinite. s = s⁺ − s⁻, con s⁺, s⁻ ≥ 0;
  vincoli D(s⁺ − s⁻) ≤ 1, −D(s⁺ − s⁻) ≤ 1 e P̄'ᵀ(s⁺ + s⁻) ≤ 100, dove D = P' − media mobile di P' (p e μ eliminati).
- **Partenza:** s⁰ con elementi indipendenti uniformi su [0, 1].
- **Arresto:** al massimo 5 programmi lineari. Ci si ferma prima se il valore ottimo, calcolato con il gradiente non
  riscalato (c_kᵀ s_k), cambia meno di 1e-3 in relativo rispetto al programma precedente.
- Se un programma lineare non termina con successo (stato ≠ 0), l'inizializzazione non dà un paniere.

**Pulizia (codice ufficiale).** Dopo la procedura si tengono solo i titoli con |s_j| P̄'_j > 0,05 Σ_i |s_i| P̄'_i.
- Se non ne resta nessuno, l'inizializzazione non dà un paniere.
- Se ne sono stati tolti, si ripete la procedura (di nuovo al massimo 5 programmi lineari) sui soli titoli rimasti,
  partendo dagli s rimasti, e si rifà la pulizia, finché nessun titolo viene tolto.
- Le quantità ai prezzi originali sono s_j / m_j.

**Inizializzazioni.** 10 per data. I panieri con lo stesso insieme di titoli sono duplicati e si tiene il primo, in
ordine di inizializzazione, anche se le quantità differiscono.

**Supporti casuali.** Per ogni paniere trovato con n titoli si estraggono 20 supporti di n titoli fra i 345.
- Sul supporto fisso si risolve lo stesso problema: una partenza uniforme su [0, 1], stessa procedura, nessuna pulizia
  (tutti gli n titoli restano, anche quelli sotto il 5%).
- Si riestrae se un programma lineare fallisce o se restano meno di min(2, n) titoli sopra il 5%. Le riestrazioni si
  contano e si riportano.
- Il libro casuale complessivo mette insieme tutti i casuali. Il libro "a posto" r-esimo (r = 1, …, 20) prende il
  supporto casuale r-esimo di ogni paniere trovato.

Il paniere a ν minima non entra: su 345 titoli l'enumerazione è impossibile, e sui 30 titoli si sa già che non si
distingue dal caso (exp04, exp44).

**Regola di trading.** Si contano i giorni fuori campione da 0 (giorno 0 = τ).
- Il valore del paniere è p_t = Σ_j s_j P_{j,t} con le quantità ai prezzi originali, e μ_t è la sua media mobile a 21
  giorni (nei primi giorni usa anche gli ultimi giorni della finestra di stima).
- La posizione in unità del paniere è q_t = μ_t − p_t. Nei giorni 124–144 si moltiplica per (144 − t)/21, cioè
  20/21, …, 0; dal giorno 144 è zero. Il paniere vive nei giorni 0–145.
- **(a)**, quella dell'articolo: q_t è decisa ed eseguita alla chiusura di t; profitto q_t (p_{t+1} − p_t).
- **(b)**, quella principale: un giorno di ritardo, come nella Parte I della tesi. La posizione tenuta è h_t = q_{t−1},
  con h = 0 prima dell'ingresso; profitto h_t (p_{t+1} − p_t).

**Capitale e liquidazione.** C0 = 0,5 Σ_j |s_j| P_{j,τ−1}, e il NAV è C0 più il profitto netto cumulato. Se alla
chiusura di t il NAV è sotto 0,25 C0, la posizione è zero dalla chiusura di t + 1 in poi. Si paga il costo di chiusura;
la posizione di t produce ancora il profitto del giorno t + 1.

**Costi.**
- **Principali:** 2 punti base per lato sul controvalore scambiato di ogni titolo, c Σ_j |Δh_t s_j| P_{j,t}, più il
  prestito titoli allo 0,5% annuo sulle posizioni corte, (0,005/252) Σ_j max(−h_t s_j, 0) P_{j,t} al giorno, sulla
  posizione tenuta dopo la chiusura.
- **Varianti descrittive:** lordo (nessun costo né prestito), 0 punti base con prestito allo 0,5%, 5 punti base con
  prestito allo 0,5%, 2 punti base con prestito al 2,5%. Ognuna in (a) e in (b): 10 varianti, la principale è (b) a
  2 punti base con prestito allo 0,5%.

**Rendimenti.**
- **Per paniere:** r_t = profitto netto del giorno / C0. Lo Sharpe del paniere è quello annualizzato (√252) sui 146
  giorni; il rendimento netto è la somma dei profitti netti / C0.
- **Libro:** il rendimento del giorno è la somma dei profitti netti dei panieri attivi diviso la somma dei loro C0. Un
  paniere è attivo nei giorni 0–145, anche dopo un'eventuale liquidazione.
- **Giorni:** quelli con almeno un paniere trovato attivo. I libri casuali usano gli stessi giorni, perché i loro
  panieri nascono con quelli trovati.

**In campione.** La stessa regola sulla finestra di stima, dalla riga 21 alla 520: senza riduzione finale e senza
liquidazione, con posizione zero sull'ultimo giorno, in (a) e in (b), a costi principali e lordi. Lo Sharpe non dipende
da C0.

**Semi.** Un solo flusso `np.random.default_rng(45)`.
- Ne escono due semi per ciascuna delle 228 date, uno per le inizializzazioni e uno per i supporti casuali, poi un
  seme per la simulazione del passo 0.
- Ogni data ha i suoi generatori, quindi il risultato non dipende dall'ordine dei processi.
- `--run` gira con 20 processi, una data per processo, e con i thread BLAS predefiniti.

## Differenze dall'articolo e scelte da dichiarare

1. **Universo.** L'articolo cerca a ogni data fra i 200 titoli più capitalizzati; qui non c'è la capitalizzazione e
   si usano tutti i 345 titoli. Sono sopravvissuti con serie complete su tutto il periodo, con la distorsione da
   sopravvivenza che ne segue.
2. **Prezzi e periodo.** Prezzi rettificati per gli split ma non per i dividendi: nessun flusso di dividendi entra nel
   profitto, né per i lunghi né per i corti. Il periodo fuori campione va dal 2007 al 2025, contro il 2010–2023
   dell'articolo.
3. **Solutore.** HiGHS di scipy invece del solutore del codice ufficiale. scipy non espone l'opzione dei thread di
   HiGHS: si usano le impostazioni predefinite di `linprog(method="highs")`.
4. **Costi.** In punti base per lato invece che dallo spread; prestito titoli allo 0,5% annuo.
5. **Tempistica.** La principale è la (b), con un giorno di ritardo; la (a) dell'articolo è descrittiva.
6. **Liquidazione.** Sotto il 25% di C0, come nel codice ufficiale; il testo dell'articolo dice 50%.
7. **Supporti casuali con n = 1.** Se un paniere trovato ha un solo titolo, il casuale deve avere quel titolo sopra il
   5%: la soglia è min(2, n) e non 2, che con n = 1 sarebbe impossibile.
8. **La riga 0 della finestra** entra solo nella media usata per la scala. μ_21 usa le righe 1–21, e banda, f e pesi
   della leva usano le righe 21–520.
9. **Monotonia di f.** s⁰ di norma non è ammissibile: sui 345 titoli la leva di uniformi su [0, 1] è circa 170.
   Quindi la monotonia di f vale dal primo programma lineare in poi, ed è così che è stata controllata.
10. **Arresto.** Il valore ottimo confrontato è quello con il gradiente non riscalato. Ogni giro di pulizia riparte
    con al massimo 5 programmi lineari.
11. **Lordo** vuol dire senza costi di negoziazione e senza prestito.
12. **In campione:** nessuna riduzione finale e nessuna liquidazione; posizione zero sull'ultimo giorno.
13. **Previsione 5:** si valuta con la tempistica (b) e i costi principali. Il prompt non specificava la tempistica.
14. **Stop di sicurezza.** Se per un paniere non si trova un supporto casuale valido in 1.000 estrazioni, `--run` si
    ferma.

## Test principale (uno solo)

Su tutti i giorni fuori campione del libro (quelli con almeno un paniere trovato attivo), con costi principali e
tempistica (b):

d_t = rendimento netto del libro dei panieri trovati − rendimento netto del libro casuale complessivo.

t-test sulla media delle d_t, a due code, α = 0,05:
- l'errore standard è quello di Newey–West con 21 ritardi: pesi di Bartlett 1 − l/22, autocovarianze divise per T,
  senza correzione per piccoli campioni;
- il p viene da una t di Student con T − 1 gradi di libertà.

Si usa la media e non lo Sharpe perché il libro casuale, con 20 volte più panieri, è più diversificato e avrebbe uno
Sharpe più alto a parità di segnale.

## Misure descrittive (nessun test)

- **Confronto con l'articolo:** numero di panieri unici, mediana dei titoli per paniere, quota di panieri con profitto
  netto positivo, Sharpe medio per paniere (712, 5, 70%, 0,84 nell'articolo). Per i panieri trovati e per i casuali, a
  costi principali e in tutte le varianti.
- **I libri:** Sharpe netto (annualizzato, √252) dei libri trovato e casuale, rendimento medio giornaliero e sua t di
  Newey–West. Il percentile dello Sharpe del libro trovato fra i 20 libri a posto (`diagnostics.percentile_of`: quota
  di libri a posto con Sharpe più basso), con mediana, minimo e massimo dei 20.
- **I periodi:** gli stessi numeri sull'intero periodo, nel 2007–2016 e nel 2017–2025, in tutte le varianti.
- **In campione e fuori:** Sharpe mediano per paniere sulla finestra di stima, in (a) e in (b), netto a costi
  principali e lordo; fuori campione a costi principali.
- **Persistenza fuori campione** del valore p_t nei giorni 0–124, per panieri trovati e casuali (mediane):
  - variance ratio a 5, 10 e 20 giorni (`features.variance_ratio`, 1 per una passeggiata aleatoria);
  - φ̂² e half-life (`diagnostics.phi2`, `half_life`), con l'avvertenza della tesi: su 125 giorni φ̂ è distorto verso
    il basso, quindi la half-life risulta più corta;
  - la quota di panieri con φ̂² > 1.
- **Liquidazione, leva, turnover:** quota di panieri liquidati, leva all'ingresso (|h| × controvalore lordo / C0 il
  primo giorno con posizione), turnover (Σ |Δh_t| × controvalore lordo / C0 sulla vita).
- **Banda:** il massimo di |p − μ| in campione (≤ 1 per costruzione) e la mediana del massimo fuori campione nei giorni
  0–123.
- **Ricerca:** date senza paniere, inizializzazioni senza paniere, duplicati, riestrazioni dei casuali.
- **Varianti:** lordo, 0 e 5 punti base, prestito al 2,5%, tempistica (a).
- **Riferimento di exp34**, senza test: lo Sharpe netto a 2 punti base nel 2017–2025 del reversal a 20 giorni sui
  residui (0,04 in (b), 0,29 in (a)) e della rete con i costi (0,39 in (b), 0,47 in (a)).

## Previsioni

1. Mediana dei titoli per paniere fra 3 e 8.
2. Quota di panieri con profitto netto positivo (costi principali, (b)) fra il 45% e il 65%.
3. Sharpe netto del libro dei panieri trovati (costi principali, (b)) fra −0,5 e +0,8.
4. Test principale: p > 0,05.
5. Sharpe mediano per paniere in campione sopra 2 ((b), costi principali).
6. Variance ratio a 20 giorni fuori campione: la mediana dei panieri trovati è fra 0,80 e 1,00 e dista meno di 0,05
   da quella dei casuali.

**Nota.** Le previsioni sono quelle scritte da Fede prima del passo 0 e non cambiano. Dopo la prova simulata, Fede
stima più bassa la probabilità di un test principale positivo e significativo: dal 25% al 10–15%.

## Regola di lettura

- p < 0,05 e differenza positiva: sui nostri dati il metodo trova struttura che i supporti casuali costruiti allo
  stesso modo non hanno.
- p < 0,05 e differenza negativa: fa peggio dei casuali.
- Altrimenti: la scelta dei titoli non si distingue dal caso.
- A parte, e senza test: se lo Sharpe netto del libro trovato è positivo, quanto ne viene dalla regola stessa (lo
  Sharpe del libro casuale) e quanto dalla scelta dei titoli.

## Regola di stop

- **Passo 0.** Ci si ferma se un controllo fallisce o se i tempi superano 4 ore. Si è fermato una volta, per la prova
  simulata; Fede ha deciso di andare avanti, con il controllo sostitutivo descritto sopra.
- **`--run`.** Si ferma se `preregistration.md` non è committata o è cambiata dopo il commit, se un controllo sui
  dati fallisce, o se un supporto casuale valido non si trova in 1.000 estrazioni. In quei casi si chiede a Fede.
- **Dopo i risultati** non si aggiungono configurazioni.

È un'analisi separata dalla tesi e non cambia nessun suo risultato.
