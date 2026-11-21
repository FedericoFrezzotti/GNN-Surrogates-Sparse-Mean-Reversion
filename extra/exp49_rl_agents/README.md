# exp49 (extra, dopo la tesi): agenti di Deep RL sui dati veri, PPO più lungo e SAC

Analisi **separata dalla tesi**: non cambia nessun risultato, file o macro della tesi (tag `consegna-17-11`).

**La domanda** (percorso 1 di Morini). Un agente di Deep RL impara sui dati veri una politica che batte il reversal
sparso a 20 giorni al netto dei costi? Lo stato è fatto di microstruttura, correlazioni, volatilità e macro. L'agente
sceglie K = 5 + 5 titoli e i loro pesi ed è premiato col rendimento netto.

**Gli agenti** (il disegno completo è in `preregistration.md`, committata da sola in `fa14ba8` prima di qualunque
addestramento sui dati veri):

- **P**: il braccio B di exp46 (PPO) col triplo del budget, 5.760.000 giorni-ambiente per seme. Parte dal checkpoint
  10 di exp46 nel simulatore e si addestra sulle decisioni fino al 2013.
- **S**: SAC con pesi continui. Ogni titolo riceve un punteggio a_i = 3·tanh(u); si prendono i 5 più alti e i 5 più
  bassi; dentro ogni lato i pesi sono un softmax; il libro ha beta zero e lordo 1.
  - Budget: 960.000 giorni-ambiente per seme, 240.000 nel simulatore e 192.000 di rifinitura.
  - Il gradiente dell'attore passa per uno straight-through a T = 0,3, deciso al passo 0 (sezione 5.3 della
    preregistrazione).
- **A1**: il braccio A di exp46 addestrato una volta sola e congelato. Per le decisioni 2014–2016 usa i modelli di
  validazione di exp46, dal 2017 al 2025 i modelli di exp46 del 2017.

Per tutti: validazione 2014–2016 (si sceglie il migliore di 30 candidati), rifinitura fino al 2016, test
2017-01-03 … 2025-11-20 (2.235 giorni) congelato. Non c'è cancello. Nel simulatore si riporta solo S (taglio 1: P col
triplo del budget nel simulatore non si è fatto).

Dalla radice del repo, con `python` (torch: 3 processi da 5 thread):

```
python -I -B extra/exp49_rl_agents/exp49_rl_agents.py --check   # passo 0: controlli e tempi
python -I -B extra/exp49_rl_agents/exp49_rl_agents.py --run     # passo 2: l'esperimento
```

Con `EXP49_SMOKE=1`, `--run` fa la prova di fumo: dati simulati al posto dei veri, budget di 40.000, nessun limite di
tempo. `--run` si ferma senza scrivere risultati in questi casi:
- `preregistration.md` non è committata o è cambiata dopo il commit;
- una fase supera il doppio della stima del passo 0;
- la RAM libera è sotto 3 GiB prima di una fase lunga;
- un controllo contro exp46 o exp42 non torna (titoli di exp42, reversal, A1 nel 2017, soglie dei regimi).

Le fasi riprendono dalla cache (`%TEMP%\exp49_cache`, fuori dal repo, 77 MB; non si committa). La cache di exp46 si
legge e non si scrive.

## File

- `lib49.py`:
  - il libro di S (`select_sides`, `book_weights`, `book_soft`, `book_torch`);
  - l'ambiente di S (`EnvS`);
  - le reti e l'addestramento di SAC (`Actor`, `Critic`, `Replay`, `SACTrainer`);
  - la politica greedy (`run_greedy_S`);
  - i lavori in parallelo (`job_A`, `job_ppo`, `job_sac`, `run_pool`, con i limiti di tempo);
  - la RAM (`free_ram`, `top_memory`).
- `exp49_rl_agents.py`: il passo 0 (`--check`) e l'avvio del passo 2 (`--run`).
- `run49.py`: il passo 2:
  - simulatore;
  - P e S sui dati veri;
  - validazione;
  - rifiniture e A1;
  - test e descrittive.

## Funzioni riusate (importate, nessuna copiata, nessun `main()` chiamato; le principali)

| file | funzioni | uso |
|---|---|---|
| `extra/exp46_learned_sparse/lib46.py` | `real_panel`, `residuals_range`, `features_day`, `common_std`, `input_mask`, `side_weights`, `book_series`, `net`, `sharpe`, `lw_test`, `holm`, `yahoo_arrays`, `keep_awake` | pannello, ingressi, libro beta zero, costi, Sharpe, Ledoit–Wolf, Holm |
| `extra/exp46_learned_sparse/nets46.py` | `Inputs`, `Env`, `Policy`, `PPOTrainer`, `train_A`, `predict`, `run_greedy` | P, A1 |
| `extra/exp46_learned_sparse/run46.py` | `Ev`, `load_policy`, `greedy_val`, `select_bands`, `sig_scores`, `summary_row`, `deflated`, `random_set`, `decay_curve`, `share_after_5`, `duration_stats` | valutazione, scelta, DSR, libri a caso, decadimento |
| exp42, exp34, exp33, exp32 (tramite lib46) | `data_check`, `lw_sharpe_test` e quelle che usa lib46 | apertura (c), Ledoit–Wolf |

## Controlli del passo 0 (`results/check_*.csv`)

- `check_reproduction.csv`: exp46 riprodotto. Reversal, A e firma hanno scarto 0 in (a), (b) e (c); il B scelto da
  exp46, ricaricato, dà 1,0393 nel simulatore.
- `check_step0.csv`:
  - log-probabilità di SAC (scarto 6e-13);
  - libro di S contro un ciclo scritto a parte (8e-17);
  - replay buffer (scarto 0);
  - giocattolo (8 titoli AR(1), K = 1):
    - col critico del prompt 0,11 dell'oracolo;
    - con lo straight-through 0,93.
- `check_toy_curve.csv`, `check_toy_variants.csv`: le curve del giocattolo e le due varianti morbide (0,92).
- `check_lookahead.csv`: nessuno sguardo al futuro su 20 giorni a caso (scarto 0).
- `check_times.csv`: velocità, budget e taglio fissati al passo 0.

**Prova di fumo** (prima del commit della preregistrazione, su dati simulati, 0,32 h). Ha trovato un difetto: SAC
salvava 11 checkpoint quando il budget non era un multiplo di 10 passi. È stato corretto prima del lancio; con i
budget veri i checkpoint cadono negli stessi passi.

## Uscite del passo 2 (`results/`)

`sim.csv`, `validation.csv`, `training_curves.csv`, `training_trend.csv`, `daily.parquet`, `holdings.parquet`,
`summary.csv`, `tests.csv`, `years.csv`, `weeks.csv`, `decay.csv`, `regimes.csv`, `weights_S.csv`, `log.txt`.
Nessun file supera 50 MB: il più grosso è `daily.parquet`, 1,0 MB.

## Risultati (passo 2, lanciato il 20/11 alle 14:38, 11,13 h)

- **Controlli.**
  - Titoli di exp42: 335 accettati.
  - Reversal sparso contro la serie giornaliera di exp46: scarto 0.
  - A1 contro A di exp46 sulle decisioni 2017: scarto 0.
  - Soglie dei regimi uguali a quelle di exp46.
  - RAM libera prima delle fasi lunghe fra 3,35 e 3,59 GiB.
- **Simulatore** (`sim.csv`, netto (b) sugli anni simulati di prova):

  | | Sharpe netto (b) | t |
  |---|---|---|
  | S (seme 1, checkpoint 8) | −1,04 | −3,3 |
  | oracolo (exp46) | 12,75 | 40,0 |
  | reversal (exp46) | 0,57 | 1,8 |
  | A (exp46) | 2,74 | 8,6 |
  | firma (exp46) | 0,32 | 1,0 |
  | B (exp46) | 1,04 | 3,3 |

  - S contro il reversal: −1,61 (LW p 0,0002).
  - S non impara nel simulatore: la ricompensa resta fra −0,040 e −0,037 (×100) e solo 3 candidati su 30 sono
    positivi in validazione.
- **Validazione** (`validation.csv`, netto (b) 2014–2016):

  | | scelto | valore del scelto | mediana dei 30 | candidati positivi |
  |---|---|---|---|---|
  | P | seme 1, checkpoint 8 | 1,233 | 0,418 | 27 su 30 |
  | S | seme 3, checkpoint 10 | 0,160 | −1,013 | 1 su 30 |
  | reversal | banda 50 | 0,019 | | |

- **Test 2017–2025** (`summary.csv`, Sharpe netto a 2 bp + prestito 0,5%):

  | | (b) | (a) | (c) | lordo (b) | turnover | tenuta mediana (giorni) | percentile fra libri a caso (b) |
  |---|---|---|---|---|---|---|---|
  | P | −0,47 | −0,32 | −0,35 | −0,33 | 0,287 | 2 | 25 |
  | S | +0,31 | +0,36 | +0,42 | +0,59 | 0,895 | 1 | 99 |
  | A1 | −0,37 | −0,25 | −0,23 | −0,22 | 0,225 | 9 | 29 |
  | A di exp46 (riaddestrato ogni anno) | +0,11 | +0,17 | +0,03 | +0,27 | 0,223 | 8 | |
  | reversal | +0,04 | +0,04 | −0,02 | +0,12 | 0,165 | 15 | |
  | firma di exp46 | −0,08 | +0,04 | −0,11 | +0,03 | 0,185 | | |

  - S a 5 bp: −0,09.
  - DSR: P 0,000, S 0,001, A1 0,000, reversal 0,089.
- **Test principale** (`tests.csv`, Ledoit–Wolf, Holm m = 2):

  | | differenza | SE | p | p di Holm | esito |
  |---|---|---|---|---|---|
  | P − reversal | −0,514 | 0,443 | 0,245 | 0,491 | nessun successo |
  | S − reversal | +0,265 | 0,308 | 0,388 | 0,491 | nessun successo |

  - Descrittive in (b):
    - S − A1 +0,684 (p 0,14);
    - P − A1 −0,095 (p 0,84);
    - A1 − reversal −0,419 (p 0,40).
- **Previsioni** (sezione 11 della preregistrazione):

  | | previsione | esito |
  |---|---|---|
  | 1 | P col triplo del budget nel simulatore | non verificabile |
  | 2 | S nel simulatore con t > 3 (30%) | non vale: t = −3,3 |
  | 3 | netto (b) di P (75%) e di S (70%) fra −0,3 e +0,3 | non vale per nessuno dei due: P −0,47, S +0,310 |
  | 4 | successo del test principale, P 3% e S 3% | nessuno dei due ha successo |
  | 5 | P e S tutti e due sotto A1 (65%) | non vale: P sì, S no |
  | 6 | ricompensa di P ancora in salita nell'ultimo 10% (50%) | vale, in 3 semi su 3 (+0,035, +0,024, +0,057) |

- **Descrittive** (`training_trend.csv`, `weeks.csv`, `decay.csv`, `regimes.csv`, `years.csv`, `weights_S.csv`):
  - **Curve di P.** Sulle decisioni 2006–2013 la ricompensa media sale da 0,03–0,04 a 0,45 (×100, rendimento netto
    giornaliero) in tutti e tre i semi.
  - **Curve di S.** La ricompensa finale (×100) è +0,13 nel seme 1, −0,01 nel seme 2 e +0,06 nel seme 3.
  - **Il cesto fermo.** Il cesto scelto in un giorno, tenuto fermo, guadagna al netto:

    | | 5 giorni | 20 giorni | 40 giorni | F |
    |---|---|---|---|---|
    | S | +0,18% | +0,62% | +1,1% | 0,71 (intervallo 0,41–0,96) |
    | P | | −0,30% | | |
    | A1 | | −0,08% | | |
    | reversal | | −0,01% | | |

  - **Regimi:** Sharpe netto (b) per terzile della volatilità del giorno di decisione.

    | | bassa | media | alta |
    |---|---|---|---|
    | S | +0,10 | +0,37 | +0,66 |
    | reversal | −0,35 | −0,47 | +1,24 |
    | P | −0,06 | −1,01 | −0,73 |
    | A1 | −0,18 | −1,40 | +0,42 |

  - **Anni.** S è negativo in (b) nel 2017, 2018 e 2022; P è positivo solo nel 2020 e 2021.
  - **I pesi di S.**
    - Dentro ogni lato il peso massimo medio è 0,37.
    - I titoli efficaci sono 3,9 sul lato lungo e 4,1 sul corto, su 5.
    - A pesi uguali sugli stessi titoli il netto (b) è 0,17: S fa +0,14 (LW p 0,26).

**Nota.** Il −1,04 di S nel simulatore e il +1,04 di B di exp46 coincidono solo per caso: −1,043 contro +1,039. Gli
Sharpe lordi in (a) sono +0,59 e +1,22, e nel giocattolo il segno di S è corretto (0,93 dell'oracolo).
