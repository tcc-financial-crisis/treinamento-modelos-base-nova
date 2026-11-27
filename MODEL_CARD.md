# MODEL CARD — predição de onset de crise

Rodada oficial: `output/run_2026-11-17/`. Todo número abaixo vem de um CSV/JSON
dessa pasta; a coluna "fonte" indica o arquivo.

---

## 1. Hipótese

Indicadores macro-financeiros observados em um mês contêm informação sobre a
**probabilidade de uma crise começar nos próximos h meses**. Antes de testar a
hipótese, o alvo e o protocolo são fixados; nenhuma decisão posterior é tomada
olhando o conjunto de teste.

## 2. Definição do alvo (onset)

```
in_crisis(t) = crisis_class(t) > 0
onset(t)     = in_crisis(t) e não in_crisis(t-1)
target_h(t)  = 1 se existe onset em (t, t+h]
usable(t)    = não in_crisis(t) e t + h <= última data coberta
```

- `target_h = 1` significa **"a crise começa nos próximos h meses"**.
- Meses **dentro** de crise são removidos do conjunto de modelagem (não são
  rotulados como 0).
- As últimas `h` linhas são removidas por não terem rótulo observável.
- Episódios (fonte `etl/data/crisis_events.csv`): 1990-07, 1997-07, 2000-03,
  2007-08, 2010-04, 2020-02, 2022-03.

## 3. Dataset

| Item | Valor | Fonte |
|---|---|---|
| arquivo | `raw/dataset_v2.csv` | `dataset.json` |
| sha256 | `ac0ade6df0ec452900f5fe1ae5f2d77307f2d85e16be514160323c975bd6791a` | `dataset.json` |
| período | 1990-02 a 2025-09 | `dataset.json` |
| linhas | 299 | `dataset.json` |
| features | 14 (6 séries + diff/mom/yoy) | `treinamento.py` |
| positivos h=3 / 6 / 12 | 21 / 41 / 74 | `dataset.json` |

Prevalência em 12 meses: 24,7%.

## 4. Protocolo de avaliação

Split cronológico **70/30 com purge** de `horizon` meses entre os blocos:

| Bloco | Meses | Período | Positivos (h=12) |
|---|---|---|---|
| ajuste | 143 | 1990-02 a 2006-11 | — |
| validação | 42 | 2009-11 a 2015-09 | 5 |
| treino (refit) | 197 | 1990-02 a 2015-09 | 50 |
| teste | 90 | 2016-10 a 2025-09 | 24 |

Fonte: `dataset.json` → `split`.

Regras:

1. **Purge.** Entre ajuste e validação, e entre treino e teste, descartam-se
   `h` meses. Nenhum mês de treino tem rótulo cuja janela invada o bloco seguinte.
2. **Validação.** Últimos 20% do bloco de treino. Como 2003-2006 não contém
   nenhum onset, a janela foi **expandida para trás até conter ≥ 5 positivos**
   (regra declarada no código antes da execução). Resultado: 42 meses,
   2009-11 a 2015-09.
3. **Hiperparâmetros.** `GridSearchCV(TimeSeriesSplit(n_splits=5, gap=h))`
   dentro do bloco de ajuste, scoring `average_precision`. Grids enxutos
   (ver `PARAM_GRIDS` em `treinamento.py`).
4. **Seleção.** Modelo, limiar e calibrador são escolhidos **só na validação**.
   O teste é avaliado **uma vez**.
5. **Baselines são referência**, não candidatos a modelo final. A persistência
   (`score(t) = target(t-1)`) também não é implementável em tempo real: o rótulo
   em `t-1` só é observável em `t-1+h`.
6. **Avaliação primária:** walk-forward expansivo, refit mensal, `gap = h`.
   A avaliação secundária é o split único acima.

## 5. Critério de escolha (declarado antes do número)

> Entre os 8 modelos treinados (DT, KNN, RF, Voting × sem PCA / PCA), escolhe-se
> o de **maior average precision (PR-AUC) na validação**; empate é desempatado
> pelo **menor Brier na validação**; persistindo empate, permanece o primeiro na
> ordem de avaliação dos candidatos (DT sem PCA primeiro, depois DT com PCA,
> KNN sem PCA, ...).

Limiar de decisão: custo declarado **1 crise não prevista = 5 alarmes falsos**
(`custo_fn=5`, `custo_fp=1`), minimizado na validação e aplicado no teste.
Calibração: isotônica ajustada na validação, aplicada no teste.

## 6. Baselines

| Baseline | Definição |
|---|---|
| `dummy` | classe mais frequente (`DummyClassifier(strategy="most_frequent")`) |
| `persistencia` | `score(t) = target(t-1)` |
| `vix` | percentil empírico do VIX no treino (fração de meses do treino com VIX ≤ VIX(t)) |
| `logreg` | regressão logística nas 6 séries cruas, scaler ajustado no treino |

## 7. Resultado no teste (uma rodada, h=12)

Limiar por custo escolhido na validação; score cru. Fonte: `resultados.csv`
(IC 95% por bootstrap em blocos de 12 meses).

| modelo | PCA | PR-AUC val | AUC teste | AUC IC95% | PR-AUC teste | Brier | recall crise | prec. crise | F1 crise |
|---|---|---|---|---|---|---|---|---|---|
| dummy | – | 0,119 | 0,500 | 0,500–0,500 | 0,267 | 0,267 | 0,000 | 0,000 | 0,000 |
| persistencia | – | 0,833 | **0,943** | 0,880–0,986 | **0,862** | 0,044 | 0,917 | 0,917 | 0,917 |
| vix | – | **0,654** | 0,571 | 0,254–0,836 | 0,283 | 0,322 | 0,458 | 0,306 | 0,367 |
| logreg | – | 0,229 | 0,319 | 0,035–0,573 | 0,199 | 0,545 | 1,000 | 0,273 | 0,429 |
| dt_sem_pca | não | 0,119 | 0,424 | 0,200–0,559 | 0,260 | 0,405 | 0,250 | 0,182 | 0,211 |
| dt_pca | sim | 0,119 | 0,490 | 0,336–0,598 | 0,312 | 0,245 | 0,250 | 0,231 | 0,240 |
| knn_sem_pca | não | 0,119 | 0,258 | 0,044–0,441 | 0,185 | 0,311 | 0,042 | 0,032 | 0,036 |
| knn_pca | sim | 0,119 | 0,434 | 0,158–0,638 | 0,275 | 0,304 | 0,375 | 0,209 | 0,269 |
| rf_sem_pca | não | 0,086 | 0,391 | 0,075–0,596 | 0,215 | 0,230 | 0,292 | 0,152 | 0,200 |
| rf_pca | sim | 0,087 | 0,515 | 0,267–0,676 | 0,306 | 0,203 | 0,000 | 0,000 | 0,000 |
| voting_sem_pca | não | 0,080 | 0,300 | 0,014–0,551 | 0,196 | 0,306 | 0,750 | 0,265 | 0,391 |
| voting_pca | sim | 0,083 | 0,513 | 0,172–0,748 | 0,301 | 0,213 | 0,042 | 0,333 | 0,074 |

Baseline de acurácia no teste (classe majoritária): **73,3%** (`dummy`,
`resultados.csv`).

**Calibração isotônica:** com 5 positivos na validação, o calibrador colapsa as
probabilidades para a prevalência da validação (0,119) na maioria dos modelos —
Brier calibrado em 0,213–0,217 para 9 dos 12 (logreg 0,197; VIX 0,302;
persistência 0,044), pior que o Brier cru de vários deles (`resultados.csv` →
`brier_cru`, `brier_calibrado`). Só o baseline de VIX melhora na validação
(0,199 → 0,037); no teste, 0,322 → 0,302.

## 8. Walk-forward (avaliação primária)

Janela expansiva, refit mensal, `gap = 12`, início com 100 meses de treino
(primeira previsão: 2004-04). Fonte: `wf_metricas.csv`.

| modelo | AUC (188 meses) | PR-AUC | Brier | recall crise | AUC no teste (90) |
|---|---|---|---|---|---|
| persistencia | 0,956 | 0,887 | 0,032 | 0,933 | 0,943 |
| vix | **0,618** | **0,323** | 0,277 | 0,622 | **0,593** |
| logreg | 0,400 | 0,194 | 0,346 | 0,133 | 0,298 |
| dt | 0,317 | 0,183 | 0,421 | 0,022 | 0,340 |
| knn | 0,261 | 0,194 | 0,289 | 0,000 | 0,197 |
| rf | 0,285 | 0,166 | 0,245 | 0,022 | 0,366 |
| voting | 0,221 | 0,156 | 0,285 | 0,000 | 0,223 |

O walk-forward é pior que o split único para todos os modelos, e **todos os
modelos treinados ficam abaixo de 0,5 de AUC** — pior que aleatório. O único
método acima de 0,5, sem usar o rótulo defasado, é o baseline de VIX.

### Recall por episódio (janela de 12 meses antes do onset)

Fonte: `wf_episodios.csv`.

| episódio | meses na janela | RF | VIX | persistência |
|---|---|---|---|---|
| 1990-07 S&L | 0 (fora do WF) | – | – | – |
| 1997-07 Ásia/LTCM | 0 (fora do WF) | – | – | – |
| 2000-03 Dotcom | 0 (fora do WF) | – | – | – |
| 2007-08 GFC | 12 | 0,000 | 0,083 | 0,917 |
| 2010-04 Dívida soberana | 9 | 0,000 | 1,000 | 1,000 |
| 2020-02 COVID | 12 | 0,000 | 0,500 | 0,917 |
| 2022-03 Choque inflacionário | 12 | 0,083 | 1,000 | 0,917 |

Os três primeiros episódios ficam antes do início do walk-forward (mínimo de 100
meses de treino), portanto não são avaliáveis nesse protocolo.

### Recall por bloco de anos

Fonte: `wf_blocos_anos.csv`.

| bloco | meses | AUC RF | recall RF | AUC VIX | recall VIX |
|---|---|---|---|---|---|
| 2000-2009 | 46 | 0,099 | 0,000 | 0,599 | 0,389 |
| 2010-2019 | 91 | 0,301 | 0,000 | 0,656 | 0,643 |
| 2020-2025 | 51 | 0,162 | 0,077 | 0,599 | 0,923 |

## 9. Curva de purge

Random Forest sem PCA, mesmo split, purge de 0 a 12 meses. Fonte:
`purge_curve.csv`.

| purge | AUC | PR-AUC | Brier |
|---|---|---|---|
| 0 | 0,258 | 0,189 | 0,280 |
| 1 | 0,266 | 0,190 | 0,272 |
| 3 | 0,259 | 0,190 | 0,273 |
| 6 | 0,256 | 0,189 | 0,276 |
| 9 | 0,271 | 0,191 | 0,267 |
| 12 | 0,284 | 0,194 | 0,264 |

A curva é **plana** e toda abaixo de 0,5: não há inflação de AUC por
sobreposição de rótulos a remover — e também não há sinal. Contraste com a
hipótese da seção 1.6 do plano (0,776 em h=3): com o alvo de onset, o padrão
não se reproduz.

## 10. Horizontes

Fonte: `horizontes.csv` (split 70/30, purge = h).

| h | purge | positivos no teste | AUC RF | PR-AUC RF | AUC logreg |
|---|---|---|---|---|---|
| 3 | 3 | 6 | 0,492 | 0,072 | 0,444 |
| 6 | 6 | 12 | 0,378 | 0,110 | 0,408 |
| 12 | 12 | 24 | 0,284 | 0,194 | 0,319 |

Com o alvo de onset **não há sinal em nenhum horizonte**, e a AUC não decresce
com h de forma limpa. A queda de AUC observada no estudo antigo (1.6 do plano)
não se repete neste dataset.

## 11. Modelo escolhido

Critério: maior PR-AUC na validação, desempate por Brier (seção 5).

**Escolhido: `dt_sem_pca`** — Decision Tree, sem PCA, `max_depth=3`,
`min_samples_leaf=1`. PR-AUC validação 0,119 (empatado com `dt_pca`,
`knn_sem_pca` e `knn_pca`; desempate pelo Brier de validação). Artefatos:
`modelo_final.joblib`, `scaler.joblib`, `pca.joblib` (a PCA dumpada é a
ajustada no treino; `dataset.json` → `pca_usado_pelo_modelo_final = false`).

**Por que um modelo ruim foi escolhido:** porque o critério foi declarado antes
do número e a validação não separou os modelos (todos em 0,08–0,12 de PR-AUC,
contra 0,65 do VIX). Trocar o critério depois de ver o teste seria exatamente o
que este protocolo proíbe.

**Nenhum vencedor é declarado.** No teste, `dt_sem_pca` tem AUC 0,424
(IC 95% 0,200–0,559); o baseline de VIX tem 0,571 (IC 0,254–0,836) e o
walk-forward confirma (0,317 vs 0,618). Todos os intervalos cruzam 0,5. A
conclusão honesta é: **nenhum modelo treinado superou o baseline de VIX, e
nenhum superou o acaso de forma estatisticamente distinguível.**

A persistência (AUC 0,943) não é um resultado de previsão: com rótulos de janela
de 12 meses, `target(t-1)` e `target(t)` compartilham 11 meses de janela. Ela
mede sobreposição de rótulos — que é precisamente o artefato que o alvo de
onset e o purge deveriam remover. É reportada para deixar isso explícito.

## 12. Leitura do resultado

1. Em h=12 não há sinal utilizável nos modelos treinados com 1990–2015.
2. O sinal que existe no teste é capturado por uma regra simples e sem
   treino (percentil de VIX) e não pelas árvores/vizinhos.
3. O purge não muda nada porque não havia vazamento a remover nesse split.
4. O achado metodológico do trabalho continua válido, mas o número muda: a curva
   de purge é plana, não decrescente; e o horizonte curto (3–6 meses) também não
   apresenta sinal com o alvo de onset.

## 13. Limitações

- **Validação com 5 positivos.** Isotônica e limiar de custo são instáveis;
  a calibração colapsa para a prevalência. Um `Platt` ou validação maior seriam
  preferíveis; o protocolo atual não permite.
- **Teste com 24 positivos em 2 episódios** (COVID e choque inflacionário). A AUC
  do teste é, na prática, a média de desempenho em duas crises.
- **Walk-forward não cobre 1990, 1997 e 2000** (mínimo de 100 meses de treino).
- **Persistência não é causal** para um alvo que olha 12 meses à frente: um
  operador em `t` não conhece `target(t-1)`.
- **Permutation importance** (`importancia.csv`) foi calculada no teste, apenas
  para interpretação; não foi usada para selecionar nada. A importância do RF
  sem PCA é dominada por `industrial_production_yoy` e `inflation_yoy`.
- **Sem validação externa.** Não há dados fora dos EUA nem outro período.

## 14. Reprodutibilidade

```bash
cd treinamento-modelos-base-nova
source env/bin/activate
cp ../etl/build/data/processed/dataset_v2.csv raw/
python treinamento.py --dataset raw/dataset_v2.csv --horizon 12
python validacao_walk_forward.py
```

Determinismo: `random_state=42` em todos os estimadores, splits e bootstraps;
`TimeSeriesSplit(gap=h)`; nenhuma amostragem aleatória além do bootstrap com
seed fixa.
