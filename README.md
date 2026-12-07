# Treinamento ML — onset de crises financeiras

Treino e avaliação de classificadores binários para prever **se uma crise começa nos
próximos h meses** (`h = 3, 6, 12`), a partir de 14 indicadores macro-financeiros
(6 séries + variações diff/mom/yoy).

O alvo é de **onset**: meses dentro de crise são removidos do conjunto de
modelagem, e as últimas `h` linhas também (não têm rótulo observável). A regra
completa está em `MODEL_CARD.md` e é gerada pelo ETL (`etl/app/targets.py`).

## Arquivos

| Arquivo | Papel |
|---|---|
| `treinamento.py` | split 70/30 com purge, ajuste/validação, grids, teste único, artefatos |
| `avaliacao.py` | métricas, limiar por custo, bootstrap em blocos, calibração, curvas, PNGs |
| `baselines.py` | dummy, persistência, VIX, regressão logística |
| `validacao_walk_forward.py` | walk-forward mensal, recall por episódio, curva de purge, horizontes |
| `MODEL_CARD.md` | protocolo, critério de escolha, resultados e limitações |
| `raw/dataset_v2.csv` | dataset de modelagem (cópia de `etl/build/data/processed/dataset_v2.csv`) |
| `model_training.ipynb`, `model_training_grid_search.ipynb` | notebooks antigos (exploração; **não** são fonte de números) |
| `output/run_<YYYY-MM-DD>/` | artefatos de uma rodada |

## Dataset

`raw/dataset_v2.csv` — 299 linhas, 1990-02 a 2025-09, colunas `date`, 14 features,
`target_3m`, `target_6m`, `target_12m`. Positivos: 21 / 41 / 74 (7,0% / 13,7% / 24,7%).

O arquivo é copiado da saída do ETL e nunca editado à mão. O hash da rodada fica em
`output/run_<id>/dataset.json`.

| Grupo | Variáveis |
|---|---|
| Crédito | `credit_spread`, `credit_spread_diff` |
| Produção | `industrial_production`, `industrial_production_mom`, `industrial_production_yoy` |
| Inflação | `price_index`, `inflation_mom`, `inflation_yoy` |
| Juros | `real_interest`, `real_interest_diff` |
| Volatilidade | `volatility_index`, `volatility_index_mom` |
| Curva de juros | `yield_curve_slope`, `yield_curve_slope_diff` |

## Como rodar

Com o ETL já publicado no S3 (nada de copiar CSV à mão):

```bash
source env/bin/activate
export AWS_PROFILE=faculdade           # credenciais do Learner Lab
export DATA_BUCKET=crisis-tcc-data-<conta>

python treinamento.py \
  --dataset s3://$DATA_BUCKET/processed/dataset_v2.csv \
  --horizon 12 --upload
```

`--upload` grava a rodada em `s3://$DATA_BUCKET/artifacts/<run_id>/` e atualiza
`artifacts/latest.json`. Lendo do S3, o script confere o `sha256` do CSV com o
`processed/latest.json` do ETL e aborta se não bater.

Offline, a partir de uma cópia local, o fluxo antigo continua igual:

```bash
cp ../etl/build/data/processed/dataset_v2.csv raw/
python treinamento.py --dataset raw/dataset_v2.csv --horizon 12
python validacao_walk_forward.py
```

### Na AWS (Lambda de treino)

A Lambda `crisis-tcc-treino` roda a mesma `run()` a partir do dataset no S3. É
imagem de container porque scikit-learn + scipy passam do limite de 250 MB do
pacote zip.

```bash
cd infra
./build.sh                                       # docker build + push; imprime a URI
terraform init
terraform apply -var="image_uri=<URI impressa pelo build.sh>"
```

Quem dispara no dia a dia é a Lambda do ETL (invocação assíncrona depois de
gravar um mês novo). No fim do treino a mesma função publica o payload do
serving (`backtest/MM_AAAA.json`), então o painel atualiza sem passo manual.
Para rodar à mão:

```bash
aws lambda invoke --function-name crisis-tcc-treino \
  --payload '{"run_id":"demo"}' /tmp/treino.json && cat /tmp/treino.json
```

O build da imagem monta o contexto achatado em `infra/build/ctx` e inclui
`model.py`/`publicacao.py` copiados de `crisis-prediction-poc/`: é de lá que
vem a avaliação que gera o payload. Mudou esses arquivos, rebuild a imagem.


Ambos escrevem em `output/run_<YYYY-MM-DD>/`. A rodada oficial é a que estiver no
`MODEL_CARD.md`. `validacao_walk_forward.py` reaproveita os hiperparâmetros de
`output/run_<id>/dataset.json` quando eles existem.

Outros horizontes:

```bash
python treinamento.py --dataset raw/dataset_v2.csv --horizon 3
python treinamento.py --dataset raw/dataset_v2.csv --horizon 6
```

### Argumentos

| Script | Argumento | Descrição | Padrão |
|---|---|---|---|
| ambos | `--dataset` | CSV de entrada | `./raw/dataset_v2.csv` |
| ambos | `--output-dir` | diretório base | `./output` |
| ambos | `--run-id` | nome da pasta da rodada | data atual (BR) |
| `treinamento.py` | `--horizon` | 3, 6 ou 12 | 12 |
| `treinamento.py` | `--no-plots` | não gera PNGs | — |
| `treinamento.py` | `--upload` | publica a rodada em `s3://$DATA_BUCKET/artifacts/<run_id>/` | — |
| `treinamento.py` | `--no-upload` | aceito por compatibilidade; o padrão é não publicar | — |
| `validacao_walk_forward.py` | `--min-train` | meses mínimos de treino | 100 |

`--dataset` aceita caminho local ou `s3://bucket/chave`. Lendo do S3, o script confere o
`sha256` do CSV com o `processed/latest.json` publicado pelo ETL e aborta se não bater
(dataset desatualizado ou consolidado fora de sincronia com as partições).

## Protocolo em uma linha

Split 70/30 com purge de `h` meses → ajuste (80%) e validação (20%) com purge de
`h` → `GridSearchCV(TimeSeriesSplit(5, gap=h))` no ajuste → modelo, limiar por
custo e calibrador escolhidos na validação → teste avaliado uma vez →
walk-forward mensal como avaliação principal. Nada é escolhido no teste.

## Artefatos de uma rodada

```
output/run_<id>/
  dataset.json          # versão, sha256, período, contagens, split, critério, best_params
  resultados.csv/.json  # uma linha por modelo × PCA × métrica (com IC bootstrap)
  calibracao.csv        # bins: previsto médio × observado
  curvas/roc.csv        # fpr/tpr/threshold por modelo
  curvas/pr.csv         # precision/recall/threshold por modelo
  curvas/*.png          # ROC e PR por modelo
  cm/<modelo>.png       # matriz de confusão no limiar aplicado
  importancia.csv       # permutation importance no teste (média ± dp, 30 repetições)
  modelo_final.joblib   # modelo escolhido na validação
  scaler.joblib         # scaler ajustado no treino
  pca.joblib            # PCA(3) ajustada no treino
  walk_forward.csv      # mês, y, score e pred por modelo
  wf_metricas.csv       # métricas por período e modelo
  wf_episodios.csv      # recall na janela de 12 meses antes de cada onset
  wf_blocos_anos.csv    # recall por bloco de anos
  purge_curve.csv       # AUC × meses removidos (0..12)
  horizontes.csv        # h = 3, 6, 12 com purge = h
```

## Dependências

`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib` (ver `requirements.txt`;
`boto3`, `psutil`, `tensorflow`, `seaborn` e `jinja2` restaram de versões anteriores
e não são usados por estes scripts).
