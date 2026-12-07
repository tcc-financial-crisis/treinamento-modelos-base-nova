"""Handler da Lambda de modelo (imagem de container): treina e publica.

Lê o consolidado do ETL no S3 (`processed/dataset_v2.csv`), treina, publica a
rodada em `artifacts/<run_id>/` e, no fim, monta o payload do serving
(`backtest/MM_AAAA.json`) com os hiperparâmetros dessa rodada. Depois disso o
painel já serve o mês novo, sem passo manual.

Evento: `{"run_id": "..."}` só nomeia a rodada.
"""

import os
from pathlib import Path

import boto3

import treinamento
from publicacao import publicar


def lambda_handler(event, context):
    bucket = os.getenv("DATA_BUCKET")
    if not bucket:
        raise RuntimeError("DATA_BUCKET nao definido")
    chave = os.getenv("DATASET_KEY", "processed/dataset_v2.csv")
    dataset = os.getenv("DATASET") or f"s3://{bucket}/{chave}"

    resumo = treinamento.run(
        dataset=dataset,
        output_dir=Path(os.getenv("OUT_DIR", "/tmp/treino")),
        horizon=int(os.getenv("HORIZON", "12")),
        plots=False,
        run_id=(event or {}).get("run_id") or treinamento._data_br(),
        upload=True,
        bucket=bucket,
    )
    resumo["publicacao"] = publicar(boto3.client("s3"), bucket)
    return resumo
