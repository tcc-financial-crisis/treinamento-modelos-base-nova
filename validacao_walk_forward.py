#!/usr/bin/env python3
"""Validacao walk-forward (avaliacao primaria), curva de purge e horizontes.

- Janela expansiva, refit mensal, `gap = horizon`: o modelo que preve o mes t
  usa apenas meses <= t - horizon.
- Comeca quando ha >= 100 meses de treino utilizavel.
- Tabela por episodio (recall nos 12 meses anteriores a cada onset) e por bloco
  de anos.
- purge_curve.csv: Random Forest sem PCA, purge 0..12.
- horizontes.csv: h = 3, 6, 12 com purge = h.

Uso:
    python validacao_walk_forward.py
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import avaliacao as av
from baselines import LogRegBaseline, PersistenciaBaseline, VIXBaseline
from treinamento import ALVOS, FEATURES, PARAMS_FIXOS, _prob, construir

# Onsets declarados em etl/data/crisis_events.csv (fonte: Fase 0).
ONSETS = [
    ("1990-07", "US Recession and S&L Crisis"),
    ("1997-07", "Asian Financial Crisis and LTCM Contagion"),
    ("2000-03", "Dotcom Bust and Corporate Credit Crisis"),
    ("2007-08", "Global Financial Crisis"),
    ("2010-04", "European Sovereign Debt Crisis"),
    ("2020-02", "COVID Recession"),
    ("2022-03", "Inflation Shock and Monetary Tightening Cycle"),
]
MODELOS_WF = ["dt", "knn", "rf", "voting"]
BLOCOS_ANOS = [("1990-1999", 1990, 1999), ("2000-2009", 2000, 2009),
               ("2010-2019", 2010, 2019), ("2020-2025", 2020, 2025)]
SEED = 42


def _data_br() -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%Y-%m-%d")


def carregar_params(run_dir: Path) -> dict:
    """Hiperparametros escolhidos no ajuste da rodada, se existirem."""
    caminho = run_dir / "dataset.json"
    if not caminho.exists():
        return {}
    best = json.loads(caminho.read_text(encoding="utf-8")).get("best_params", {})
    return {k.replace("_sem_pca", ""): v for k, v in best.items() if k.endswith("_sem_pca")}


def walk_forward(df: pd.DataFrame, alvo: str, horizon: int, params: dict, min_train: int = 100) -> pd.DataFrame:
    iniciar = min_train + horizon - 1
    linhas = []
    for i in range(iniciar, len(df)):
        treino = df.iloc[: i - horizon + 1]
        atual = df.iloc[[i]]
        y_tr = treino[alvo]

        linha = {"date": df["date"].iloc[i], "y": int(df[alvo].iloc[i])}
        # persistencia: rotulo do mes anterior
        persistencia = PersistenciaBaseline().fit(treino, y_tr)
        linha["prob_persistencia"] = float(persistencia.predict_proba(atual)[0, 1])
        # logreg nas 6 series cruas
        logreg = LogRegBaseline(SEED).fit(treino, y_tr)
        linha["prob_logreg"] = float(logreg.predict_proba(atual)[0, 1])
        # VIX sozinho: percentil empirico do treino
        vix = VIXBaseline().fit(treino, y_tr)
        linha["prob_vix"] = float(vix.predict_proba(atual)[0, 1])
        for chave in MODELOS_WF:
            modelo = construir(chave, False, params.get(chave, PARAMS_FIXOS[chave]))
            modelo.fit(treino[FEATURES], y_tr)
            linha[f"prob_{chave}"] = float(_prob(modelo, atual[FEATURES])[0])
        linhas.append(linha)
        if (i - iniciar + 1) % 40 == 0:
            print(f"  {i - iniciar + 1}/{len(df) - iniciar} meses")

    preds = pd.DataFrame(linhas)
    for col in [c for c in preds.columns if c.startswith("prob_")]:
        preds[col.replace("prob_", "pred_")] = (preds[col] >= 0.5).astype(int)
    return preds


def metricas_por_periodo(preds: pd.DataFrame, periodo: str) -> list[dict]:
    registros = []
    for col in [c for c in preds.columns if c.startswith("prob_")]:
        modelo = col.replace("prob_", "")
        score = preds[col].to_numpy()
        y = preds["y"].to_numpy()
        m = av.metricas(y, score, 0.5)
        registros.append({
            "periodo": periodo, "modelo": modelo, "inicio": f"{preds['date'].min():%Y-%m}",
            "fim": f"{preds['date'].max():%Y-%m}", "meses": len(preds),
            "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"],
            "accuracy": m["accuracy"], "precision_crise": m["precision_crise"],
            "recall_crise": m["recall_crise"], "f1_crise": m["f1_crise"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
        })
    return registros


def recall_por_episodio(preds: pd.DataFrame) -> pd.DataFrame:
    registros = []
    for inicio_txt, nome in ONSETS:
        inicio = pd.Timestamp(f"{inicio_txt}-01")
        janela = preds[(preds["date"] >= inicio - pd.DateOffset(months=12)) & (preds["date"] < inicio)]
        for col in [c for c in janela.columns if c.startswith("prob_")]:
            modelo = col.replace("prob_", "")
            registros.append({
                "episodio": nome,
                "onset": inicio_txt,
                "meses_na_janela": len(janela),
                "meses_com_rotulo_1": int(janela["y"].sum()) if len(janela) else 0,
                "modelo": modelo,
                "meses_sinalizados": int(janela[col.replace("prob_", "pred_")].sum()) if len(janela) else 0,
                "recall_janela_12m": float(janela[col.replace("prob_", "pred_")].mean()) if len(janela) else np.nan,
                "score_medio": float(janela[col].mean()) if len(janela) else np.nan,
            })
    return pd.DataFrame(registros)


def recall_por_bloco(preds: pd.DataFrame) -> pd.DataFrame:
    registros = []
    for rotulo, ano_ini, ano_fim in BLOCOS_ANOS:
        bloco = preds[(preds["date"].dt.year >= ano_ini) & (preds["date"].dt.year <= ano_fim)]
        if bloco.empty:
            continue
        registros.extend(metricas_por_periodo(bloco, rotulo))
    return pd.DataFrame(registros)


def purge_curve(df: pd.DataFrame, alvo: str, n_treino: int) -> pd.DataFrame:
    teste = df.iloc[n_treino:]
    y_teste = teste[alvo].to_numpy()
    registros = []
    for purge in range(13):
        treino = df.iloc[: n_treino - purge]
        modelo = construir("rf", False, PARAMS_FIXOS["rf"])
        modelo.fit(treino[FEATURES], treino[alvo])
        score = _prob(modelo, teste[FEATURES])
        registros.append({
            "purge_meses": purge,
            "n_treino": len(treino),
            "roc_auc": float(roc_auc_score(y_teste, score)),
            "pr_auc": float(average_precision_score(y_teste, score)),
            "brier": float(brier_score_loss(y_teste, score)),
        })
    return pd.DataFrame(registros)


def horizontes(dataset: Path, n_treino: int) -> pd.DataFrame:
    registros = []
    for h in (3, 6, 12):
        alvo = ALVOS[h]
        df = pd.read_csv(dataset, parse_dates=["date"])[["date", *FEATURES, alvo]].dropna()
        df = df.sort_values("date").reset_index(drop=True)
        treino, teste = df.iloc[: n_treino - h], df.iloc[n_treino:]
        y_teste = teste[alvo].to_numpy()
        for nome, modelo in (
            ("rf_sem_pca", construir("rf", False, PARAMS_FIXOS["rf"])),
            ("logreg", LogRegBaseline(SEED)),
        ):
            modelo.fit(treino[FEATURES], treino[alvo])
            score = _prob(modelo, teste[FEATURES])
            registros.append({
                "horizonte": h,
                "alvo": alvo,
                "purge_meses": h,
                "modelo": nome,
                "n_treino": len(treino),
                "n_teste": len(teste),
                "positivos_teste": int(y_teste.sum()),
                "roc_auc": float(roc_auc_score(y_teste, score)),
                "pr_auc": float(average_precision_score(y_teste, score)),
                "brier": float(brier_score_loss(y_teste, score)),
            })
    return pd.DataFrame(registros)


def parse_args():
    parser = argparse.ArgumentParser(description="Walk-forward, curva de purge e horizontes")
    parser.add_argument("--dataset", default="./raw/dataset_v2.csv")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--horizon", type=int, default=12, choices=sorted(ALVOS))
    parser.add_argument("--min-train", type=int, default=100)
    parser.add_argument("--run-id", default=_data_br())
    parser.add_argument("--extra-features", default="", help="colunas extras do CSV, separadas por vírgula")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extras = [c.strip() for c in args.extra_features.split(",") if c.strip()]
    if extras:
        FEATURES.extend(extras)
    dataset = Path(args.dataset)
    alvo = ALVOS[args.horizon]
    df = pd.read_csv(dataset, parse_dates=["date"])[["date", *FEATURES, alvo]].dropna()
    df = df.sort_values("date").reset_index(drop=True)
    df["y_lag1"] = df[alvo].shift(1).fillna(0).astype(int)

    run_dir = Path(args.output_dir) / f"run_{args.run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    params = carregar_params(run_dir)
    if params:
        print(f"Hiperparametros lidos de {run_dir / 'dataset.json'}")

    print(f"Dataset: {len(df)} meses ({df['date'].min():%Y-%m} a {df['date'].max():%Y-%m})")
    print(f"Walk-forward: janela expansiva, gap={args.horizon}, minimo {args.min_train} meses de treino")

    preds = walk_forward(df, alvo, args.horizon, params, args.min_train)
    n_treino = int(round(len(df) * 0.7))
    inicio_teste = df["date"].iloc[n_treino]

    wf_metricas = pd.DataFrame(
        metricas_por_periodo(preds, "walk-forward completo")
        + metricas_por_periodo(preds[preds["date"] >= inicio_teste], f"teste (>={inicio_teste:%Y-%m})")
        + metricas_por_periodo(preds[preds["date"] < inicio_teste], f"antes do teste (<{inicio_teste:%Y-%m})")
    )
    episodios = recall_por_episodio(preds)
    blocos = recall_por_bloco(preds)

    print("\nCurva de purge (Random Forest sem PCA)...")
    curva = purge_curve(df, alvo, n_treino)
    print("\nHorizontes 3/6/12...")
    tab_horizontes = horizontes(dataset, n_treino)

    preds.assign(date=preds["date"].dt.strftime("%Y-%m-%d")).to_csv(run_dir / "walk_forward.csv", index=False)
    wf_metricas.to_csv(run_dir / "wf_metricas.csv", index=False)
    episodios.to_csv(run_dir / "wf_episodios.csv", index=False)
    blocos.to_csv(run_dir / "wf_blocos_anos.csv", index=False)
    curva.to_csv(run_dir / "purge_curve.csv", index=False)
    tab_horizontes.to_csv(run_dir / "horizontes.csv", index=False)

    with pd.option_context("display.max_columns", None, "display.width", 220):
        print("\n===== Walk-forward: metricas por periodo =====")
        print(wf_metricas.round(3).to_string(index=False))
        print("\n===== Recall na janela de 12 meses antes de cada onset (populacao RF) =====")
        print(episodios[episodios["modelo"] == "rf"].round(3).to_string(index=False))
        print("\n===== Recall por bloco de anos (populacao RF) =====")
        print(blocos[blocos["modelo"] == "rf"].round(3).to_string(index=False))
        print("\n===== Curva de purge =====")
        print(curva.round(4).to_string(index=False))
        print("\n===== Horizontes =====")
        print(tab_horizontes.round(4).to_string(index=False))
    print(f"\nArtefatos em {run_dir}")


if __name__ == "__main__":
    main()
