#!/usr/bin/env python3
"""Treino e avaliacao honesta de modelos de onset de crise.

Protocolo (Fase 1 do PLANO-CORRECAO.md):
- split cronologico 70/30 com purge de `horizon` meses entre treino e teste;
- dentro do treino: bloco de ajuste (80%) e validacao (20%), com purge de
  `horizon` meses entre eles;
- hiperparametros via GridSearchCV(TimeSeriesSplit(5, gap=horizon)) so no ajuste;
- escolha de modelo, limiar por custo e calibrador isotonic so na validacao;
- teste avaliado uma unica vez.

Uso:
    python treinamento.py --dataset raw/dataset_v2.csv --horizon 12
    python treinamento.py --dataset s3://$DATA_BUCKET/processed/dataset_v2.csv --upload
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import avaliacao as av
from baselines import adicionar_lag, construir_baselines

FEATURES = [
    "credit_spread",
    "credit_spread_diff",
    "industrial_production",
    "industrial_production_mom",
    "industrial_production_yoy",
    "price_index",
    "inflation_mom",
    "inflation_yoy",
    "real_interest",
    "real_interest_diff",
    "volatility_index",
    "volatility_index_mom",
    "yield_curve_slope",
    "yield_curve_slope_diff",
]
ALVOS = {3: "target_3m", 6: "target_6m", 12: "target_12m"}
MODELOS = {
    "dt": "Decision Tree",
    "knn": "KNN",
    "rf": "Random Forest",
    "voting": "Voting",
}
PARAM_GRIDS = {
    "dt": {
        "model__max_depth": [3, 5, 7],
        "model__min_samples_leaf": [1, 3],
        "model__class_weight": [None, "balanced"],
    },
    "knn": {
        "model__n_neighbors": [5, 9, 15],
        "model__weights": ["distance"],
    },
    "rf": {
        "model__n_estimators": [200],
        "model__max_depth": [3, 5],
        "model__min_samples_leaf": [3],
        "model__class_weight": [None, "balanced"],
    },
    "voting": {
        "model__weights": [None, [1, 1, 2, 1]],
    },
}
PARAMS_FIXOS = {
    "dt": {"max_depth": 3, "min_samples_leaf": 3, "class_weight": "balanced"},
    "knn": {"n_neighbors": 9, "weights": "distance"},
    "rf": {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 3, "class_weight": "balanced"},
    "voting": {"weights": None},
}
BASELINES = {"dummy", "persistencia", "vix", "logreg"}
SEED = 42
DEFAULT_DATASET = "./raw/dataset_v2.csv"


def _data_br() -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%Y-%m-%d")


def _voting_base() -> list:
    return [
        ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance")),
        ("dt", DecisionTreeClassifier(max_depth=3, random_state=SEED)),
        ("rf", RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED, n_jobs=1)),
        ("logreg", LogisticRegression(max_iter=1000, random_state=SEED)),
    ]


def _estimador(nome: str):
    if nome == "dt":
        return DecisionTreeClassifier(random_state=SEED)
    if nome == "knn":
        return KNeighborsClassifier()
    if nome == "rf":
        return RandomForestClassifier(random_state=SEED, n_jobs=1)
    if nome == "voting":
        return VotingClassifier(estimators=_voting_base(), voting="soft")
    raise ValueError(nome)


def construir(nome: str, pca: bool, params: dict | None = None) -> Pipeline:
    """Pipeline com scaler (e PCA opcional) dentro, para ajustar em cada fold."""
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=3, random_state=SEED)))
    steps.append(("model", _estimador(nome)))
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipe


def _prob(estimador, X) -> np.ndarray:
    proba = estimador.predict_proba(X)
    classes = list(getattr(estimador, "classes_", [0, 1]))
    return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))


def _ler_dataset(origem: str) -> bytes:
    """CSV do dataset: caminho local ou s3://bucket/chave."""
    if not origem.startswith("s3://"):
        return Path(origem).read_bytes()
    import boto3

    bucket, _, chave = origem[5:].partition("/")
    return boto3.client("s3").get_object(Bucket=bucket, Key=chave)["Body"].read()


def _sha_publicado(origem: str) -> str | None:
    """sha256 registrado pelo ETL em processed/latest.json (só para origem no S3)."""
    if not origem.startswith("s3://"):
        return None
    import boto3
    from botocore.exceptions import ClientError

    bucket, _, chave = origem[5:].partition("/")
    prefixo = chave.rsplit("/", 1)[0]
    try:
        corpo = boto3.client("s3").get_object(
            Bucket=bucket, Key=f"{prefixo}/latest.json"
        )["Body"].read()
    except ClientError:
        return None
    return json.loads(corpo)["sha256"]


def carregar(conteudo: bytes, horizon: int) -> pd.DataFrame:
    alvo = ALVOS[horizon]
    df = pd.read_csv(BytesIO(conteudo), parse_dates=["date"])
    df = df[["date", *FEATURES, *ALVOS.values()]].dropna().sort_values("date").reset_index(drop=True)
    return df


def dividir(df: pd.DataFrame, alvo: str, horizon: int, test_size=0.3, val_size=0.2, min_pos_validacao=5) -> dict:
    """Split 70/30 com purge; dentro do treino, ajuste/validacao com purge.

    Regra declarada: a validacao comeca nos ultimos 20% do bloco de treino e e
    expandida para tras ate conter ao menos `min_pos_validacao` positivos. Sem
    isso, 2003-2006 nao tem onset e nao existe validacao com classe positiva.
    """
    n = len(df)
    n_treino_bruto = int(round(n * (1 - test_size)))
    treino = df.iloc[:n_treino_bruto]
    teste = df.iloc[n_treino_bruto:]
    treino_util = treino.iloc[: max(1, n_treino_bruto - horizon)]

    idx_val = int(round(len(treino_util) * (1 - val_size)))
    expandida = False
    while idx_val > 0 and treino_util[alvo].iloc[idx_val:].sum() < min_pos_validacao:
        idx_val -= 1
        expandida = True
    ajuste = treino_util.iloc[: max(1, idx_val - horizon)]
    validacao = treino_util.iloc[idx_val:]
    return {
        "ajuste": ajuste,
        "validacao": validacao,
        "treino": treino_util,
        "teste": teste,
        "validacao_expandida": expandida,
    }


def _intervalo(frame: pd.DataFrame) -> str:
    return f"{frame['date'].min():%Y-%m} a {frame['date'].max():%Y-%m}"


def _ajustar(
    nome: str,
    pca: bool,
    X: pd.DataFrame,
    y: pd.Series,
    horizon: int,
) -> tuple[Pipeline, dict, float]:
    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    grid = GridSearchCV(
        construir(nome, pca),
        PARAM_GRIDS[nome],
        cv=cv,
        scoring="average_precision",
        n_jobs=1,
        refit=True,
    )
    grid.fit(X, y)
    params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    return grid.best_estimator_, params, float(grid.best_score_)


def _hashear(conteudo: bytes) -> str:
    return hashlib.sha256(conteudo).hexdigest()


def _tabela_stdout(df: pd.DataFrame) -> str:
    colunas = [
        "nome", "pca", "ap_validacao", "threshold_val", "roc_auc", "pr_auc",
        "brier", "recall_crise", "precision_crise", "f1_crise",
    ]
    return df[colunas].round(3).to_string(index=False)


def run(
    dataset: str,
    output_dir: Path,
    horizon: int,
    plots: bool,
    run_id: str,
    upload: bool = False,
    bucket: str | None = None,
) -> dict:
    alvo = ALVOS[horizon]
    conteudo = _ler_dataset(dataset)
    sha_dataset = _hashear(conteudo)
    esperado = _sha_publicado(dataset)
    if esperado and esperado != sha_dataset:
        raise SystemExit(
            f"dataset {dataset} nao corresponde ao sha256 publicado pelo ETL "
            f"({sha_dataset[:12]} != {esperado[:12]}): rode o ETL de novo"
        )
    df = carregar(conteudo, horizon)
    partes = dividir(df, alvo, horizon)
    ajuste, validacao, treino, teste = partes["ajuste"], partes["validacao"], partes["treino"], partes["teste"]

    X_base = adicionar_lag(df, alvo)
    pos = {k: (partes[k].index[0], partes[k].index[-1]) for k in ("ajuste", "validacao", "treino", "teste")}
    Xfeat = df[FEATURES]
    Xb = X_base[FEATURES + ["y_lag1"]]
    fatias = {
        k: {"X": Xfeat.iloc[a : b + 1], "Xbase": Xb.iloc[a : b + 1], "y": df[alvo].iloc[a : b + 1], "df": df.iloc[a : b + 1]}
        for k, (a, b) in pos.items()
    }

    run_dir = Path(output_dir) / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "cm").mkdir(exist_ok=True)
    (run_dir / "curvas").mkdir(exist_ok=True)

    print(f"Dataset: {len(df)} meses ({_intervalo(df)}) | alvo={alvo} | positivos={int(df[alvo].sum())}")
    print(
        f"Ajuste: {len(ajuste)} ({_intervalo(ajuste)}) | "
        f"Validacao: {len(validacao)} ({_intervalo(validacao)}) | "
        f"Treino refit: {len(treino)} ({_intervalo(treino)}) | "
        f"Teste: {len(teste)} ({_intervalo(teste)}) | "
        f"purge={horizon} entre cada bloco"
    )
    if partes["validacao_expandida"]:
        print("Validacao expandida para tras ate conter >=5 positivos (ultimos 20% nao tinham nenhum).")

    y_ajuste = fatias["ajuste"]["y"]
    y_val = fatias["validacao"]["y"]
    y_treino = fatias["treino"]["y"]
    y_teste = fatias["teste"]["y"]

    candidatos: dict[str, dict] = {}

    # 4 baselines (sem PCA)
    for chave, baseline in construir_baselines(SEED).items():
        baseline.fit(fatias["ajuste"]["Xbase"], y_ajuste)
        score_val = _prob(baseline, fatias["validacao"]["Xbase"])
        final = construir_baselines(SEED)[chave]
        final.fit(fatias["treino"]["Xbase"], y_treino)
        score_teste = _prob(final, fatias["teste"]["Xbase"])
        candidatos[chave] = {
            "nome": f"Baseline {chave}", "chave": chave, "pca": False,
            "modelo_val": baseline, "modelo_treino": final,
            "score_val": score_val, "score_teste": score_teste, "params": {},
        }

    # 4 algoritmos x (sem PCA, com PCA)
    for chave, rotulo in MODELOS.items():
        for pca in (False, True):
            nome = f"{chave}_{'pca' if pca else 'sem_pca'}"
            modelo_val, params, _ = _ajustar(
                chave, pca, fatias["ajuste"]["X"], y_ajuste, horizon
            )
            final = construir(chave, pca, params)
            final.fit(fatias["treino"]["X"], y_treino)
            candidatos[nome] = {
                "nome": f"{rotulo} ({'PCA' if pca else 'sem PCA'})",
                "chave": chave,
                "pca": pca,
                "modelo_val": modelo_val,
                "modelo_treino": final,
                "score_val": _prob(modelo_val, fatias["validacao"]["X"]),
                "score_teste": _prob(final, fatias["teste"]["X"]),
                "params": params,
            }
            print(f"  {nome}: AP(val)={average_precision_score(y_val, candidatos[nome]['score_val']):.3f} params={params}")

    # ---- selecao na validacao (AP; desempate por Brier) ----
    for cand in candidatos.values():
        cand["ap_validacao"] = float(average_precision_score(y_val, cand["score_val"]))
        cand["brier_validacao"] = float(brier_score_loss(y_val, cand["score_val"]))
        cand["threshold_val"], cand["custo_val"] = av.limiar_por_custo(y_val, cand["score_val"])
    # Baselines sao referencia, nao candidatos a modelo final. Persistencia, alem
    # disso, nao e causal (score(t)=target(t-1) exige desfechos ate t-1+h).
    selecionaveis = [k for k in candidatos if k not in BASELINES]
    escolhido = min(
        selecionaveis,
        key=lambda k: (-candidatos[k]["ap_validacao"], candidatos[k]["brier_validacao"]),
    )
    print(f"\nModelo escolhido na validacao (criterio: maior AP, desempate menor Brier; baselines fora): {escolhido}")

    # ---- teste: reportado uma vez ----
    resultados = []
    calib_rows = []
    roc_list, pr_list = [], []
    for nome, cand in candidatos.items():
        cal = av.calibrar(y_val, cand["score_val"], y_teste, cand["score_teste"], cand["threshold_val"])
        thr_cal = cal.get("threshold_val_calibrado", cand["threshold_val"])
        # primario: score cru no limiar escolhido na validacao (rocauc/pr_auc nao
        # mudam com isotonica; a calibracao e reportada em colunas proprias)
        m = av.metricas(y_teste, cand["score_teste"], cand["threshold_val"])
        m_cal = av.metricas(y_teste, cal["score_test_calibrado"], thr_cal)
        m05 = av.metricas(y_teste, cand["score_teste"], 0.5)
        roc_ic = av.bootstrap_ic(y_teste, cand["score_teste"], "roc_auc")
        pr_ic = av.bootstrap_ic(y_teste, cand["score_teste"], "pr_auc")
        resultados.append({
            "modelo": nome,
            "nome": cand["nome"],
            "pca": cand["pca"],
            "alvo": alvo,
            "horizonte": horizon,
            "params": json.dumps(cand["params"]),
            "ap_validacao": cand["ap_validacao"],
            "brier_validacao": cand["brier_validacao"],
            "threshold_val": cand["threshold_val"],
            "threshold_aplicado": cand["threshold_val"],
            "custo_esperado_val": cand["custo_val"],
            **m,
            "brier_cru": cal["brier_teste_antes"],
            "brier_calibrado": cal["brier_teste_depois"],
            "threshold_calibrado": thr_cal,
            "recall_crise_calibrado": m_cal["recall_crise"],
            "precision_crise_calibrado": m_cal["precision_crise"],
            "f1_crise_calibrado": m_cal["f1_crise"],
            "brier_val_antes": cal["brier_val_antes"],
            "brier_val_depois": cal["brier_val_depois"],
            "f1_crise_thr05": m05["f1_crise"],
            "recall_crise_thr05": m05["recall_crise"],
            "precision_crise_thr05": m05["precision_crise"],
            "roc_auc_ic95_inf": roc_ic[0],
            "roc_auc_ic95_sup": roc_ic[1],
            "pr_auc_ic95_inf": pr_ic[0],
            "pr_auc_ic95_sup": pr_ic[1],
        })

        bins = av.bins_calibracao(y_teste, cal["score_test_calibrado"])
        bins.insert(0, "modelo", nome)
        calib_rows.append(bins)

        roc_df, pr_df = av.curvas_csv(y_teste, cand["score_teste"])
        roc_df.insert(0, "modelo", nome)
        pr_df.insert(0, "modelo", nome)
        roc_list.append(roc_df)
        pr_list.append(pr_df)

        if plots:
            pred = (cand["score_teste"] >= cand["threshold_val"]).astype(int)
            av.matriz_confusao_png(y_teste, pred, run_dir / "cm" / f"{nome}.png", f"{cand['nome']} | limiar {cand['threshold_val']:.2f}")
            av.curva_png("roc", y_teste, cand["score_teste"], run_dir / "curvas" / f"roc_{nome}.png", f"ROC - {cand['nome']}")
            av.curva_png("pr", y_teste, cand["score_teste"], run_dir / "curvas" / f"pr_{nome}.png", f"PR - {cand['nome']}")

    df_res = pd.DataFrame(resultados)
    df_res.to_csv(run_dir / "resultados.csv", index=False)
    df_res.to_json(run_dir / "resultados.json", orient="records", indent=2, force_ascii=False)
    pd.concat(calib_rows, ignore_index=True).to_csv(run_dir / "calibracao.csv", index=False)
    pd.concat(roc_list, ignore_index=True).to_csv(run_dir / "curvas" / "roc.csv", index=False)
    pd.concat(pr_list, ignore_index=True).to_csv(run_dir / "curvas" / "pr.csv", index=False)

    # ---- importancias (permutation no teste, interpretacao apenas) ----
    alvo_imp = escolhido if escolhido in candidatos and not escolhido.startswith(("dummy", "persistencia", "vix", "logreg")) else "rf_sem_pca"
    modelo_imp = candidatos[alvo_imp]["modelo_treino"]
    imp = permutation_importance(
        modelo_imp, fatias["teste"]["X"], y_teste,
        scoring="roc_auc", n_repeats=30, random_state=SEED, n_jobs=1,
    )
    pd.DataFrame({
        "modelo": alvo_imp,
        "feature": FEATURES,
        "importancia_media": imp.importances_mean,
        "importancia_dp": imp.importances_std,
    }).sort_values("importancia_media", ascending=False).to_csv(run_dir / "importancia.csv", index=False)

    # ---- artefatos do modelo final ----
    joblib.dump(candidatos[escolhido]["modelo_treino"], run_dir / "modelo_final.joblib")
    scaler_ref = StandardScaler().fit(fatias["treino"]["X"])
    pca_ref = PCA(n_components=3, random_state=SEED).fit(scaler_ref.transform(fatias["treino"]["X"]))
    joblib.dump(scaler_ref, run_dir / "scaler.joblib")
    joblib.dump(pca_ref, run_dir / "pca.joblib")

    # ---- dataset.json ----
    dataset_info = {
        "dataset": dataset,
        "dataset_versao": "v2 (alvo de onset)",
        "sha256": sha_dataset,
        "periodo": {"inicio": f"{df['date'].min():%Y-%m}", "fim": f"{df['date'].max():%Y-%m}"},
        "linhas": int(len(df)),
        "alvo": alvo,
        "horizonte": horizon,
        "positivos": {h: int(df[a].sum()) for h, a in ALVOS.items()},
        "split": {
            "ajuste": {"meses": len(ajuste), "periodo": _intervalo(ajuste)},
            "validacao": {"meses": len(validacao), "periodo": _intervalo(validacao)},
            "treino_refit": {"meses": len(treino), "periodo": _intervalo(treino)},
            "teste": {"meses": len(teste), "periodo": _intervalo(teste), "positivos": int(y_teste.sum())},
            "purge_meses": horizon,
            "regra_validacao": "ultimos 20% do treino, expandidos para tras ate >=5 positivos",
            "validacao_expandida": bool(partes["validacao_expandida"]),
            "positivos_validacao": int(y_val.sum()),
        },
        "modelo_escolhido": escolhido,
        "criterio_selecao": "maior average_precision na validacao entre os 8 modelos treinados; desempate por menor Brier; baselines sao referencia",
        "pca_usado_pelo_modelo_final": bool(candidatos[escolhido]["pca"]),
        "limiar_custo": {"custo_fn": 5, "custo_fp": 1},
        "random_state": SEED,
        "best_params": {nome: c["params"] for nome, c in candidatos.items() if c["params"]},
        "gerado_em": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "dataset.json").write_text(json.dumps(dataset_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== RESULTADOS NO TESTE (uma rodada, sem ajuste posterior) =====")
    print(_tabela_stdout(df_res))
    print(f"\nArtefatos em {run_dir}")
    resumo = {"run_id": run_id, "output_dir": str(run_dir), "modelo_escolhido": escolhido}
    if upload:
        if not bucket:
            raise SystemExit("--upload exige a variavel de ambiente DATA_BUCKET")
        resumo["s3"] = _publicar(
            run_dir,
            run_id,
            bucket,
            {
                "run_id": run_id,
                "dataset": dataset,
                "dataset_sha256": sha_dataset,
                "modelo_escolhido": escolhido,
            },
        )
    return resumo


def _publicar(run_dir: Path, run_id: str, bucket: str, resumo: dict) -> dict:
    """Sobe a rodada inteira para artifacts/<run_id>/ e aponta artifacts/latest.json."""
    import boto3

    s3 = boto3.client("s3")
    prefixo = f"artifacts/{run_id}"
    for caminho in sorted(run_dir.rglob("*")):
        if caminho.is_file():
            s3.upload_file(
                str(caminho), bucket, f"{prefixo}/{caminho.relative_to(run_dir).as_posix()}"
            )
    ponteiro = {
        **resumo,
        "prefixo": f"{prefixo}/",
        "gerado_em": datetime.now(timezone.utc).isoformat(),
    }
    s3.put_object(
        Bucket=bucket,
        Key="artifacts/latest.json",
        Body=json.dumps(ponteiro, ensure_ascii=False).encode("utf-8"),
    )
    print(f"Rodada publicada em s3://{bucket}/{prefixo}/")
    return {"bucket": bucket, "prefixo": f"{prefixo}/"}


def parse_args():
    parser = argparse.ArgumentParser(description="Treino de classificadores de onset de crise")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="caminho local ou s3://bucket/chave")
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--horizon", type=int, default=12, choices=sorted(ALVOS))
    parser.add_argument("--run-id", default=_data_br())
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--upload", action="store_true", help="publica em s3://$DATA_BUCKET/artifacts/<run_id>/")
    parser.add_argument("--no-upload", action="store_true", help="aceito por compatibilidade; o padrao e nao publicar")
    parser.add_argument("--extra-features", default="", help="colunas extras do CSV, separadas por vírgula")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extras = [c.strip() for c in args.extra_features.split(",") if c.strip()]
    if extras:
        FEATURES.extend(extras)
    resumo = run(
        dataset=args.dataset,
        output_dir=Path(args.output_dir),
        horizon=args.horizon,
        plots=not args.no_plots,
        run_id=args.run_id,
        upload=args.upload,
        bucket=os.getenv("DATA_BUCKET"),
    )
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
