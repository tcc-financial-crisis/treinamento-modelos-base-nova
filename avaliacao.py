#!/usr/bin/env python3
"""Metricas, limiar por custo, bootstrap em blocos, calibracao e graficos.

Tudo aqui e agnostico de modelo: recebe y_true/y_score e devolve numeros.
Nenhuma funcao deste modulo deve ser usada para escolher nada no teste; o
teste so e reportado.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve  # noqa: F401  (documenta a origem dos bins)
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASSES = [0, 1]


def metricas(y_true, y_score, threshold: float = 0.5) -> dict:
    """Metricas completas de um score continuo aplicado em um limiar."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=CLASSES).ravel()
    duas_classes = len(np.unique(y_true)) > 1

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "precision_crise": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_crise": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_crise": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if duas_classes else np.nan,
        "pr_auc": float(average_precision_score(y_true, y_score)) if duas_classes else np.nan,
        "brier": float(brier_score_loss(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
    }


def limiar_por_custo(
    y_true,
    y_score,
    custo_fn: float = 5,
    custo_fp: float = 1,
    grid=None,
) -> tuple[float, float]:
    """Limiar que minimiza custo esperado por mes = (custo_fn*FN + custo_fp*FP)/n.

    Deve ser chamado na validacao; o valor devolvido e aplicado no teste uma vez.
    """
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    melhor_t, melhor_custo = 0.5, np.inf
    for t in grid:
        y_pred = (y_score >= t).astype(int)
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        custo = (custo_fn * fn + custo_fp * fp) / len(y_true)
        if custo < melhor_custo:
            melhor_t, melhor_custo = float(t), float(custo)
    return melhor_t, melhor_custo


def _valor_metrica(y: np.ndarray, s: np.ndarray, metrica, threshold: float) -> float:
    """Caminho rapido: so a metrica pedida (metricas() completo custa ~10 ms)."""
    if callable(metrica):
        return float(metrica(y, s))
    if metrica == "roc_auc":
        return float(roc_auc_score(y, s))
    if metrica == "pr_auc":
        return float(average_precision_score(y, s))
    if metrica == "brier":
        return float(brier_score_loss(y, s))
    pred = (s >= threshold).astype(int)
    if metrica == "recall_crise":
        return float(((pred == 1) & (y == 1)).sum() / max(1, (y == 1).sum()))
    if metrica == "precision_crise":
        return float(((pred == 1) & (y == 1)).sum() / max(1, pred.sum()))
    return float(metricas(y, s, threshold)[metrica])


def bootstrap_ic(
    y_true,
    y_score,
    metrica="roc_auc",
    n: int = 1000,
    bloco: int = 12,
    seed: int = 42,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """IC 95% por bootstrap em blocos contiguos de `bloco` meses (reamostragem da serie)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    n_obs = len(y)
    if n_obs < 2:
        return (np.nan, np.nan)
    bloco = min(bloco, n_obs)
    starts = np.arange(0, n_obs - bloco + 1)
    rng = np.random.default_rng(seed)
    n_blocos = int(np.ceil(n_obs / bloco))
    valores = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s0, s0 + bloco) for s0 in rng.choice(starts, n_blocos)])[:n_obs]
        if metrica in ("roc_auc", "pr_auc") and len(np.unique(y[idx])) < 2:
            continue
        v = _valor_metrica(y[idx], s[idx], metrica, threshold)
        if np.isfinite(v):
            valores.append(v)
    if not valores:
        return (np.nan, np.nan)
    low, high = np.percentile(valores, [2.5, 97.5])
    return float(low), float(high)


def calibrar(y_val, score_val, y_test, score_test, threshold_val: float | None = None) -> dict:
    """Isotonic ajustada na validacao e aplicada no teste (nunca ajustada no teste)."""
    y_val = np.asarray(y_val).astype(int)
    score_val = np.asarray(score_val, dtype=float)
    y_test = np.asarray(y_test).astype(int)
    score_test = np.asarray(score_test, dtype=float)

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(score_val, y_val)
    val_cal = iso.predict(score_val)
    test_cal = iso.predict(score_test)

    resultado = {
        "score_val_calibrado": val_cal,
        "score_test_calibrado": test_cal,
        "brier_val_antes": float(brier_score_loss(y_val, score_val)),
        "brier_val_depois": float(brier_score_loss(y_val, val_cal)),
        "brier_teste_antes": float(brier_score_loss(y_test, score_test)),
        "brier_teste_depois": float(brier_score_loss(y_test, test_cal)),
        "calibrador": iso,
    }
    if threshold_val is not None:
        resultado["threshold_val_calibrado"] = float(iso.predict([threshold_val])[0])
    return resultado


def bins_calibracao(y_true, y_score, n_bins: int = 5) -> pd.DataFrame:
    """Bins por quantil de score: media prevista x fracao observada."""
    df = pd.DataFrame({"y": np.asarray(y_true).astype(int), "p": np.asarray(y_score, dtype=float)})
    n_bins = max(1, min(n_bins, len(df)))
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    tabela = (
        df.groupby("bin")
        .agg(previsto_medio=("p", "mean"), observado=("y", "mean"), meses=("y", "size"))
        .reset_index()
    )
    tabela["desvio"] = tabela["previsto_medio"] - tabela["observado"]
    return tabela


def matriz_confusao_png(y_true, y_pred, path: str | Path, titulo: str = "") -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Crise"]).plot(ax=ax, colorbar=False)
    ax.set_title(titulo)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def curva_png(tipo: str, y_true, y_score, path: str | Path, titulo: str = "") -> None:
    """tipo='roc' ou 'pr'."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    if tipo == "roc":
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_score):.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
        ax.set_xlabel("Falso positivo")
        ax.set_ylabel("Verdadeiro positivo")
    else:
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        ax.plot(rec, prec, label=f"PR-AUC = {average_precision_score(y_true, y_score):.3f}")
        ax.axhline(y_true.mean(), linestyle="--", color="grey", label="prevalencia")
        ax.set_xlabel("Recall crise")
        ax.set_ylabel("Precisao crise")
    ax.set_title(titulo)
    ax.legend(loc="best")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def curvas_csv(y_true, y_score) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curvas ROC e PR prontas para CSV."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    fpr, tpr, thr = roc_curve(y_true, y_score)
    roc = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
    prec, rec, thr2 = precision_recall_curve(y_true, y_score)
    pr = pd.DataFrame({
        "precision": prec,
        "recall": rec,
        "threshold": np.append(thr2, np.nan),
    })
    return roc, pr
