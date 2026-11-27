#!/usr/bin/env python3
"""Baselines de referencia para comparar com os modelos ajustados.

Todos expoem a mesma interface (`fit`, `predict_proba`) e recebem o mesmo
DataFrame de entrada, com as 14 features e a coluna `y_lag1` (alvo defasado
em 1 mes, sem olhar o futuro).

1. DummyBaseline      - classe mais frequente (sklearn DummyClassifier).
2. PersistenciaBaseline - score(t) = target(t-1).
3. VIXBaseline        - percentil empirico do VIX no treino: fracao de meses do
                        treino com VIX <= VIX(t). Sem ajuste e sem futuro.
4. LogRegBaseline     - regressao logistica sobre as 6 series cruas, scaler
                        ajustado apenas no treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SERIES_CRUAS = [
    "credit_spread",
    "industrial_production",
    "price_index",
    "real_interest",
    "volatility_index",
    "yield_curve_slope",
]


class PersistenciaBaseline:
    """Ultimo rotulo conhecido: se houve onset no mes anterior, repete 1."""

    classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        if "y_lag1" not in X:
            raise KeyError("PersistenciaBaseline exige a coluna y_lag1")
        p = X["y_lag1"].to_numpy(dtype=float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {}


class VIXBaseline:
    """Probabilidade = posicao percentual do VIX dentro da distribuicao do treino."""

    classes_ = np.array([0, 1])

    def fit(self, X, y):
        self.referencia_ = np.sort(X["volatility_index"].to_numpy(dtype=float))
        return self

    def predict_proba(self, X):
        vix = X["volatility_index"].to_numpy(dtype=float)
        p = np.searchsorted(self.referencia_, vix, side="right") / len(self.referencia_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {}


class LogRegBaseline:
    """Regressao logistica nas 6 series cruas (sem PCA, sem features derivadas)."""

    classes_ = np.array([0, 1])

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def fit(self, X, y):
        self.pipeline_ = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=self.random_state)),
        ])
        self.pipeline_.fit(X[SERIES_CRUAS], np.asarray(y).astype(int))
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X[SERIES_CRUAS])

    def predict(self, X):
        return self.pipeline_.predict(X[SERIES_CRUAS])

    def get_params(self, deep=True):
        return {"random_state": self.random_state}


def construir_baselines(random_state: int = 42) -> dict:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "persistencia": PersistenciaBaseline(),
        "vix": VIXBaseline(),
        "logreg": LogRegBaseline(random_state=random_state),
    }


def adicionar_lag(df: pd.DataFrame, alvo: str) -> pd.DataFrame:
    """Copia do frame com `y_lag1` = alvo defasado em 1 mes (mesmo indice)."""
    out = df.copy()
    out["y_lag1"] = df[alvo].shift(1).fillna(0).astype(int)
    return out
