"""Constrói o credit-to-GDP gap dos EUA e o dataset v3 (14 features + gap).

Metodologia: razão crédito/PIB do setor privado não financeiro, tendência por
filtro Hodrick-Prescott unilateral (lambda = 400.000, padrão BIS), gap = razão
menos tendência, em pontos percentuais. O filtro unilateral usa apenas
informação disponível na data, evitando o look-ahead da tendência reestimada.

Defasagem: o BIS publica o gap com cerca de dois trimestres. A série é aplicada
ao mês e deslocada em 6 meses, de modo que o modelo em t só veja o gap que
estaria publicado em t.

Uso: python build_credit_gap.py
Saída: raw/credit_gap_us.csv e raw/dataset_v3.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "raw"
CRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=QUSPAMUSDA"
GDP_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDP"
LAMBDA = 400_000.0
LAG_MESES = 6


def hp_trend(y: np.ndarray, lamb: float) -> np.ndarray:
    """Tendência de Hodrick-Prescott (solução exata)."""
    n = len(y)
    if n < 3:
        return y.copy()
    k = np.zeros((n - 2, n))
    for i in range(n - 2):
        k[i, i] = 1.0
        k[i, i + 1] = -2.0
        k[i, i + 2] = 1.0
    a = np.eye(n) + lamb * (k.T @ k)
    return np.linalg.solve(a, y)


def baixar(url: str, coluna: str) -> pd.DataFrame:
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df.columns = ["date", coluna]
    df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    return df.dropna().sort_values("date").reset_index(drop=True)


def main() -> None:
    cred = baixar(CRED_URL, "credito")
    gdp = baixar(GDP_URL, "pib")
    df = cred.merge(gdp, on="date").dropna().sort_values("date").reset_index(drop=True)
    df["ratio"] = df["credito"] / df["pib"] * 100.0

    gaps = []
    for i in range(len(df)):
        if i < 16:          # precisa de história para a tendência
            gaps.append(np.nan)
            continue
        serie = df["ratio"].to_numpy()[: i + 1]
        gaps.append(serie[-1] - hp_trend(serie, LAMBDA)[-1])
    df["gap"] = gaps
    df = df.dropna(subset=["gap"])

    out = df[["date", "ratio", "gap"]].rename(columns={"ratio": "credit_ratio"})
    out.to_csv(RAW / "credit_gap_us.csv", index=False)
    print(f"gap: {len(out)} trimestres, {out.date.min():%Y-%m} a {out.date.max():%Y-%m}")

    # mensal: o valor do trimestre vale para seus três meses; depois defasa
    mensal = out.set_index("date")[["gap"]].resample("MS").ffill()
    mensal["credit_gap"] = mensal["gap"].shift(LAG_MESES)
    mensal = mensal[["credit_gap"]]

    base = pd.read_csv(RAW / "dataset_v2.csv", parse_dates=["date"])
    v3 = base.merge(mensal, left_on="date", right_index=True, how="left")
    antes = len(v3)
    v3 = v3.dropna(subset=["credit_gap"]).reset_index(drop=True)
    v3.to_csv(RAW / "dataset_v3.csv", index=False)

    print(f"dataset_v3: {len(v3)} linhas (de {antes}); feature 'credit_gap' defasada {LAG_MESES} meses")
    print(f"positivos: {int(v3.target_12m.sum())} ({v3.target_12m.mean():.1%})")
    print(v3[["date", "credit_gap", "target_12m"]].tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
