"""Divisão treino/teste por usuário.

- temporal: as notas mais recentes de cada usuário vão para o teste (padrão; não deixa o modelo
  "ver o futuro").
- random: amostra aleatória por usuário (só para comparar; tende a inflar as métricas).

Nos dois casos cada usuário mantém pelo menos uma nota no treino, para ter embedding treinado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def split_by_user(ratings: pd.DataFrame, test_frac: float, method: str = "temporal",
                  seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_frac < 1:
        raise ValueError("test_frac deve estar em (0, 1)")
    if method == "temporal":
        order = ratings.sort_values(["u_idx", "timestamp"], kind="mergesort")
    elif method == "random":
        rng = np.random.default_rng(seed)
        order = ratings.assign(_r=rng.random(len(ratings))).sort_values(["u_idx", "_r"]).drop(columns="_r")
    else:
        raise ValueError(f"método de split desconhecido: {method!r}")

    pos = order.groupby("u_idx").cumcount()
    size = order.groupby("u_idx")["u_idx"].transform("size")
    n_test = np.floor(size * test_frac).astype(int).clip(upper=size - 1)
    is_test = pos >= (size - n_test)
    return order[~is_test].copy(), order[is_test].copy()
