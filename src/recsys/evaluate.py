"""Métricas: erro de nota (RMSE/MAE) e qualidade de ranking (Precision@K / Recall@K)."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

RATING_MIN, RATING_MAX = 0.5, 5.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


@torch.no_grad()
def predict(model: nn.Module, users: np.ndarray, items: np.ndarray, genre_matrix: torch.Tensor,
            batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(users), batch_size):
        u = torch.tensor(users[s:s + batch_size], dtype=torch.long)
        i = torch.tensor(items[s:s + batch_size], dtype=torch.long)
        out.append(model(u, i, genre_matrix[i]).numpy())
    return np.clip(np.concatenate(out), RATING_MIN, RATING_MAX) if out else np.array([])


def rating_metrics(model: nn.Module, df: pd.DataFrame, genre_matrix: torch.Tensor) -> dict[str, float]:
    pred = predict(model, df["u_idx"].to_numpy(), df["i_idx"].to_numpy(), genre_matrix)
    y = df["rating"].to_numpy()
    return {"rmse": rmse(y, pred), "mae": mae(y, pred)}


def ranking_metrics(score_user: Callable[[int, np.ndarray], np.ndarray], train: pd.DataFrame,
                    test: pd.DataFrame, k: int = 10, threshold: float = 4.0,
                    min_train_ratings: int = 1) -> dict[str, float]:
    """Precision@K e Recall@K.

    Para cada usuário com ao menos um filme relevante no teste (nota >= threshold), pontua os
    candidatos (filmes com >= min_train_ratings notas no treino), remove os que o próprio usuário
    já avaliou no treino, pega o top-K e conta quantos estão entre os relevantes do teste.
    """
    counts = train["i_idx"].value_counts()
    candidates = np.sort(counts[counts >= min_train_ratings].index.to_numpy())
    seen = train.groupby("u_idx")["i_idx"].apply(set).to_dict()
    relevant = test[test["rating"] >= threshold].groupby("u_idx")["i_idx"].apply(set).to_dict()

    precisions, recalls = [], []
    for u, rel in relevant.items():
        scores = score_user(u, candidates)
        mask = ~np.isin(candidates, list(seen.get(u, ())))
        cand_u, scores_u = candidates[mask], scores[mask]
        top = cand_u[np.argsort(-scores_u, kind="stable")[:k]]
        hits = len(rel.intersection(top.tolist()))
        precisions.append(hits / k)
        recalls.append(hits / len(rel))
    return {f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
            f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
            "users_evaluated": len(precisions)}


def model_scorer(model: nn.Module, genre_matrix: torch.Tensor) -> Callable[[int, np.ndarray], np.ndarray]:
    @torch.no_grad()
    def score(u: int, items: np.ndarray) -> np.ndarray:
        model.eval()
        i = torch.as_tensor(items, dtype=torch.long)
        uu = torch.full_like(i, u)
        return model(uu, i, genre_matrix[i]).numpy()
    return score


def coldstart_metrics(recommender, train: pd.DataFrame, test: pd.DataFrame, alphas: list[float],
                      n_selected: int = 5, k: int = 10, threshold: float = 4.0,
                      min_ratings: int = 20) -> dict[str, dict[str, float]]:
    """Avalia a estratégia do app (cold start, A + C) simulando usuários novos.

    Para cada usuário de teste: as `n_selected` notas >= threshold mais recentes do treino viram
    as "escolhas" no app; todo o resto do treino dele é excluído; o top-K recomendado é comparado
    com os filmes relevantes dele no teste. `recommender` deve ter sido montado só com dados de treino.
    Inclui α = None como fallback de popularidade (sem escolhas), como referência.

    Além da precisão, mede o que ela não premia:
    - cobertura: fração dos filmes elegíveis (>= min_ratings notas) que aparece em algum top-K;
    - novidade: média de -log2(fração de usuários que avaliaram o filme) dos itens recomendados
      (quanto maior, menos óbvio é o filme).
    """
    train_sorted = train.sort_values(["u_idx", "timestamp"])
    liked = train_sorted[train_sorted["rating"] >= threshold].groupby("u_idx")["movieId"].apply(list)
    seen = train.groupby("u_idx")["movieId"].apply(list)
    relevant = test[test["rating"] >= threshold].groupby("u_idx")["movieId"].apply(set)
    users = [u for u in relevant.index if u in liked.index]

    movies = recommender.movies
    pop = dict(zip(movies["movieId"].astype(int), movies["n_ratings"].astype(int)))
    n_train_users = train["u_idx"].nunique()
    n_eligible = int((movies["n_ratings"] >= min_ratings).sum())

    out: dict[str, dict[str, float]] = {}
    for alpha in [None, *alphas]:
        precisions, recalls, novelties = [], [], []
        recommended: set[int] = set()
        for u in users:
            selected = liked[u][-n_selected:] if alpha is not None else []
            res = recommender.recommend(selected, alpha=alpha if alpha is not None else 0.5, top_n=k,
                                        min_ratings=min_ratings, exclude_movie_ids=seen[u])
            ids = [r.movie_id for r in res.items]
            hits = len(relevant[u].intersection(ids))
            precisions.append(hits / k)
            recalls.append(hits / len(relevant[u]))
            recommended.update(ids)
            if ids:
                novelties.append(float(np.mean([novelty(pop[m], n_train_users) for m in ids])))
        key = "popularidade" if alpha is None else f"alpha={alpha:.2f}"
        out[key] = {f"precision@{k}": float(np.mean(precisions)), f"recall@{k}": float(np.mean(recalls)),
                    "coverage": len(recommended) / n_eligible if n_eligible else 0.0,
                    "novelty": float(np.mean(novelties)) if novelties else 0.0,
                    "users_evaluated": len(users)}
    return out


def novelty(n_ratings: int, n_users: int) -> float:
    """Auto-informação: -log2(p), com p = fração de usuários que avaliaram o filme."""
    p = max(n_ratings, 1) / max(n_users, 1)
    return float(-np.log2(min(p, 1.0)))


def popularity_scorer(train: pd.DataFrame) -> Callable[[int, np.ndarray], np.ndarray]:
    """Linha de base sem personalização: nº de notas no treino."""
    counts = train["i_idx"].value_counts()
    def score(u: int, items: np.ndarray) -> np.ndarray:
        return counts.reindex(items, fill_value=0).to_numpy(dtype=np.float64)
    return score
