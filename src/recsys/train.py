"""Treino e avaliação.

Uso:  python -m recsys.train [--split temporal|random] [--epochs N] [--seed S]

1. baixa/carrega o MovieLens e separa treino/validação/teste por usuário;
2. treina MFBaseline e HybridNCF com early stopping na validação;
3. avalia no teste (RMSE/MAE e Precision/Recall@K), com linhas de base de média global e popularidade;
4. re-treina o HybridNCF com todas as notas pelo nº de épocas encontrado e salva os artefatos do app.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys import config
from recsys.config import TrainConfig
from recsys.data import MovieLensData, bayesian_mean, load_movielens
from recsys.evaluate import (coldstart_metrics, mae, model_scorer, popularity_scorer, ranking_metrics,
                             rating_metrics, rmse)
from recsys.model import HybridNCF, MFBaseline
from recsys.recommender import Recommender
from recsys.split import split_by_user


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(kind: str, data: MovieLensData, cfg: TrainConfig, global_mean: float) -> nn.Module:
    if kind == "mf":
        return MFBaseline(data.n_users, data.n_items, cfg.emb_dim, global_mean)
    return HybridNCF(data.n_users, data.n_items, len(data.genre_names), cfg.emb_dim,
                     cfg.genre_dim, cfg.hidden, cfg.dropout, global_mean)


def _tensors(df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (torch.tensor(df["u_idx"].to_numpy(), dtype=torch.long),
            torch.tensor(df["i_idx"].to_numpy(), dtype=torch.long),
            torch.tensor(df["rating"].to_numpy(), dtype=torch.float32))


def fit(model: nn.Module, train: pd.DataFrame, genres: torch.Tensor, cfg: TrainConfig,
        val: pd.DataFrame | None = None, epochs: int | None = None, label: str = "") -> tuple[nn.Module, int, list[dict]]:
    """Treina com MSE + Adam. Com `val`, faz early stopping e devolve o melhor estado."""
    u, i, r = _tensors(train)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    max_epochs = epochs or cfg.max_epochs
    best_rmse, best_state, best_epoch, bad = float("inf"), None, max_epochs, 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(r))
        total = 0.0
        for s in range(0, len(r), cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            pred = model(u[idx], i[idx], genres[i[idx]])
            loss = loss_fn(pred, r[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_rmse": (total / len(r)) ** 0.5}

        if val is not None:
            row["val_rmse"] = rating_metrics(model, val, genres)["rmse"]
            if row["val_rmse"] < best_rmse - 1e-4:
                best_rmse, best_state, best_epoch, bad = row["val_rmse"], copy.deepcopy(model.state_dict()), epoch, 0
            else:
                bad += 1
        history.append(row)
        print(f"  [{label}] época {epoch:2d}  treino {row['train_rmse']:.4f}"
              + (f"  val {row['val_rmse']:.4f}" if val is not None else ""))
        if val is not None and bad >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, history


def train_only_recommender(data: MovieLensData, train: pd.DataFrame, model: nn.Module) -> Recommender:
    """Recommender com embeddings do modelo de avaliação e estatísticas de nota só do treino (sem vazamento)."""
    movies = data.movies.copy()
    stats = train.groupby("i_idx")["rating"].agg(["count", "mean"])
    gmean = float(train["rating"].mean())
    movies["n_ratings"] = stats["count"].reindex(movies.index, fill_value=0).astype(np.int64)
    movies["mean_rating"] = stats["mean"].reindex(movies.index).fillna(gmean)
    movies["bayes_score"] = bayesian_mean(movies["mean_rating"], movies["n_ratings"], gmean, config.BAYES_PRIOR_WEIGHT)
    return Recommender(movies, model.item_emb.weight.detach().numpy(), data.genre_matrix, data.genre_names)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["temporal", "random"], default="temporal")
    ap.add_argument("--epochs", type=int, default=None, help="máximo de épocas")
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--emb-source", choices=["mf", "ncf"], default=config.APP_EMB_SOURCE,
                    help="de qual modelo vêm os embeddings usados na similaridade do app")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # acentos no console do Windows

    cfg = TrainConfig(split=args.split)
    if args.epochs:
        cfg.max_epochs = args.epochs
    set_seed(args.seed)
    t0 = time.time()

    data = load_movielens()
    ratings = data.ratings
    density = len(ratings) / (data.n_users * data.n_items)
    print(f"{len(ratings):,} notas | {data.n_users} usuários | {data.n_items:,} filmes | densidade {density:.2%}")

    train_full, test = split_by_user(ratings, cfg.test_frac, cfg.split, args.seed)
    train, val = split_by_user(train_full, cfg.val_frac, cfg.split, args.seed)
    genres = torch.as_tensor(data.genre_matrix)
    mu = float(train["rating"].mean())
    print(f"split {cfg.split}: treino {len(train):,} | validação {len(val):,} | teste {len(test):,}")

    results: dict[str, dict] = {}
    y_test = test["rating"].to_numpy()
    results["media_global"] = {"rmse": rmse(y_test, np.full_like(y_test, mu)), "mae": mae(y_test, np.full_like(y_test, mu))}
    rank_kw = dict(k=cfg.k, threshold=config.RELEVANT_THRESHOLD, min_train_ratings=config.DEFAULT_MIN_RATINGS)
    results["popularidade"] = ranking_metrics(popularity_scorer(train_full), train_full, test, **rank_kw)

    best_epochs: dict[str, int] = {}
    histories: dict[str, list] = {}
    trained: dict[str, nn.Module] = {}
    for kind, name in (("mf", "MFBaseline"), ("ncf", "HybridNCF")):
        print(f"\ntreinando {name} ...")
        set_seed(args.seed)
        model, best_epoch, hist = fit(build_model(kind, data, cfg, mu), train, genres, cfg, val=val, label=name)
        best_epochs[kind], histories[kind], trained[kind] = best_epoch, hist, model
        res = rating_metrics(model, test, genres)
        res.update(ranking_metrics(model_scorer(model, genres), train_full, test, **rank_kw))
        res["best_epoch"] = best_epoch
        results[name] = res

    print("\nresultados no teste:")
    for name, res in results.items():
        print(f"  {name:13s} " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))

    # estratégia do app (cold start A + C) com embeddings e estatísticas só do treino
    coldstart: dict[str, dict] = {}
    for kind, name in (("mf", "MFBaseline"), ("ncf", "HybridNCF")):
        print(f"\navaliando a estratégia do app com embeddings do {name} (usuário novo com 5 escolhas) ...")
        coldstart[kind] = coldstart_metrics(train_only_recommender(data, train_full, trained[kind]), train_full, test,
                                            alphas=[0.0, 0.3, 0.5, 0.7, 0.85, 1.0], k=cfg.k,
                                            threshold=config.RELEVANT_THRESHOLD, min_ratings=config.DEFAULT_MIN_RATINGS)
        for key, res in coldstart[kind].items():
            print(f"  {key:13s} precision@{cfg.k}={res[f'precision@{cfg.k}']:.4f}  recall@{cfg.k}={res[f'recall@{cfg.k}']:.4f}"
                  f"  cobertura={res['coverage']:.1%}  novidade={res['novelty']:.2f}")

    # modelos do app: re-treina com todas as notas (mais sinal para os embeddings)
    global_mean = float(ratings["rating"].mean())
    final: dict[str, nn.Module] = {}
    for kind in ("mf", "ncf"):
        print(f"\nre-treinando {kind} com todas as notas por {best_epochs[kind]} épocas ...")
        set_seed(args.seed)
        final[kind], _, _ = fit(build_model(kind, data, cfg, global_mean), ratings, genres, cfg,
                                epochs=best_epochs[kind], label=f"final-{kind}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ncf_kwargs = dict(n_users=data.n_users, n_items=data.n_items, n_genres=len(data.genre_names),
                      emb_dim=cfg.emb_dim, genre_dim=cfg.genre_dim, hidden=list(cfg.hidden), dropout=cfg.dropout,
                      global_mean=global_mean)
    mf_kwargs = dict(n_users=data.n_users, n_items=data.n_items, emb_dim=cfg.emb_dim, global_mean=global_mean)
    torch.save({"state_dict": final["ncf"].state_dict(), "kwargs": ncf_kwargs}, config.NCF_PATH)
    torch.save({"state_dict": final["mf"].state_dict(), "kwargs": mf_kwargs}, config.MF_PATH)
    np.save(config.ITEM_EMB_PATH, final[args.emb_source].item_emb.weight.detach().numpy())
    np.savez(config.GENRES_PATH, matrix=data.genre_matrix, names=np.array(data.genre_names))
    data.movies.reset_index().to_parquet(config.MOVIES_PATH, index=False)

    metrics = {
        "dataset": {"name": config.DATASET_NAME, "n_ratings": len(ratings), "n_users": data.n_users,
                    "n_items": data.n_items, "density": density},
        "split": {"method": cfg.split, "train": len(train), "val": len(val), "test": len(test)},
        "config": asdict(cfg),
        "results": results,
        "coldstart": coldstart,
        "app_emb_source": args.emb_source,
        "history": histories,
        "train_seconds": round(time.time() - t0, 1),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nartefatos salvos em {config.MODELS_DIR} ({metrics['train_seconds']}s)")


if __name__ == "__main__":
    main()
