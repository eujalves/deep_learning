"""Caminhos, hiperparâmetros e valores padrão do projeto."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"

DATASET_NAME = "ml-latest-small"
DATASET_URL = f"https://files.grouplens.org/datasets/movielens/{DATASET_NAME}.zip"
DATASET_DIR = DATA_RAW / DATASET_NAME

# artefatos gerados pelo treino e lidos pelo app
NCF_PATH = MODELS_DIR / "ncf.pt"
MF_PATH = MODELS_DIR / "mf.pt"
ITEM_EMB_PATH = MODELS_DIR / "item_emb.npy"
MOVIES_PATH = MODELS_DIR / "movies.parquet"
GENRES_PATH = MODELS_DIR / "genres.npz"
METRICS_PATH = MODELS_DIR / "metrics.json"

SEED = 42

# recomendador
APP_EMB_SOURCE = "mf"        # embeddings da similaridade: o cosseno é natural no espaço do produto escalar
DEFAULT_ALPHA = 0.7          # peso da similaridade de embedding (colaborativa) vs. gênero (conteúdo)
DEFAULT_TOP_N = 10
DEFAULT_MIN_RATINGS = 20     # filmes com poucas notas têm embedding ruidoso
BAYES_PRIOR_WEIGHT = 20      # "m" da média bayesiana no fallback de popularidade
RELEVANT_THRESHOLD = 4.0     # nota >= isso conta como relevante em Precision/Recall@K


# engajamento (feedback na interface + teste A/B)
EVENTS_DB = ROOT / "data" / "events.db"
# variantes do teste A/B: None = popularidade (o que existe sem o modelo); número = α do híbrido
EXPERIMENT_VARIANTS: dict[str, float | None] = {"controle": None, "tratamento": DEFAULT_ALPHA}


def events_db_path() -> Path:
    """Lido a cada chamada para poder ser trocado por variável de ambiente (testes, outro ambiente)."""
    return Path(os.environ.get("RECSYS_EVENTS_DB", EVENTS_DB))


def experiment_enabled() -> bool:
    """Teste A/B ligado com RECSYS_AB=1. Desligado: o usuário escolhe o α livremente (modo demo)."""
    return os.environ.get("RECSYS_AB", "0").lower() in ("1", "true", "sim", "yes")


@dataclass
class TrainConfig:
    emb_dim: int = 32
    genre_dim: int = 16
    hidden: tuple[int, ...] = (64, 32)
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 512
    max_epochs: int = 40
    patience: int = 4
    test_frac: float = 0.2    # fração das notas de cada usuário que vai para teste
    val_frac: float = 0.1     # fração do treino usada para early stopping
    split: str = "temporal"   # "temporal" ou "random"
    k: int = 10               # K de Precision@K / Recall@K
