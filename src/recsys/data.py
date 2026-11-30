"""Download, carga e pré-processamento do MovieLens (ml-latest-small)."""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys import config

NO_GENRE = "(no genres listed)"
_YEAR_RE = re.compile(r"\((\d{4})(?:[–-]\d{0,4})?\)\s*$")
_ARTICLE_RE = re.compile(r"^(?P<body>.+), (?P<art>The|A|An)$")


# ---------------------------------------------------------------- download
def download_dataset(dest: Path = config.DATA_RAW, url: str = config.DATASET_URL) -> Path:
    """Baixa e extrai o zip do MovieLens se ainda não existir. Retorna a pasta extraída."""
    target = dest / config.DATASET_NAME
    if (target / "ratings.csv").exists():
        return target
    import requests

    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / f"{config.DATASET_NAME}.zip"
    print(f"baixando {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    zip_path.unlink()
    return target


# ---------------------------------------------------------------- títulos e gêneros
def parse_year(title: str) -> int | None:
    """'Matrix, The (1999)' -> 1999. Sem ano -> None."""
    m = _YEAR_RE.search(title)
    return int(m.group(1)) if m else None


def clean_title(title: str) -> str:
    """'Matrix, The (1999)' -> 'The Matrix'. Remove o ano e devolve o artigo para a frente."""
    base = _YEAR_RE.sub("", title).strip()
    m = _ARTICLE_RE.match(base)
    return f"{m.group('art')} {m.group('body')}" if m else base


def split_genres(genres: str) -> list[str]:
    """'Action|Sci-Fi' -> ['Action', 'Sci-Fi']; '(no genres listed)' -> []."""
    if not isinstance(genres, str) or genres == NO_GENRE:
        return []
    return [g for g in genres.split("|") if g and g != NO_GENRE]


def build_genre_matrix(genre_lists: list[list[str]]) -> tuple[np.ndarray, list[str]]:
    """Multi-hot (n_filmes, n_gêneros). Filme sem gênero vira linha de zeros."""
    names = sorted({g for gs in genre_lists for g in gs})
    col = {g: j for j, g in enumerate(names)}
    mat = np.zeros((len(genre_lists), len(names)), dtype=np.float32)
    for i, gs in enumerate(genre_lists):
        for g in gs:
            mat[i, col[g]] = 1.0
    return mat, names


def bayesian_mean(mean: pd.Series, count: pd.Series, global_mean: float, m: int) -> pd.Series:
    """Média puxada para a média global quando há poucas notas: (n·média + m·μ) / (n + m)."""
    return (count * mean + m * global_mean) / (count + m)


# ---------------------------------------------------------------- dataset completo
@dataclass
class MovieLensData:
    ratings: pd.DataFrame        # userId, movieId, rating, timestamp, u_idx, i_idx
    movies: pd.DataFrame         # indexado por i_idx (0..n_items-1)
    genre_matrix: np.ndarray     # (n_items, n_genres), alinhado com movies
    genre_names: list[str]

    @property
    def n_users(self) -> int:
        return int(self.ratings["u_idx"].max()) + 1

    @property
    def n_items(self) -> int:
        return len(self.movies)


def encode_ids(ratings: pd.DataFrame, movie_ids: pd.Series) -> pd.DataFrame:
    """IDs do MovieLens não são contíguos; nn.Embedding precisa de 0..N-1.

    Itens são indexados pela ordem do catálogo (movies.csv), inclusive filmes sem nota,
    para que o índice do embedding bata com a linha da tabela de filmes.
    """
    user_map = {uid: i for i, uid in enumerate(sorted(ratings["userId"].unique()))}
    item_map = {mid: i for i, mid in enumerate(movie_ids)}
    out = ratings.copy()
    out["u_idx"] = out["userId"].map(user_map).astype(np.int64)
    out["i_idx"] = out["movieId"].map(item_map)
    out = out.dropna(subset=["i_idx"])
    out["i_idx"] = out["i_idx"].astype(np.int64)
    return out


def build_movie_table(movies: pd.DataFrame, links: pd.DataFrame | None, ratings: pd.DataFrame) -> pd.DataFrame:
    """Catálogo com título limpo, ano, gêneros, estatísticas de nota e tmdbId."""
    df = movies.reset_index(drop=True).copy()
    df["year"] = df["title"].map(parse_year).astype("Int64")
    df["display_title"] = df["title"].map(clean_title)
    df["genre_list"] = df["genres"].map(split_genres)

    stats = ratings.groupby("movieId")["rating"].agg(n_ratings="count", mean_rating="mean")
    df = df.merge(stats, how="left", left_on="movieId", right_index=True)
    df["n_ratings"] = df["n_ratings"].fillna(0).astype(np.int64)
    gmean = float(ratings["rating"].mean())
    df["mean_rating"] = df["mean_rating"].fillna(gmean)
    df["bayes_score"] = bayesian_mean(df["mean_rating"], df["n_ratings"], gmean, config.BAYES_PRIOR_WEIGHT)

    if links is not None:
        df = df.merge(links[["movieId", "tmdbId"]], how="left", on="movieId")
    if "tmdbId" not in df:
        df["tmdbId"] = pd.NA
    df["tmdbId"] = df["tmdbId"].astype("Int64")

    df.index.name = "i_idx"
    return df[["movieId", "title", "display_title", "year", "genres", "genre_list",
               "n_ratings", "mean_rating", "bayes_score", "tmdbId"]]


def load_movielens(dataset_dir: Path | None = None, download: bool = True) -> MovieLensData:
    if dataset_dir is None:
        dataset_dir = download_dataset() if download else config.DATASET_DIR
    ratings = pd.read_csv(dataset_dir / "ratings.csv")
    movies = pd.read_csv(dataset_dir / "movies.csv")
    links_path = dataset_dir / "links.csv"
    links = pd.read_csv(links_path) if links_path.exists() else None

    movie_table = build_movie_table(movies, links, ratings)
    ratings = encode_ids(ratings, movie_table["movieId"])
    genre_matrix, genre_names = build_genre_matrix(movie_table["genre_list"].tolist())
    return MovieLensData(ratings, movie_table, genre_matrix, genre_names)
