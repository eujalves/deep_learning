"""Recomendação para um usuário novo (cold start): o modelo pontua, o app decide.

O usuário do app não existe no treino, mas os filmes que ele escolhe têm embeddings treinados.

    w_i        = nota_i − 3 para filmes avaliados em estrelas; 1 para os escolhidos sem nota ("gostei")
    sim_emb(c) = Σ w_i · cos(emb_c, emb_i) / Σ |w_i|                                      (colaborativa)
    sim_gen(c) = cosseno entre o perfil de gêneros Σ w_i · gêneros_i e o multi-hot de c     (conteúdo)
    score(c)   = α · norm(sim_emb) + (1 − α) · norm(sim_gen)

Pesos negativos (notas 1–2) empurram os parecidos para longe; sem pesos, é a média simples.
norm() é min-max sobre os candidatos elegíveis: as duas similaridades têm escalas diferentes
(cosseno de embedding fica em [-1, 1] e costuma ser baixo; o de gênero fica em [0, 1]), e sem isso
o α não significaria "peso relativo".

Pipeline: pontuar -> remover o perfil, os ocultos e filmes com poucas notas -> ordenar -> top-N ->
explicar (o motivo só cita filmes com peso positivo).
Sem escolhas, ou só com pesos ≤ 0: fallback por popularidade (média bayesiana).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from recsys import config


@dataclass
class Recommendation:
    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    score: float
    n_ratings: int
    mean_rating: float
    tmdb_id: int | None
    reason: str
    # critérios (vazios no modo popularidade)
    sim_emb: float | None = None          # cosseno médio bruto com os escolhidos
    sim_gen: float | None = None          # cosseno bruto com o perfil de gêneros
    part_emb: float | None = None         # α · norm(sim_emb)
    part_gen: float | None = None         # (1 − α) · norm(sim_gen)
    closest_title: str | None = None      # filme escolhido mais parecido
    closest_sim: float | None = None
    shared_genres: list[str] = field(default_factory=list)


@dataclass
class RecommendationResult:
    mode: str                              # "hibrido" ou "popularidade"
    alpha: float | None
    items: list[Recommendation]
    genre_profile: dict[str, int]          # contagem de gêneros dos escolhidos
    n_candidates: int                      # quantos filmes passaram pelos filtros


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


class Recommender:
    def __init__(self, movies: pd.DataFrame, item_emb: np.ndarray, genre_matrix: np.ndarray,
                 genre_names: list[str]):
        """`movies` deve estar alinhado por posição com `item_emb` e `genre_matrix` (linha = i_idx)."""
        if not (len(movies) == len(item_emb) == len(genre_matrix)):
            raise ValueError("movies, item_emb e genre_matrix precisam ter o mesmo nº de linhas")
        self.movies = movies.reset_index(drop=True)
        self.emb_n = _l2_normalize(item_emb.astype(np.float32))
        self.genres = genre_matrix.astype(np.float32)
        self.genres_n = _l2_normalize(self.genres)
        self.genre_names = list(genre_names)
        self._idx_by_movie = {int(m): i for i, m in enumerate(self.movies["movieId"])}

    # ------------------------------------------------------------ carga
    @classmethod
    def load(cls, models_dir: Path = config.MODELS_DIR) -> "Recommender":
        movies = pd.read_parquet(models_dir / config.MOVIES_PATH.name).sort_values("i_idx")
        movies["genre_list"] = movies["genre_list"].map(list)
        item_emb = np.load(models_dir / config.ITEM_EMB_PATH.name)
        g = np.load(models_dir / config.GENRES_PATH.name, allow_pickle=False)
        return cls(movies, item_emb, g["matrix"], [str(n) for n in g["names"]])

    @staticmethod
    def artifacts_exist(models_dir: Path = config.MODELS_DIR) -> bool:
        return all((models_dir / p.name).exists()
                   for p in (config.MOVIES_PATH, config.ITEM_EMB_PATH, config.GENRES_PATH))

    # ------------------------------------------------------------ helpers p/ UI
    def label(self, movie_id: int) -> str:
        row = self.movies.iloc[self._idx_by_movie[movie_id]]
        return f"{row.display_title} ({row.year})" if pd.notna(row.year) else row.display_title

    def catalog_options(self, min_ratings: int = 1) -> list[int]:
        """movieIds para o seletor, do mais avaliado para o menos (mais fácil achar filmes conhecidos)."""
        df = self.movies[self.movies["n_ratings"] >= min_ratings]
        return df.sort_values("n_ratings", ascending=False)["movieId"].astype(int).tolist()

    # ------------------------------------------------------------ recomendação
    def _eligible_mask(self, exclude: list[int], min_ratings: int, genre_filter: list[str] | None,
                       year_range: tuple[int, int] | None) -> np.ndarray:
        m = self.movies
        mask = (m["n_ratings"] >= min_ratings).to_numpy().copy()  # pandas 3 (CoW) devolve array read-only
        if exclude:
            mask[exclude] = False
        if genre_filter:
            wanted = set(genre_filter)
            mask &= m["genre_list"].map(lambda gs: bool(wanted.intersection(gs))).to_numpy()
        if year_range:
            y = m["year"].astype("float64").to_numpy()
            mask &= (y >= year_range[0]) & (y <= year_range[1])
        return mask

    def _base_rec(self, i: int, score: float, reason: str) -> Recommendation:
        row = self.movies.iloc[i]
        return Recommendation(
            movie_id=int(row.movieId), title=str(row.display_title),
            year=int(row.year) if pd.notna(row.year) else None, genres=list(row.genre_list),
            score=float(score), n_ratings=int(row.n_ratings), mean_rating=float(row.mean_rating),
            tmdb_id=int(row.tmdbId) if pd.notna(row.tmdbId) else None, reason=reason)

    def recommend(self, selected_movie_ids: list[int], alpha: float = config.DEFAULT_ALPHA,
                  top_n: int = config.DEFAULT_TOP_N, min_ratings: int = config.DEFAULT_MIN_RATINGS,
                  genre_filter: list[str] | None = None,
                  year_range: tuple[int, int] | None = None,
                  exclude_movie_ids: list[int] | None = None,
                  weights: dict[int, float] | None = None) -> RecommendationResult:
        """`exclude_movie_ids`: filmes que não devem aparecer além dos escolhidos (ex.: já vistos).

        `weights`: peso de cada filme do perfil (movieId -> nota − 3). Ausente = 1, um "gostei" (4
        implícito). Positivo puxa os parecidos; negativo empurra para longe; zero só tira da lista.
        Sem nenhum peso positivo, não há do que partir: cai na popularidade.
        """
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha deve estar em [0, 1]")
        sel_ids = [m for m in dict.fromkeys(selected_movie_ids) if m in self._idx_by_movie]
        sel = [self._idx_by_movie[m] for m in sel_ids]
        extra = [self._idx_by_movie[m] for m in (exclude_movie_ids or ()) if m in self._idx_by_movie]
        mask = self._eligible_mask(sel + extra, min_ratings, genre_filter, year_range)
        cand = np.flatnonzero(mask)

        w = np.array([float((weights or {}).get(m, 1.0)) for m in sel_ids], dtype=np.float32)
        pos = w > 0
        if not sel or not pos.any():
            return self._popular(cand, top_n)

        # colaborativa: média dos cossenos ponderada pelo peso (negativos subtraem)
        sims = self.emb_n[cand] @ self.emb_n[sel].T                     # (n_cand, n_sel)
        sim_emb = sims @ w / np.abs(w).sum()
        closest = np.where(pos, sims, -np.inf).argmax(axis=1)            # motivo: só filmes de que gostou

        # conteúdo: cosseno com o perfil de gêneros ponderado (gênero de filme mal avaliado pesa contra)
        profile = (w[:, None] * self.genres[sel]).sum(axis=0)
        p_norm = np.linalg.norm(profile)
        sim_gen = self.genres_n[cand] @ (profile / p_norm) if p_norm > 0 else np.zeros(len(cand), np.float32)

        part_emb = alpha * _minmax(sim_emb)
        part_gen = (1 - alpha) * _minmax(sim_gen)
        score = part_emb + part_gen

        # desempate pela média bayesiana (com α=0 vários filmes têm exatamente o mesmo perfil de gênero)
        bayes = self.movies["bayes_score"].to_numpy()[cand]
        order = np.lexsort((-bayes, -np.round(score, 9)))[:top_n]
        profile_names = {self.genre_names[j] for j in np.flatnonzero(profile > 0)}
        sel_titles = [self.movies.iloc[s].display_title for s in sel]

        items = []
        for o in order:
            i = int(cand[o])
            shared = [g for g in self.movies.iloc[i].genre_list if g in profile_names]
            closest_title = sel_titles[int(closest[o])]
            closest_sim = float(sims[o, closest[o]])
            parts = [f"parecido com {closest_title} (cosseno {closest_sim:.2f})"] if alpha > 0 else []
            parts.append(f"gêneros em comum: {', '.join(shared)}" if shared else "sem gêneros em comum")
            rec = self._base_rec(i, score[o], " · ".join(parts))
            rec.sim_emb, rec.sim_gen = float(sim_emb[o]), float(sim_gen[o])
            rec.part_emb, rec.part_gen = float(part_emb[o]), float(part_gen[o])
            rec.closest_title, rec.closest_sim, rec.shared_genres = closest_title, closest_sim, shared
            items.append(rec)

        liked_counts = self.genres[np.array(sel)[pos]].sum(axis=0)       # perfil exibido: só o que gostou
        genre_profile = {self.genre_names[j]: int(liked_counts[j]) for j in np.argsort(-liked_counts)
                         if liked_counts[j] > 0}
        return RecommendationResult("hibrido", alpha, items, genre_profile, len(cand))

    def _popular(self, cand: np.ndarray, top_n: int) -> RecommendationResult:
        bayes = self.movies["bayes_score"].to_numpy()[cand]
        order = np.argsort(-bayes, kind="stable")[:top_n]
        items = []
        for o in order:
            i = int(cand[o])
            row = self.movies.iloc[i]
            reason = (f"popular: média {row.mean_rating:.2f} em {row.n_ratings} notas "
                      f"(média bayesiana {row.bayes_score:.2f})")
            items.append(self._base_rec(i, bayes[o], reason))
        return RecommendationResult("popularidade", None, items, {}, len(cand))
