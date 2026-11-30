"""Recursos compartilhados entre as páginas: modelo, eventos, TMDB, estado da sessão e callbacks."""
from __future__ import annotations

import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys import config  # noqa: E402
from recsys.engagement import EventLog, assign_variant  # noqa: E402
from recsys.recommender import Recommendation, Recommender  # noqa: E402
from recsys import tmdb  # noqa: E402

MIN_CHOICES = 3          # escolhas para liberar as recomendações (chegada)
SHOWN_TOP_N = 25         # quantos filmes o modelo devolve para montar destaque + grupos
GROUP_MAX = 6            # cards por grupo
GROUP_MIN = 3            # grupos menores que isso vão para "Mais para você"

GENRES_PT = {"Action": "Ação", "Adventure": "Aventura", "Animation": "Animação", "Children": "Infantil",
             "Comedy": "Comédia", "Crime": "Crime", "Documentary": "Documentário", "Drama": "Drama",
             "Fantasy": "Fantasia", "Film-Noir": "Noir", "Horror": "Terror", "IMAX": "IMAX",
             "Musical": "Musical", "Mystery": "Mistério", "Romance": "Romance", "Sci-Fi": "Ficção científica",
             "Thriller": "Suspense", "War": "Guerra", "Western": "Faroeste"}


# ------------------------------------------------------------------ recursos (cache entre sessões)
@st.cache_resource
def load_recommender() -> Recommender:
    return Recommender.load()


@st.cache_resource
def get_event_log(path: str) -> EventLog:
    return EventLog(Path(path))


@st.cache_resource
def get_tmdb(api_key: str | None, cache_path: str | None) -> tmdb.TmdbCatalog:
    return tmdb.TmdbCatalog(api_key, Path(cache_path) if cache_path else None)


def load_metrics() -> dict | None:
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return None


def resources() -> tuple[Recommender, EventLog, tmdb.TmdbCatalog]:
    key = tmdb.get_api_key()
    return (load_recommender(), get_event_log(str(config.events_db_path())),
            get_tmdb(key, str(tmdb.CACHE_PATH) if key else None))


# ------------------------------------------------------------------ filme pronto para exibir
@dataclass
class MovieView:
    movie_id: int
    title: str               # pt-BR do TMDB quando houver
    year: int | None
    genres: list[str]        # em português
    rating: float
    n_ratings: int
    overview: str
    runtime: int | None
    poster_path: str | None
    backdrop_path: str | None = None

    def poster(self, size: str = "w342") -> str | None:
        return tmdb.image_url(self.poster_path, size)

    def backdrop(self, size: str = "w1280") -> str | None:
        return tmdb.image_url(self.backdrop_path, size)

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})" if self.year else self.title


def views(rec: Recommender, cat: tmdb.TmdbCatalog, movie_ids: list[int]) -> dict[int, MovieView]:
    """Resolve vários filmes de uma vez (uma rodada de requisições paralelas ao TMDB)."""
    movies = rec.movies
    idx = {int(m): i for i, m in enumerate(movies["movieId"])}
    rows = [movies.iloc[idx[m]] for m in movie_ids if m in idx]
    cat.prefetch([int(r.tmdbId) if r.tmdbId == r.tmdbId else None for r in rows])
    out = {}
    for r in rows:
        d = cat.get(int(r.tmdbId)) if r.tmdbId == r.tmdbId else None
        out[int(r.movieId)] = MovieView(
            movie_id=int(r.movieId), title=(d or {}).get("title") or str(r.display_title),
            year=int(r.year) if r.year == r.year else None,
            genres=[GENRES_PT.get(g, g) for g in r.genre_list], rating=float(r.mean_rating),
            n_ratings=int(r.n_ratings), overview=(d or {}).get("overview") or "",
            runtime=(d or {}).get("runtime"), poster_path=(d or {}).get("poster_path"),
            backdrop_path=(d or {}).get("backdrop_path"))
    return out


# ------------------------------------------------------------------ sessão: usuário, grupo do A/B, gosto
def init_session() -> None:
    ss = st.session_state
    # id anônimo na URL (mesmo link = mesmo usuário e mesmo grupo do A/B); a sessão guarda o id
    # para não trocar de usuário quando a navegação entre páginas perde o parâmetro
    uid = st.query_params.get("uid") or ss.get("user_id") or uuid.uuid4().hex[:12]
    st.query_params["uid"] = uid
    ss.user_id = uid
    ss.ab_enabled = config.experiment_enabled()
    ss.variant = assign_variant(ss.user_id, list(config.EXPERIMENT_VARIANTS)) if ss.ab_enabled else "livre"
    ss.setdefault("chosen", [])          # "Seu gosto": movieIds
    ss.setdefault("entered", False)      # já passou da chegada
    ss.setdefault("feedback", {})        # movie_id -> quero_ver | ja_vi | nao_interessa
    ss.setdefault("mylist", [])          # "Minha lista": movieIds na ordem em que foram salvos
    ss.setdefault("ratings", {})         # notas do "Já assisti": movie_id -> 1..5
    ss.setdefault("f_genres", [])


def app_alpha() -> float | None:
    """α do usuário final: fixo (config) ou o da variante do A/B; None = controle (popularidade)."""
    ss = st.session_state
    return config.EXPERIMENT_VARIANTS[ss.variant] if ss.ab_enabled else config.DEFAULT_ALPHA


def profile() -> tuple[list[int], dict[int, float]]:
    """Filmes do perfil e seus pesos (nota − 3). Escolhidos sem nota valem 1 ("gostei").

    Notas 4–5 estão no gosto (puxam); 1–2 entram só no perfil (empurram os parecidos); 3 é neutra.
    """
    ss = st.session_state
    negatives = [m for m, s in ss.ratings.items() if s <= 2 and m not in ss.chosen]
    return ss.chosen + negatives, {m: float(s - 3) for m, s in ss.ratings.items()}


def hidden_ids() -> list[int]:
    return [m for m, a in st.session_state.feedback.items() if a in ("ja_vi", "nao_interessa")]


# ------------------------------------------------------------------ callbacks (rodam antes do rerun)
def _log(event: str, movie_id: int, position: int | None, mode: str, context: dict | None = None) -> None:
    ss = st.session_state
    _, log, _ = resources()
    log.log(ss.user_id, ss.variant, event, movie_id, position=position, alpha=app_alpha(), mode=mode,
            n_selected=len(ss.chosen), context=context)


def toggle_choice(movie_id: int) -> None:
    ss = st.session_state
    ss.chosen = [m for m in ss.chosen if m != movie_id] if movie_id in ss.chosen else ss.chosen + [movie_id]


def add_choice_from_search(key: str) -> None:
    ss = st.session_state
    m = ss.get(key)
    if m is not None and m not in ss.chosen:
        ss.chosen = ss.chosen + [m]
    ss[key] = None


def remove_choice(movie_id: int) -> None:
    ss = st.session_state
    ss.chosen = [m for m in ss.chosen if m != movie_id]
    ss.ratings.pop(movie_id, None)
    if not ss.chosen:
        ss.entered = False


def enter_recommendations() -> None:
    st.session_state.entered = True


def toggle_save(movie_id: int, position: int, mode: str, title: str = "") -> None:
    ss = st.session_state
    if movie_id in ss.mylist:
        ss.mylist = [m for m in ss.mylist if m != movie_id]
        ss.feedback.pop(movie_id, None)
        st.toast(f"{title} saiu da Minha lista")
    else:
        _log("quero_ver", movie_id, position, mode)
        ss.mylist = ss.mylist + [movie_id]
        ss.feedback[movie_id] = "quero_ver"
        st.toast(f"{title} foi para a Minha lista")


def remove_saved(movie_id: int) -> None:
    ss = st.session_state
    ss.mylist = [m for m in ss.mylist if m != movie_id]
    ss.feedback.pop(movie_id, None)


def rate_seen(movie_id: int, position: int, mode: str, title: str, key: str) -> None:
    """"Já assisti" com nota: 4–5 entra no gosto, 3 é neutra, 1–2 afasta os parecidos."""
    ss = st.session_state
    idx = ss.get(key)
    if idx is None:
        return
    stars = int(idx) + 1
    _log("ja_vi", movie_id, position, mode, context={"nota": stars})
    ss.feedback[movie_id] = "ja_vi"
    ss.ratings = {**ss.ratings, movie_id: stars}
    if stars >= 4:
        if movie_id not in ss.chosen:
            ss.chosen = ss.chosen + [movie_id]
        st.toast(f"{title} entrou no seu gosto com {stars} estrelas. A lista foi refeita.")
    elif stars == 3:
        st.toast(f"{title}: anotado, não muda suas recomendações")
    else:
        st.toast(f"Vamos mostrar menos filmes parecidos com {title}")


def forget_rating(movie_id: int) -> None:
    """Desfaz uma nota baixa: o filme deixa de afastar os parecidos."""
    ss = st.session_state
    ss.ratings = {m: s for m, s in ss.ratings.items() if m != movie_id}


def dismiss(movie_id: int, position: int, mode: str, title: str = "") -> None:
    _log("nao_interessa", movie_id, position, mode)
    st.session_state.feedback[movie_id] = "nao_interessa"
    st.toast(f"{title} não aparece mais")


def clear_filters() -> None:
    st.session_state.f_genres = []
    st.session_state.pop("f_decades", None)   # o widget volta ao intervalo completo


def log_impressions(movie_ids: list[int], mode: str) -> None:
    """Registra a lista exibida; rerun sem mudança na lista não conta de novo."""
    ss = st.session_state
    key = (ss.variant, app_alpha(), tuple(movie_ids))
    if not movie_ids or ss.get("last_impression") == key:
        return
    _, log, _ = resources()
    log.log_many([dict(user_id=ss.user_id, variant=ss.variant, event="impressao", movie_id=m, position=p,
                       alpha=app_alpha(), mode=mode, n_selected=len(ss.chosen),
                       context={"selected": ss.chosen} if p == 1 else None)
                  for p, m in enumerate(movie_ids, start=1)])
    ss.last_impression = key


def group_recommendations(items: list[Recommendation]) -> tuple[Recommendation | None, list[tuple[str | None, list[Recommendation]]]]:
    """Destaque + grupos "Porque você curtiu X" (ordem do melhor item); grupos pequenos vão para o fim."""
    if not items:
        return None, []
    hero, rest = items[0], items[1:]
    groups: dict[str | None, list[Recommendation]] = {}
    for r in rest:
        groups.setdefault(r.closest_title, []).append(r)
    big = [(k, v[:GROUP_MAX]) for k, v in groups.items() if len(v) >= GROUP_MIN]
    small = [r for k, v in groups.items() if len(v) < GROUP_MIN for r in v]
    if small:
        big.append((None, small[:GROUP_MAX]))
    return hero, big
