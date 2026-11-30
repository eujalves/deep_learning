"""Descobrir — esta tela existe para a pessoa achar o próximo filme a partir do que já gosta,
entendendo por que cada um foi sugerido. Ela não é a tela de configurar o modelo nem de ver métricas.

Estados: chegada (escolher ≥ 3 filmes) → recomendações (destaque + grupos "Porque você curtiu X").
"""
from __future__ import annotations

import streamlit as st

import common as c
import ui
from recsys import config

rec, log, cat = c.resources()
ss = st.session_state
GENRES_EN = {pt: en for en, pt in c.GENRES_PT.items()}
YEARS = rec.movies["year"].dropna().astype(int)
DECADES = list(range(int(YEARS.min()) // 10 * 10, int(YEARS.max()) // 10 * 10 + 10, 10))


def search_box(key: str, placeholder: str) -> None:
    st.selectbox("Buscar um filme", options=rec.catalog_options(min_ratings=1), format_func=rec.label,
                 index=None, placeholder=placeholder, key=key, label_visibility="collapsed",
                 on_change=c.add_choice_from_search, args=(key,))


# ------------------------------------------------------------------ chegada
def chegada() -> None:
    popular = [r.movie_id for r in rec.recommend([], top_n=32, min_ratings=config.DEFAULT_MIN_RATINGS).items]
    extra = [m for m in ss.chosen if m not in popular[:16]]          # escolhidos pela busca vêm primeiro
    grid_ids = (extra + [m for m in popular if m not in extra])[:16]
    mv = c.views(rec, cat, list(dict.fromkeys(grid_ids + ss.chosen)))
    chosen_mv = [mv[m] for m in ss.chosen if m in mv]

    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        st.html('<div class="pick-title">Escolha filmes que você curte</div>', width="content")
        st.html(ui.film_strip(chosen_mv), width="content")
    st.html('<div class="pick-sub">Escolha 3 ou mais. A lista sai deles. Clique de novo para tirar.</div>')
    with st.container(width=420):
        search_box("busca_chegada", "Buscar outro filme")

    with st.container(key="picker-has" if ss.chosen else "picker"):
        for start in range(0, len(grid_ids), 8):
            cols = st.columns(8, gap="small")
            for col, m in zip(cols, grid_ids[start:start + 8]):
                on = m in ss.chosen
                with col, st.container(key=f"tile-{m}-{'on' if on else 'off'}"):
                    st.html(ui.tile(mv[m], on))
                    st.button(("Tirar " if on else "Escolher ") + mv[m].title, key=f"pk-{m}",
                              on_click=c.toggle_choice, args=(m,))

    missing = c.MIN_CHOICES - len(ss.chosen)
    st.button(f"Escolha mais {missing}" if missing > 0 else "Ver recomendações", key="cta", type="primary",
              disabled=missing > 0, on_click=c.enter_recommendations)


# ------------------------------------------------------------------ recomendações
def actions(movie_id: int, position: int, mode: str, title: str, primary: bool = False) -> None:
    saved = movie_id in ss.mylist
    with st.container(key=f"acts-{movie_id}", horizontal=True, gap="small"):
        st.button("Na lista" if saved else "Quero ver", key=f"{'sv' if saved else 'qv'}-{movie_id}",
                  type="primary" if primary and not saved else "secondary", width="stretch",
                  on_click=c.toggle_save, args=(movie_id, position, mode, title))
        with st.container(key=f"more-{movie_id}", width="content"):
            with st.popover("Mais opções"):
                st.markdown("**Já assisti** · que nota você dá?")
                st.feedback("stars", key=f"stars-{movie_id}", on_change=c.rate_seen,
                            args=(movie_id, position, mode, title, f"stars-{movie_id}"))
                st.html('<div class="stars-hint">4 ou 5 entra no seu gosto · 1 ou 2 mostra menos parecidos</div>')
                st.divider()
                st.button("Não tenho interesse", key=f"dis-{movie_id}", type="tertiary",
                          on_click=c.dismiss, args=(movie_id, position, mode, title))


def _movie_row(m: int, mv: dict[int, c.MovieView], key: str, on_click, stars: int | None = None) -> None:
    """Linha de lista dentro de um popover: miniatura + título (+ nota) + "Tirar"."""
    with st.container(horizontal=True, vertical_alignment="center"):
        label = (mv[m].label if m in mv else str(m)) + (f" · {stars}★" if stars else "")
        st.html(ui.thumb(mv.get(m)) + f'<span class="lbl" style="color:var(--ink)">{label}</span>', width="stretch")
        st.button("Tirar", key=key, type="tertiary", on_click=on_click, args=(m,))


def _filters_active() -> int:
    full = (DECADES[0], DECADES[-1])
    dec = ss.get("f_decades")
    return len(ss.f_genres) + (1 if dec and tuple(dec) != full else 0)


def context_strip(mv: dict[int, c.MovieView]) -> None:
    """Seu gosto (+ adicionar) à esquerda; filtros e Minha lista à direita."""
    with st.container(key="strip"):
        left, right = st.columns([1, 1], vertical_alignment="center")
    with left, st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html(ui.minis([mv[m] for m in ss.chosen if m in mv], "Seu gosto"), width="content")
        with st.container(key="add-gosto", width="content"), st.popover("Adicionar"):
            search_box("busca_gosto", "Buscar um filme")
            for m in ss.chosen:
                _movie_row(m, mv, f"rm-{m}", c.remove_choice, ss.ratings.get(m))
            avoided = [m for m, s in ss.ratings.items() if s <= 2]
            if avoided:
                st.html('<div class="lbl" style="margin-top:8px">Mostrando menos parecidos com</div>')
                for m in avoided:
                    _movie_row(m, mv, f"unrate-{m}", c.forget_rating, ss.ratings[m])
    with right, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small"):
        n_f = _filters_active()
        with st.container(key="filt", width="content"), st.popover(f"Filtrar · {n_f}" if n_f else "Filtrar"):
            st.multiselect("Gênero", sorted(c.GENRES_PT.values()), key="f_genres", placeholder="Todos")
            # value= define o modo intervalo; o estado fica na key (Limpar filtros apaga a key)
            st.select_slider("Década", options=DECADES, value=(DECADES[0], DECADES[-1]), key="f_decades",
                             format_func=lambda d: f"{d}s")
            if n_f:
                st.button("Limpar filtros", key="clear-f", type="tertiary", on_click=c.clear_filters)
        if ss.mylist:
            st.html(ui.minis([mv[m] for m in ss.mylist if m in mv], f"Minha lista · {len(ss.mylist)}"),
                    width="content")
            with st.container(key="more-lista", width="content"), st.popover("Minha lista"):
                for m in ss.mylist:
                    _movie_row(m, mv, f"unsave-{m}", c.remove_saved)
        else:
            st.html('<span class="lbl">Minha lista · vazia</span>', width="content")


def recomendacoes() -> None:
    alpha = c.app_alpha()
    hidden = c.hidden_ids()
    genre_filter = [GENRES_EN[g] for g in ss.f_genres] or None
    dec = ss.get("f_decades")
    year_range = None if not dec or tuple(dec) == (DECADES[0], DECADES[-1]) else (dec[0], dec[1] + 9)
    kw = dict(top_n=c.SHOWN_TOP_N, min_ratings=config.DEFAULT_MIN_RATINGS, genre_filter=genre_filter,
              year_range=year_range)
    if alpha is None:   # grupo controle do A/B: popularidade, sem revelar o grupo
        result = rec.recommend([], exclude_movie_ids=ss.chosen + hidden, **kw)
        hero, groups = (result.items[0], [(None, result.items[1:13])]) if result.items else (None, [])
    else:
        ids, weights = c.profile()
        result = rec.recommend(ids, alpha=alpha, exclude_movie_ids=hidden, weights=weights, **kw)
        hero, groups = c.group_recommendations(result.items)

    shown = ([hero.movie_id] if hero else []) + [r.movie_id for _, items in groups for r in items]
    by_title = {rec.movies.loc[rec.movies["movieId"] == m, "display_title"].iloc[0]: m for m in ss.chosen}
    mv = c.views(rec, cat, list(dict.fromkeys(shown + ss.chosen + ss.mylist + list(ss.ratings))))
    c.log_impressions(shown, result.mode)
    context_strip(mv)

    if hero is None:
        st.html('<div class="g-head"><h2>Nada com esses filtros</h2></div>')
        st.button("Limpar filtros", key="clear-empty", on_click=c.clear_filters)
        return

    because = mv.get(by_title.get(hero.closest_title)) if result.mode == "hibrido" else None
    if backdrop_css := ui.hero_backdrop(mv[hero.movie_id]):   # sem TMDB não há backdrop
        st.html(backdrop_css)
    with st.container(key="hero", horizontal=True):
        st.html(ui.hero_media(mv[hero.movie_id]), width="content")
        with st.container(key="hero-body"):
            st.html(ui.hero_text(mv[hero.movie_id], because,
                                 ss.ratings.get(by_title.get(hero.closest_title)) if because else None))
            with st.container(width=200):
                actions(hero.movie_id, 1, result.mode, mv[hero.movie_id].title, primary=True)

    pos = 2
    for because_title, items in groups:
        group_because = mv.get(by_title.get(because_title)) if because_title else None
        st.html(ui.group_head(group_because, given=ss.ratings.get(by_title.get(because_title)) if group_because else None))
        cols = st.columns(6, gap="medium")
        for col, r in zip(cols, items):
            with col:
                item_because = (mv.get(by_title.get(r.closest_title))
                                if because_title is None and result.mode == "hibrido" else None)
                st.html(ui.card(mv[r.movie_id], item_because))
                actions(r.movie_id, pos, result.mode, mv[r.movie_id].title)
            pos += 1


if ss.entered and ss.chosen:
    recomendacoes()
else:
    chegada()
