import numpy as np
import pandas as pd
import pytest

from recsys.recommender import Recommender

GENRES = ["Action", "Comedy", "Romance", "Sci-Fi"]


@pytest.fixture
def rec():
    # dois "clusters" no espaço de embedding: ficção (0-2) e romance (3-5); 6 é raro
    movies = pd.DataFrame({
        "movieId": [1, 2, 3, 4, 5, 6, 7],
        "display_title": ["Matrix", "Blade Runner", "Alien", "Notting Hill", "Amélie", "Love Actually", "Obscuro"],
        "year": pd.array([1999, 1982, 1979, 1999, 2001, 2003, 2010], dtype="Int64"),
        "genre_list": [["Action", "Sci-Fi"], ["Sci-Fi"], ["Sci-Fi"], ["Comedy", "Romance"],
                       ["Comedy", "Romance"], ["Romance"], ["Sci-Fi"]],
        "n_ratings": [300, 200, 150, 100, 120, 80, 2],
        "mean_rating": [4.2, 4.0, 3.9, 3.5, 4.1, 3.4, 5.0],
        "bayes_score": [4.1, 3.9, 3.8, 3.5, 4.0, 3.45, 3.6],
        "tmdbId": pd.array([603, 78, 348, 509, 194, 508, None], dtype="Int64"),
    })
    emb = np.array([[1, 0.1], [0.9, 0.2], [0.8, 0.0], [0.1, 1], [0.0, 0.9], [-0.1, 1], [1, 0]], dtype=np.float32)
    gm = np.array([[1 if g in gs else 0 for g in GENRES] for gs in movies["genre_list"]], dtype=np.float32)
    return Recommender(movies, emb, gm, GENRES)


def ids(result):
    return [r.movie_id for r in result.items]


def test_excludes_selected_and_respects_top_n(rec):
    res = rec.recommend([1], top_n=3, min_ratings=10)
    assert 1 not in ids(res)
    assert len(res.items) == 3
    assert res.mode == "hibrido"


def test_similar_cluster_comes_first(rec):
    res = rec.recommend([1], alpha=0.7, top_n=2, min_ratings=10)
    assert set(ids(res)) == {2, 3}
    assert res.items[0].closest_title == "Matrix"
    assert "Sci-Fi" in res.items[0].shared_genres


def test_min_ratings_filters_rare_movies(rec):
    assert 7 not in ids(rec.recommend([1], top_n=10, min_ratings=10))
    assert 7 in ids(rec.recommend([1], top_n=10, min_ratings=1))


def test_no_selection_falls_back_to_popularity(rec):
    res = rec.recommend([], top_n=3, min_ratings=10)
    assert res.mode == "popularidade"
    assert ids(res) == [1, 5, 2]          # ordenado pela média bayesiana
    assert "popular" in res.items[0].reason


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_alpha_extremes_use_only_one_part(rec, alpha):
    res = rec.recommend([1, 4], alpha=alpha, top_n=5, min_ratings=10)
    for r in res.items:
        if alpha == 0.0:
            assert r.part_emb == pytest.approx(0.0)
        else:
            assert r.part_gen == pytest.approx(0.0)
        assert r.score == pytest.approx(r.part_emb + r.part_gen)


def test_alpha_zero_is_pure_genre(rec):
    # só conteúdo: com Matrix (Action|Sci-Fi), Blade Runner e Alien empatam (Sci-Fi) e romance zera
    res = rec.recommend([1], alpha=0.0, top_n=5, min_ratings=10)
    scores = {r.movie_id: r.score for r in res.items}
    assert scores[2] == pytest.approx(scores[3])
    assert scores[4] == pytest.approx(0.0)
    # empate desfeito pela média bayesiana (Blade Runner 3.9 > Alien 3.8) e sem citar cosseno
    assert ids(res)[:2] == [2, 3]
    assert "parecido com" not in res.items[0].reason


def test_exclude_movie_ids(rec):
    res = rec.recommend([1], top_n=5, min_ratings=10, exclude_movie_ids=[2])
    assert 2 not in ids(res) and 1 not in ids(res)


def test_genre_profile_and_filters(rec):
    res = rec.recommend([1, 2], top_n=5, min_ratings=10, genre_filter=["Romance"])
    assert res.genre_profile == {"Sci-Fi": 2, "Action": 1}
    assert set(ids(res)) <= {4, 5, 6}
    res = rec.recommend([1], top_n=5, min_ratings=10, year_range=(1990, 2002))
    assert all(1990 <= r.year <= 2002 for r in res.items)


def test_weights_default_is_same_as_no_weights(rec):
    a = rec.recommend([1, 4], top_n=5, min_ratings=10)
    b = rec.recommend([1, 4], top_n=5, min_ratings=10, weights={1: 1.0, 4: 1.0})
    assert ids(a) == ids(b)


def test_negative_weight_pushes_similar_movies_down(rec):
    # gostou de Matrix (5 → +2) e detestou Notting Hill (1 → −2): romance despenca, ficção sobe
    res = rec.recommend([1, 4], top_n=4, min_ratings=10, weights={1: 2.0, 4: -2.0})
    assert ids(res)[:2] in ([2, 3], [3, 2])
    assert ids(res)[-1] in (5, 6)                            # os parecidos com o rejeitado vão para o fim
    neutral = rec.recommend([1, 4], top_n=4, min_ratings=10)
    pos_neg = {r.movie_id: r.score for r in res.items}
    pos_neu = {r.movie_id: r.score for r in neutral.items}
    assert pos_neg[5] < pos_neu[5]                           # Amélie (romance) pontua menos que no perfil neutro


def test_reason_only_cites_liked_movies(rec):
    res = rec.recommend([1, 4], top_n=4, min_ratings=10, weights={1: 2.0, 4: -2.0})
    assert all(r.closest_title == "Matrix" for r in res.items)
    assert res.genre_profile == {"Action": 1, "Sci-Fi": 1}   # perfil exibido não conta o rejeitado


def test_only_negative_or_neutral_falls_back_to_popularity(rec):
    res = rec.recommend([4, 1], top_n=3, min_ratings=10, weights={4: -2.0, 1: 0.0})
    assert res.mode == "popularidade"
    assert 4 not in ids(res) and 1 not in ids(res)           # os avaliados nunca voltam


def test_invalid_alpha(rec):
    with pytest.raises(ValueError):
        rec.recommend([1], alpha=1.5)


def test_unknown_ids_are_ignored(rec):
    assert rec.recommend([999], top_n=2, min_ratings=10).mode == "popularidade"
