import numpy as np
import pandas as pd
import pytest

from recsys.data import build_genre_matrix, build_movie_table, clean_title, encode_ids, parse_year, split_genres
from recsys.split import split_by_user


@pytest.mark.parametrize("title,year", [
    ("Matrix, The (1999)", 1999),
    ("Toy Story (1995) ", 1995),
    ("Stranger Things (2016–)", 2016),
    ("Babylon 5", None),
])
def test_parse_year(title, year):
    assert parse_year(title) == year


@pytest.mark.parametrize("title,clean", [
    ("Matrix, The (1999)", "The Matrix"),
    ("Few Good Men, A (1992)", "A Few Good Men"),
    ("Blade Runner (1982)", "Blade Runner"),
])
def test_clean_title(title, clean):
    assert clean_title(title) == clean


def test_split_genres_handles_no_genre():
    assert split_genres("Action|Sci-Fi") == ["Action", "Sci-Fi"]
    assert split_genres("(no genres listed)") == []


def test_genre_matrix_multi_hot():
    mat, names = build_genre_matrix([["Action", "Sci-Fi"], [], ["Drama"]])
    assert names == ["Action", "Drama", "Sci-Fi"]
    np.testing.assert_array_equal(mat, [[1, 0, 1], [0, 0, 0], [0, 1, 0]])


@pytest.fixture
def tiny():
    movies = pd.DataFrame({"movieId": [10, 20, 30],
                           "title": ["A (2000)", "B (2001)", "C (2002)"],
                           "genres": ["Action", "Drama", "(no genres listed)"]})
    ratings = pd.DataFrame({"userId": [5, 5, 5, 9, 9, 9],
                            "movieId": [10, 20, 30, 10, 20, 30],
                            "rating": [5.0, 3.0, 4.0, 4.0, 2.0, 1.0],
                            "timestamp": [1, 2, 3, 30, 10, 20]})
    return movies, ratings


def test_encode_ids_contiguous(tiny):
    movies, ratings = tiny
    enc = encode_ids(ratings, movies["movieId"])
    assert sorted(enc["u_idx"].unique()) == [0, 1]
    assert sorted(enc["i_idx"].unique()) == [0, 1, 2]
    assert enc.loc[enc["movieId"] == 20, "i_idx"].iloc[0] == 1


def test_movie_table_stats(tiny):
    movies, ratings = tiny
    table = build_movie_table(movies, None, ratings)
    assert table.loc[0, "n_ratings"] == 2
    assert table.loc[0, "mean_rating"] == pytest.approx(4.5)
    assert table.loc[2, "genre_list"] == []


def test_temporal_split_takes_latest_and_keeps_train(tiny):
    movies, ratings = tiny
    enc = encode_ids(ratings, movies["movieId"])
    train, test = split_by_user(enc, test_frac=0.34, method="temporal")
    # usuário 5: última nota (ts=3) vai para o teste; usuário 9: ts=30
    assert set(test["timestamp"]) == {3, 30}
    assert set(train["u_idx"]) == {0, 1}
    assert len(train) + len(test) == len(enc)


def test_random_split_keeps_every_user_in_train(tiny):
    movies, ratings = tiny
    enc = encode_ids(ratings, movies["movieId"])
    train, test = split_by_user(enc, test_frac=0.9, method="random")
    assert set(train["u_idx"]) == {0, 1}
