"""Smoke tests da interface: rodam o app de verdade (sem navegador) com os artefatos treinados."""
from pathlib import Path

import pytest

from recsys.engagement import EventLog
from recsys.recommender import Recommender

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

pytestmark = pytest.mark.skipif(not Recommender.artifacts_exist(),
                                reason="rode `python -m recsys.train` antes")


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "events.db"
    monkeypatch.setenv("RECSYS_EVENTS_DB", str(path))      # não suja o banco real
    monkeypatch.delenv("TMDB_API_KEY", raising=False)      # sem chamadas externas no teste
    monkeypatch.setattr("recsys.tmdb.SECRETS_PATH", tmp_path / "sem_secrets.toml")
    monkeypatch.delenv("RECSYS_AB", raising=False)
    return path


def make_app(uid="teste123"):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params["uid"] = uid
    return app


def pick_buttons(at):
    return [b for b in at.button if b.key and b.key.startswith("pk-")]


def enter(at, n=3):
    """Escolhe os n primeiros pôsteres da chegada e entra nas recomendações."""
    at.run()
    for _ in range(n):
        free = [b for b in pick_buttons(at) if b.label.startswith("Escolher")]
        free[0].click().run()
    at.button(key="cta").click().run()
    return at


def test_chegada_requires_three_choices(db):
    at = make_app()
    at.run()
    assert not at.exception
    cta = at.button(key="cta")
    assert cta.disabled and cta.label == "Escolha mais 3"
    assert len(pick_buttons(at)) == 16
    pick_buttons(at)[0].click().run()
    assert at.button(key="cta").label == "Escolha mais 2"
    assert len(at.session_state["chosen"]) == 1


def test_recommendations_after_choosing(db):
    at = enter(make_app())
    assert not at.exception
    assert at.session_state["entered"] is True
    shown = at.session_state["last_impression"][2]
    assert len(shown) >= 10                                     # destaque + grupos
    assert not set(shown) & set(at.session_state["chosen"])     # nunca recomenda o que já escolheu
    ev = EventLog(db).frame()
    assert (ev["event"] == "impressao").sum() == len(shown)
    assert set(ev["variant"]) == {"livre"}


def test_feedback_flow(db):
    at = enter(make_app())
    shown = list(at.session_state["last_impression"][2])
    hero, second, third = shown[0], shown[1], shown[2]

    at.button(key=f"qv-{hero}").click().run()                   # Quero ver → Minha lista
    assert not at.exception
    assert at.session_state["mylist"] == [hero]
    assert at.button(key=f"sv-{hero}").label == "Na lista"

    n_chosen = len(at.session_state["chosen"])
    at.feedback(key=f"stars-{second}").set_value(4).run()       # Já assisti → 5 estrelas → entra no gosto
    assert not at.exception
    assert second in at.session_state["chosen"] and len(at.session_state["chosen"]) == n_chosen + 1
    assert at.session_state["ratings"][second] == 5
    assert second not in at.session_state["last_impression"][2]

    at.button(key=f"dis-{third}").click().run()                 # Não tenho interesse → some
    assert third not in at.session_state["last_impression"][2]

    ev = EventLog(db).frame()
    assert ev[ev["event"] == "quero_ver"]["movie_id"].tolist() == [hero]
    assert ev[ev["event"] == "ja_vi"]["movie_id"].tolist() == [second]
    assert '"nota": 5' in ev[ev["event"] == "ja_vi"]["context"].iloc[0]
    assert ev[ev["event"] == "nao_interessa"]["movie_id"].tolist() == [third]


def test_low_rating_pushes_away_without_entering_taste(db):
    at = enter(make_app())
    shown = list(at.session_state["last_impression"][2])
    target = shown[1]
    chosen_before = list(at.session_state["chosen"])
    at.feedback(key=f"stars-{target}").set_value(0).run()       # 1 estrela
    assert not at.exception
    assert at.session_state["chosen"] == chosen_before          # não entra no gosto
    assert at.session_state["ratings"][target] == 1
    assert target not in at.session_state["last_impression"][2]
    at.button(key=f"unrate-{target}").click().run()             # desfaz a nota baixa
    assert target not in at.session_state["ratings"]


def test_ab_mode_assigns_variant(db, monkeypatch):
    monkeypatch.setenv("RECSYS_AB", "1")
    at = enter(make_app())
    assert not at.exception
    variants = set(EventLog(db).frame()["variant"])
    assert len(variants) == 1 and variants <= {"controle", "tratamento"}
    assert not [s for s in at.slider if "α" in s.label]         # o usuário final não vê o α


def test_bastidores_page(db):
    at = make_app()
    at.run()
    at.switch_page("views/bastidores.py").run()
    assert not at.exception
    assert any(s.label.startswith("α") for s in at.slider)      # o laboratório do α mora aqui
