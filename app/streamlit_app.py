"""Interface web do CASE 5.  Rodar:  streamlit run app/streamlit_app.py

Duas páginas:
- Descobrir (usuário final): escolher filmes de que gosta e ver o que assistir a seguir, com o motivo.
- Bastidores (avaliador): como o modelo decide, laboratório do α, métricas offline e engajamento.

Teste A/B (opcional):  $env:RECSYS_AB = "1"  antes de rodar. Cada usuário (parâmetro ?uid= da URL)
cai sempre no mesmo grupo: controle = popularidade, tratamento = modelo híbrido.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Recomendador de Filmes", layout="wide")

import common  # noqa: E402
import ui  # noqa: E402
from recsys.recommender import Recommender  # noqa: E402

ui.inject_css()

if not Recommender.artifacts_exist():
    st.html('<div class="page-title">Recomendador de Filmes</div>')
    st.error("Modelo ainda não treinado. Rode no terminal, na raiz do projeto: `python -m recsys.train`")
    st.stop()

common.init_session()

descobrir = st.Page("views/descobrir.py", title="Descobrir", default=True, url_path="descobrir")
bastidores = st.Page("views/bastidores.py", title="Bastidores", url_path="bastidores")
page = st.navigation([descobrir, bastidores], position="hidden")

with st.container(key="nav", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    with st.container(key="nav-left", horizontal=True, width="content", vertical_alignment="center"):
        st.html('<span class="brand">Recomendador de Filmes</span>', width="content")
        st.page_link(descobrir, label="Descobrir")
    with st.container(key="nav-right", horizontal=True, width="content"):
        st.page_link(bastidores, label="Bastidores")

page.run()
