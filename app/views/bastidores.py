"""Bastidores — esta área existe para o avaliador entender como o modelo decide e se ele funciona,
offline e com usuários. Ela não é a tela de recomendar filmes. O α mora aqui, como laboratório.

Ordem: como decide → laboratório → funciona offline? → funciona com gente?
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import common as c
import ui
from recsys import config
from recsys.engagement import compare_variants, rate_by_position, sample_size_per_group, summarize

rec, log, cat = c.resources()
metrics = c.load_metrics() or {}
ss = st.session_state
def br(x: float, nd: int = 0) -> str:
    """Número no formato pt-BR (milhar com ponto, decimal com vírgula)."""
    inteiro, _, dec = f"{x:,.{nd}f}".partition(".")
    inteiro = inteiro.replace(",", ".")
    return f"{inteiro},{dec}" if dec else inteiro


INK, INK2, INK3, LINE, CARD, ACC = "#ece8e1", "#a7adb5", "#7d848d", "#2a313a", "#1a1f25", "#f2b544"

st.html('<div class="page-title">Bastidores</div>'
        '<p class="page-sub">Como o recomendador decide, um laboratório para mexer no peso α e as evidências '
        'de que ele funciona — nos dados e com pessoas.</p>')

# ------------------------------------------------------------------ como decide
st.html('<div class="sec">Como decide</div>'
        '<div class="pipe">'
        '<div class="st"><b>100 mil notas</b><span>MovieLens: 610 pessoas, 9,7 mil filmes, 1,7% da matriz preenchida</span></div><div class="ar">→</div>'
        '<div class="st"><b>Embeddings</b><span>fatoração de matrizes (MF) e NCF híbrido aprendem um vetor por filme</span></div><div class="ar">→</div>'
        '<div class="st"><b>Pontuação</b><span>α · cosseno com seus filmes + (1−α) · cosseno de gêneros</span></div><div class="ar">→</div>'
        '<div class="st"><b>Decisão</b><span>tira os escolhidos, os vistos e os com menos de 20 notas</span></div><div class="ar">→</div>'
        '<div class="st"><b>Top-N + motivo</b><span>agrupa pelo filme seu mais parecido</span></div>'
        '</div>')

# ------------------------------------------------------------------ laboratório
st.html('<div class="sec">Laboratório</div>')
lab_left, lab_mid, lab_right = st.columns([1, 1.7, 1.3], gap="large")
default_profile = ss.chosen or [2571, 260, 541]
with lab_left:
    profile = st.multiselect("Perfil de teste", rec.catalog_options(min_ratings=1), default=default_profile,
                             format_func=rec.label, max_selections=10, key="lab_profile")
    alpha = st.slider("α · gênero ← → padrão de notas", 0.0, 1.0, config.DEFAULT_ALPHA, 0.05, key="lab_alpha",
                      help="0 = só gêneros (conteúdo); 1 = só o padrão de notas aprendido pelo modelo (colaborativa). Nos dados, a novidade cai levemente com α maior.")
    min_ratings = st.slider("Mínimo de notas por filme", 1, 100, config.DEFAULT_MIN_RATINGS, key="lab_min")
    top_n = st.slider("Quantidade", 5, 20, 10, key="lab_n")

with lab_mid:
    res = rec.recommend(profile, alpha=alpha, top_n=top_n, min_ratings=min_ratings)
    if res.mode == "popularidade":
        st.caption("Sem perfil: o app cai na popularidade (média bayesiana).")
    names = c.views(rec, cat, [r.movie_id for r in res.items])
    rows = [{"filme": names[r.movie_id].label if r.movie_id in names else r.title,
             "colaborativa": r.part_emb, "gênero": r.part_gen} for r in res.items]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=38 + 35 * len(rows),
                 column_config={
                     "filme": st.column_config.TextColumn("filme", width="large"),
                     "colaborativa": st.column_config.ProgressColumn("α · colaborativa", min_value=0, max_value=1,
                                                                     format="%.2f", width="small"),
                     "gênero": st.column_config.ProgressColumn("(1−α) · gênero", min_value=0, max_value=1,
                                                               format="%.2f", width="small"),
                 })
    if res.mode == "hibrido":
        st.html(f'<p class="note">Perfil de gêneros: {" · ".join(f"{c.GENRES_PT.get(g, g)} ×{n}" for g, n in res.genre_profile.items())} '
                f'· {br(res.n_candidates)} candidatos após os filtros.</p>')

cs = metrics.get("coldstart", {})
src = metrics.get("app_emb_source", "mf")
k = metrics.get("config", {}).get("k", 10)
with lab_right:
    curve = cs.get(src, {})
    pts = [{"alpha": float(key.split("=")[1]), "p": v[f"precision@{k}"]} for key, v in curve.items() if key.startswith("alpha=")]
    if pts:
        df = pd.DataFrame(pts).sort_values("alpha")
        pop = curve.get("popularidade", {}).get(f"precision@{k}")
        nearest = df.iloc[(df["alpha"] - alpha).abs().argsort()[:1]]
        base = alt.Chart(df).encode(
            x=alt.X("alpha:Q", title="α", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(values=[0, .25, .5, .75, 1], format=".2~f", grid=False, tickColor=LINE, domainColor=LINE)),
            y=alt.Y("p:Q", title=None, scale=alt.Scale(zero=True),
                    axis=alt.Axis(format=".3f", tickCount=4, gridColor=LINE, gridWidth=1, domain=False, ticks=False)))
        hover = alt.selection_point(on="pointerover", nearest=True, fields=["alpha"], empty=False)
        line = base.mark_line(color=INK2, strokeWidth=2, strokeCap="round", strokeJoin="round")
        dots = base.mark_circle(size=64, color=INK2, stroke=CARD, strokeWidth=2, opacity=1).encode(
            tooltip=[alt.Tooltip("alpha:Q", title="α", format=".2f"), alt.Tooltip("p:Q", title=f"Precision@{k}", format=".4f")]
        ).add_params(hover)
        cur = alt.Chart(nearest).mark_circle(size=144, color=ACC, stroke=CARD, strokeWidth=2, opacity=1).encode(
            x="alpha:Q", y="p:Q")
        cur_lbl = alt.Chart(nearest).mark_text(dy=-14, color=INK, fontSize=12, fontWeight=600).encode(
            x="alpha:Q", y="p:Q", text=alt.Text("p:Q", format=".3f"))
        layers = [line, dots, cur, cur_lbl]
        if pop is not None:
            ref = alt.Chart(pd.DataFrame({"p": [pop]}))
            layers += [ref.mark_rule(color=INK3, strokeWidth=1, strokeDash=[4, 4]).encode(y="p:Q"),
                       ref.mark_text(align="left", baseline="bottom", dy=-4, color=INK2, fontSize=12).encode(
                           y="p:Q", x=alt.value(4), text=alt.value(f"popularidade {br(pop, 3)}"))]
        chart = (alt.layer(*layers).properties(width="container", height=220,
                                                title=alt.TitleParams(f"Precision@{k} conforme o α", anchor="start",
                                                                      color=INK, fontSize=14, fontWeight=600))
                 .configure_view(stroke=None)
                 .configure(background="transparent", font="Instrument Sans",
                            locale={"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["R$", ""]}})
                 .configure_axis(labelColor=INK2, titleColor=INK2, labelFontSize=12, titleFontSize=12))
        st.altair_chart(chart, width="stretch")
        st.html(f'<p class="note">Protocolo B, simulação de usuário novo: 5 filmes bem avaliados de cada pessoa viram as escolhas; '
                f'o ponto em destaque é o α mais próximo do escolhido ao lado. Embeddings do {src.upper()}.</p>')
        with st.expander("Ver dados"):
            st.dataframe(df.rename(columns={"alpha": "α", "p": f"Precision@{k}"}), hide_index=True, width="stretch")
    else:
        st.caption("Rode `python -m recsys.train` para gerar a curva.")

# ------------------------------------------------------------------ funciona nos dados?
st.html('<div class="sec">Funciona nos dados?</div>')
if metrics:
    ds, sp = metrics["dataset"], metrics["split"]
    res_ = metrics["results"]
    hyb = cs.get(src, {}).get(f"alpha={config.DEFAULT_ALPHA:.2f}", {})
    popc = cs.get(src, {}).get("popularidade", {})
    ncf_rmse = res_.get("HybridNCF", {}).get("rmse")
    if hyb and popc and ncf_rmse:
        st.html(f'<p class="verdict"><b>Veredito:</b> para prever a nota, o NCF é o melhor (RMSE {br(ncf_rmse, 3)}). '
                f'Para montar a lista de um usuário novo, nenhum α supera a popularidade em precisão '
                f'({br(hyb[f"precision@{k}"], 3)} vs. {br(popc[f"precision@{k}"], 3)}); o modelo ganha em cobertura '
                f'({hyb["coverage"]:.0%} vs. {popc["coverage"]:.0%} do catálogo) e em novidade.</p>')
    off_left, off_right = st.columns([2, 1.2], gap="large")
    with off_left:
        st.html(f'<div class="sub-t">Protocolo A · ranking por nota prevista, catálogo inteiro</div>')
        rows = [{"modelo": {"media_global": "Média global", "popularidade": "Popularidade"}.get(n, n),
                 "RMSE": r.get("rmse"), "MAE": r.get("mae"), f"Precision@{k}": r.get(f"precision@{k}")}
                for n, r in res_.items()]
        fmt = lambda v: br(v, 3) if v is not None else ""  # noqa: E731 — vazio vira "—" no CSS
        st.html(ui.table(["modelo", "RMSE", "MAE", f"Precision@{k}"],
                         [[r["modelo"], fmt(r["RMSE"]), fmt(r["MAE"]), fmt(r[f"Precision@{k}"])] for r in rows]))
        st.html(f'<p class="note">Split {sp["method"]}: as notas mais recentes de cada pessoa ficam no teste '
                f'({br(sp["test"])} notas). Este protocolo ordena todo o catálogo pela nota prevista; o gráfico do '
                f'laboratório e os números ao lado usam o protocolo B (usuário novo com 5 escolhas), por isso a '
                f'popularidade aparece com {fmt(res_.get("popularidade", {}).get(f"precision@{k}"))} aqui e '
                f'{fmt(popc.get(f"precision@{k}"))} lá.</p>')
    with off_right:
        st.html('<div class="sub-t">Protocolo B · usuário novo, α = '
                f'{br(config.DEFAULT_ALPHA, 1)}</div>')
        t1, t2 = st.columns(2)
        if hyb and popc:
            t1.html(f'<div class="tile-m"><div class="n">{hyb["coverage"]:.0%}</div><div class="l">do catálogo aparece em '
                    f'alguma lista · popularidade {popc["coverage"]:.0%}</div></div>')
            t2.html(f'<div class="tile-m"><div class="n">{br(hyb["novelty"], 1)}</div><div class="l">de novidade · '
                    f'popularidade {br(popc["novelty"], 1)}</div></div>')
else:
    st.caption("Rode `python -m recsys.train` para gerar as métricas.")

# ------------------------------------------------------------------ funciona com pessoas?
st.html('<div class="sec">Funciona com pessoas?</div>')
events = log.frame()
ab_on = config.experiment_enabled()
GROUP_PT = {"livre": "sem experimento", "controle": "controle", "tratamento": "tratamento"}
NEEDED = sample_size_per_group(0.05, 0.10)          # impressões por grupo para ver +10% sobre 5%
MIN_FOR_RATES = 1000                                # abaixo disso, taxa por posição é ruído

n_imp = int((events["event"] == "impressao").sum()) if not events.empty else 0
if not ab_on:
    verdict = "sem experimento ligado, não dá para comparar o modelo com a popularidade."
elif n_imp == 0:
    verdict = "experimento ligado, ainda sem impressões."
else:
    verdict = None
summary = summarize(events) if not events.empty else None
cmp = compare_variants(summary) if summary is not None else None
if verdict is None and cmp:
    per_group = int(summary["impressoes"].min())
    verdict = ("diferença significativa no “Quero ver”." if cmp["p_value"] < 0.05 and per_group >= NEEDED else
               f"inconclusivo: {br(per_group)} de ~{br(NEEDED)} impressões por grupo necessárias.")
elif verdict is None:
    verdict = "os dois grupos ainda não têm impressões."
st.html(f'<p class="verdict"><b>Veredito:</b> {verdict}</p>'
        '<p class="note">Cada filme exibido conta uma impressão. “Quero ver” é a métrica principal; “Já assisti” e '
        '“Não tenho interesse” são as de guarda. '
        + ("Teste A/B ligado: controle = popularidade, tratamento = modelo." if ab_on else
           "Para comparar, o app precisa rodar com o teste A/B ligado (variável <code>RECSYS_AB=1</code>).")
        + "</p>")
if summary is not None:
    if cmp:
        a, b, p = st.columns(3)
        a.html(f'<div class="tile-m"><div class="n">{cmp["control_rate"]:.1%}</div><div class="l">“Quero ver” por impressão · controle</div></div>')
        b.html(f'<div class="tile-m"><div class="n">{cmp["treatment_rate"]:.1%}</div><div class="l">“Quero ver” por impressão · tratamento '
               f'({cmp["diff"] * 100:+.1f} p.p.)</div></div>')
        p.html(f'<div class="tile-m"><div class="n">p = {br(cmp["p_value"], 3)}</div><div class="l">teste z de duas proporções</div></div>')
    shown = summary.rename(index=GROUP_PT).rename_axis("grupo")
    counts = shown[["usuarios", "impressoes", "quero_ver", "ja_vi", "nao_interessa"]].rename(columns={
        "usuarios": "pessoas", "impressoes": "impressões", "quero_ver": "quero ver", "ja_vi": "já assisti",
        "nao_interessa": "sem interesse"})
    eng_left, eng_right = st.columns([1.4, 1], gap="large")
    with eng_left:
        st.dataframe(counts, width="stretch")
    with eng_right:
        if n_imp >= MIN_FOR_RATES:
            by_pos = rate_by_position(events).rename(columns=GROUP_PT).rename_axis("posição")
            st.dataframe(by_pos.style.format("{:.1%}", na_rep="—"), width="stretch")
            st.html('<p class="note">Taxa de “Quero ver” por posição na lista.</p>')
        else:
            st.html(f'<p class="note">Taxas por posição aparecem a partir de {br(MIN_FOR_RATES)} impressões '
                    f'(hoje: {br(n_imp)}). Com menos que isso, um único clique vira “50%”.</p>')
    st.download_button("Baixar eventos (CSV)", events.to_csv(index=False).encode("utf-8"), "eventos.csv", "text/csv")
else:
    st.caption("Ainda não há eventos. Use o Descobrir para gerar alguns.")

with st.expander("Glossário"):
    st.html('<dl class="gloss">'
            '<dt>Embedding</dt><dd>vetor de números que o modelo aprende para cada filme a partir das notas; filmes avaliados do mesmo jeito pelas mesmas pessoas ficam próximos.</dd>'
            '<dt>MF · NCF</dt><dd>fatoração de matrizes (afinidade = produto escalar) e Neural Collaborative Filtering (embeddings + gêneros → camadas densas).</dd>'
            '<dt>Cosseno</dt><dd>semelhança entre dois vetores, de −1 a 1.</dd>'
            '<dt>α</dt><dd>peso entre o padrão de notas (embeddings) e os gêneros na pontuação.</dd>'
            '<dt>RMSE · MAE</dt><dd>erro médio da nota prevista, na escala de 0,5 a 5 (menor é melhor).</dd>'
            f'<dt>Precision@{k}</dt><dd>dos {k} primeiros da lista, a fração que a pessoa de fato avaliou com nota ≥ 4 depois.</dd>'
            '<dt>Cobertura</dt><dd>fração do catálogo elegível que aparece em alguma lista.</dd>'
            '<dt>Novidade</dt><dd>−log₂ da fração de pessoas que avaliaram o filme: quanto maior, menos óbvio.</dd>'
            '<dt>Impressão</dt><dd>um filme exibido numa posição da lista.</dd>'
            '</dl>')
