"""Identidade visual "Sala escura" (receitas em .claude/skills/deslop/receitas.md): CSS, ícones e HTML.

Os componentes visuais são HTML (st.html); as ações continuam sendo widgets do Streamlit, estilizados
por CSS a partir da `key` de cada um (o Streamlit expõe a key como classe `st-key-<key>`).
"""
from __future__ import annotations

from html import escape
from urllib.parse import quote

import streamlit as st

from common import MovieView

# ícones próprios: traço 1,5 px, cantos arredondados, grade de 16 px
_SVG = {
    "save": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="black" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M4 2.5h8v11l-4-2.6-4 2.6z"/><path d="M8 5.5v4M6 7.5h4"/></svg>',
    "saved": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="black" stroke="black" stroke-width="1.5" stroke-linejoin="round"><path d="M4 2.5h8v11l-4-2.6-4 2.6z"/></svg>',
    "more": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="black"><circle cx="3.5" cy="8" r="1.3"/><circle cx="8" cy="8" r="1.3"/><circle cx="12.5" cy="8" r="1.3"/></svg>',
    "plus": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="black" stroke-width="1.5" stroke-linecap="round"><path d="M8 3v10M3 8h10"/></svg>',
    "filter": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="black" stroke-width="1.5" stroke-linecap="round"><path d="M2.5 4.5h11M4.5 8h7M6.5 11.5h3"/></svg>',
    "check": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 8.5l3 3 6-7"/></svg>',
    "star": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" fill="black"><path d="M8 1.8l1.9 3.9 4.3.6-3.1 3 .7 4.3L8 11.6l-3.8 2 .7-4.3-3.1-3 4.3-.6z"/></svg>',
}


def _mask(name: str) -> str:
    return f'url("data:image/svg+xml,{quote(_SVG[name])}")'


CSS = f"""
<style>
:root {{ --canvas:#121519; --card:#1a1f25; --line:#2a313a; --ink:#ece8e1; --ink2:#a7adb5; --ink3:#7d848d;
        --acc:#f2b544; --acc-ink:#1a1408; }}
/* moldura do Streamlit some */
/* o cabeçalho fixo do Streamlit fica por cima da navegação e engole o clique: sai de vez */
[data-testid="stHeader"] {{ display:none; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display:none; }}
[data-testid="stMainBlockContainer"] {{ max-width:1344px; padding:8px 32px 64px; }}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display:none; }}
h1, h2, h3 {{ font-weight:600 !important; letter-spacing:-.015em; }}

/* navegação própria */
.st-key-nav {{ min-height:64px; border-bottom:1px solid var(--line); margin-bottom:8px; align-items:center; gap:24px; }}
.st-key-nav [data-testid="stPageLink"] {{ white-space:nowrap; }}
.st-key-nav [data-testid="stPageLink"] a {{ padding:4px 0; background:transparent !important; }}
.st-key-nav [data-testid="stPageLink"] p {{ color:var(--ink2); font-size:14px; }}
.st-key-nav [data-testid="stPageLink"] a[aria-current="page"] p {{ color:var(--ink); }}
.st-key-nav-left {{ gap:24px; align-items:center; }}
.st-key-nav-right [data-testid="stPageLink"] p {{ color:var(--ink3); }}
.st-key-nav-right [data-testid="stPageLink"] a[aria-current="page"] p {{ color:var(--ink); }}
.brand {{ font-weight:600; font-size:16px; letter-spacing:-.01em; color:var(--ink); margin-right:16px; white-space:nowrap; }}

/* botões: primário (acento) e secundário (contorno) */
.stButton button, [data-testid="stPopover"] button {{ border-radius:8px; font-weight:400; }}
.stButton button[kind="primary"] {{ background:var(--acc); color:var(--acc-ink); border:0; font-weight:600; }}
.stButton button[kind="primary"]:hover {{ background:#f5c262; color:var(--acc-ink); }}
.stButton button[kind="primary"]:disabled {{ opacity:.4; background:var(--acc); color:var(--acc-ink); }}
.pick-sub {{ color:var(--ink2); font-size:14px; margin-top:4px; }}
.film-count {{ color:var(--ink2); font-size:14px; margin-left:12px; font-variant-numeric:tabular-nums; }}
.stButton button[kind="secondary"], [data-testid="stPopover"] > div > button {{ background:transparent; border:1px solid var(--line); color:var(--ink2); }}
.stButton button[kind="secondary"]:hover, [data-testid="stPopover"] > div > button:hover {{ border-color:var(--ink3); color:var(--ink); }}

/* ícones nos botões por prefixo de key */
[class*="st-key-qv-"] button::before, [class*="st-key-sv-"] button::before, [class*="st-key-add-"] button::before,
[class*="st-key-filt"] button::before {{
  content:""; width:16px; height:16px; margin-right:6px; background:currentColor; flex:none;
  -webkit-mask:var(--ic) center/16px no-repeat; mask:var(--ic) center/16px no-repeat; }}
[class*="st-key-qv-"] {{ --ic:{_mask("save")}; }}
[class*="st-key-sv-"] {{ --ic:{_mask("saved")}; }}
[class*="st-key-add-"] {{ --ic:{_mask("plus")}; }}
[class*="st-key-filt"] {{ --ic:{_mask("filter")}; }}
[class*="st-key-sv-"] button {{ color:var(--acc) !important; border-color:color-mix(in srgb, var(--acc) 45%, transparent) !important; }}
[class*="st-key-qv-"] button, [class*="st-key-sv-"] button, [class*="st-key-add-"] button, [class*="st-key-filt"] button {{
  justify-content:center; }}
[class*="st-key-qv-"] button > div, [class*="st-key-sv-"] button > div, [class*="st-key-add-"] button > div,
[class*="st-key-filt"] button > div {{ flex:0 0 auto; width:auto; }}
/* popovers da faixa: sem a setinha padrão */
.st-key-strip [data-testid="stPopover"] button [data-testid="stIconMaterial"] {{ display:none; }}
/* "Mais" (popover): só o ícone de três pontos */
[class*="st-key-more-"] [data-testid="stPopover"] > div > button {{ width:32px; min-width:32px; padding:0; justify-content:center; }}
[class*="st-key-more-"] [data-testid="stPopover"] > div > button p,
[class*="st-key-more-"] [data-testid="stPopover"] > div > button svg,
[class*="st-key-more-"] [data-testid="stPopover"] > div > button [data-testid="stIconMaterial"] {{ display:none; }}
[class*="st-key-more-"] [data-testid="stPopover"] > div > button::before {{ content:""; width:16px; height:16px; background:currentColor;
  -webkit-mask:{_mask("more")} center/16px no-repeat; mask:{_mask("more")} center/16px no-repeat; }}
[data-baseweb="tag"] {{ background:var(--card) !important; border:1px solid var(--line); }}
[data-baseweb="tag"] span {{ color:var(--ink) !important; }}
[data-baseweb="tag"] svg {{ color:var(--ink2) !important; }}
[data-testid="stPopoverBody"] {{ background:var(--card); border:1px solid var(--line); border-radius:10px; }}
[data-testid="stPopoverBody"] hr {{ margin:8px 0; }}
[class*="st-key-stars-"] button {{ color:var(--ink3); }}
[class*="st-key-stars-"] button:hover, [class*="st-key-stars-"] button[aria-checked="true"] {{ color:var(--acc); }}
.stars-hint {{ color:var(--ink2); font-size:12px; margin-top:4px; }}

/* faixa de contexto */
.st-key-strip {{ padding:8px 0 16px; }}
.lbl {{ font-size:12px; color:var(--ink3); white-space:nowrap; margin-right:4px; }}
.minis {{ display:flex; gap:8px; align-items:center; }}
.mini {{ width:32px; aspect-ratio:2/3; border-radius:4px; object-fit:cover; display:block; background:var(--card); }}

/* destaque */
/* acabamento (dose média): degradê tonal; o backdrop do filme entra por cima via hero_backdrop() */
.st-key-hero {{ background:linear-gradient(180deg, #1f252c 0%, var(--card) 70%); border:1px solid #313944;
  border-radius:10px; padding:24px; gap:32px; background-size:cover; background-position:center 30%; }}
.poster, .hero-poster {{ box-shadow:inset 0 0 0 1px rgba(255,255,255,.06), 0 10px 18px -10px rgba(5,7,10,.75); }}
.st-key-hero-body {{ gap:0; }}
.hero-poster {{ width:220px; aspect-ratio:2/3; border-radius:6px; object-fit:cover; display:block; }}
.kicker {{ font-size:12px; color:var(--acc); font-weight:600; letter-spacing:.02em; }}
.hero-title {{ font-size:40px; line-height:1.1; font-weight:600; letter-spacing:-.02em; margin:8px 0 0; color:var(--ink); }}
.meta {{ color:var(--ink2); margin-top:12px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; font-size:14px; }}
.star {{ display:inline-flex; align-items:center; gap:4px; color:var(--ink); }}
.ic {{ display:inline-block; width:14px; height:14px; background:currentColor; flex:none;
  -webkit-mask:var(--ic) center/contain no-repeat; mask:var(--ic) center/contain no-repeat; }}
.ic-star {{ --ic:{_mask("star")}; color:var(--acc); }}
.ic-check {{ --ic:{_mask("check")}; }}
.overview {{ color:var(--ink2); max-width:640px; margin-top:16px; font-size:16px; line-height:1.5;
  display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; }}
.why {{ display:flex; align-items:center; gap:12px; margin:24px 0 16px; color:var(--ink2); font-size:14px; }}
.why img, .why .ph {{ width:28px; aspect-ratio:2/3; border-radius:3px; object-fit:cover; }}
.why b {{ color:var(--ink); font-weight:600; }}

/* grupos e cards */
.g-head {{ display:flex; align-items:center; gap:12px; margin:40px 0 4px; }}
.g-head img {{ width:28px; aspect-ratio:2/3; border-radius:3px; object-fit:cover; }}
.g-head h2 {{ font-size:20px; font-weight:600; margin:0; padding:0; color:var(--ink); }}
.g-head h2 span {{ color:var(--ink3); font-weight:400; }}
.poster {{ width:100%; aspect-ratio:2/3; border-radius:6px; object-fit:cover; display:block; background:var(--card); }}
.ph {{ background:var(--card); border:1px solid var(--line); display:flex; flex-direction:column; justify-content:flex-end;
  padding:12px; color:var(--ink); font-weight:600; line-height:1.2; overflow:hidden; }}
.ph small {{ color:var(--ink2); font-weight:400; margin-top:4px; }}
.c-title {{ margin-top:12px; font-weight:600; line-height:1.3; color:var(--ink); font-size:14px;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; min-height:2.6em; }}
.c-sub {{ color:var(--ink3); font-size:12px; margin-top:4px; display:flex; gap:6px; align-items:center; }}
.c-why {{ display:flex; gap:6px; align-items:center; font-size:12px; color:var(--ink2); margin-top:6px; }}
.c-why img {{ width:16px; aspect-ratio:2/3; border-radius:2px; object-fit:cover; }}
[class*="st-key-acts-"] {{ gap:8px; margin-top:4px; }}
[class*="st-key-acts-"] .stButton {{ flex:1; }}

/* chegada: seletor de pôsteres */
.pick-title {{ font-size:28px; line-height:1.15; font-weight:600; letter-spacing:-.015em; color:var(--ink); margin:32px 0 0; }}
.film {{ display:inline-flex; align-items:center; padding:10px 8px; background:#0b0c0e; border-radius:4px;
  background-image:radial-gradient(circle,#2c3036 1.6px,transparent 1.8px),radial-gradient(circle,#2c3036 1.6px,transparent 1.8px);
  background-size:8px 8px; background-repeat:repeat-x; background-position:2px 1px, 2px calc(100% - 1px); }}
.film .fr {{ width:28px; height:42px; margin:0 4px; border-radius:2px; background:#23262b; overflow:hidden; display:block; }}
.film .fr img {{ width:100%; height:100%; object-fit:cover; display:block; }}
.film-more {{ color:var(--ink2); font-size:12px; margin-left:8px; }}
[class*="st-key-tile-"] {{ position:relative; gap:0; transition:opacity .2s ease-out; }}
/* o botão cobre o pôster inteiro: quem é posicionado é o contêiner do botão (filho direto do tile),
   senão o "inset:0" se mede pelo próprio contêiner, que fica abaixo da imagem */
[class*="st-key-tile-"] > [data-testid="stElementContainer"]:has(.stButton) {{ position:absolute; inset:0; z-index:2; margin:0;
  width:100% !important; height:100% !important; max-width:none !important; }}
[class*="st-key-tile-"] .stButton, [class*="st-key-tile-"] .stButton > div {{ position:static; width:100%; height:100%; }}
[class*="st-key-tile-"] .stButton button {{ position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:pointer; }}
[class*="st-key-tile-"] .stButton button:focus-visible {{ opacity:1; background:transparent; outline:2px solid var(--acc); }}
.tile {{ position:relative; }}
.tile .ck {{ position:absolute; top:8px; right:8px; width:24px; height:24px; border-radius:12px; background:var(--acc);
  color:var(--acc-ink); display:none; align-items:center; justify-content:center; }}
.tile .ck .ic {{ width:14px; height:14px; }}
.tile.on .ck {{ display:flex; }}
.tile.on .poster {{ outline:2px solid var(--acc); outline-offset:2px; box-shadow:0 -12px 24px -12px color-mix(in srgb, var(--acc) 45%, transparent); }}
.tile .t {{ font-size:12px; color:var(--ink2); margin-top:8px; line-height:1.3; min-height:2.6em;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }}
/* efeito "pôster aceso": com alguma escolha, os não escolhidos apagam */
.st-key-picker-has [class*="st-key-tile-"][class*="-off"] {{ opacity:.6; }}
.st-key-picker-has [class*="st-key-tile-"][class*="-off"]:hover {{ opacity:.8; }}
@media (prefers-reduced-motion: reduce) {{ [class*="st-key-tile-"] {{ transition:none; }} }}

/* bastidores */
.sec {{ font-size:20px; font-weight:600; margin:48px 0 12px; color:var(--ink); }}
.page-title {{ font-size:28px; font-weight:600; letter-spacing:-.015em; margin:32px 0 4px; color:var(--ink); }}
.page-sub {{ color:var(--ink2); font-size:14px; max-width:720px; }}
.pipe {{ display:flex; gap:8px; align-items:stretch; margin-top:16px; }}
.pipe .st {{ flex:1; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; }}
.pipe .st b {{ display:block; color:var(--ink); font-weight:600; font-size:14px; }}
.pipe .st span {{ color:var(--ink2); font-size:12px; }}
.pipe .ar {{ color:var(--ink3); align-self:center; }}
.tile-m {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; height:100%; }}
.tile-m .n {{ font-size:28px; font-weight:600; font-variant-numeric:tabular-nums; color:var(--ink); }}
.tile-m .l {{ font-size:12px; color:var(--ink2); margin-top:4px; }}
.note {{ color:var(--ink2); font-size:12px; max-width:760px; margin-top:8px; }}
.verdict {{ color:var(--ink); font-size:16px; max-width:900px; margin:0 0 16px; line-height:1.5; }}
.verdict b {{ font-weight:600; }}
.sub-t {{ color:var(--ink2); font-size:12px; margin-bottom:8px; }}
.gloss {{ display:grid; grid-template-columns:160px 1fr; gap:8px 16px; font-size:14px; margin:0; }}
.gloss dt {{ color:var(--ink); font-weight:600; }}
.gloss dd {{ color:var(--ink2); margin:0; }}
.tbl {{ width:100%; border-collapse:collapse; font-size:14px; }}
.tbl th {{ text-align:left; font-weight:400; color:var(--ink2); font-size:12px; padding:8px 12px; border-bottom:1px solid var(--line); }}
.tbl td {{ padding:10px 12px; border-bottom:1px solid var(--line); color:var(--ink); }}
.tbl .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.tbl td.num:empty::after {{ content:"—"; color:var(--ink3); }}
</style>
"""


def inject_css() -> None:
    st.html(CSS)


# ------------------------------------------------------------------ peças em HTML
def poster(mv: MovieView, size: str = "w342", cls: str = "poster") -> str:
    url = mv.poster(size)
    if url:
        return f'<img class="{cls}" src="{url}" alt="{escape(mv.title)}" loading="lazy">'
    year = f"<small>{mv.year}</small>" if mv.year else ""
    return f'<div class="{cls} ph">{escape(mv.title)}{year}</div>'


def thumb(mv: MovieView | None, cls: str = "mini") -> str:
    if mv is None:
        return ""
    url = mv.poster("w92")
    return (f'<img class="{cls}" src="{url}" alt="{escape(mv.title)}" title="{escape(mv.label)}">' if url
            else f'<span class="{cls} ph" title="{escape(mv.label)}"></span>')


def stars(rating: float) -> str:
    return f'<span class="star"><span class="ic ic-star"></span>{f"{rating:.1f}".replace(".", ",")}</span>'


def minis(items: list[MovieView], label: str = "") -> str:
    lbl = f'<span class="lbl">{escape(label)}</span>' if label else ""
    return f'<div class="minis">{lbl}' + "".join(thumb(m) for m in items) + "</div>"


def hero_media(mv: MovieView) -> str:
    return poster(mv, "w500", "hero-poster")


def because_text(because: MovieView, given: int | None) -> str:
    if given:
        return f'Porque você deu <b>{given} estrelas</b> para <b>{escape(because.title)}</b>'
    return f'Porque você curtiu <b>{escape(because.title)}</b>'


def hero_text(mv: MovieView, because: MovieView | None, given: int | None = None) -> str:
    meta = " · ".join(x for x in [str(mv.year) if mv.year else "", f"{mv.runtime} min" if mv.runtime else ""] if x)
    why = (f'<div class="why">{thumb(because, "")}<span>{because_text(because, given)}</span></div>'
           if because else '<div class="why"></div>')
    overview = f'<p class="overview">{escape(mv.overview)}</p>' if mv.overview else ""
    return (f'<div class="kicker">Sua melhor aposta</div><div class="hero-title">{escape(mv.title)}</div>'
            f'<div class="meta"><span>{meta}</span><span>{escape(", ".join(mv.genres))}</span>{stars(mv.rating)}</div>'
            f"{overview}{why}")


def hero_backdrop(mv: MovieView) -> str:
    """CSS do destaque com o backdrop do filme; o degradê deixa a área do texto quase sólida (contraste)."""
    url = mv.backdrop("w1280")
    if not url:
        return ""
    card = "26,31,37"
    return ("<style>.st-key-hero { background-image:"
            f"linear-gradient(90deg, rgb({card}) 0%, rgb({card}) 32%, rgba({card},.94) 58%, rgba({card},.5) 100%),"
            f"linear-gradient(0deg, rgb({card}) 0%, rgba({card},0) 45%), url('{url}'); }}</style>")


def group_head(because: MovieView | None, title: str | None = None, given: int | None = None) -> str:
    if because is None:
        return f'<div class="g-head"><h2>{escape(title or "Mais para você")}</h2></div>'
    lead = f"Porque você deu {given} estrelas para" if given else "Porque você curtiu"
    return (f'<div class="g-head">{thumb(because, "")}<h2><span>{lead}</span> '
            f"{escape(because.title)}</h2></div>")


def card(mv: MovieView, because: MovieView | None = None) -> str:
    why = (f'<div class="c-why">{thumb(because, "")}{escape(because.title)}</div>' if because else "")
    year = f"{mv.year} · " if mv.year else ""
    return (f'{poster(mv, "w342")}<div class="c-title">{escape(mv.title)}</div>'
            f'<div class="c-sub">{year}{stars(mv.rating)}</div>{why}')


def tile(mv: MovieView, on: bool) -> str:
    return (f'<div class="tile {"on" if on else ""}">{poster(mv, "w342")}<span class="ck"><span class="ic ic-check"></span></span>'
            f'<div class="t">{escape(mv.title)}</div></div>')


def table(headers: list[str], rows: list[list[str]], num_from: int = 1) -> str:
    """Tabela na identidade: colunas a partir de `num_from` são números (direita, algarismos tabulares)."""
    th = "".join(f'<th class="{"num" if i >= num_from else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i >= num_from else ""}">{escape(v)}</td>'
                                    for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f'<table class="tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def film_strip(chosen: list[MovieView], frames: int = 3) -> str:
    cells = "".join(f'<span class="fr">{thumb(chosen[i], "") if i < len(chosen) else ""}</span>' for i in range(frames))
    more = f'<span class="film-more">+{len(chosen) - frames}</span>' if len(chosen) > frames else ""
    label = f"{len(chosen)} de {frames}" if len(chosen) <= frames else f"{len(chosen)} escolhidos"
    return (f'<span class="film" role="img" aria-label="{label}">{cells}</span>{more}'
            f'<span class="film-count">{label}</span>')
