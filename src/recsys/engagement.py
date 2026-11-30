"""Medição de engajamento: eventos da interface, sorteio do teste A/B e análise.

Eventos gravados (tabela `events` num SQLite local):
- impressao      : um filme foi exibido numa posição da lista (denominador das taxas)
- quero_ver      : interesse explícito (o "clique" que conta como engajamento)
- ja_vi          : o usuário já conhecia o filme (recomendação óbvia, sinal de baixa novidade)
- nao_interessa  : rejeição explícita

Com usuários reais, `summarize` responde "o modelo aumenta o engajamento?" comparando a taxa de
quero_ver por impressão entre controle (popularidade) e tratamento (modelo), com teste z.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ACTIONS = ("quero_ver", "ja_vi", "nao_interessa")
EVENT_TYPES = ("impressao", *ACTIONS)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT    NOT NULL,
    user_id    TEXT    NOT NULL,
    variant    TEXT    NOT NULL,
    event      TEXT    NOT NULL,
    movie_id   INTEGER NOT NULL,
    position   INTEGER,
    alpha      REAL,
    mode       TEXT,
    n_selected INTEGER,
    context    TEXT
)
"""


def assign_variant(user_id: str, variants: list[str], salt: str = "case5-ab-v1") -> str:
    """Sorteio determinístico: o mesmo usuário cai sempre no mesmo grupo (sem guardar estado)."""
    h = int(hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest(), 16)
    return variants[h % len(variants)]


class EventLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def log(self, user_id: str, variant: str, event: str, movie_id: int, position: int | None = None,
            alpha: float | None = None, mode: str | None = None, n_selected: int | None = None,
            context: dict | None = None) -> None:
        self.log_many([dict(user_id=user_id, variant=variant, event=event, movie_id=movie_id,
                            position=position, alpha=alpha, mode=mode, n_selected=n_selected, context=context)])

    def log_many(self, rows: list[dict]) -> None:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        values = []
        for r in rows:
            if r["event"] not in EVENT_TYPES:
                raise ValueError(f"evento desconhecido: {r['event']!r}")
            values.append((ts, r["user_id"], r["variant"], r["event"], int(r["movie_id"]), r.get("position"),
                           r.get("alpha"), r.get("mode"), r.get("n_selected"),
                           json.dumps(r["context"], ensure_ascii=False) if r.get("context") else None))
        with self._conn() as c:
            c.executemany("INSERT INTO events (ts, user_id, variant, event, movie_id, position, alpha, mode, "
                          "n_selected, context) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", values)

    def frame(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT * FROM events ORDER BY id", c)


# ---------------------------------------------------------------- análise
def summarize(events: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por variante: usuários, impressões e taxas de cada ação por impressão."""
    if events.empty:
        return pd.DataFrame()
    counts = events.pivot_table(index="variant", columns="event", values="id", aggfunc="count", fill_value=0)
    for e in EVENT_TYPES:
        if e not in counts:
            counts[e] = 0
    out = pd.DataFrame({
        "usuarios": events.groupby("variant")["user_id"].nunique(),
        "impressoes": counts["impressao"],
        **{a: counts[a] for a in ACTIONS},
    })
    imp = out["impressoes"].where(out["impressoes"] > 0)
    out["taxa_quero_ver"] = out["quero_ver"] / imp
    out["taxa_ja_vi"] = out["ja_vi"] / imp
    out["taxa_rejeicao"] = out["nao_interessa"] / imp
    return out.fillna(0.0)


def rate_by_position(events: pd.DataFrame, action: str = "quero_ver", max_pos: int = 10) -> pd.DataFrame:
    """Taxa da ação por posição na lista (viés de posição: o topo recebe mais atenção)."""
    if events.empty:
        return pd.DataFrame()
    ev = events[events["position"].notna() & (events["position"] <= max_pos)]
    imp = ev[ev["event"] == "impressao"].groupby(["variant", "position"]).size()
    act = ev[ev["event"] == action].groupby(["variant", "position"]).size()
    rate = (act.reindex(imp.index, fill_value=0) / imp).rename(f"taxa_{action}")
    return rate.unstack("variant").sort_index()


def two_proportion_ztest(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Teste z para diferença de proporções (bilateral). Retorna (z, p-valor)."""
    if min(n1, n2) == 0:
        return 0.0, 1.0
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (x2 / n2 - x1 / n1) / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return z, p


def compare_variants(summary: pd.DataFrame, control: str = "controle", treatment: str = "tratamento",
                     action: str = "quero_ver") -> dict | None:
    """Diferença na taxa da ação (tratamento − controle) e significância. None se faltar variante."""
    if summary.empty or control not in summary.index or treatment not in summary.index:
        return None
    c, t = summary.loc[control], summary.loc[treatment]
    z, p = two_proportion_ztest(int(c[action]), int(c["impressoes"]), int(t[action]), int(t["impressoes"]))
    rc, rt = float(c[f"taxa_{action}"]), float(t[f"taxa_{action}"])
    return {"control_rate": rc, "treatment_rate": rt, "diff": rt - rc,
            "lift": (rt / rc - 1) if rc > 0 else None, "z": z, "p_value": p}


def sample_size_per_group(base_rate: float, min_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Impressões por grupo para detectar um aumento relativo `min_lift` sobre `base_rate`."""
    from statistics import NormalDist

    p1, p2 = base_rate, base_rate * (1 + min_lift)
    za = NormalDist().inv_cdf(1 - alpha / 2)
    zb = NormalDist().inv_cdf(power)
    p_bar = (p1 + p2) / 2
    n = ((za * math.sqrt(2 * p_bar * (1 - p_bar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
         / (p2 - p1) ** 2)
    return math.ceil(n)
