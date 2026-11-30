"""Pôsteres, títulos e sinopses em pt-BR via TMDB (opcional).

O links.csv do MovieLens já traz o tmdbId de cada filme. A chave vem da variável de ambiente
TMDB_API_KEY ou de `.streamlit/secrets.toml` (aceita a "API Key" v3 ou o "Read Access Token" v4).
Sem chave, ou se a API falhar, tudo devolve None e o app segue com o título do MovieLens e um
cartaz tipográfico.

Os metadados (não a chave) ficam em cache em memória e num JSON em disco, para não repetir
requisições entre execuções.
"""
from __future__ import annotations

import json
import os
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from recsys.config import ROOT

SECRETS_PATH = ROOT / ".streamlit" / "secrets.toml"
CACHE_PATH = ROOT / "data" / "tmdb_cache.json"
API_URL = "https://api.themoviedb.org/3/movie/{tmdb_id}"
IMG_URL = "https://image.tmdb.org/t/p/{size}{path}"


def get_api_key() -> str | None:
    """Variável de ambiente TMDB_API_KEY ou, se não houver, `.streamlit/secrets.toml` (fora do git)."""
    if os.environ.get("TMDB_API_KEY"):
        return os.environ["TMDB_API_KEY"]
    secrets = SECRETS_PATH
    if secrets.exists():
        try:
            return tomllib.loads(secrets.read_text(encoding="utf-8")).get("TMDB_API_KEY") or None
        except (tomllib.TOMLDecodeError, OSError):
            return None
    return None


def _auth(api_key: str) -> tuple[dict, dict]:
    # token v4 é um JWT longo (Bearer); a chave v3 é curta (query string)
    if len(api_key) > 40:
        return {"Authorization": f"Bearer {api_key}"}, {}
    return {}, {"api_key": api_key}


def fetch_details(tmdb_id: int, api_key: str, language: str = "pt-BR", timeout: float = 6.0) -> dict | None:
    """{title, overview, poster_path, runtime} no idioma pedido, ou None se falhar."""
    headers, params = _auth(api_key)
    try:
        r = requests.get(API_URL.format(tmdb_id=int(tmdb_id)), headers=headers,
                         params={**params, "language": language}, timeout=timeout)
        if r.status_code != 200:
            return None
        d = r.json()
        return {"title": d.get("title"), "overview": d.get("overview") or "",
                "poster_path": d.get("poster_path"), "backdrop_path": d.get("backdrop_path"),
                "runtime": d.get("runtime")}
    except (requests.RequestException, ValueError):
        return None


def image_url(poster_path: str | None, size: str = "w342") -> str | None:
    return IMG_URL.format(size=size, path=poster_path) if poster_path else None


def poster_url(tmdb_id: int | None, api_key: str | None, timeout: float = 5.0) -> str | None:
    """Compatibilidade: URL do pôster (w342) de um filme, sem cache."""
    if not tmdb_id or not api_key:
        return None
    d = fetch_details(tmdb_id, api_key, timeout=timeout)
    return image_url(d.get("poster_path")) if d else None


class TmdbCatalog:
    """Cache de metadados do TMDB (memória + JSON em disco) com busca em paralelo."""

    def __init__(self, api_key: str | None, cache_path: Path | None = CACHE_PATH, workers: int = 8):
        self.api_key = api_key
        self.cache_path = cache_path
        self.workers = workers
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if cache_path and cache_path.exists():
            try:
                self._data = json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def get(self, tmdb_id: int | None) -> dict | None:
        if tmdb_id is None:
            return None
        return self._data.get(str(int(tmdb_id)))

    def prefetch(self, tmdb_ids: list[int | None]) -> None:
        """Busca os que faltam no cache, em paralelo, e grava o cache em disco."""
        if not self.enabled:
            return
        # entradas antigas do cache sem backdrop_path são buscadas de novo
        missing = sorted({int(t) for t in tmdb_ids if t is not None
                          and "backdrop_path" not in self._data.get(str(int(t)), {})})
        if not missing:
            return
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            results = list(pool.map(lambda t: (t, fetch_details(t, self.api_key)), missing))
        with self._lock:
            for t, d in results:
                if d is not None:
                    self._data[str(t)] = d
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
