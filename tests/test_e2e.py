"""Ponta a ponta com cliques REAIS de mouse no Chrome (opcional: RECSYS_E2E=1).

Os testes com AppTest acionam os widgets direto e não percebem quando um elemento está coberto por
outro ou quando a área clicável está no lugar errado. Este teste sobe o app de verdade e clica pelas
coordenadas da tela (passa pelo hit-testing do navegador).
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from recsys.recommender import Recommender

ROOT = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe")

pytestmark = [
    pytest.mark.skipif(os.environ.get("RECSYS_E2E") != "1", reason="defina RECSYS_E2E=1 para rodar"),
    pytest.mark.skipif(not Path(CHROME).exists(), reason="Chrome não encontrado (CHROME_PATH)"),
    pytest.mark.skipif(not Recommender.artifacts_exist(), reason="rode `python -m recsys.train` antes"),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_cliques_reais(tmp_path):
    port = _free_port()
    env = dict(os.environ, RECSYS_EVENTS_DB=str(tmp_path / "events.db"), PYTHONUTF8="1")
    env.pop("RECSYS_AB", None)
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
                               "--server.headless=true", f"--server.port={port}"],
                              cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        run = subprocess.run([sys.executable, str(ROOT / "tests" / "e2e" / "cliques_reais.py"), str(port)],
                             capture_output=True, text=True, encoding="utf-8", timeout=300)
        assert run.returncode == 0, run.stdout + run.stderr
    finally:
        server.terminate()
