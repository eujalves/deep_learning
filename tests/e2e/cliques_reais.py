"""Verifica a interface com cliques REAIS de mouse (Input.dispatchMouseEvent nas coordenadas),
que passam pelo hit-testing do navegador — diferente de element.click(), que pula essa etapa.

uso: python real_clicks.py PORTA
"""
import asyncio, json, os, subprocess, sys, tempfile, time, urllib.request
import websockets

CHROME = os.environ.get("CHROME_PATH", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
PORT = int(sys.argv[1]); DBG = 9361
READY = ("document.body && document.body.innerText.includes('Recomendador') && "
         "![...document.querySelectorAll('button')].some(b => b.innerText.trim() === 'Stop')")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("OK   " if ok else "FALHOU ") + name + (f"  ({detail})" if detail else ""))


async def main():
    chrome = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", f"--remote-debugging-port={DBG}",
                               f"--user-data-dir={tempfile.mkdtemp()}", "--window-size=1440,900", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                tabs = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{DBG}/json").read())
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page"); break
            except Exception:
                time.sleep(0.2)
        async with websockets.connect(ws_url, max_size=100_000_000) as ws:
            n = 0
            async def call(m, **p):
                nonlocal n; n += 1; my = n
                await ws.send(json.dumps({"id": my, "method": m, "params": p}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == my:
                        return msg.get("result", {})
            async def js(expr):
                return (await call("Runtime.evaluate", returnByValue=True, expression=expr)).get("result", {}).get("value")
            async def settle(extra=1.2):
                await asyncio.sleep(0.8)
                for _ in range(100):
                    if await js(READY):
                        break
                    await asyncio.sleep(0.3)
                await asyncio.sleep(extra)
            async def mouse_click(selector):
                """Rola até o elemento e clica com o mouse no centro visível dele."""
                box = await js(f"""(() => {{ const e = document.querySelector({json.dumps(selector)});
                    if (!e) return null; e.scrollIntoView({{block:'center'}});
                    const b = e.getBoundingClientRect(); return [b.x + b.width/2, b.y + b.height/2]; }})()""")
                if not box:
                    return False
                await asyncio.sleep(0.4)
                box = await js(f"(() => {{ const b = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return [b.x + b.width/2, b.y + b.height/2]; }})()")
                x, y = box
                for t in ("mouseMoved", "mousePressed", "mouseReleased"):
                    await call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)
                await settle()
                return True

            await call("Emulation.setDeviceMetricsOverride", width=1440, height=900, deviceScaleFactor=1, mobile=False)
            await call("Page.navigate", url=f"http://localhost:{PORT}/?uid=realclick"); await settle(2)

            # 1. pôster: clicar no CENTRO da imagem tem que escolher o filme
            await mouse_click("[class*='st-key-tile-'] .tile .poster")
            count = await js("document.querySelector('.film-count')?.innerText")
            check("clique no centro do pôster escolhe o filme", count == "1 de 3", f"contador: {count}")
            # 2. clicar de novo no mesmo pôster tira
            await mouse_click("[class*='st-key-tile-'][class*='-on'] .tile .poster")
            count = await js("document.querySelector('.film-count')?.innerText")
            check("clique de novo no pôster tira o filme", count == "0 de 3", f"contador: {count}")
            # 3. três escolhas + botão principal
            for _ in range(3):
                await mouse_click("[class*='st-key-tile-'][class*='-off'] .tile .poster")
            count = await js("document.querySelector('.film-count')?.innerText")
            check("três escolhas pelo mouse", count == "3 de 3", f"contador: {count}")
            await mouse_click(".st-key-cta button")
            hero = await js("!!document.querySelector('.st-key-hero')")
            check("botão 'Ver recomendações' leva às recomendações", hero)
            # 4. Quero ver no destaque
            await mouse_click(".st-key-hero [class*='st-key-qv-'] button")
            saved = await js("!!document.querySelector('.st-key-hero [class*=\"st-key-sv-\"]')")
            check("'Quero ver' do destaque salva (vira 'Na lista')", saved)
            # 5. ⋯ abre o menu
            await mouse_click(".st-key-hero [class*='st-key-more-'] button")
            menu = await js("!!document.querySelector('[data-testid=\"stPopoverBody\"]') && document.body.innerText.includes('Já assisti')")
            check("botão '⋯' abre o menu 'Já assisti'", menu)
            await call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
            await call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
            await asyncio.sleep(0.6)
            await js("window.scrollTo(0,0); document.querySelectorAll('*').forEach(e => { if (e.scrollTop) e.scrollTop = 0; })")
            # 6. link Bastidores na navegação
            await mouse_click(".st-key-nav-right [data-testid='stPageLink'] a")
            on_bast = await js("location.pathname.includes('bastidores') && document.body.innerText.includes('Laboratório')")
            check("link 'Bastidores' troca de página", on_bast, await js("location.pathname"))
            # 7. e volta pelo 'Descobrir'
            await mouse_click(".st-key-nav-left [data-testid='stPageLink'] a")
            back = await js("!location.pathname.includes('bastidores') && !!document.querySelector('.st-key-hero')")
            check("link 'Descobrir' volta (mantendo o estado)", back, await js("location.pathname"))
    finally:
        chrome.terminate()


sys.stdout.reconfigure(encoding="utf-8")
asyncio.run(main())
print(f"\n{sum(results)}/{len(results)} verificações passaram")
sys.exit(0 if all(results) else 1)
