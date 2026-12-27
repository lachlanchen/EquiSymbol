"""Loopback-only reading table for the published material or private math fixtures."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright
from research.visual_dialogue import common as c

SITE = Path("docs/eyes")
W = c.HOME / "atlas-browser"
FILES = "index.html desk.mjs paper.css retina.mjs reader.mjs run.mjs eye.wasm".split()
ASSETS = "alphabet.bin packet.bin plates.bin carrier.mjs eye.bin notices.txt release.json".split()


@contextmanager
def host(fixture=False):
    paths = {p: SITE / p for p in FILES}
    paths.update({p: (W / "fixture" if fixture else SITE) / p for p in ASSETS})
    assert all(p.is_file() for p in paths.values())
    seen = []

    class Static(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            seen.append(self.path)
            key = parsed.path[1:] or "index.html"
            if (
                key not in paths
                or parsed.netloc
                or self.headers.get("Host") != hostport
            ):
                self.send_error(404)
                return
            path = paths[key]
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                "text/javascript"
                if key.endswith(".mjs")
                else guess_type(key)[0] or "application/octet-stream",
            )
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Static) as server:
        hostport = f"127.0.0.1:{server.server_port}"
        url = f"http://{hostport}/"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield url, seen
        finally:
            server.shutdown()
            thread.join(5)


@contextmanager
def open_site(fixture=False, width=1320, height=930, lang="zh"):
    with host(fixture) as (url, seen), sync_playwright() as play:
        browser = play.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            tab = browser.new_page(
                viewport=dict(width=width, height=height),
                locale="zh-CN" if lang == "zh" else "en-US",
            )
            errors, requests = [], []
            tab.on("pageerror", lambda e: errors.append(str(e)))
            tab.on("request", lambda r: requests.append(r.url))
            tab.on(
                "console",
                lambda m: print("browser", m.text[:160], flush=True)
                if m.type == "error"
                else None,
            )
            tab.goto(url + "?lang=" + lang)
            received(tab)
            assert all(
                r.startswith(url) or r.startswith("blob:") or r.startswith("data:")
                for r in requests
            )
            assert not errors, errors
            yield tab, seen
            assert not errors, errors
        finally:
            browser.close()


def received(tab, old=0):
    tab.wait_for_function(
        """prev=>document.querySelector("#dot").dataset.state==="error" ||
        Number(document.querySelector("#mechanism").dataset.reply||0)>prev""",
        arg=old,
        timeout=60000,
    )
    assert tab.locator("#dot").get_attribute("data-state") == "ready", tab.locator(
        "#message"
    ).text_content()
    assert tab.evaluate(
        "document.documentElement.scrollWidth<=window.innerWidth"
    ), "Horizontal overflow"
    return int(tab.locator("#mechanism").get_attribute("data-reply"))


def preview():
    with open_site(True) as (tab, seen):
        print("loaded", len(seen), tab.locator("#message").inner_text())
        tab.screenshot(path=W / "fixture.png", full_page=True)
        i = received(tab)
        tested = len(seen)
        tab.locator("#text").fill("Please show the earlier and later forms of 木.")
        tab.locator("#read").click()
        i = received(tab, i)
        tab.set_viewport_size(dict(width=372, height=915))
        tab.locator("#language").click()
        tab.locator("[data-example='3']").click()
        received(tab, i)
        tab.screenshot(path=W / "fixture-mobile.png", full_page=True)
        print("later requests", seen[tested:])
        assert len(seen) == tested


if __name__ == "__main__":
    preview()
