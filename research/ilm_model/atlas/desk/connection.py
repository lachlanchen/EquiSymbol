"""One local test connection for the three immutable release files."""

from __future__ import annotations
from contextlib import contextmanager
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from threading import Thread
from pathlib import Path
from urllib.parse import urlsplit


@contextmanager
def publish(study: Path, pen: Path, atlas: Path, *, damage=None):
    """Serve exactly three paths on loopback. No directory, upload or file access."""
    files = {"/study.html": study, "/writer-lines.html": pen, "/forms.html": atlas}
    accesses = []

    class Assets(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            accesses.append((self.path, "Cookie" in self.headers, "Referer" in self.headers))
            if path not in files:
                self.send_error(404)
                return
            file = files[path]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(file.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with file.open("rb") as f:
                if path == damage:
                    self.wfile.write(bytes([f.read(1)[0] ^ 1]))
                while block := f.read(512 << 10):
                    self.wfile.write(block)

    with ThreadingHTTPServer(("127.0.0.1", 0), Assets) as http:
        t = Thread(target=http.serve_forever, args=(0.10,), daemon=True)
        t.start()
        try:
            yield "http://127.0.0.1:%d" % http.server_port, accesses
        finally:
            http.shutdown()
            t.join(timeout=3)
            if t.is_alive():
                raise RuntimeError("Reader verification did not exit")


def launch(p):
    return p.chromium.launch(
        headless=True,
        args=[
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--no-default-browser-check",
            "--no-first-run",
            "--renderer-process-limit=2",
        ],
    )


def open_page(browser, url, *, offline, width=1392, height=940):
    c = browser.new_context(viewport=dict(width=width, height=height), offline=offline)
    a = c.new_page()
    a.set_default_timeout(45000)
    errors = []
    requests = []
    a.on("pageerror", lambda e: errors.append(str(e)))
    a.on("request", lambda r: requests.append((r.method, r.url, len(r.post_data_buffer or b""))))
    if not offline:
        c.add_cookies([dict(url=url, name="study_verification", value="fixture")])
    a.goto(url, wait_until="load")
    if a.evaluate("navigator.onLine") == offline:
        raise RuntimeError("Network setting differs")
    return a, errors, requests


def inspect_requests(requests, initial, endpoints=()):
    relevant = [x for x in requests if not x[1].startswith("blob:")]
    if sorted(relevant) != sorted(("GET", url, 0) for url in [initial, *endpoints]):
        raise RuntimeError("Unexpected browser traffic", relevant)


def urls(public):
    return ["/" + public[k]["file"] + "?v=" + public[k]["sha"][:12] for k in ("pen", "atlas")]
