"""Exercise the separate installed process. Keep source material in memory."""

from base64 import b64decode, b64encode
from contextlib import contextmanager
from pathlib import Path
import os
import re
from select import select
import signal
import socket
import subprocess
from time import perf_counter
from urllib.parse import urlsplit

from equisymbol.paired_stream import PairedStrip
from research.visual_dialogue import common as c
from playwright.sync_api import sync_playwright

E = c.BASE / "ready-studio"
EXAMPLES = c.BASE / "glyph-studio"
KIT = c.BASE / "illustrated-port"
PLAN = "7193e30dbf6d4292ea87323f622197d895b7194cae0383dc65892d0265792657"
SEAL = "a5aeb755f99beaf0cac28b9f91f3863cf930014fae55b16014b9ab02136a2d26"
# The same notices from research/answer_runs/browser.py, outside the installation.
NOTICES = [
    (
        "The riverside pool opens on 18 June. The indoor pool will reopen on 30 July.",
        "When will the indoor pool reopen?",
    ),
    (
        "南站的接驳车每天上午七点出发。北站的接驳车每天上午八点出发。",
        "北站的接驳车几点出发？",
    ),
]


@contextmanager
def actual(exe, d):
    before = perf_counter()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    child = subprocess.Popen(
        [str(exe), "--no-open"],
        cwd=Path.home(),
        start_new_session=True,
        stdout=subprocess.PIPE,
        env=env,
    )
    url = None
    try:
        assert select([child.stdout], [], [], 100)[0], "listener did not answer"
        url = child.stdout.readline().decode().strip().rsplit(" ", 1)[-1]
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+/", url), url[:45]
        d["first_ready"] = perf_counter() - before
        print("listener", d["first_ready"], flush=True)
        with sync_playwright() as pw:
            br = pw.chromium.launch(
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-background-networking",
                ],
            )
            try:
                d["browser"] = br.version
                yield br, url, before
            finally:
                br.close()
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
        try:
            tail = child.communicate(timeout=125)[0].decode()
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=25)
            raise
        if url:
            with socket.socket() as sock:
                d["closed"] = sock.connect_ex(("127.0.0.1", urlsplit(url).port)) != 0
            d["exit"] = child.returncode
            d["cuda"] = (
                True
                if "CUDA initialized: True" in tail
                else False
                if "CUDA initialized: False" in tail
                else None
            )
    assert d["closed"] and d["exit"] in (0, 130, -2)
    assert d["first_ready"] < 15 and d["cuda"] is not None, (
        d["first_ready"],
        d["cuda"],
        tail[-110:],
    )


@contextmanager
def page(browser, url, lang, d):
    width, height = (1370, 960) if lang == "en" else (390, 845)
    pg = browser.new_page(
        viewport=dict(width=width, height=height), locale=lang, accept_downloads=True
    )
    pg.set_default_timeout(120000)
    errors = []
    traffic = []
    pg.on("pageerror", lambda er: errors.append(str(er)[:170]))
    pg.on(
        "request",
        lambda req: traffic.append(
            req.url.startswith(url) or req.url.startswith(("data:", "blob:"))
        ),
    )
    try:
        pg.goto(url)
        pg.locator("#quick").wait_for(timeout=10000)
        assert not pg.locator("#sample").count()
        yield pg
    finally:
        pg.close()
        if errors:
            print("Browser error", errors[0], flush=True)
    assert not errors and traffic and all(traffic)
    d["local_requests"] = d.get("local_requests", 0) + len(traffic)


def send(pg, fast=False, deny=False):
    with pg.expect_response(lambda r: r.url.endswith("/read")) as req:
        pg.click("#quick" if fast else "#run")
    pg.locator("#run:enabled").wait_for()
    data = req.value.json()
    if deny:
        assert "4B writer is unavailable" in data["error"]
        assert pg.locator("#error").is_visible() and "answer" not in data
        return
    assert "error" not in data, data.get("error")
    assert data["trace"]["path"] == (
        "quick"
        if fast
        else "observe"
        if data["trace"]["operation"] == "read"
        else "writer"
    )
    assert pg.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    )
    return data


def packet(value):
    raw = b64decode(value["packet"], validate=True)
    assert c.digest(raw) == value["sha"]
    return raw


def authentic(d):
    source = PairedStrip.loads(packet(d["source"]))
    out = packet(d["answer"])
    a, b = d["trace"]["bounds"]
    assert source.select(a, b) == PairedStrip.loads(out)
    assert packet(d["citation"]) == out
    return out


def upload(pg, filename, raw):
    pg.locator("#p input").set_input_files(
        dict(
            name=filename,
            mimeType="image/png"
            if filename.endswith(".png")
            else "application/octet-stream",
            buffer=raw,
        )
    )
    pg.locator("#p .file").wait_for()


def reuse(pg, raw):
    with pg.expect_download() as saved:
        pg.locator("#result .controls button").first.click()
    assert saved.value.path().read_bytes() == raw
    pg.click("#clear")
    pg.click('[data-mode="read"]')
    upload(pg, "answer.eqr", raw)
    back = send(pg)
    assert packet(back["source"]) == raw
    return c.digest(raw)


def prepare(pg, i):
    page, question = NOTICES[i]
    pg.click("#clear")
    pg.click('[data-mode="answer"]')
    pg.locator("#p-text").fill(page)
    pg.locator("#q-text").fill(question)


def simple(pg, i, busy=False):
    prepare(pg, i)
    t = perf_counter()
    first = send(pg, True)
    latency = perf_counter() - t
    raw = authentic(first)
    assert first["trace"]["method"] == "small"
    assert first["trace"]["writer_loaded"] is False
    if busy:
        send(pg, deny=True)
        assert (
            pg.locator("#p-text").input_value() == NOTICES[i][0]
            and pg.locator("#q-text").input_value() == NOTICES[i][1]
        )
        assert authentic(send(pg, True)) == raw
    pg.locator("#lang").scroll_into_view_if_needed()
    image = pg.screenshot(full_page=True, animations="disabled")
    return image, dict(
        quick_seconds=latency,
        text=first["answer"]["text"],
        declined_by_writer=busy,
        bounds=first["trace"]["bounds"],
        reused=reuse(pg, raw),
    )


def file(data):
    return dict(kind="file", value=b64encode(data).decode())


def call(pg, url, payload):
    req = pg.request.post(
        url + "read",
        data=payload,
        headers={
            "Origin": url[:-1],
            "X-EquiSymbol": pg.locator('meta[name="key"]').get_attribute("content"),
            "Content-Type": "application/json",
        },
        timeout=100000,
    )
    assert req.ok
    doc = req.json()
    assert "error" not in doc, doc.get("error")
    return doc
