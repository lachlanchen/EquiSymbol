"""Read both history directions from actual HTTP inputs, then inspect the originals."""

from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from PIL import Image
from playwright.sync_api import sync_playwright
import cv2
import torch

from equisymbol import timeline as app
from radial.ilm.tokens import lexicon, vocabulary
from radial.stream_folio import Glyph, png
from research.script_history import browser as previous
from . import choose as d
from .choose import c, ink, vl, history

BASE = d.W / "browser"
REPORT = d.E / "browser.json"
UI = Path("equisymbol/timeline_ui")
FILES = ["index.html", "timeline.css", "timeline.js", "water.jpg"]
STYLES = ("explicit", "optical")


def reopen(data):
    packet = app.Carrier.receive(lexicon(), data)
    assert not packet.corrections
    return packet.ink


def check(item, question):
    r = item["record"]
    files = {k: b64decode(b, validate=True) for k, b in item["files"].items()}
    assert r["files"] == {k: c.digest(b) for k, b in files.items()}
    image = ink.snapshot(question)
    assert png(image) == files["question.png"] and r["size"] == list(image.size)
    assert ink.visual_hash(image) == r["question"]
    if isinstance(question, str):
        assert ink.snapshot(reopen(files["question.eqg"])).tobytes() == image.tobytes()
    else:
        assert "question.eqg" not in files
    a = r["reply"]
    p = a["photo"]["point"]
    if p["box"]:
        assert p["point"] is not None
        box = tuple(p["box"])
        glyph = Glyph.from_image(image.crop(box))
        assert p["crop"] == glyph.digest and png(glyph.original()) == files["focus.png"]
        assert reopen(files["focus.eqg"]).cells == (glyph,)
    else:
        assert "focus.png" not in files and "focus.eqg" not in files
    if r["page"] is None:
        assert (
            a["packet"] is None
            and a["marks"] is None
            and not r["forms"]
            and a["stop"] != "stop"
        )
        assert all(k not in files for k in ("answer.png", "answer.eqg", "page.png"))
        return files
    assert a["packet"] == c.digest(files["answer.eqg"]) and a["stop"] == "stop"
    out = reopen(files["answer.eqg"])
    assert a["marks"] == [g.digest for g in out.cells]
    assert app.exchange.preview(out) == files["answer.png"]
    page = Image.open(BytesIO(files["page.png"]))
    assert ink.visual_hash(page) == a["page"] and list(page.size) == r["page"]["size"]
    assert a["rows"] == [g["row"] for g in r["forms"]]
    expected = [j + 1 for j, (b, u) in enumerate(r["scores"]) if b > 0]
    expected.sort(
        key=lambda j: r["scores"][j - 1][1], reverse=not a["photo"]["reverse"]
    )
    assert a["rows"] == expected
    for obj, cell in zip(r["forms"], out.cells, strict=True):
        addr = obj["files"]
        assert obj["digest"] == cell.digest
        assert obj["values"] == r["scores"][obj["row"] - 1]
        assert png(cell.original()) == files[addr["original"]]
        assert cell == Glyph.from_image(page.crop(tuple(obj["box"])))
        assert reopen(files[addr["stream"]]).cells == (cell,)
        m = (obj["box"][1] + obj["box"][3]) // 2
        assert files[addr["caption"]] == png(page.crop((72, m - 32, 456, m + 32)))
    return files


def same(a, b):
    assert {k: v for k, v in a.items() if k not in ("reply", "elapsed")} == {
        k: v for k, v in b.items() if k not in ("reply", "elapsed")
    }
    assert {k: v for k, v in a["reply"].items() if k != "seconds"} == {
        k: v for k, v in b["reply"].items() if k != "seconds"
    }


def screen(tab, dest):
    tab.evaluate("Promise.all(Array.from(document.images, x=>x.src?x.decode():null))")
    assert tab.evaluate(
        "Array.from(document.images).every(x=>!x.src||x.naturalWidth>0)"
    )
    tab.evaluate("document.fonts.ready.then(()=>true)")
    assert tab.evaluate("document.documentElement.scrollWidth<=innerWidth")
    tab.screenshot(full_page=True, path=str(dest))
    return c.sha(dest)


def download(tab, selector, expected):
    with tab.expect_download() as req:
        tab.locator(selector).click()
    assert req.value.path().read_bytes() == expected
    req.value.delete()


def exercise(tab, url, question, mode, file=None, bad=False):
    if tab.locator("#detach").is_visible():
        tab.locator("#detach").click()
    tab.locator("#mode").select_option(mode)
    if file is not None or isinstance(question, bytes):
        name, kind, raw = (
            file if file is not None else ("question.jpg", "image/jpeg", question)
        )
        tab.locator("#attach").set_input_files(
            dict(name=name, mimeType=kind, buffer=raw)
        )
        assert tab.locator("#query").is_disabled()
    else:
        tab.locator("#query").fill(question)
    with tab.expect_response(url + "/page") as pending:
        tab.locator("#ask").click()
    res = pending.value
    tab.locator("#ask:enabled").wait_for()
    if bad:
        assert (
            res.status == 422
            and tab.locator("#result").is_hidden()
            and tab.locator("#status").is_visible()
        )
        return
    assert res.status == 200
    msg = res.request.post_data_json
    tab.wait_for_selector("#result:not([hidden])")
    if file is None:
        obs = msg["question"]
        assert (
            obs["text"] if isinstance(question, str) else b64decode(obs["image"])
        ) == question
    data = res.json()
    meta = data["record"]
    assert msg["mode"] == meta["requested"] == mode
    assert tab.locator(".piece").count() == len(meta["forms"])
    for k, row in enumerate(meta["forms"]):
        b = tab.locator(".piece").nth(k)
        assert b.locator("span").inner_text() == row["printed"]
        b.click()
        assert b.get_attribute("aria-pressed") == "true"
        assert (
            tab.locator("#cell").get_attribute("href").split(",")[1]
            == data["files"][row["files"]["stream"]]
        )
    if meta["forms"]:
        tab.locator(".piece").first.click()
    tab.evaluate("scrollTo(0,0)")
    return meta, check(data, question)


def outcome(book, title, reverse, meta, files, train):
    expected = previous.ordered(book, title)
    if reverse:
        expected.reverse()
    r = meta["reply"]
    name = r["photo"]["title"]
    entry = meta["page"]["title"] if meta["page"] else None
    seen = name == title and entry == title
    actual = reopen(files["answer.eqg"]).cells if "answer.eqg" in files else ()
    correct = (
        tuple(g for _, g in expected) == actual and len({n for n, _ in expected}) >= 2
    )
    return dict(
        title=title,
        reverse=reverse,
        source=meta["question"],
        file=meta["files"]["question.png"],
        seen=seen,
        read=name,
        opened=entry,
        state=r["state"],
        route=r["photo"]["task"],
        direction=r["photo"]["reverse"],
        direction_correct=reverse == r["photo"]["reverse"],
        fit=title in train,
        expected=[g.digest for _, g in expected],
        observed=[g.digest for g in actual],
        stage=[s for s, _ in expected],
        exact=seen and correct and r["stop"] == "stop",
        packet=r["packet"],
        stop=r["stop"],
        elapsed=meta["elapsed"],
    )


def count(rows):
    both = {h: all(r["exact"] for r in rows if r["title"] == h) for h in d.EXAMPLES}
    assert {(h, b) for h in d.EXAMPLES for b in (False, True)} == {
        (r["title"], r["reverse"]) for r in rows
    }
    assert len(rows) == 24
    return dict(
        both=sum(both.values()),
        families=12,
        questions=len(rows),
        heading=sum(r["seen"] for r in rows),
        direction=sum(r["direction_correct"] for r in rows),
        stopped=sum(r["stop"] == "stop" for r in rows),
        correct=sum(r["exact"] for r in rows),
        primary=sum(r["exact"] and not r["reverse"] for r in rows),
        reverse=sum(r["exact"] and r["reverse"] for r in rows),
        warm_median_s=statistics.median(r["elapsed"] for r in rows[1:]),
    )


def scan(pw, http, base, book, train):
    browser = pw.chromium.launch(
        headless=True, args=["--disable-gpu", "--disable-background-networking"]
    )
    ui = browser.new_page(viewport=dict(width=1280, height=940))
    errors = []
    ui.on("pageerror", lambda e: errors.append(str(e)))
    ui.goto(http.url + "/timeline?lang=zh")
    detail = {}
    downloaded = False
    for mode in STYLES:
        detail[mode] = []
        for j, head in enumerate(d.EXAMPLES):
            for reverse in (False, True):
                key = f"{mode}-{j:02d}-{int(reverse)}"
                q = previous.request(head, reverse)
                meta, files = exercise(ui, http.url, q, mode)
                app.exchange.save(base / key, meta, files)
                row = outcome(book, head, reverse, meta, files, train)
                row["screen"] = screen(ui, base / (key + ".png"))
                detail[mode].append(row)
                if not downloaded and "answer.eqg" in files:
                    download(ui, "#save", files["answer.eqg"])
                    downloaded = key
        print(mode, count(detail[mode]), flush=True)
    first = base / "explicit-00-0"
    primary = c.read(first / "reply.json")
    text = previous.request(d.EXAMPLES[0], False)
    q = (first / "question.eqg").read_bytes()
    tokens = json.dumps(
        dict(vocabulary="native", ids=vocabulary().encode(text))
    ).encode()
    download_count = 0
    for kind, raw in (("json", tokens), ("eqg", q)):
        record, assets = exercise(
            ui,
            http.url,
            text,
            "explicit",
            (f"question.{kind}", "application/octet-stream", raw),
        )
        same(primary, record)
        download(ui, "#paper", q)
        download_count += 1
        app.exchange.save(base / kind, record, assets)
    ui.set_viewport_size(dict(width=390, height=844))
    ui.locator("#lang").click()
    ui.locator("#camera").click()
    ui.locator("#filename").filter(has_text="question.jpg").wait_for(state="attached")
    with ui.expect_response(http.url + "/page") as pending:
        ui.locator("#ask").click()
    ui.wait_for_selector("#result:not([hidden])")
    sample = pending.value.json()
    check(sample, previous.request("水", True))
    same(c.read(base / "explicit-00-1/reply.json"), sample["record"])
    mobile = screen(ui, base / "mobile.png")
    exercise(
        ui,
        http.url,
        text,
        "explicit",
        ("broken.jpg", "image/jpeg", b"broken"),
        bad=True,
    )
    assert not errors, errors
    version = browser.version
    browser.close()
    return detail, dict(
        mobile=mobile,
        downloaded=downloaded,
        question_downloads=download_count,
        token_equivalence=True,
        stream_equivalence=True,
        malformed_rejected=True,
        chromium=version,
    )


def run(result, protocol, earlier):
    t = c.start()
    assert c.cost(t)["memory.max"] == str(8 << 30)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if BASE.exists() or REPORT.exists():
        raise FileExistsError(BASE)
    bindings = {
        str(d.E / "desk.md"): protocol,
        str(history.E / "browser.json"): earlier,
        **c.pins(
            [d.R / "browser.py", history.R / "browser.py", "research/sight/examples.py"]
        ),
    }
    interface = c.pins(
        [
            "equisymbol/timeline.py",
            "equisymbol/lightbox.py",
            "equisymbol/visual_workspace.py",
            c.M / "exchange.py",
            c.M / "reference_book.py",
            c.M / "characters.py",
            "radial/stream_shelf.py",
            *[UI / k for k in FILES],
        ]
    )
    c.verify(bindings)
    assert (
        c.read(history.E / "browser.json", earlier)["combined"]
        == app.reference_book.PRIOR
    )
    held = c.read(d.E / "result.json", result)
    reader, edition = app.load(result, experimental=True)
    assert (
        previous.TITLES == d.EXAMPLES
        and previous.request("水", True) == (UI / "water.jpg").read_bytes()
    )
    train = {r["title"] for r in vl.source(history.LIB, "fit")}
    with TemporaryDirectory(dir=d.W) as name:
        base = Path(name) / "captures"
        base.mkdir()
        with app.reference_book.open_book() as book, app.serve(
            reader, edition, book
        ) as http, sync_playwright() as pw:
            actor = Thread(target=http.serve_forever, daemon=True)
            actor.start()
            try:
                observed, test = scan(pw, http, base, book, train)
            finally:
                http.shutdown()
                actor.join()
        target = base / "cli"
        command = [
            sys.executable,
            "-m",
            "equisymbol.timeline",
            "--result",
            result,
            "--experimental",
            "answer",
            "--text",
            previous.request(d.EXAMPLES[0], False),
            "--out",
            str(target),
        ]
        completed = subprocess.run(
            command, check=True, timeout=180, capture_output=True
        )
        fresh = json.loads(completed.stdout)
        same(c.read(base / "explicit-00-0/reply.json"), fresh)
        assert fresh == c.read(target / "reply.json") and all(
            c.sha(target / k) == h for k, h in fresh["files"].items()
        )
        test["cli"] = True
        test["cli_record"] = c.sha(target / "reply.json")
        counts = {k: count(rows) for k, rows in observed.items()}
        accepted = bool(
            held["decision"]["passed"]
            and counts["explicit"]["both"] >= 9
            and test["downloaded"]
        )
        c.verify(bindings)
        c.verify(interface)
        output = dict(
            interactive_book=book.edition,
            weights=held["weights"],
            result=result,
            interface=interface,
            bindings=bindings,
            counts=counts,
            cases=observed,
            checks=test,
            passed=accepted,
            cost=c.cost(t),
        )
        base.rename(BASE)
        print("browser", c.save(REPORT, output), output["cost"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
