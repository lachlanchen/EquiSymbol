"""Photographs go in, source crops and portable glyphs come back.

The browser sends only the two encoded images. Expected words stay outside
the application and are checked after the original records are collected.
"""

import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import struct

from PIL import Image
from playwright.sync_api import sync_playwright
from equisymbol.visible_reply import Carrier
from radial.stream_selection_base import lexicon
from .examples import DEST, EXAMPLES, sources, reproduce

PIN = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"


def tag(b):
    return sha256(b).hexdigest()


def inspect(r, photograph=None):
    assert r["model"] == PIN and r["stop"] == "interval" and r["status"] == "ok"
    assert 0 <= r["start"] < r["end"] <= r["marks"]
    out = {}
    for role, stream in r["streams"].items():
        raw = b64decode(stream["packet"], validate=True)
        assert tag(raw) == stream["sha256"]
        restored = Carrier.receive(lexicon()[1], raw)
        cells = restored.ink.cells
        spelling = None if restored.unidentified else "".join(restored.characters)
        assert len(cells) == stream["count"] and stream["text"] == spelling
        assert stream["order"] == [m.digest for m in cells]
        for g in cells:
            tile = Image.open(
                BytesIO(b64decode(r["shapes"][g.digest]["png"], validate=True))
            ).convert("RGBA")
            assert tag(struct.pack("<II", *tile.size) + tile.tobytes()) == g.digest
        out[role] = dict(
            packet=tag(raw), count=len(cells), spelling=spelling, marks=stream["order"]
        )
    assert out["answer"]["count"] == out["evidence"]["count"] == r["end"] - r["start"]
    if photograph:
        p = Image.open(BytesIO(photograph))
        for box, mark in zip(r["locations"], out["evidence"]["marks"], strict=True):
            fresh = p.crop(tuple(box)).convert("RGBA")
            assert tag(struct.pack("<II", *fresh.size) + fresh.tobytes()) == mark
    return out


def exercise(browser, root, save):
    p = browser.new_page(viewport={"width": 1320, "height": 900}, accept_downloads=True)
    p.set_default_timeout(35000)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on(
        "request",
        lambda r: errors.append("off-host")
        if not r.url.startswith((root + "/", "blob:", "data:"))
        else None,
    )

    def run(f):
        with p.expect_response(
            lambda x: x.url == root + "/page"
            and x.request.post_data_json["op"] == "see"
        ) as pending:
            f()
        resp = pending.value
        assert resp.ok, resp.json().get("error")
        p.locator("#ask:enabled").wait_for()
        p.locator("#result").wait_for(state="visible")
        r = resp.json()
        assert set(r["streams"]) == {"question", "answer", "evidence"}
        assert p.locator("#letters").inner_text() == (
            r["streams"]["answer"]["text"] or "仅有图形"
        )
        for c in ["answer", "evidence", "page"]:
            assert p.locator("#" + c).evaluate("c=>c.width>0 && c.height>0")
        return resp.request.post_data_json, r

    def screen(name):
        assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        p.evaluate("window.scrollTo(0,0)")
        p.mouse.move(0, 0)
        p.screenshot(path=save / (name + ".png"), full_page=True)

    def download(selector, r, k, filename):
        with p.expect_download() as d:
            p.click(selector)
        raw = Path(d.value.path()).read_bytes()
        assert raw == b64decode(r["streams"][k]["packet"], validate=True)
        (save / filename).write_bytes(raw)

    readings = []
    for item, key in enumerate(("train", "parcel", "calendar", "umbrella")):

        def begin():
            if item == 0:
                p.goto(root + "/see?lang=zh&sample=train")
            else:
                p.click(f"[data-try={key}]")

        for v, q, trigger in (
            (0, 0, begin),
            (1, 0, lambda: p.click("#flip")),
            (1, 1, lambda: p.click("#other")),
            (0, 1, lambda: p.click("#flip")),
        ):
            req, r = run(trigger)
            assert set(req) == {"source", "question", "op"}
            assert set(req["source"]) == set(req["question"]) == {"image"}
            photo, ask = (
                b64decode(req[k]["image"], validate=True)
                for k in ("source", "question")
            )
            assert (photo, ask) == sources(key, v, q)[:2]
            disp = inspect(r, photo)
            readings.append(
                dict(
                    note=key,
                    version=v,
                    query=q,
                    page=tag(photo),
                    image=tag(ask),
                    span=[r["start"], r["end"]],
                    coordinates=r["locations"],
                    stop=r["stop"],
                    streams=disp,
                )
            )
            if key == "train" and q == 0:
                screen("first" if v == 0 else "second")
                download("#save", r, "answer", f"train-{v}.eqg")
                download("#saveOriginal", r, "evidence", f"photo-{v}.eqg")
                if v == 0:
                    p.click("#show")
                    assert p.locator("#letters").inner_text() == "—"
                    p.click("#show")
                else:
                    p.set_viewport_size({"width": 390, "height": 860})
                    screen("phone")
                    p.set_viewport_size({"width": 1320, "height": 900})
            if key == "umbrella" and (v, q) == (0, 1):
                p.click("#more summary")
                screen("wrong")

    # Upload files through the ordinary controls and compare the packets.
    def upload(key, filename):
        with p.expect_file_chooser() as fc:
            p.click("#" + key + "Pick")
        fc.value.set_files(filename)
        p.locator("#ask:enabled").wait_for()
        p.locator("#result").wait_for(state="hidden")

    upload("page", EXAMPLES / "train-page-0.png")
    upload("q", EXAMPLES / "train-question-0.jpg")
    req, r = run(lambda: p.click("#ask"))
    assert (
        inspect(r, (EXAMPLES / "train-page-0.png").read_bytes())
        == readings[0]["streams"]
    )
    # Reopen the returned physical sequence. Nothing supplied to the next call reveals its spelling.
    old_packet = r["streams"]["answer"]["packet"]
    p.click("#reuse")
    p.locator("#question").fill("哪个城市？")
    req, r = run(lambda: p.click("#ask"))
    assert req["source"] == dict(packet=old_packet) and req["question"] == dict(
        text="哪个城市？"
    )
    repeated = inspect(r)
    assert r["marks"] == readings[0]["streams"]["answer"]["count"]
    p.click("#lang")
    p.click("#typePage")
    p.fill("#pageText", "On Monday, Nina was in Paris. On Tuesday, Nina was in Zurich.")
    p.fill("#question", "Where was Nina on Tuesday?")
    req, r = run(lambda: p.click("#ask"))
    typed = inspect(r)
    assert set(req["source"]) == set(req["question"]) == {"text"}
    assert not errors, errors
    p.close()
    return readings, repeated, typed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8187)
    parser.add_argument("--output", type=Path, required=True)
    cfg = parser.parse_args()
    root = f"http://127.0.0.1:{cfg.port}"
    d = cfg.output
    assert __debug__ and not (d / "browser.json").exists()
    d.mkdir(exist_ok=True, parents=True)
    reproduce()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        try:
            observed, reused, typed = exercise(browser, root, d)
        finally:
            browser.close()
    assert (
        len(observed) == 16
        and len({(x["note"], x["version"], x["query"]) for x in observed}) == 16
    )
    for x in observed:
        _, _, q, a = sources(x["note"], x["version"], x["query"])
        x.update(
            target=a,
            question=q,
            question_exact=q == x["streams"]["question"]["spelling"],
            exact=a == x["streams"]["answer"]["spelling"],
        )

    def switches(keys):
        groups = {}
        for x in observed:
            groups.setdefault(tuple(x[v] for v in keys), set()).add(
                tuple(x["streams"]["answer"]["marks"])
            )
        assert len(groups) == 8
        return sum(len(v) == 2 for v in groups.values())

    files = (
        "equisymbol/see.py",
        "equisymbol/read_articles.py",
        "research/sight/examples.py",
        "research/sight/browser.py",
        "equisymbol/sight_ui/app.js",
        "equisymbol/sight_ui/index.html",
        "equisymbol/sight_ui/style.css",
    )
    totals = dict(
        images=len(observed),
        exact=sum(x["exact"] for x in observed),
        question_exact=sum(x["question_exact"] for x in observed),
        crops=sum(len(x["coordinates"]) for x in observed),
        new_source_reply_changes=switches(("note", "query")),
        new_question_reply_changes=switches(("note", "version")),
    )
    result = dict(
        reader=PIN,
        code={str(f): tag(Path(f).read_bytes()) for f in files},
        assets={
            f.name: tag(f.read_bytes())
            for f in d.iterdir()
            if f.is_file() and f.suffix in (".png", ".eqg")
        },
        totals=totals,
        reuse=reused,
        typed=typed,
        observed=observed,
    )
    if d == DEST:
        assert len(result["assets"]) == 8
    (d / "browser.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print("terminal", totals, reused["answer"]["spelling"], typed["answer"]["spelling"])


if __name__ == "__main__":
    main()
