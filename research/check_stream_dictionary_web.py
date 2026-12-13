"""Compare local CDP uploads and image streams against authenticated page predictions.

Use the project browser and loopback desk only. The model receives bytes, not
the known page or row number. The screenshot stays local.
"""

from __future__ import annotations

import base64
import hashlib
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import time

import fitz
from PIL import Image
from playwright.sync_api import sync_playwright

from radial.stream_exchange import loads
from radial.stream_sign_readings import native
from radial.stream_folio import png
from radial.stream_entry_pixels import FORMS
from research.stream_legend import sha, read, write
from research.questions_stream_entry import REQUEST, INBOX, query
from research.reserve_stream_entries import SUBSET, RESERVE
from research.grade_stream_entries import RESULT
from research.emit_stream_entries import results
from research.stream_entry_inventory import BOOKS, PUBLIC, original, source, fingerprint
from research.emit_stream_inline import cpu, receipt

CDP = "http://127.0.0.1:9478"
URL = "http://127.0.0.1:8180/dictionary"
FROZEN = PUBLIC / "test-freeze.json"
OUTPUT = PUBLIC / "web.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def roster(pin, joint):
    assert __debug__ and sha(RESULT) == pin
    old = read(RESULT)
    assert sha(FROZEN) == old["freeze"] and sha(REQUEST) == old["challenge"]
    assert sha(RESERVE) == read(REQUEST)["selection"]
    assert sha(SUBSET / "test.json") == read(RESERVE)["ledgers"]["test"]
    assert all(sha(INBOX / "test" / f) == d for f, d in read(REQUEST)["test"]["files"].items())
    assert all(sha(results("test") / f) == d for f, d in read(FROZEN)["files"].items())
    pages = read(SUBSET / "test.json")
    answers = read(results("test") / "scores.json")
    keys = read(INBOX / "test" / "key.json")
    selected = old["selected"] + "/both"
    data = []
    for volume in BOOKS:
        i, p = next((i, p) for i, p in enumerate(pages) if p["book"] == volume)
        res = answers[i]
        with fitz.open(source(volume)) as pdf:
            sheet = original(pdf[p["page"] - 1])
        assert fingerprint(sheet) == res["pixels"] == p["pixels"]
        raw = png(sheet)
        for present in ("missing", "present"):
            for mode in FORMS:
                (col,) = [
                    j
                    for j, u in enumerate(res["ids"])
                    if keys[u]["row"] == 0 and keys[u]["method"] == mode and keys[u]["case"] == present
                ]
                addr = keys[res["ids"][col]]
                assert addr["page"] == i
                entry = p["rows"][0]
                word = entry["word"] if present == "present" else entry["missing"]["word"]
                v = query(word, mode, joint)
                assert digest(v.encode() if isinstance(v, str) else v) == addr["input"]
                j = res["selections"][selected][col]
                expected = res["candidates"][j] if j is not None else None
                data.append((volume, raw, mode, present, v, expected))
    assert len(data) == 12
    return data


def field(frame, mode, v):
    if mode == "type":
        frame.locator("#word").fill(v)
    else:
        filename, mime = (
            ("cue.eqg", "application/octet-stream") if mode == "stream" else ("cue.jpg", "image/jpeg")
        )
        frame.locator("#wordFile").set_input_files({"name": filename, "mimeType": mime, "buffer": v})


def verify(answer, doc, joint, expected):
    assert answer["event"] == "entry"
    status = answer["record"]
    assert status["source"] == digest(doc)
    assert bool(answer.get("image")) == (status["status"] == "cited")
    decision = dict(
        accepted=status["status"] == "cited",
        seconds=answer["seconds"],
        same_decision=(expected is not None) == (status["status"] == "cited"),
    )
    if not decision["accepted"]:
        assert "eqg" not in answer and not status["box"]
        return decision
    raw = base64.b64decode(answer["image"])
    head = base64.b64decode(answer["heading"])
    wire = base64.b64decode(answer["eqg"])
    folio = joint.read(loads(wire, joint)).cells
    assert folio.fingerprint == status["visual"] and len(folio) == len(status["glyph_boxes"])
    actual = {"answer.png": digest(raw), "heading.png": digest(head), "answer.eqg": digest(wire)}
    assert [status[k] for k in ("png", "heading_png", "eqg")] == list(actual.values())
    page = Image.open(BytesIO(doc)).convert("RGBA")
    region = page.crop(tuple(status["box"]))
    image = Image.open(BytesIO(raw))
    assert image.size == region.size and image.tobytes() == region.tobytes()
    assert Image.open(BytesIO(head)).tobytes() == page.crop(tuple(status["heading"])).tobytes()
    space = Image.new("1", image.size, 0)
    for mark, box in zip(folio.cells, status["glyph_boxes"], strict=True):
        assert mark.rgba == image.crop(box).tobytes() and not space.crop(box).getbbox()
        space.paste(1, box)
    assert not space.getpixel((0, 0)) == 0 and space.getextrema()[0] > 0
    return dict(
        **decision,
        match=bool(expected and expected["sha256"] == actual),
        cells=len(folio),
        source_exact=True,
    )


def run(pin):
    start = time.perf_counter()
    group = cpu()
    assert not OUTPUT.exists()
    joint = native()
    prepared = roster(pin, joint)
    details = []
    hooks = []
    dest = SUBSET / "browser"
    assert not dest.exists()
    with tempfile.TemporaryDirectory(dir=SUBSET) as temporary, sync_playwright() as pw:
        work = Path(temporary)
        browser = pw.chromium.connect_over_cdp(CDP)
        # Operate only a fresh tab on the one project desktop.
        pg = browser.contexts[0].new_page()
        pg.on("pageerror", lambda err: hooks.append(type(err).__name__))
        try:
            # Check the exact bytes behind each download URL. The page policy
            # allows blob images but intentionally disallows fetch(blob:...).
            pg.add_init_script("""{
                const create = URL.createObjectURL.bind(URL);
                const revoke = URL.revokeObjectURL.bind(URL);
                const files = new Map();
                URL.createObjectURL = data => { const id = create(data); files.set(id,data); return id; };
                URL.revokeObjectURL = id => { files.delete(id); return revoke(id); };
                window.verifyFile = async link => [
                    link.download,Array.from(new Uint8Array(await files.get(link.href).arrayBuffer()))
                ];
            }""")
            pg.goto(URL, wait_until="load")
            pg.locator("#device").filter(has_text="1,597,297").wait_for(timeout=15000)
            prior = None
            for idx, (book, doc, mode, present, v, expected) in enumerate(prepared):
                if book != prior:
                    prior = book
                    pg.locator("#pageFile").set_input_files(
                        {"name": "page.png", "mimeType": "image/png", "buffer": doc}
                    )
                    pg.locator("#viewer").wait_for()
                field(pg, mode, v)
                with pg.expect_response(URL.replace("/dictionary", "/api/glyph")) as r:
                    pg.locator("#go").click()
                resp = r.value
                assert resp.status == 200
                pg.locator("#seconds").filter(has_text=" s").wait_for(timeout=20000)
                item = resp.json()
                filled = verify(item, doc, joint, expected)
                assert pg.locator("#result").is_visible() == filled["accepted"]
                if filled["accepted"]:
                    assert (
                        pg.locator("#strip").get_attribute("src")
                        == "data:image/png;base64," + item["image"]
                    )
                    for control, k in (("download", "image"), ("eqg", "eqg")):
                        filename, data = pg.locator("#" + control).evaluate(
                            "link => window.verifyFile(link)"
                        )
                        assert filename == ("explanation.eqg" if k == "eqg" else "explanation.png")
                        assert bytes(data) == base64.b64decode(item[k])
                assert not pg.locator("#error").is_visible()
                assert pg.evaluate("document.documentElement.scrollWidth<=window.innerWidth+1")
                if mode == "type":
                    pg.screenshot(path=work / f"{book}-{present}.png", full_page=True)
                details.append(dict(book=book, mode=mode, test=present, **filled))
                print("verified", idx + 1, flush=True)
            assert not hooks
            work.rename(dest)
        finally:
            pg.close()
    code = {
        f: sha(f)
        for f in (
            "radial/stream_dictionary_desk.py",
            "radial/stream_desk.py",
            "radial/desk/dictionary.html",
            "radial/desk/dictionary.css",
            "radial/desk/dictionary.js",
            str(Path(__file__).relative_to(Path.cwd())),
        )
    }
    write(
        OUTPUT,
        dict(
            result=pin,
            decision=read(RESULT)["decision"],
            code=code,
            checks=details,
            resource=receipt(group, start),
            local={f.name: sha(f) for f in sorted(dest.iterdir())},
        ),
    )
    print(sha(OUTPUT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
