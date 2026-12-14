"""Submit both illustrated fields through the local browser and check the returned ink."""

from __future__ import annotations
import json
import sys
import re
from time import perf_counter
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from base64 import b64decode
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw
from radial.stream_exchange import dumps, loads
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import sheet, unpack
from research import grade_stream_editions as grades
from research import emit_stream_editions as prior
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

HERE = grades.OUT.parent.parent
RULE = "048fb326594b5c7f8f5b86e4e12f5bdbf4c3dd6be6a3fc3f9311d67ad579a140"
RESULT = "71d43f9376dcfeff1ba3027c7975ffb0b20df879bfea098643b7b442ab44145b"
FROZEN = "f056eb0f153169b076f3cbc20e1257a6ef74d0afe6a3064d7eb6eea66236261d"
ADDRESS = "http://127.0.0.1:8180"
SCRIPT = "research/check_stream_quote_desk.py"
IMPLEMENTATION = (
    SCRIPT,
    "radial/desk/reading.js",
    "radial/desk/reading.html",
    "radial/stream_quote_desk.py",
    "radial/stream_quote_page.py",
    "radial/stream_reading_desk.py",
)


def h(raw):
    return sha256(raw).hexdigest()


def pixels(seq):
    return tuple((x.width, x.height, x.rgba) for x in seq.cells)


def open_wire(joint, wire):
    return joint.read(loads(wire, joint)).cells


def sample(j, sequence):
    img = Image.new("RGB", (25 + j, 35), "white")
    pen = ImageDraw.Draw(img)
    pen.line(
        [(5, 28), (8 + j, 6), (11, 15), (20 + j, 5), (14, 26), (8, 21), (3, 5)], fill="black", width=2
    )
    g = Glyph.from_image(img)
    assert all(z.digest != g.digest for z in sequence.cells)
    return g


def submit(pg, selector, name, wire):
    pg.locator(selector).set_input_files(
        dict(name=name, mimeType="application/octet-stream", buffer=wire)
    )


def result(r):
    records = [json.loads(line) for line in r.value.body().splitlines() if line.strip()]
    if any(x["event"] == "error" for x in records):
        raise RuntimeError(str([x["error"] for x in records if x["event"] == "error"])[:180])
    return records


def load_and_read(pg, name, wire, joint, expected):
    with pg.expect_response("**/api/glyph") as r:
        submit(pg, "#uploadFile", name, wire)
    info = result(r)[0]
    assert info["event"] == "glyphs"
    readback = b64decode(info["details"]["capture"]["eqg"], validate=True)
    assert pixels(open_wire(joint, readback)) == pixels(expected)
    pg.locator("#run:enabled").wait_for()
    return h(readback)


def download(pg, key):
    with pg.expect_download() as output:
        pg.locator('#files button[title="' + key + '"]').click()
    doc = output.value
    assert doc.suggested_filename == key
    data = Path(doc.path()).read_bytes()
    doc.delete()
    return data


def run(joint, pg, arm, doc, q, serial, form, folder, tag):
    ext = "eqg" if form == "binary" else "html"

    def content(f):
        return dumps(joint.encode(f)) if ext == "eqg" else sheet(f)

    name = f"question-{serial}.{ext}"
    wire = content(doc)
    question = content(q)
    readback = load_and_read(pg, f"source-{serial}.{ext}", wire, joint, doc)
    submit(pg, "#questionFile", name, question)
    pg.get_by_text(name, exact=True).wait_for(state="attached")
    pg.locator("#run:enabled").wait_for()
    assert pg.input_value("#task") == "select" and pg.input_value("#pointer") == arm
    if arm != "image":
        pg.check("#compareFocus")
    with pg.expect_response("**/api/glyph") as reply:
        pg.click("#run")
    events = result(reply)
    record = events[-1]
    assert record["event"] == "answer"
    r = record["data"]
    pg.locator("#answer:not([hidden])").wait_for()
    pg.locator("#run:enabled").wait_for()
    assert r["route"] == "select" and r["reader"] == arm and r["stop"] == "edge"
    assert pixels(open_wire(joint, b64decode(r["pictured_question"]["marks"]["eqg"]))) == pixels(q)
    assert (r["comparison"] is not None) == (arm != "image")
    a, b = r["left"], r["right"]
    assert r["original_positions"] == list(range(a, b)) and 0 <= a < b <= len(doc)
    expected = Folio(doc.cells[a:b])
    address = download(pg, "answer.eqg")
    pure = download(pg, "answer.html")
    assert b64decode(r["answer"]["eqg"]) == address and b64decode(r["answer"]["html"]) == pure
    assert pixels(open_wire(joint, address)) == pixels(unpack(pure)) == pixels(expected)
    assert pg.locator("#seenQuestion img").count() == len(q)
    if tag == "altered":
        pg.screenshot(path=str(folder / (str(serial) + ".png")), full_page=True)
    returned = load_and_read(pg, "answer.html", pure, joint, expected)
    return dict(
        first=a,
        last=b,
        seconds=record["total"],
        question=h(question),
        source=h(wire),
        capture=readback,
        answer=h(address),
        image=h(pure),
        reentry=returned,
        answer_cells=b - a,
        comparison_same=r["comparison"]["same"] if arm != "image" else None,
    )


def main(group, protocol, port="9478"):
    start = perf_counter()
    unit = cpu()
    if not __debug__ or group not in ("native", "partner") or not re.fullmatch(r"\d{4,5}", port):
        raise ValueError("Use an existing local session")
    out = HERE / (group + "-browser.json")
    if out.exists() or sha(HERE / "interface.md") != protocol or protocol != RULE:
        raise ValueError("Preserve prior receipts")
    folder = prior.source.LOCAL / ("browser-" + group)
    folder.mkdir(exist_ok=True)
    assert sha(grades.OUT) == RESULT and read(grades.OUT)["freeze"] == FROZEN
    meta, emitted = prior.closed(FROZEN)
    _, joint = prior.source.lexicon()
    rows = list(load_rows(grades.LEDGER, read(grades.OUT)["ledger"]))
    assert len(rows) == 344
    arms = ["image", "native"] if group == "native" else ["partner"]
    results = []
    skipped = []
    errors = []
    number = 0
    stamps = {name: sha(name) for name in IMPLEMENTATION}
    with ZipFile(prior.source.LOCAL / "pages.zip") as bank, sync_playwright() as p:
        context = p.chromium.connect_over_cdp("http://127.0.0.1:" + port).new_context(
            accept_downloads=True, viewport=dict(width=1390, height=950)
        )
        try:
            service = context.request.get(ADDRESS + "/api/model").json()["desk"]["extensions"]["quote"]
            for arm in arms:
                assert service[arm]["fit"] == meta["models"][arm]
                pg = context.new_page()
                pg.on("pageerror", lambda err: errors.append(str(err)))
                pg.set_default_timeout(60000)
                pg.goto(ADDRESS + "/read?pointer=" + arm + "&lang=en")
                pg.locator("#status.ok").wait_for(state="attached")
                for lang in ("en", "zh"):
                    for hit in (True, False):

                        def good(r):
                            return r["valid"] and r["exact"] == hit and r["uses_mark"]

                        r = next(
                            (
                                r
                                for r in rows
                                if r["lang"] == lang and good(r["editions"]["matched"]["arms"][arm])
                            ),
                            None,
                        )
                        index = dict(arm=arm, language=lang, reference_hit=hit)
                        if r is None:
                            skipped.append(index)
                            continue
                        src = next(
                            x
                            for x in emitted
                            if x["initial"] == r["index"] and x["edition"] == "matched"
                        )
                        q, document = prior.fetch(bank, joint, src)
                        target = src["arms"][arm]
                        a, b = target["left"], target["right"]
                        j = next(i for i in range(a, b) if joint.known(document.cells[i]) is None)
                        unknown = sample(number, document)
                        assert joint.known(unknown) is None
                        change = Folio(document.cells[:j] + (unknown,) + document.cells[j + 1 :])
                        info = {}
                        for form, view, ext in (
                            ("binary", document, "binary"),
                            ("html", document, "html"),
                            ("altered", change, "html"),
                        ):
                            info[form] = run(
                                joint, pg, arm, view, q, 3 * number + len(info), ext, folder, form
                            )

                        def same(k):
                            return (a, b) == (info[k]["first"], info[k]["last"])

                        assert all(
                            info["binary"][k] == info["html"][k] for k in ("first", "last", "image")
                        )
                        carry = info["altered"]["first"] <= j < info["altered"]["last"]
                        results.append(
                            dict(
                                **index,
                                index=r["index"],
                                stored=[a, b],
                                changed=j,
                                replacement=unknown.digest,
                                parity=same("binary"),
                                retained_address=same("altered"),
                                returned=carry,
                                trials=info,
                            )
                        )
                        print(
                            number, index, r["index"], same("binary"), same("altered"), carry, flush=True
                        )
                        number += 1
                pg.close()
        finally:
            context.close()
    assert not errors
    write(
        out,
        dict(
            rule=protocol,
            prior=RESULT,
            implementation=stamps,
            installed={arm: service[arm] for arm in arms},
            cases=results,
            missing=skipped,
            transfer={arm: sum(v["returned"] for v in results if v["arm"] == arm) for arm in arms},
            matching=sum(v["parity"] for v in results),
            cost=receipt(unit, start),
        ),
    )
    print("terminal", sha(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
