"""Real browser, independent CPU language decoder and physical download checks."""

from __future__ import annotations

import hashlib
from base64 import b64decode
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from radial.stream_codec import START, USER, ASSISTANT, END
from radial.stream_selection_base import lexicon, frozen
from radial.stream_decoding import Decoder
from radial.stream_optical_words import OpticalReader
from radial.stream_intermediate import open_observations
from radial.stream_ink_sheet import unpack, sheet
from radial.stream_folio import Glyph, Folio
from radial.stream_exchange import loads
from radial.stream_edges import Edges
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt
from research import check_stream_drawing_desk as ui

ROOT = Path("evidence/stream-v1/reading-layer")
OUT = ROOT / "browser"
SITE = ui.URL + "/read"
CH = "日月山水"
EN = "The garden is quiet after the rain."
ASK = "What does a telescope do?"
ZH = "花园里有一棵树。"
PAPER = ["The red bird flew over the hill.", "A blue bird sat by the river."]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def data(v):
    return b64decode(v, validate=True)


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def recover(pg, label, expected):
    pg.evaluate("window.saved=null")
    pg.locator(f'button[title="{label}"]').click()
    name, body = pg.evaluate("window.saved")
    assert name == label and bytes(body) == expected, label
    return expected


def wait(pg):
    pg.locator("#status.ok").wait_for()
    pg.wait_for_function("() => !document.querySelector('#run').disabled")
    assert not pg.locator("#alert").is_visible(), pg.locator("#alert").inner_text()


def step(pg, use, *, fail=False):
    with pg.expect_response(ui.URL + "/api/glyph") as event:
        use()
    response = event.value
    raw = response.body()
    rows = [json.loads(a) for a in raw.splitlines()]
    if fail:
        pg.locator("#alert").wait_for()
        assert len(rows) == 1 and rows[0].get("error")
        return rows[0]["error"]
    assert response.ok and rows and all(a["event"] != "error" for a in rows), str(rows[-1])[:200]
    wait(pg)
    assert rows[0]["event"] == "glyphs"
    details = rows[0]["details"]
    assert pg.locator("#spelling").text_content() == "".join(
        "□" if c is None else c for c in details["assigned"]
    )
    if len(rows) > 1:
        assert rows[-1]["event"] == "answer"
        assert pg.locator("#returned > img").count() == rows[-1]["data"]["answer"]["cells"]
    return rows


def type_input(pg, text, task="inspect", *, mode="text", rule="exact", policy="path", question=""):
    pg.locator("#clear").click()
    pg.locator("#type").select_option(mode)
    pg.locator("#typed").fill(text)
    pg.locator("#task").select_option(task)
    pg.locator("#rule").select_option(rule)
    if task in ("ask", "select"):
        pg.locator("#question").fill(question)
    if task in ("ask", "zh", "en"):
        pg.locator("#ruleout").select_option(policy)
    return step(pg, pg.locator("#run").click)


def load(pg, name, content, field="#uploadFile", *, fail=False):
    packet = dict(name=name, mimeType="application/octet-stream", buffer=content)
    if name.endswith(".png"):
        packet["mimeType"] = "image/png"
    return step(pg, lambda: pg.locator(field).set_input_files(packet), fail=fail)


def check_file(pg, joint, tag, packet):
    content = data(packet["eqg"])
    if len(content) > 0:
        recover(pg, tag + ".eqg", content)
    restored = joint.read(loads(content, joint)).cells
    assert restored.fingerprint == packet["fingerprint"] and len(restored) == packet["cells"]
    if packet.get("html"):
        book = recover(pg, tag + ".html", data(packet["html"]))
        shapes = unpack(book)
        assert shapes.strip_labels() == restored.strip_labels()
    for cell, item in zip(restored.cells, packet["items"], strict=True):
        thumb = Image.open(BytesIO(data(packet["tiles"][item["tile"]]))).convert("RGBA")
        assert thumb.tobytes() == cell.visual(48).convert("RGBA").tobytes()
    return restored


def photo():
    font = ImageFont.truetype(FONT, 34)
    img = Image.new("L", (int(max(font.getlength(line) for line in PAPER) + 56), 142), 255)
    for i, line in enumerate(PAPER):
        ImageDraw.Draw(img).text((24, 14 + 60 * i), line, font=font, fill=0)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def snap(pg, dest, size):
    pg.set_viewport_size(dict(width=size[0], height=size[1]))
    pg.evaluate("window.scrollTo(0,0)")
    pg.evaluate("document.fonts.ready")
    pg.wait_for_function("() => Array.from(document.images).every(x=>!x.src||x.complete)")
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    pg.screenshot(
        path=str(dest), full_page=True, animations="disabled", style="html {scrollbar-width: none}"
    )
    pg.set_viewport_size(dict(width=1340, height=964))


class Check:
    def __init__(self, pg, fit, work):
        self.page = pg
        self.work = work
        self.fit = fit
        codec, self.joint = lexicon()
        net, self.net = frozen("cpu")
        self.decoder = Decoder(net, codec, compact=True)
        self.camera = OpticalReader.load(fit)
        self.results = []

    def inspect(self, label, rows, *, ordinary=None):
        pg = self.page
        view = rows[0]["details"]
        assert view["fit"] == self.fit and view["reader"] == self.camera.label
        source = check_file(pg, self.joint, "source", view["capture"])
        matrix = recover(pg, "source.eqr", data(view["observation"]))
        assert view["matrix"] == digest(matrix)
        observations = open_observations(source, self.camera.digest, matrix)
        (original,) = self.camera.observe([source])
        assert view["changed"] == (observations != original).any(dim=1).nonzero().flatten().tolist()
        (test,) = self.camera.project([source], [observations])
        assert test.letters == view["candidate"] and test.data == data(view["code"])
        assert tuple(view["probability"]) == test.probability
        note = dict(
            case=label,
            source=source.fingerprint,
            count=len(source),
            matrix=digest(matrix),
            codes=digest(test.data),
            candidate=test.letters,
            decisions=view["assigned"],
            changed=view["changed"],
            policy=view["policy"],
            downloads=True,
        )
        self.results.append(note)
        print(label, len(source), repr(test.letters[:48]))
        if len(rows) == 1:
            return view
        ending = rows[-1]["data"]
        answer = check_file(pg, self.joint, "answer", ending["answer"])
        note.update(
            route=ending["route"],
            stop=ending["stop"],
            text=ending["spelling"],
            answer=answer.fingerprint,
            glyphs=len(answer),
        )
        if ending["route"] == "select":
            assert len(rows) == 2
            span, distance = Edges.receive(data(ending["edges"]))
            assert not any(distance)
            assert span.subset(source).strip_labels() == answer.strip_labels()
            note.update(first=span.left, selected=span.length)
            return ending
        raw = check_file(pg, self.joint, "raw", ending["before"])
        emitted = rows[1:-1]
        assert len(emitted) == len(ending["feedback"]) == len(ending["boundaries"])
        offset = 0
        for i, (stroke, (n, end)) in enumerate(zip(emitted, ending["boundaries"], strict=True)):
            assert stroke["event"] == "strokes" and stroke["step"] == i and end == stroke["end"]
            assert len(stroke["tiles"]) == n and "id" not in stroke
            for p in stroke["tiles"]:
                image = Image.open(BytesIO(data(p))).convert("RGBA")
                cell = raw.cells[offset]
                assert image.size == (cell.width, cell.height) and image.tobytes() == cell.rgba
                offset += 1
        assert offset == len(raw) == pg.locator("#raw > img").count()
        note.update(actions=len(emitted), physical=raw.fingerprint, raw_cells=len(raw))
        if ordinary is not None:
            assert ending["route"] == "native"
            seq = self.decoder.codec.encode(ordinary)
            answer_ids = self.decoder.generate([START, USER, *seq, END, ASSISTANT], limit=192, wire=True)
            assert list(answer_ids.ids) == ending["feedback"] and answer_ids.text == ending["spelling"]
            assert answer_ids.stop == ending["stop"] and answer_ids.valid_utf8
            note.update(greedy_replay=True)
        print("reply", note["route"], repr(note["text"][:80]))
        return ending

    def check(self):
        page = self.page
        page.goto(SITE)
        wait(page)
        cells = self.inspect("type", type_input(page, CH, rule="optical"))
        assert not cells["changed"]
        snap(page, self.work / "reading.png", (1340, 964))
        snap(page, self.work / "portrait.png", (408, 852))
        page.locator("#edit > summary").click()
        page.locator("#from").fill("2")
        new = self.inspect("replace", step(page, page.locator("#replace").click))
        assert new["capture"] == cells["capture"]
        assert new["changed"] == [0] and new["candidate"] != cells["candidate"]
        assert new["used"] != cells["used"]
        redo = self.inspect("revert", step(page, page.locator("#revert").click))
        assert redo == cells
        imported = self.inspect(
            "import", load(page, "source.eqr", data(new["observation"]), "#matrixFile")
        )
        assert imported == new
        raw = data(new["observation"])
        error = load(page, "broken.eqr", raw[:-1] + bytes((raw[-1] ^ 1,)), "#matrixFile", fail=True)
        assert "damaged" in error.lower()
        aliases = self.inspect("ambiguous", type_input(page, CH, mode="print"))
        assert aliases["capture"]["fingerprint"] == cells["capture"]["fingerprint"]
        other = "池泉花江"
        native = self.inspect("native-type", type_input(page, other))
        fresh = self.inspect("outlines", type_input(page, other, mode="print"))
        assert fresh["capture"]["fingerprint"] != native["capture"]["fingerprint"]
        assert "".join(fresh["assigned"]) == other
        mismatch = load(page, "old.eqr", raw, "#matrixFile", fail=True)
        assert "different" in mismatch.lower()
        self.inspect("continuous", load(page, "page.png", photo()))
        for task, s, prefix in (
            ("zh", EN, "请翻译成中文。\n"),
            ("en", ZH, "Translate into English.\n"),
            ("ask", ASK, ""),
        ):
            rows = type_input(page, s, task)
            answer = self.inspect(task, rows, ordinary=prefix + s)
            if task == "zh":
                snap(page, self.work / "translation.png", (1340, 964))
            if len(answer["answer"]["items"]):
                replay = self.inspect(task + "-again", step(page, page.locator("#again").click))
                assert replay["capture"]["fingerprint"] == answer["answer"]["fingerprint"]
        self.inspect("mass", type_input(page, EN, "zh", policy="mass"))
        record = self.inspect("choose", type_input(page, EN, "select", question="What is quiet?"))
        assert record["answer"]["cells"] > 0
        page.locator("#clear").click()
        page.locator("#rule").select_option("exact")
        sample = self.inspect("sample", step(page, page.locator("#useSample").click))
        assert None in sample["assigned"]
        with Image.open(ROOT.parent / "visible-law/return/returned.png") as face:
            glyph = Glyph.from_image(face)
        assert (glyph.width, glyph.height) == (144, 195)
        art = sheet(Folio((glyph,)))
        open_glyph = self.inspect("anonymous", load(page, "one.html", art))
        assert open_glyph["assigned"] == [None]
        page.locator("#task").select_option("select")
        page.locator("#question").fill("Which drawing is on the page?")
        original = self.inspect("copy", step(page, page.locator("#run").click))
        assert original["answer"]["fingerprint"] == open_glyph["capture"]["fingerprint"]
        assert (original["left"], original["right"]) == (0, 1)
        snap(page, self.work / "anonymous.png", (1340, 964))
        for fmt, field in (("eqg", "eqg"), ("html", "html")):
            view = self.inspect(fmt, load(page, "sample." + fmt, data(original["answer"][field])))
            assert view["matrix"] == open_glyph["matrix"]
        page.locator("#task").select_option("ask")
        page.locator("#question").fill("What can you see here?")
        mixed = self.inspect("mixed", step(page, page.locator("#run").click))
        assert mixed["route"] == "illustrated"
        page.locator("#locale").click()
        assert page.evaluate("document.documentElement.lang") in ("zh-Hans", "en")
        return dict(
            cases=self.results,
            rejected=[error, mismatch],
            language=self.net,
            scan=digest(photo()),
            scan_font=sha(FONT),
        )


def main(fit, proof):
    root = cpu()
    start = perf_counter()
    if OUT.exists() or not __debug__ or sha(ROOT / "transfer/verification.json") != proof:
        raise ValueError("expected the bound verification and an empty output folder")
    assert sha(ROOT / "transfer/result.json") == read(ROOT / "transfer/verification.json")["scores"]
    with TemporaryDirectory(dir=ROOT) as tmp, sync_playwright() as pw:
        folder = Path(tmp)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:9478")
        context = browser.new_context(accept_downloads=False, viewport=dict(width=1340, height=964))
        page = context.new_page()
        errors = []
        try:
            page.set_default_timeout(27000)
            page.add_init_script(ui.HOOK)
            page.on("pageerror", lambda error: errors.append(str(error)))
            details = page.request.get(ui.URL + "/api/model").json()["desk"]["extensions"]
            layer = details["reading_layer"]
            assert layer["code"] == fit and layer["mode"] == "field"
            report = Check(page, fit, folder).check()
            assert not errors, errors
        finally:
            context.close()
        report.update(
            fit=fit,
            layer=layer,
            pointer=details["passage"],
            proof=proof,
            script=sha(__file__),
            files={
                key: sha(key)
                for key in (
                    "radial/stream_desk.py",
                    "radial/stream_reading_desk.py",
                    "radial/stream_intermediate.py",
                    "radial/stream_optical_words.py",
                    "radial/desk/reading.html",
                    "radial/desk/reading.js",
                    "radial/desk/reading.css",
                )
            },
            pictures={p.name: sha(p) for p in sorted(folder.glob("*.png"))},
            cost=receipt(root, start),
        )
        write(folder / "result.json", report)
        folder.rename(OUT)
    print(sha(OUT / "result.json"), len(report["cases"]))


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
