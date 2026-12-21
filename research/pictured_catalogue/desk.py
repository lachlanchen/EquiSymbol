"""Use one ordinary shelf, both questions and the actual bilingual desk in Chromium."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from radial.ilm.tokens import lexicon
from radial.stream_folio import png, Glyph
from equisymbol import sightline_model as app, catalogue_room as desk
from equisymbol.visual_dialogue import ink, volume
from equisymbol.visible_reply import Carrier
from research.script_history.pages import positions
from research.sightline.desk import Visit, getfile, clean
from research.train_stream_corpus import energy
from . import study as s
from .study import c

QUESTIONS = (
    "Show me the historical forms of 水 from the earliest to the latest.",
    "水字的写法发生过什么变化？请从晚到早排列。",
)
FOLDER = s.W / "desk"


def drawing(question):
    return png(ink.snapshot(question, serif=True, damage=13))


def payload(metadata, folder):
    for name, digest in metadata["files"].items():
        c.check(folder / name, digest)
    if metadata["stop"] != "stop":
        assert not metadata["rows"] and "answer.eqg" not in metadata["files"]
        return None
    stream = Carrier.receive(lexicon(), (folder / "answer.eqg").read_bytes())
    assert not stream.corrections
    marks = []
    with Image.open(BytesIO((folder / "entry.png").read_bytes())) as im:
        for mark, row in zip(stream.ink.cells, metadata["rows"], strict=True):
            original = (folder / row["original"]).read_bytes()
            assert (
                mark == Glyph.from_image(im.crop(row["box"]))
                and png(mark.original()) == original
            )
            marks.append(mark.digest)
    assert marks == metadata["trace"]["marks"]
    return marks


def score(table, value, k):
    route = positions(table, reverse=bool(k)) if table else ()
    wants = [table.rows[i - 1].ink.digest for i in route]
    right = table is not None and value["title"]["name"] == table.title
    sequence = value.get("trace", {}).get("marks")
    return dict(
        heading=right,
        covered=table is not None,
        direction=value["direction"]["reverse"] == bool(k),
        exact=right and sequence == wants and value["stop"] == "stop",
        expected=len(wants) if table else None,
        received=len(sequence) if sequence is not None else None,
        certificate=value["title"]["certified"],
        source=value["files"]["question.png"],
        answer=value["files"].get("answer.eqg"),
        end=value["stop"],
        region_labels=c.digest(c.orjson.dumps([r["label"] for r in value["rows"]])),
    )


def direct(reader, edition, root, questions):
    a = root / "type"
    (root / "reverse.png").write_bytes(drawing(questions[1]))
    tokens = reader.proc.tokenizer.encode(questions[0], add_special_tokens=False)
    c.save(root / "token.json", dict(vocabulary="qwen", ids=tokens))
    events = {}
    costs = {}
    for key, flag, content in (
        ("type", "--text", questions[0]),
        ("tokens", "--tokens", root / "token.json"),
        ("marks", "--glyphs", a / "question/glyphs.eqg"),
        ("image", "--image", a / "question.png"),
        ("reverse", "--image", root / "reverse.png"),
    ):
        folder = root / key
        start = perf_counter()
        x = app.arguments(["--drawings", flag, str(content), "--out", str(folder)])
        q = [app.file_input(*p) for p in x.parts]
        out = edition.ask(*q)
        read = perf_counter()
        out.save(folder)
        meta = c.read(folder / "reply.json")
        payload(meta, folder)
        costs[key] = dict(
            read_s=read - start,
            read_export_check_s=perf_counter() - start,
            parts=meta["clocks"],
        )
        events[key] = meta
        if key in ("tokens", "marks", "image"):
            original = events["type"]
            assert original["files"]["question.png"] == meta["files"]["question.png"]
            for field in ("status", "title", "direction", "trace", "rows", "stop"):
                assert original.get(field) == meta.get(field)
            for field in ("answer.eqg", "answer.png", "entry.png", "title.eqg"):
                assert original["files"].get(field) == meta["files"].get(field)
    return events, costs


class Web(desk.Room):
    def dispatch(self, key, msg, send):
        result = super().dispatch(key, msg, send)
        if msg["op"] == "drawings":
            self.last = result["illustration"]
        return result


def check_page(web, folder, events, p, questions):
    v = Visit(web, p, folder)
    checks = {}
    for k, key in enumerate(("type", "reverse")):
        if k:
            v.new()
            p.locator("#language").click()
            p.set_viewport_size({"width": 412, "height": 900})
            v.take(folder / "reverse.png", question=True)
        else:
            p.locator("#query").fill(questions[0])
        p.locator("#drawings").click()
        clean(p)
        p.wait_for_selector(".book-sources")
        p.evaluate("Promise.all(Array.from(document.images,x=>x.src?x.decode():null))")
        p.locator(".book-heading").scroll_into_view_if_needed()
        assert not v.errors
        data = web.last
        rec = json.loads(json.dumps(data["record"]))
        ref = events[key]
        for field in ("files", "title", "direction", "status", "stop", "trace", "rows"):
            assert rec.get(field) == ref.get(field), field
        pics = data["pictures"]
        for path, b in pics.items():
            raw = desk.base.decoded(b)
            assert raw == (folder / key / path).read_bytes()
        cells = p.locator(".book-grid img")
        assert cells.count() == len(rec["rows"])
        for i, row in enumerate(rec["rows"]):
            assert cells.nth(i).get_attribute("alt") == row["label"]
            assert (
                cells.nth(i).get_attribute("src").split(",")[-1]
                == pics[row["original"]]
            )
        p.screenshot(path=folder / (key + ".png"))
        report = dict(
            rows=len(rec["rows"]),
            desk_s=data["seconds"],
            width=p.evaluate(
                "[window.innerWidth,document.documentElement.scrollWidth]"
            ),
            download=False,
            reused=False,
        )
        if "answer.eqg" in pics:
            actions = p.locator(".book-turn > .actions button")
            raw = getfile(p, actions.nth(0), folder / (key + ".eqg"))
            assert c.digest(raw) == ref["files"]["answer.eqg"]
            report["download"] = True
            if rec["rows"]:
                actions.nth(2).click()
                clean(p)
                p.wait_for_selector("#askPic[src]")
                expected = Carrier.receive(lexicon(), raw)
                assert v.tab().slot["question"].glyphs == expected.ink
                report["reused"] = True
        checks[key] = report
    if v.errors:
        raise AssertionError("Browser console errors")
    return checks


def both(reader, book, folder, events, questions):
    with Web(reader, book, 0) as web, ThreadPoolExecutor(max_workers=1) as worker:
        thread = worker.submit(web.serve_forever)
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=["--disable-gpu"])
                try:
                    p = browser.new_page(
                        viewport=dict(width=1320, height=862),
                        accept_downloads=True,
                        locale="en-US",
                    )
                    results = check_page(web, folder, events, p, questions)
                    return dict(chromium=browser.version, turns=results)
                finally:
                    browser.close()
        finally:
            web.shutdown()
            thread.result()


def main(checked, protocol, amendment):
    t = s.begin("desk", gpu=True)
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    c.check(s.A / "desk.md", protocol)
    c.check(s.A / "desk-check.md", amendment)
    report = s.read("recount", checked)
    previous = s.read("result", report["bindings"][str(s.path("result"))])
    still = s.read("answers", previous["bindings"][str(s.path("answers"))])
    assert still["read"]["cli"] == c.sha("equisymbol/sightline_model.py")
    files = c.pins(
        [
            s.A / "protocol.md",
            s.A / "desk.md",
            s.A / "desk-check.md",
            s.R / "desk.py",
            s.path("recount"),
            s.path("answers"),
            "research/sightline/desk.py",
            "equisymbol/catalogue_room.py",
            "equisymbol/sightline_room.py",
            *(desk.HERE.relative_to(Path.cwd()) / x[0] for x in desk.FILES.values()),
            *(
                desk.base.UI.relative_to(Path.cwd()) / x[0]
                for x in desk.base.FILES.values()
            ),
        ]
    )
    board = [energy([0])]
    start = perf_counter()
    with TemporaryDirectory(dir=s.W) as tmp:
        dest = Path(tmp) / "out"
        dest.mkdir()
        with app.opened() as reader, reader.books() as edition:
            load = perf_counter() - start
            board.append(energy([0]))
            assert reader.about == still["read"]["model"]
            tests = {}
            for key, char in (("missing", "水"), ("covered", "日")):
                entry = edition.book.lookup(char)
                assert (entry is not None) == (key == "covered")
                if entry:
                    assert char in edition.allowed and len(volume.pictures(entry)) == 6
                table = volume.table(edition.book, entry)[0] if entry else None
                folder = dest / key
                folder.mkdir()
                questions = tuple(q.replace("水", char) for q in QUESTIONS)
                events, clocks = direct(reader, edition, folder, questions)
                board.append(energy([0]))
                browser = both(reader, edition, folder, events, questions)
                board.append(energy([0]))
                scores = {
                    name: score(table, event, name == "reverse")
                    for name, event in events.items()
                }
                tests[key] = dict(
                    questions=questions, api=scores, browser=browser, clocks=clocks
                )
            peak = torch.cuda.max_memory_allocated()
        hashes = {
            str(x.relative_to(dest)): c.sha(x) for x in dest.rglob("*") if x.is_file()
        }
        dest.rename(FOLDER)
    s.publish(
        "desk",
        t,
        files,
        positions=4,
        second_print=True,
        examples=tests,
        restore_s=load,
        peak=peak,
        board=board,
        private_digests=hashes,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
