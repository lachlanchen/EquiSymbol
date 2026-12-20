"""Verify the actual reader across four input channels and a live browser."""

from base64 import b64decode
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import png, Glyph
from equisymbol import visual_reader
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import focus, ink, exchange
from research.visual_dialogue import common as c, interact, desk
from . import choose as d, grade

DEST = d.W / "application"
PLAN = d.E / "interface.md"
OUTPUT = d.E / "application.json"
ASKS = [
    ("ox", "牛", "牛字先给我甲骨文，再给我篆书，最后附上拼音。", False),
    ("tree", "木", "木字先给我甲骨文，再给我篆书，最后附上拼音。", False),
    ("word", "nautical", "Which parts make up the word nautical?", False),
    (
        "type",
        "木",
        "For 木, show its bronze form, type the reading, then show its seal form.",
        True,
    ),
]


def examples(proc, text):
    ids = proc.tokenizer.encode(text, add_special_tokens=False)
    pieces = exchange.pieces(dict(vocabulary="qwen", ids=ids))
    assert pieces.text == text
    stream = Carrier.make(lexicon(), ink.typeset(text))
    image = ink.snapshot(stream.ink)
    camera = ink.snapshot(text, serif=True, damage=13)
    return [
        ("text", text),
        ("tokens", pieces),
        ("glyphs", stream),
        ("image", png(image)),
        ("camera", png(camera)),
    ]


def verify(doc, files):
    assert doc["files"] == {k: c.digest(v) for k, v in files.items()}
    pos = doc["focus"]
    if pos["crop"]:
        original = ink.photo(files["question/image.png"])
        actual = Glyph.from_image(original.crop(tuple(pos["box"])))
        packet = Carrier.receive(lexicon(), files["focus.eqg"])
        assert packet.ink.cells == (actual,) and pos["crop"] == actual.digest
        assert png(actual.original()) == files["focus.png"]
        if pos["used"]:
            assert files["title.eqg"] == files["focus.eqg"]
    else:
        assert "focus.eqg" not in files
    if doc["status"] == "opened":
        packet = Carrier.receive(lexicon(), files["answer.eqg"])
        for j, cell in enumerate(packet.ink.cells, 1):
            assert files[f"returned/{j}.png"] == png(cell.original())
        if doc["output_mode"] == "originals":
            image = ink.photo(files["entry.png"])
            marks = [
                Glyph.from_image(image.crop(tuple(doc["entry"]["boxes"][a - 1])))
                for a in doc["answer"]["actions"]
                if a
            ]
            assert tuple(marks) == packet.ink.cells
    else:
        assert "answer.eqg" not in files
    return dict(
        picture=doc["question"]["image"],
        method=doc["title"]["stop"],
        proposed=doc["title"]["text"],
        heading=doc["files"]["title.eqg"],
        box=pos["box"],
        crop=pos["crop"],
        status=doc["status"],
        answer=doc["files"].get("answer.eqg"),
        stop=doc.get("answer", {}).get("stop"),
        mixed=doc["output_mode"] == "mixed",
    )


def native(reader, folder):
    rows = {}
    for name, title, text, mixed in ASKS:
        current = {}
        for channel, source in examples(reader.model.proc, text):
            response = reader.consult(source, mixed=mixed)
            doc, files = response.export(reader.about)
            exchange.save(folder / name / channel, doc, files)
            actual = verify(doc, files)
            current[channel] = dict(
                actual=actual,
                found=actual["proposed"] == title,
                seconds=response.elapsed["total_s"],
                manifest=c.sha(folder / name / channel / "reply.json"),
            )
        before = current["text"]["actual"]
        assert all(
            current[k]["actual"]["picture"] == before["picture"]
            for k in ("glyphs", "tokens", "image")
        )
        assert current["camera"]["actual"]["picture"] != before["picture"]
        rows[name] = dict(
            same=all(
                current[k]["actual"] == before for k in ("glyphs", "tokens", "image")
            ),
            inputs=current,
            title=title,
            question=text,
        )
    x, y = (ink.typeset(ASKS[i][2]).cells for i in (0, 1))
    assert len(x) == len(y) and [
        i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a != b
    ] == [0]
    return rows


def in_browser(tab, name, word, channel):
    tab.visit("none", "zh", phone=False)
    tab.loc("inlineMode").set_checked(False)
    if channel == "camera":
        raw = png(ink.snapshot(word, serif=True, damage=13))
        tab.loc("questionFile").set_input_files(
            dict(name="question.png", mimeType="image/png", buffer=raw)
        )
        tab.loc("questionPicture").wait_for(state="visible")
        tab.ready()
    else:
        tab.loc("question").fill(word)
    events, seconds, msg = tab.click("book")
    req = msg["question"]
    if channel == "camera":
        assert req["kind"] == "image" and b64decode(req["value"]) == raw
    else:
        assert req["kind"] == "text" and req["value"] == word
    shown = events[-1]["consultation"]
    assert events[0]["event"] == "letterhead"
    tab.capture(name)
    tab.tap("entryLog summary")
    data = tab.fetch("getEntry")
    key = tab.store(name + ".zip", data)
    doc, files = interact.unpack(data)
    assert files["title.eqg"] == tab.fetch("getTitle")
    assert b64decode(shown["question"]) == files["question/image.png"]
    assert b64decode(shown["titleInk"]) == files["title.png"]
    if doc["status"] == "opened":
        assert b64decode(shown["page"]) == files["entry.png"]
        assert len(shown["patches"]) == len(doc["answer"]["marks"])
        for j, p in enumerate(shown["patches"], 1):
            assert b64decode(p) == files[f"returned/{j}.png"]
    return dict(actual=verify(doc, files), archive=key, seconds=seconds)


def run(plan, edition, score):
    start = c.start()
    assert not DEST.exists()
    c.check(PLAN, plan)
    c.check(visual_reader.RECEIPT, edition)
    results = c.read(grade.RESULT, score)
    tx = visual_reader.Edition.checked()
    files = c.pins(
        [
            d.R / "application.py",
            PLAN,
            c.M / "focus.py",
            c.M / "subject.py",
            c.M / "workspace.py",
            c.M / "web.py",
            c.M / "studio/app.js",
            c.M / "studio/index.html",
            c.M / "studio/style.css",
            "equisymbol/visual_reader.py",
            visual_reader.RECEIPT,
            grade.RESULT,
        ]
    )
    with TemporaryDirectory(dir=d.W) as parent, visual_reader.open_reader(
        "0", books=True, edition=tx
    ) as (model, books):
        work = Path(parent) / "output"
        reader = focus.Focused.load(books, score, experimental=True)
        rows = native(reader, work)
        print(
            "input comparisons", [(k, r["same"]) for k, r in rows.items()], flush=True
        )
        (work / "desk").mkdir()
        browser = {}
        with desk.open_tab(model, work / "desk", reader) as tab:
            for i, channel in ((0, "text"), (1, "camera")):
                name, _, text, _ = ASKS[i]
                output = in_browser(tab, name, text, channel)
                output.update(
                    same=output["actual"] == rows[name]["inputs"][channel]["actual"]
                )
                browser[name] = output
            screens = tab.screens
        assert not tab.errors
        peak = torch.cuda.max_memory_allocated()
        status = Counter(
            v["actual"]["status"] for r in rows.values() for v in r["inputs"].values()
        )
        c.verify(files)
        work.rename(DEST)
    record = dict(
        bindings=files,
        rows=rows,
        browser=browser,
        screens=screens,
        peak=peak,
        recommended=results["accepted"],
        statuses=status,
        cost=c.cost(start),
    )
    print("sealed", c.save(OUTPUT, record), status, record["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
