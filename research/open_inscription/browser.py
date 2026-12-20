"""Four fixed examples with the open, independently sourced page edition."""

from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import torch

from research.visual_dialogue import common as c, desk, interact
from research.visual_focus import application as previous
from equisymbol import open_inscription as app
from equisymbol.visual_dialogue import ink, volume, open_forms
from . import choose as d


ZH = "先给我看@的金文，再给我篆书，最后附上拼音。"
EN = "For @, show the seal form, then the bronze form, then give its Mandarin reading."
CASES = (
    ("first", "水", "zh", ZH),
    ("swap", "火", "zh", ZH),
    ("reverse", "水", "en", EN),
    ("print", "水", "zh", ZH),
)


def check_case(tab, reader, folder, name, title, lang, word):
    tab.visit("none", lang)
    if name == "print":
        raw = None
        tab.loc("question").fill(word.replace("@", title))
    else:
        raw = app.prepare(word, atlas=title, book=reader.book)
        tab.loc("questionFile").set_input_files(
            dict(name="question.png", mimeType="image/png", buffer=raw)
        )
        tab.loc("questionPicture").wait_for(state="visible")
        tab.ready()
    events, seconds, msg = tab.click("book")
    assert events[0]["event"] == "letterhead"
    if raw is not None:
        assert (
            msg["question"]["kind"] == "image"
            and b64decode(msg["question"]["value"]) == raw
        )
    else:
        assert msg["question"]["kind"] == "text" and msg["question"][
            "value"
        ] == word.replace("@", title)
    shown = events[-1]["consultation"]
    tab.capture(name)
    tab.tap("entryLog summary")
    stream = tab.fetch("getEntry")
    doc, files = interact.unpack(stream)
    actual = previous.verify(doc, files)
    assert files["title.eqg"] == tab.fetch("getTitle")
    assert b64decode(shown["question"]) == files["question/image.png"]
    if raw is not None:
        assert ink.visual_hash(ink.photo(raw)) == ink.visual_hash(
            ink.photo(files["question/image.png"])
        )
    assert b64decode(shown["titleInk"]) == files["title.png"]
    table, _ = volume.table(reader.book, reader.book.lookup(title))
    want = [
        next(x.ink.digest for x in table.rows if x.field == f) for f in d.FIELDS[lang]
    ]
    picks = []
    if doc["status"] == "opened":
        assert b64decode(shown["page"]) == files["entry.png"]
        assert len(shown["patches"]) == len(doc["answer"]["marks"])
        for j, piece in enumerate(shown["patches"], 1):
            assert b64decode(piece) == files[f"returned/{j}.png"]
        picks = [
            doc["entry"]["slots"][i - 1]["field"] for i in doc["answer"]["actions"] if i
        ]
    # Release the browser's original downloads. All cases use the public book exclusively.
    work = folder / name
    work.mkdir()
    (work / "desk.zip").write_bytes(stream)
    for filename, value in files.items():
        f = Path(filename)
        if f.is_absolute() or ".." in f.parts:
            raise ValueError("Unexpected download filename")
        if f.suffix == ".png" or filename in ("answer.eqg", "focus.eqg"):
            (work / f).parent.mkdir(parents=True, exist_ok=True)
            (work / f).write_bytes(value)
    if raw is not None:
        (work / "source.png").write_bytes(raw)
    got = doc.get("answer", {}).get("marks", [])
    return dict(
        name=name,
        heading=title,
        lang=lang,
        question=word,
        submitted=c.digest(raw) if raw else None,
        actual=actual,
        fields=picks,
        expected=d.FIELDS[lang],
        selected_right=actual["proposed"] == title,
        correct=actual["proposed"] == title
        and actual["stop"] == "stop"
        and want == got,
        returned=got,
        download=c.digest(stream),
        seconds=seconds,
    )


def run(plan, edition, result):
    start = c.start()
    assert plan == app.DESK and edition == app.EDITION
    c.check(d.E / "interface.md", plan)
    outcome = c.read(d.E / "result.json", result)
    bindings = {
        **open_forms.FILES,
        **c.pins(
            [
                d.E / "result.json",
                d.E / "interface.md",
                "equisymbol/open_inscription.py",
                "equisymbol/visual_reader.py",
                d.ROOT / "browser.py",
                "research/visual_focus/application.py",
                "research/visual_dialogue/desk.py",
                "research/visual_dialogue/interact.py",
                *(
                    c.M / f
                    for f in (
                        "focus.py",
                        "workspace.py",
                        "web.py",
                        "studio/index.html",
                        "studio/style.css",
                        "studio/app.js",
                    )
                ),
            ]
        ),
    }
    dest = d.E / "examples"
    receipt = d.E / "browser.json"
    if dest.exists() or receipt.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=d.E) as tmp:
        folder = Path(tmp) / "public"
        folder.mkdir()
        begun = perf_counter()
        with app.open_atlas("0", result, experimental=True) as (model, reader):
            loaded = perf_counter() - begun
            with desk.open_tab(model, folder, reader) as tab:
                cases = []
                for case in CASES:
                    row = check_case(tab, reader, folder, *case)
                    print(
                        "browser",
                        row["name"],
                        row["actual"]["proposed"],
                        row["fields"],
                        row["correct"],
                        flush=True,
                    )
                    cases.append(row)
                shots = tab.screens
            assert not tab.errors
            archive = {
                str(f.relative_to(folder)): c.sha(f)
                for f in folder.rglob("*")
                if f.is_file()
            }
            peak = torch.cuda.max_memory_allocated()
            assert peak <= 19 * 1024**3
            about = reader.about
            assert outcome["accepted"] == about["focus"]["recommended"]
        c.verify(bindings)
        folder.rename(dest)
    doc = dict(
        bindings=bindings,
        score=result,
        release=edition,
        examples=cases,
        screens=shots,
        files=archive,
        reader=about,
        switched=cases[0]["returned"] != cases[1]["returned"],
        load_s=loaded,
        peak=peak,
        cost=c.cost(start),
    )
    print("browser seal", c.save(receipt, doc), len(archive), doc["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
