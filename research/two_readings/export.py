"""Reopen two fresh command-line runs and reproduce both stages in the Python interface."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

from equisymbol import glyphs, paragraph_png
from equisymbol.day import across as desk, across_run
from research.visual_dialogue import common as c
from research.two_readings.browser import ROOT, LOCAL, select, BOOK


def match(step, target):
    if step is None:
        assert target is None
        return
    assert target["action"] == step.record["action"]
    assert target["locations"] == step.record["locations"]
    assert target["packets"] == {k: c.digest(v.eqg) for k, v in step.strips.items()}


def compare(got, ref):
    assert got.handoff == ref["handoff"]
    match(got.first, ref["first"])
    match(got.second, ref["final"])


def archive(root, ref, run):
    item = c.read(root / "handoff.json")
    assert item["handoff"] == run.handoff and item["release"] == desk.PIN
    assert set(item["files"]) == ({"first", "second"} if run.second else {"first"})
    n = 0
    for key, files in item["files"].items():
        stage = getattr(run, key)
        folder = root / key
        assert set(files) == {p.name for p in folder.iterdir()}
        for name, pin in files.items():
            assert Path(name).name == name
            c.check(folder / name, pin)
        record = c.read(folder / "record.json")
        assert record["strips"] == stage.record["strips"]
        assert record["locations"] == stage.record["locations"]
        assert record["action"] == stage.record["action"]
        for name, strip in stage.strips.items():
            assert all(
                (folder / f).read_bytes() == raw for f, raw in strip.files(name).items()
            )
            n += len(strip)
        if stage.answer:
            for size, pin in record.get("paragraphs", {}).items():
                p = c.check(folder / ("answer-" + size + ".png"), pin)
                assert paragraph_png.load(p.read_bytes()) == stage.answer.ink
                if size == "14":
                    assert (
                        ref / (key + "-paragraph.png")
                    ).read_bytes() == p.read_bytes()
            assert stage.answer.eqg == (ref / (key + ".eqg")).read_bytes()
            assert stage.answer.png == (ref / (key + "-answer.png")).read_bytes()
    return dict(
        manifest=c.sha(root / "handoff.json"),
        marks=n,
        files=sum(len(v) for v in item["files"].values()),
        packets={
            k: {f: v for f, v in d.items() if f.endswith(".eqg")}
            for k, d in item["files"].items()
        },
    )


def main(pin, tag):
    assert tag.isalnum()
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    client = ROOT / "reader"
    receipt = c.read(client / "result.json", pin)
    assert (
        receipt["verified"]
        and receipt["devices"]["desktop"] == receipt["devices"]["phone"]
    )
    c.verify(receipt["bindings"])
    c.verify({str(client / k): v for k, v in receipt["files"].items()})
    panel, arm, _ = select(
        receipt["study"], c.sha(c.BASE / receipt["study"] / "check.json")
    )
    assert arm == receipt["arm"]
    expect = receipt["devices"]["desktop"]
    books = c.read(ROOT / "books.json", BOOK)
    dependencies = c.pins(
        [
            client / "result.json",
            __file__
            if not Path(__file__).is_absolute()
            else Path(__file__).relative_to(Path.cwd()),
            "tools/ilm-across",
            "equisymbol/day/across_run.py",
            "equisymbol/glyphs.py",
            "equisymbol/page_packets.py",
            "equisymbol/paragraph_png.py",
        ]
    )
    reader = across_run.Reader()
    exports = []
    timings = []
    replayed = 0
    for j in range(2):
        name = f"print{j}"
        images = client / "desktop" / name
        paths = tuple(images / (x + ".png") for x in ("page-1", "page-2", "question"))
        issued = reader.ask(*paths)
        compare(issued, expect[name])
        timings.append(
            issued.second.record["seconds"]
            if issued.second
            else issued.first.record["seconds"]
        )
        exports.append(archive(LOCAL / tag / name, images, issued))
        typed = (books["first"][j], books["second"], books["questions"][j])
        reply = reader.ask(*typed)
        compare(reply, expect[f"type{j}"])
        from equisymbol.linked_question import marks

        for fields in (
            tuple(marks(x) for x in typed),
            tuple(
                glyphs.Carrier.make(glyphs.lexicon(), marks(x)).payload for x in typed
            ),
        ):
            compare(reader.ask(*fields), expect[f"ink{j}"])
        if reply.second:
            with tempfile.TemporaryDirectory(dir=LOCAL / tag) as tmp:
                base = reply.save(Path(tmp) / "saved")
                for ext in (".eqg", ".ids.json"):
                    compare(
                        reader.ask(
                            base / "first" / ("page" + ext),
                            base / "second" / ("page" + ext),
                            base / "first" / ("question" + ext),
                        ),
                        expect[f"type{j}"],
                    )
                    replayed += 1
    n = sent = 0
    for j, (inputs, _) in enumerate(panel):
        pair = reader.ask(*inputs)
        compare(pair, expect[f"held{j}"])
        sent += int(bool(pair.second))
        n += 1
    assert n == 8
    c.verify(dependencies)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    digest = c.save(
        ROOT / "export.json",
        dict(
            verified=True,
            bindings=dependencies,
            reader=pin,
            release=desk.PIN,
            arm=arm,
            cli=exports,
            held=n,
            sent=sent,
            pictured_s=timings,
            typed=2,
            streams=2,
            encoded=2,
            reopened=replayed,
            cost=cost,
        ),
    )
    print("matches", n, sent, replayed, digest)


if __name__ == "__main__":
    main(*sys.argv[1:])
