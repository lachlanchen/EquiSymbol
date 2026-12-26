"""Replay the writing unconditionally, then make anonymous review sheets."""

from collections import Counter
from contextlib import ExitStack
import sys
from zipfile import ZipFile
from radial.stream_folio import Folio
from equisymbol.visual_dialogue import library, ink, entry_vision as ev, reading_edition
from research.glyph_citations import mask, study as prior, write as old
from research.visual_dialogue import common as c, responses
from research.visual_library import ledger
from . import study as s


def canonical(d):
    return c.orjson.loads(c.orjson.dumps(d))


def restore(z, book, pool, turn, streams, photos):
    title = responses.replay(z, turn["title"], streams)
    table, status = library.read_page(book, title)
    assert turn["sheet"] == (ledger.summary(table) if table else None)
    opened = selected = words = None
    if table is not None:
        opened = reading_edition.Sheet(table, table, dict(kind="book", edition=pool))
        pen = library.Pen(table)
        for logits in turn["selected"]["logits"]:
            chosen = pen.write(logits)
            assert chosen == max(range(len(logits)), key=logits.__getitem__)
        selected = pen.finish()
        assert canonical(selected.record()) == turn["selected"]
        ev.reread(table, selected)
        words = responses.replay(z, turn["words"], streams)
        assert turn["words"]["limit"] == 192 and turn["positions"] > 0
    else:
        assert (
            turn["words"] is None
            and turn["selected"] is None
            and turn["positions"] == 0
        )
    obj = ev.Answer(
        title,
        status,
        opened,
        selected,
        words,
        turn["positions"],
        "page-first/original",
        turn["live"]["seconds"],
    )
    info, files = obj.export()
    if canonical(info) != turn["live"]:
        raise ValueError("Printed evidence or title path changed")
    for k, raw in files.items():
        h = c.digest(raw)
        suffix = k[k.index(".") :]
        assert h == info["files"][k] and z.read(h + suffix) == raw
        (streams if suffix == ".eqg" else photos).add(h)
    return obj


def check(run, save=False):
    source = old.read_sources(prior.read("data", run["data"]))
    data = list(c.consume(s.W / "answers.jsonl.gz", run["outputs"]))
    assert len(source) == 64
    streams, photos = set(), set()
    folder = s.W / "cards"
    if save:
        folder.mkdir()
    keys = {}
    counts = Counter()
    with ExitStack() as stack:
        books = old.banks(stack)
        z = stack.enter_context(ZipFile(c.check(s.W / "packets.zip", run["archive"])))
        for row, record in zip(source, data, strict=True):
            assert row["rank"] == record["rank"]
            book = books[row["pool"]]
            sheet = old.supplied(row, book)[0].render()[0]
            for i, (q, t) in enumerate(
                zip(row["questions"], record["turns"], strict=True)
            ):
                photo = ink.snapshot(q["text"])
                assert ink.visual_hash(photo) == q["photo"] == t["photo"]
                ans = restore(z, book, row["pool"], t, streams, photos)
                counts["requests"] += 1
                if ans.words is not None:
                    counts["opened"] += 1
                    counts["steps"] += len(ans.words.decisions) + len(
                        ans.selected.actions
                    )
                    counts["rows"] += len(ans.selected.packet.ink)
                if row["index"] >= 8:
                    continue
                marks = Folio(()) if ans.packet is None else ans.packet.ink
                view = mask.board(photo, sheet, marks)
                key = c.digest(row["rank"] + str(i) + c.digest(view))
                path = folder / (key + ".png")
                if save:
                    c.install(path, lambda f: f.write(view))
                assert path.read_bytes() == view
                keys[row["rank"], i] = key
        assert set(z.namelist()) == {h + ".eqg" for h in streams} | {
            h + ".png" for h in photos
        }
        assert (
            len(z.namelist())
            == len(streams) + len(photos)
            == run["images"] + run["packets"]
        )
        assert run["counts"] == counts and counts["requests"] == 128
    assert {p.stem for p in folder.glob("*.png")} == set(keys.values())
    assert len(keys) == len(set(keys.values())) == 32
    return source, data, keys


def main(pin):
    start = s.begin("mask")
    run = s.read("write", pin)
    _, _, keys = check(run, save=True)
    s.publish(
        "mask",
        start,
        run["bindings"] | s.bind(s.path("write"), s.R / "mask.py", prior.R / "mask.py"),
        write=pin,
        logical=len(keys),
        distinct=len(keys),
        cards=c.digest("".join(sorted(keys.values()))),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
