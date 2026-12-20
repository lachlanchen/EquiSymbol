"""Public counts are computed only after all physical replies are bound."""

from __future__ import annotations
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipInfo, ZipFile
import numpy as np

from radial.ilm.tokens import lexicon
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import library, volume as v, columns, ink
from research.visual_dialogue import common as c, responses as paths
from . import choose as d

ARMS = ("untouched", "adapted")
VIEWS = ("actual", *v.DISTINCT)
FILES = ("sequences.jsonl.gz", "packets.zip", "costs.jsonl.gz")
HOME = d.W / "replies"
CODE = (
    d.R / "ledger.py",
    d.R / "capture.py",
    c.R / "responses.py",
    "radial/stream_exchange.py",
)


def locations(arm):
    if arm not in ARMS:
        raise ValueError("Unknown condition")
    return d.E / (arm + ".json"), HOME / arm


def identity(r):
    return {k: r[k] for k in ("rank", "title", "pool", "kind", "family", "ordinal")}


def presented(book, r):
    page = book.lookup(r["title"])
    t, _ = v.table(book, page)
    if (
        page.group != r["family"]
        or [x.ink.digest for x in t.rows] != r["rows"]
        or d.drawn(t) != r["images"]
    ):
        raise ValueError("A supplied page changed")
    return {"clear": t, "rotate": t.rotated(), "blind": t}


def picture(q):
    img = d.student_photo(q)
    if ink.visual_hash(img) != q["question"]:
        raise ValueError("Request pixels changed")
    return img


def summary(table, hide=False):
    page, _ = table.render(labels=not hide)
    return dict(rgb=ink.visual_hash(page), slots=[x.ink.digest for x in table.rows])


def archive(z, seen, reply):
    raw = reply.packet.payload
    name = c.digest(raw)
    if name not in seen:
        item = ZipInfo(name + ".eqg")
        item.compress_type = ZIP_DEFLATED
        z.writestr(item, raw)
        seen.add(name)
    return dict(packet=name, **reply.record())


def replay(z, seen, record, table):
    name = record["packet"]
    payload = z.read(name + ".eqg")
    if c.digest(payload) != name:
        raise ValueError("Archive member changed")
    seen.add(name)
    packet = Carrier.receive(lexicon(), payload)
    reply = library.Reply(
        packet,
        tuple(record["actions"]),
        tuple(map(tuple, record["logits"])),
        record["stop"],
    )
    assert packet.ink.fingerprint == record["visible"] and not packet.corrections
    assert [g.digest for g in packet.ink.cells] == record["marks"]
    marks = []
    for z, action in zip(reply.logits, reply.actions, strict=True):
        selected = table.select(z)
        if action != table.receive(selected) or action != int(np.argmax(z)):
            raise ValueError("Recorded choice was not the mode")
        if action:
            marks.append(selected)
    if len(reply.actions) > columns.MAX_ROWS or tuple(marks) != packet.ink.cells:
        raise ValueError("Altered ink or unexpected deadline")
    return reply


def verify(arm, pin, bindings, source):
    result, folder = locations(arm)
    rec = c.read(result, pin)
    assert (
        rec["bindings"] == bindings
        and rec["arm"] == arm
        and sorted(rec["files"]) == sorted(FILES)
    )
    for name, h in rec["files"].items():
        c.check(folder / name, h)
    log = list(c.consume(folder / FILES[0], rec["files"][FILES[0]]))
    times = list(c.consume(folder / FILES[2], rec["files"][FILES[2]]))
    counts = Counter()
    seen = set()
    with ZipFile(folder / FILES[1]) as z, v.library() as book:
        for row, r, t in zip(log, source, times, strict=True):
            if row["source"] != identity(r) or t["rank"] != r["rank"]:
                raise ValueError("Lost or changed a family")
            inventory = presented(book, r)
            for turn, q in zip(row["turns"], r["questions"], strict=True):
                picture(q)
                if (
                    turn["question"] != q["question"]
                    or turn["title"]["limit"] != columns.MAX_TITLE
                ):
                    raise ValueError("Wrong title task")
                title = paths.replay(z, turn["title"], seen)
                table, status = library.read_page(book, title)
                assert status == turn["status"] and set(turn["views"]) == set(VIEWS)
                counts["requests"] += 1
                for key in VIEWS:
                    item = turn["views"][key]
                    use = table if key == "actual" else inventory[key]
                    if use is None:
                        assert key == "actual" and item is None
                        continue
                    assert item["input"] == summary(use, key == "blind")
                    replay(z, seen, item["answer"], use)
                    counts[key] += 1
        assert len(seen) == len(z.namelist()) == rec["packets"]
        assert set(z.namelist()) == {name + ".eqg" for name in seen}
    assert rec["counts"] == counts and counts["requests"] == len(log) * 4 == 896
    return log
