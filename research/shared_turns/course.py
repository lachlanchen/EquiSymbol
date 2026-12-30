"""Compile real bilingual questions, adding earlier requests on QuAC only."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from research.reading_windows import build, reserve as q
from research.turn_memory import course as speech
from . import study as s
from .study import c, old

ROOT = s.W / "course"


def append_history(rows, books, limit=256):
    """The preceding question must itself be a member of this course."""
    accepted = {x["id"] for x in rows if x["collection"] == "QuAC"}
    known = {}
    counts = Counter()
    for doc in books:
        before = None
        for j, z in enumerate(doc["qas"]):
            k = old.key("en", "train", *doc["index"], j, str(z["id"]))
            spoken = q.horizontal(z["question"])
            if k in accepted:
                if j and before is None:
                    counts["skipped_previous"] += 1
                if k in known:
                    raise ValueError("Repeated turn")
                known[k] = (spoken, before)
                before = spoken
            else:
                before = None
    if accepted != set(known):
        raise ValueError("Incomplete conversation alignment")
    for row in rows:
        if row["collection"] != "QuAC":
            continue
        now, earlier = known[row["id"]]
        if now != row["question"]:
            raise ValueError("Question mismatch")
        counts["course"] += 1
        if earlier is None:
            counts["single"] += 1
        elif len(earlier) + len(now) + 1 > limit:
            counts["long"] += 1
        else:
            counts["contextual"] += 1
            row["question"] = earlier + " " + now
    return counts


def dependencies():
    return [
        *speech.files(),
        s.R / "course.py",
        s.R / "roster.py",
        old.R / "study.py",
        old.R / "reserve.py",
        s.path("roster"),
        old.path("course"),
        speech.s.path("course"),
    ]


def main(roster, other):
    assert __debug__
    t, b = s.begin("course", *dependencies())
    b.update(q.SRCS)
    assert s.read("roster", roster)["verified"]
    before = old.read("course", s.COURSE)
    voices = speech.s.read("course", other)
    c.verify(voices["files"])
    unknown = voices["bank"][s.UNKNOWN]
    raw = speech.BAG / unknown["file"]
    bank = speech.Carrier.receive(
        speech.BookInput("trained").symbols,
        c.check(raw, unknown["sha256"]).read_bytes(),
    )
    assert unknown["count"] == 1369 and "".join(bank.characters) == "unknown"
    assert voices["lock"] == s.CENSUS and len(voices["bank"]) == 8
    assert voices["labels"]["classes"][s.UNKNOWN] == unknown["count"]
    items, screen = build.filtered()
    assert before["unavailable"] == screen
    rows = items.pop("train")
    del items
    h = sha256()
    for x in rows:
        h.update(x["id"].encode())
    assert len(rows) == 162549 and h.hexdigest() == before["source_order"]["train"]
    stats = append_history(rows, q.source("en", True))
    print(stats, flush=True)
    assert stats["course"] == 47176
    no = np.asarray([x["absent"] for x in rows], np.bool_)
    assert no.sum() == 43253
    letters = set(" ")
    qh = sha256()
    for r in rows:
        letters.update(r["question"])
        letters.update(r["passage"])
        word = r["question"].encode()
        qh.update(len(word).to_bytes(4, "little") + word)
    assert not ROOT.exists()
    with TemporaryDirectory(dir=s.W) as d:
        root = Path(d) / ROOT.name
        root.mkdir()
        ids, inventory, lex, address = build.table(letters, root)
        shadow = build.geometry()
        np.save(root / "geometry.npy", shadow)
        np.save(root / "unanswerable.npy", no)
        book = build.encode(rows, root / "train", ids, lex, address, shadow)
        expected = before["counts"]["train"]
        assert all(book[k] == expected[k] for k in ("questions", "inventory", "sites"))
        assert book["sites"] == len(rows) - int(no.sum())
        root.rename(ROOT)
    print(book, flush=True)
    pins = c.pins(sorted(f for f in ROOT.rglob("*") if f.is_file()))
    size = sum(Path(k).stat().st_size for k in pins)
    assert size < 5 << 30
    s.finish(
        "course",
        t,
        b,
        files=pins,
        roster=roster,
        voices=other,
        inventory=inventory,
        reconstruction=h.hexdigest(),
        questions=qh.hexdigest(),
        turns=stats,
        counts=book,
        bytes=size,
        declines=int(no.sum()),
        variant=unknown["sha256"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
