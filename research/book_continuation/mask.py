"""Place genuine, mismatched and written passages on the same proof sheets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from PIL import Image

from equisymbol.visual_dialogue import reading
from research.printed_language.seal import board
from . import books, project, seal, study as s
from .study import c

OUT = s.W / "review"
MAP = s.W / "cards.jsonl.gz"


def key(source, reply):
    return c.digest("1200727/" + source + "/" + reply)


def collect(record, folder):
    observations = seal.validate(record)
    panel = s.read("panel", record["panel"])
    docs = c.read(books.TEXT, panel["private"])
    arms, data = seal.verified(record["arms"])
    assert len(docs) == panel["books"] and len(observations) == 4 * (2 * len(docs) + 1)
    cases = panel["cases"]
    cards = {}
    rows = []

    def add(work, reply, role, view):
        p = cases[work]
        img = p["prints"]["serif"]
        name = key(img, reply.fingerprint)
        with Image.open(c.check(books.PAGES / (img + ".png"), img)) as im:
            rendered = board(im, reply)
        sha = c.digest(rendered)
        if name not in cards:
            cards[name] = sha
            if folder is not None:
                (folder / (name + ".png")).write_bytes(rendered)
        assert sha == cards[name]
        rows.append(
            dict(work=work, card=name, arm=role, view=view, visible=reply.fingerprint)
        )

    with project.Cache(data) as cache:
        for arm, report in arms.items():
            for turn, (_, out) in zip(
                cache.turns, seal.walk(cache, arm, report), strict=True
            ):
                if turn["view"] != s.BLANK:
                    add(turn["work"], out.displayed.ink, arm, turn["view"])
    for j, doc in enumerate(docs):
        assert cases[j]["ordinal"] == j and all(
            cases[j][k] == doc[k] for k in ("title", "entry", "digest", "start", "rank")
        )
        for k in ("prefix", "successor"):
            assert cases[j][k]["sha"] == c.digest(doc[k])
        for mode, u in (("genuine", j), ("donor", (j + 1) % len(docs))):
            ink = reading.spelled(docs[u]["successor"])
            assert ink.fingerprint == cases[u]["successor"]["ink"]
            add(j, ink, mode, "control")
    assert len(rows) == len(docs) * 10
    return rows, dict(sorted(cards.items()))


def verified(pin, replay=False):
    record = s.read("mask", pin)
    closed = s.read("sealed", record["sealed"])
    rows = list(c.consume(MAP, record["private"]))
    assert len(rows) == record["cases"] and set(x["card"] for x in rows) == set(
        record["cards"]
    )
    assert sorted(x.stem for x in OUT.glob("*.png")) == sorted(record["cards"])
    for name, sha in record["cards"].items():
        c.check(OUT / (name + ".png"), sha)
    if replay:
        assert (rows, record["cards"]) == collect(closed, None)
    return closed, rows, record


def main(sha):
    t = s.begin("mask")
    record = s.read("sealed", sha)
    b = record["bindings"] | s.bind(
        s.path("sealed"), s.R / "mask.py", "research/printed_language/seal.py"
    )
    if OUT.exists() or MAP.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "cards"
        folder.mkdir()
        rows, cards = collect(record, folder)
        address = c.rows(MAP, rows)
        c.verify(b)
        folder.rename(OUT)
    s.publish(
        "mask",
        t,
        b,
        sealed=sha,
        cards=cards,
        cases=len(rows),
        distinct=len(cards),
        private=address,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
