"""Build two training tensors with exactly the same turns, sites and word bank."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from equisymbol.visible_reply import Carrier
from radial.ilm.paper import BookInput
from research.reading_windows import build

from . import study as s, lessons, census
from .study import c

PLAN = "9f4518f13f4204e6d539b2f7b6efbbb7e25103db9367f32a68b431e6ee4ad903"
LOCK = "106b5ddd910fbb311059dd3cfc2e2e52aea7844beae85bfdf7e3663bb2a305c1"
BAG = s.W / "course"
ARMS = ("current", "words")


def files():
    parents, tiles = build.dependency()
    return [
        c.check(s.A / "learning.md", PLAN),
        s.R / "course.py",
        s.R / "lessons.py",
        s.R / "census.py",
        c.check(s.path("census"), LOCK),
        s.old.R / "build.py",
        "equisymbol/visible_reply.py",
        "radial/stream_attention_transfer.py",
        "radial/stream_pointer_vision.py",
        "radial/ilm/paper.py",
        "equisymbol/phrase_runs.py",
        "equisymbol/phrase_runs.cpp",
        "equisymbol/window_reader.py",
        "equisymbol/phrase_reader.py",
        "research/visual_evidence/project.py",
        "research/visual_support/course.py",
        "research/visual_language/cache.py",
        *parents.values(),
        *tiles,
    ]


def main():
    t, b = s.begin("course", *files())
    cfg = s.read("census", LOCK)
    assert not BAG.exists()
    stories = list(s.rows(cfg, census.FIT))
    strings, freq = lessons.vocabulary(stories)
    assert len(strings) == 8
    rows, second, extra, info = lessons.labels(stories, strings)
    del stories
    assert len(rows) == len(second) == cfg["screen"]["retained"] and extra.shape == (
        len(rows),
        5,
    )
    print("training", info, flush=True)
    chars = set(" ")
    h = hashlib.sha256()
    for row in rows:
        chars.update(row["passage"])
        chars.update(row["question"])
        h.update(row["id"].encode())
    print("types", len(chars), flush=True)
    with TemporaryDirectory(dir=s.W) as d:
        root = Path(d) / BAG.name
        root.mkdir()
        ids, inventory, lex, address = build.table(chars, root)
        table = build.geometry()
        np.save(root / "geometry.npy", table)
        np.save(root / "labels.npy", extra)
        printer = BookInput("trained")
        bank = []
        for i, value in enumerate(strings):
            blind = printer.stream(value).blind().visual.strip_labels()
            packet = Carrier.make(printer.symbols, blind)
            assert (
                packet.ink == blind
                and packet.corrections == 0
                and "".join(packet.characters) == value
            )
            raw = packet.payload
            assert len(blind) == len(value) and not any(
                getattr(cell, "label", None) for cell in blind.cells
            )
            name = f"bank-{i:02d}.eqg"
            (root / name).write_bytes(raw)
            bank.append(
                dict(file=name, marks=len(blind), count=freq[i], sha256=c.digest(raw))
            )
        counts = {}
        for arm in ARMS:
            if arm == "words":
                for q, r in zip(second, rows, strict=True):
                    r["question"] = q
            counts[arm] = build.encode(rows, root / arm, ids, lex, address, table)
            print(arm, counts[arm], flush=True)
        root.rename(BAG)
    pins = c.pins(sorted(p for p in BAG.rglob("*") if p.is_file()))
    size = sum(Path(k).stat().st_size for k in pins)
    assert size < 10 << 30
    s.finish(
        "course",
        t,
        b,
        files=pins,
        counts=counts,
        order=h.hexdigest(),
        bytes=size,
        inventory=inventory,
        labels=info,
        bank=bank,
        lock=LOCK,
        verified=True,
    )


if __name__ == "__main__":
    main()
