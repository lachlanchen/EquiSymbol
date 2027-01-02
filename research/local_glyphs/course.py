"""Seal the two identical schedules, using the teaching split alone."""

from dataclasses import dataclass
import sys
import numpy as np
import torch

from equisymbol.following_ink import runs
from equisymbol.ink_translation import addresses
from equisymbol.local_glyphs import message, symbols
from . import study as s, extend, census as r
from .study import c, fi

EXTENSION = "73cc7c01908e486ad5c6459f874864196a9879db925a6ec61cbb1132494c492e"
BANK = "b6ced20898046b64ed72636ccd5592c561d01d78590f3c9b1941ba345256dd7c"
PLAN = "bb50bab42077c3347b43d0a998154d7212e922afb96b17ca2a54b1b5b366d88a"
SEED = 20270102
CAP = 4096
ORDER = "blocks.jsonl.gz"
EPOCHS = 3


def files():
    return [
        s.R / "course.py",
        s.R / "extend.py",
        s.R / "census.py",
        c.check(s.A / "plan.md", PLAN),
        c.check(s.path("extension"), EXTENSION),
        s.path("census"),
        c.check(fi.path("bank"), BANK),
        fi.initial.path("book"),
        s.E / "message.py",
        s.E / "simplex.py",
        s.E / "pen.py",
        *(fi.E / (k + ".py") for k in ("runs", "model", "runtime", "write")),
        fi.initial.E / "addresses.py",
        "equisymbol/paired_stream.py",
        "equisymbol/visible_reply.py",
        "radial/stream_folio.py",
        "radial/stream_exchange.py",
        "radial/ilm/tokens.py",
    ]


def intake():
    e = s.read("extension", EXTENSION)
    assert (
        e["qualified"]
        and e["census"] == extend.CENSUS
        and len(extend.replay(e["roster"])) == e["shapes"]
    )
    return s.read("census", e["census"])


def spec():
    return c.read(fi.file(fi.read("bank", BANK), "addresses.json"))


def pipeline():
    return addresses.Surface(fi.inventory()["grid"]), runs.English(spec())


@dataclass(frozen=True)
class Pair:
    source: tuple
    pointers: tuple
    target: tuple
    count: int


def convert(english, ink, row):
    x = row["source"]
    spans, _, inv = symbols.localize(x)
    reading = message.encode(english, x, spans)
    target = message.labels(ink, row["target"], inv)
    sequence = reading.keys + tuple(
        message.feedback(english.size, k) for k in target[:-1]
    )
    assert (
        1 <= len(inv) <= 8
        and len(sequence) < 512
        and len(target) <= 120
        and target[-1] == 1
    )
    assert all(1 <= k < runs.ALPHABET + len(inv) for k in target)
    assert sum(k >= english.size for k in reading.keys) == len(spans)
    return Pair(sequence, reading.addresses, target, len(inv))


def sequence(rows, training):
    rng = np.random.default_rng(SEED)
    widths = np.array([(len(x.source) + 15) // 16 * 16 for x in rows])
    for repeat in range(EPOCHS if training else 1):
        blocks = []
        for width in np.unique(widths).tolist():
            ix = np.flatnonzero(widths == width)
            if training:
                rng.shuffle(ix)
            count = CAP // width
            for j in range(0, len(ix), count):
                blocks.append(
                    dict(epoch=repeat, width=width, rows=ix[j : j + count].tolist())
                )
        if training:
            rng.shuffle(blocks)
        assert sorted(k for v in blocks for k in v["rows"]) == list(range(len(rows)))
        yield from blocks


def batch(rows, block, device="cuda"):
    here = [rows[i] for i in block["rows"]]
    n = len(here)
    width = block["width"]
    assert max(len(z.source) for z in here) <= width and width * n <= CAP
    length = max(len(z.target) for z in here)
    p = max(len(z.pointers) for z in here)
    data = np.zeros((n, width + p + 2 * length + 1), np.int32)
    ids, source, steps, target, cards = np.split(
        data, [width, width + p, width + p + length, width + p + 2 * length], axis=1
    )
    for i, row in enumerate(here):
        ids[i, : len(row.source)] = row.source
        source[i, : len(row.pointers)] = row.pointers
        steps[i, : len(row.target)] = range(
            len(row.source) - len(row.target), len(row.source)
        )
        target[i, : len(row.target)] = row.target
        cards[i, 0] = row.count
    return torch.from_numpy(data).to(device).split((width, p, length, length, 1), dim=1)


def split(ink, en, original, training):
    label = r.FIT if training else r.CHECK
    data = [convert(en, ink, row) for row in s.rows(original, label)]
    assert (
        len(data) == original["result"]["train" if training else "calibration"]["rows"]
    )
    return data


def main(pin):
    assert pin == EXTENSION
    t, b = s.begin("course", *files())
    original = intake()
    ink, en = pipeline()
    data = split(ink, en, original, True)
    order = list(sequence(data, True))
    exposure = sum(len(row.target) for row in data)
    local = sum(sum(k >= runs.ALPHABET for k in row.target) for row in data)
    hist = [sum(row.count == k for row in data) for k in range(1, 9)]
    print("course", len(data), len(order), exposure, local, hist, flush=True)
    s.finish(
        "course",
        t,
        b,
        extension=pin,
        census=extend.CENSUS,
        plan=PLAN,
        bank=BANK,
        examples=len(data),
        decisions=exposure,
        temporary=local,
        distinct=hist,
        seed=SEED,
        cap=CAP,
        epochs=EPOCHS,
        updates=len(order),
        files={ORDER: c.rows(s.W / ORDER, order)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
