"""Freeze an explicit course, retaining every mark and typeface choice."""

from hashlib import sha256
import sys
import numpy as np
import torch
from . import draw as d, reserve as r, study as s
from equisymbol.letter_parts import alphabet as abc
from .study import c


def sources(pin):
    return [
        c.check(s.path("population"), pin),
        s.R / "reserve.py",
        s.R / "draw.py",
        s.R / "batch.py",
        *r.TRAIN,
    ]


def verify(doc, table):
    assert table.dtype == np.dtype("<u2") and table.shape == (
        d.STEPS,
        d.BATCH,
        d.LENGTH + 1,
    )
    faces = table[:, :, 0]
    printed = table[:, :, 1:]
    assert np.all(faces < len(r.TRAIN)) and np.unique(faces).size == len(r.TRAIN)
    assert np.all(printed[:, :, 0] != abc.IDS[" "]) and np.all(
        printed[:, :, -1] != abc.IDS[" "]
    )
    count = np.bincount(printed.ravel(), minlength=abc.COUNT)
    if set(np.flatnonzero(count)) != set(d.DRAWN):
        raise ValueError("Incomplete course, unlicensed target or withheld character")
    # Independently verify the stored population again at true window starts.
    schedule = np.random.Generator(np.random.PCG64(s.SEED))
    offset = 0
    restored = {}
    for (language, n), (name, tape, positions) in zip(
        d.SCHEDULE, d.windows(doc), strict=True
    ):
        assert language == name
        body = printed[:, offset : offset + n]
        # Hash complete windows, preserving duplicate runs and draw order.
        actual = np.ascontiguousarray(body.reshape(-1, d.LENGTH))
        assert c.digest(actual.tobytes()) == restored_window_hash(
            tape, positions, n, schedule
        )
        restored[name] = len(actual)
        offset += n
    counts = {abc.SYMBOLS[i - 1]: int(count[i]) for i in np.flatnonzero(count)}
    pairs = {}
    for k in abc.HELD:
        x, y = abc.part(k)
        pairs[k] = dict(
            base=sum(n for z, n in counts.items() if abc.part(z)[0] == x),
            accent=sum(n for z, n in counts.items() if abc.part(z)[1] == y),
        )
        assert min(pairs[k].values()) > 0 and k not in counts
    return dict(
        letters=counts,
        recombinable=pairs,
        restored=restored,
        fonts=np.bincount(faces.ravel()).tolist(),
        total=int(count.sum()),
    )


def restored_window_hash(tape, positions, n, rng):
    # Replay each consumed RNG block from the ordered .conllu starts.
    h = sha256()
    remaining = n * d.STEPS
    while remaining:
        sample = rng.permutation(positions)[:remaining]
        h.update(np.ascontiguousarray(tape[sample[:, None] + np.arange(d.LENGTH)]))
        remaining -= len(sample)
    return h.hexdigest()


def load(doc):
    return np.fromfile(s.file(doc, d.COURSE), dtype="<u2").reshape(
        d.STEPS, d.BATCH, d.LENGTH + 1
    )


def main(pin):
    t, b = s.begin("batches", *sources(pin))
    doc = s.read("population", pin)
    assert doc["qualified"]
    table, counts = d.plan(doc)
    summary = verify(doc, table)
    tray = d.Tray.make("cpu")
    assert (
        tray.sha == "a625ee69f4071aee2e432ac6edbeb2f4ce2a53f829d0ac453d09e03d546c5245"
    )
    ids = torch.from_numpy(table[0].astype("i8"))
    x = tray.draw(ids, 1)
    assert x.shape == (d.BATCH, d.HEIGHT, d.WIDTH) and torch.equal(x, tray.draw(ids, 1))
    assert not torch.equal(x, tray.draw(ids, 2)) and x.amax((1, 2)).min() > 100
    files = {d.COURSE: c.install(s.W / d.COURSE, lambda f: f.write(table.tobytes()))}
    assert np.array_equal(table, load(dict(files=files)))
    print(
        "pools",
        summary["restored"],
        "samples",
        summary["total"],
        "withheld",
        summary["recombinable"],
        flush=True,
    )
    s.finish(
        "batches",
        t,
        b,
        files=files,
        population=pin,
        shape=list(table.shape),
        counts=counts,
        **summary,
        atlas=tray.sha,
        first_cpu=c.digest(x.numpy().tobytes()),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
