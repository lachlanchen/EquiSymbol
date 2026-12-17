"""Compile unlabelled endpoint links from the existing per-pixel identities."""

from time import perf_counter
from pathlib import Path
import os
import numpy as np
from equisymbol.glyph_links import ends, EDGES, SCALES
from research.drawing_order import sources as s
from research.stream_legend import write, sha
from research.glyph_law.inputs import bounds, receipt


PUBLIC = s.PUBLIC.parent / "glyph-links"
HOME = s.HOME.parent / "glyph-links"
CODE = Path("research/glyph_links")
RULE = "c7dc8aedc80a02016d9129f1e51ea3425ab2fe486567d8f040962965b1c57bd4"
DATA = "fd098f4e86d21bf47c92502d36f82f629f5f30bbcde28c386aed9eefb8612479"
EARLIER = "c7c96c3c3f2fda33cec7d3342c9334976cd2b5d3a17247862e46fb4050d13371"
INDEX = HOME / "ends.npy"
OUT = PUBLIC / "training.json"


def binding():
    prior = s.verify(DATA)
    s.check.check(s.PUBLIC / "decision.json", EARLIER)
    s.check.check(PUBLIC / "protocol.md", RULE)
    s.d.verify(s.fit.TRAIN)
    return dict(
        rule=RULE,
        previous=EARLIER,
        inputs=DATA,
        source=prior["bindings"],
        course=s.fit.TRAIN,
        code={
            str(path): sha(path)
            for path in (
                CODE / "__init__.py",
                CODE / "sources.py",
                "equisymbol/glyph_links.py",
                "equisymbol/strip_writer.py",
                "equisymbol/glyph_composition.py",
                "research/drawing_order/sources.py",
            )
        },
    )


def recount(x):
    """Independent raw tuple dictionary. Coordinates are exclusive to a single request."""
    check = np.full((len(x), EDGES), -1, dtype=np.int16)
    for j, k in enumerate(SCALES):
        runs = {}
        for a in range(len(x) - k + 1):
            runs.setdefault(x[a : a + k].tobytes(), []).append(a + k - 1)
        for seen in runs.values():
            for pos in seen[1:]:
                check[pos, 2 * j] = seen[0]
            for pos in seen[:-1]:
                check[pos, 2 * j + 1] = seen[-1]
    return check


def prepare():
    root = bounds(8, False)
    start = perf_counter()
    if INDEX.exists() or OUT.exists():
        raise FileExistsError("Preserve the first release")
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    links = binding()
    rows = s.m.Course().records
    source = np.memmap(s.d.DATA / "source.bin", dtype="<i4", mode="r")
    index = np.lib.format.open_memmap(INDEX, mode="w+", dtype="<i2", shape=(len(source), EDGES))
    n = 0
    gaps = 0
    counts = np.zeros(EDGES, dtype=np.int64)
    sample = set(np.linspace(0, len(rows) - 1, 768, dtype=int))
    sample.add(int(rows[:, 3].argmax()))
    for i, (a, _, _, width, *_) in enumerate(rows):
        assert a == n
        x = source[a : a + width]
        e = ends(x)
        if i in sample:
            assert np.array_equal(e, recount(x))
        counts += (e >= 0).sum(axis=0)
        gaps += int(np.all(e < 0, axis=1).sum())
        index[a : a + width] = e
        n += width
    assert n == len(source) == 59966875
    index.flush()
    del index
    key = sha(INDEX)
    cost = receipt(root, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            bindings=links,
            scales=list(SCALES),
            edges=counts.tolist(),
            unique_marks=gaps,
            recount=len(sample),
            records=int(len(rows)),
            marks=int(n),
            bytes=INDEX.stat().st_size,
            endpoints=key,
            cost=cost,
        ),
    )
    print("prepared", counts, gaps, sha(OUT), flush=True)


def verify(pin):
    doc = s.check.read(OUT, pin)
    assert doc["bindings"] == binding() and doc["marks"] == 59966875 and doc["scales"] == list(SCALES)
    s.check.check(INDEX, doc["endpoints"])
    return doc


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
