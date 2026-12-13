"""Compute local features from cell equality and estimated readings only."""

from __future__ import annotations

import sys
from time import perf_counter

import numpy as np

from radial.stream_pointer_vision import AUX, local, spell
from research import observe_stream_pointer as lens
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

FILE = lens.data.HERE / "local.u8"
OUT = lens.data.OUT / "structure.json"
MODULE = "research/pointer_structure.py"


def checked(pin):
    if not pin or sha(OUT) != pin:
        raise ValueError("Unrecognized feature file")
    r = read(OUT)
    assert sha(MODULE) == r["script"] and sha(FILE) == r["projection"]
    return r


def main(source):
    begin = perf_counter()
    cg = cpu()
    if FILE.exists() or OUT.exists():
        raise ValueError("Projection already recorded")
    s = lens.validate(source)
    idx, keys = lens.data.rows()
    bank, reading, names = lens.load()
    totals = np.zeros(AUX, dtype=np.uint64)
    count = 0
    glyphs = 0
    with FILE.open("xb") as f:
        for i, row in enumerate(idx):
            n = int(row["question"])
            m = n + int(row["page"])
            assert int(row["keys"]) == count
            span = slice(count, count + m)
            mark = keys[span]
            guess = reading[span]
            x = local(mark, guess, spell(names, guess), n)
            assert x.shape == (m, AUX)
            totals += x.sum(axis=0)
            glyphs += int((x[n:, 28] > 0).sum())
            f.write(x.tobytes())
            count += m
            if (i + 1) % 8192 == 0:
                print(i + 1, count, round(perf_counter() - begin, 2), flush=True)
    assert count == len(keys) == len(reading) == s["observations"] and FILE.stat().st_size == count * AUX
    result = dict(
        script=sha(MODULE),
        sensor=source,
        projection=sha(FILE),
        cells=count,
        channels=AUX,
        channel_sums=totals.tolist(),
        page_glyph_also_asked=glyphs,
        cost=receipt(cg, begin),
    )
    write(OUT, result)
    print(sha(OUT), result["cost"], count, glyphs, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
