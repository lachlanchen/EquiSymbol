"""Create the gray training planes without copying source archives."""

from collections import Counter
import sys
import cv2

from . import study as s, contract as l, coverage, targets
from .study import c


def main(coverage_pin):
    assert coverage_pin == l.CENSUS
    t, b = s.begin("prepare", s.R / "prepare.py", *l.bindings())
    doc = s.read("reserve", l.SPLIT)
    cv2.setNumThreads(1)
    rows = []
    count = Counter()

    def draw(f):
        for meta, x in coverage.targets(doc, l.SPLIT, image=True):
            data = x.pop("image")["bytes"]
            assert c.digest(data) == meta["source"]
            frame = s.photo(data)
            assert s.rgb(frame) == meta["picture"]
            gray = l.api.receipts.grey(frame)
            assert tuple(gray.shape) == (1, 1, *s.cord.SHAPE)
            f.write(gray.numpy().tobytes())
            row = targets.view(x, *frame.size)
            count["words"] += len(row["candidates"])
            count["useful"] += bool(row["answers"])
            count["unique"] += row["exact_box"] is not None
            count["multiple"] += len(row["answers"]) > 1
            rows.append(dict(row, ordinal=meta["ordinal"], source=meta["source"]))
            if len(rows) % 64 == 0:
                print(len(rows), flush=True)

    image = c.install(l.DARK, draw)
    assert (
        len(rows) == doc["counts"]["learn"]["planes"]
        and l.DARK.stat().st_size == len(rows) * 1536 * 1024
    )
    data = c.rows(l.TARGET, rows)
    assert list(c.consume(l.TARGET, data)) == rows
    s.finish(
        "prepare",
        t,
        b,
        split=l.SPLIT,
        rows=len(rows),
        stats=dict(count),
        images=image,
        labels=data,
        coverage=coverage_pin,
        admit=count["useful"] >= 300,
    )
    print(dict(count))


if __name__ == "__main__":
    main(*sys.argv[1:])
