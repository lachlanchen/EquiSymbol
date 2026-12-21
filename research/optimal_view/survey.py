"""Count training phrases for which no allowed fixed crop can hold the full wording."""

from collections import Counter
from pathlib import Path
from research.reading_field import material, study as d
from research.reading_field.study import c

EARLIER = "bd02db10784ed6f24de06d8c7e02dd56f234758f884402aff7dd62785b7c2c72"
OUT = c.BASE / "optimal-view"
HERE = Path("research/optimal_view")


def full(size, hw, rectangles):
    w, h = size
    ny, nx = hw
    x0 = min(t[0] for t in rectangles)
    x1 = max(t[2] for t in rectangles)
    y0 = min(t[1] for t in rectangles)
    y1 = max(t[3] for t in rectangles)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Bad training coordinates")

    def fits(lo, r, a, n):
        k = (n + 3) // 4
        return any(
            i * a // n <= lo and ((i + k) * a + n - 1) // n >= r
            for i in range(n + 1 - k)
        )

    return fits(x0, x1, w, nx), fits(y0, y1, h, ny)


def run():
    stamp = c.start()
    receipt = d.read("observations-2b", EARLIER)
    rows = material.roster(receipt["data"], "train")
    dims = c.consume(d.HOME / "observations-2b.jsonl.gz", receipt["ledger"])
    train = {x["id"]: x for x in rows}
    counts = Counter()
    docs = set()
    for v in dims:
        item = train.pop(v["id"])
        assert (item["encoded"], item["size"]) == (v["encoded"], v["size"])
        boxes = item["boxes"]
        x, y = full(v["size"], v["hw"], boxes)
        counts["pages"] += 1
        counts["words"] += len(boxes)
        counts["complete"] += int(x and y)
        if not (x and y):
            counts["too_wide"] += int(not x)
            counts["too_tall"] += int(not y)
            counts["neither_axis_fits"] += int(not x and not y)
            counts["misses"] += 1
            counts["several_words"] += int(len(boxes) > 1)
            docs.add(item["document"])
    assert counts["pages"] == d.TRAIN_COUNT == len(rows) and not train
    print(counts)
    print(
        c.save(
            OUT / "survey.json",
            dict(
                counts=counts,
                miss_documents=len(docs),
                train=receipt["data"],
                observations=EARLIER,
                cost=c.cost(stamp),
                bindings=c.pins(
                    [
                        HERE / "survey.py",
                        d.E / "observations-2b.json",
                        d.E / "material.json",
                        d.R / "material.py",
                        d.M / "reading_field.py",
                    ]
                ),
            ),
        )
    )


if __name__ == "__main__":
    run()
