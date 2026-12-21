"""Independent tests for the integer bootstrap and an address collision."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from PIL import Image
from research.ink_in_context import independent as v, compare, grade


def test_byte_equality_elsewhere_is_not_a_hit():
    paper = np.zeros((32, 104), dtype=np.uint8)
    mark = np.arange(1, 101, dtype=np.uint8).reshape(10, 10)
    for x in [10, 60]:
        paper[2:12, x : x + 10] = mark
    a = [10, 2, 20, 12]
    b = [60, 2, 70, 12]
    g = dict(rect=a, key=v.code(mark))
    buf = BytesIO()
    Image.fromarray(255 - mark).save(buf, format="PNG")
    payload = buf.getvalue()
    p = sha256(payload).hexdigest()
    with ZipFile(BytesIO(), "w") as z:
        z.writestr(p + ".png", payload)
        assert v.addresses([g], [a, b], [{"png": p}] * 2, paper, z) == [0, -1]


def test_integer_percentiles_match_cluster_mean():
    rng = np.random.default_rng(84)
    rows = []
    repeats = []
    cases = {}
    for i in range(27):
        cases[i] = []
        for style in ("sans", "serif"):
            mask = dict(
                available=True,
                desired=4,
                exact=4,
                full=True,
                same_centers=False,
                same_pixels=False,
                unchanged=False,
                plain_count=0,
                known=2,
                proposed=[2, 2],
            )
            record = {s: int(rng.random() > 0.6) for s in (*v.A, *v.NAMES)}
            decl = {}
            for name in v.A:
                item = {k: 0 for k in grade.MEASURES}
                item["all"] = bool(record[name])
                item["reverse"] = not item["all"] and rng.random() > 0.5
                item["individual"] = 4 * int(item["all"])
                record[name + "-reverse"] = int(item["reverse"])
                decl[name] = item
            cases[i].append(record)
            rows.append(dict(i=len(rows), style=style, key=i, arms=decl, **mask))
            hits = {
                k: [record[k + "-" + str(j)] for j in range(1200408, 1200413)]
                for k in v.S
            }
            repeats.append(
                dict(
                    i=i,
                    source="two",
                    style=style,
                    key=i,
                    hits=hits,
                    correct={k: [4 * t for t in data] for k, data in hits.items()},
                )
            )
    first = grade.summarize(rows, ("two", "en"))
    second = compare.summarize(repeats)
    total, err = v.check_stats(first, second, cases)
    assert total == 25 and err < 1.0e-14
