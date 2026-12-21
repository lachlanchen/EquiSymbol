"""Blind replay of every returned occurrence, prediction and visible stop."""

import math
from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.visual_dialogue import ink
from research.amount_reader import seal as broad
from . import emit as e, study as s
from .study import c, old


def load(pin):
    data, b = s.read("emit", pin)
    assert data["count"] == 200 and data["source"] == s.SOURCE
    inputs, h = old.groups("source", s.SOURCE)
    assert h.items() <= b.items()
    c.check(e.PACKETS, data["packets"])
    return data, b, inputs, list(c.consume(e.RECORDS, data["records"]))


def main(pin):
    t = s.begin("seal")
    data, b, groups, records = load(pin)
    b.update(s.bind(s.R / "seal.py", old.R / "seal.py"))
    seen = set()
    checks = {k: Counter() for k in s.PUBLIC_KEYS}
    j = 0
    with ZipFile(e.PACKETS) as z:
        for fold in old.FOLDS:
            for row, raw in zip(groups[fold], old.pixels(fold), strict=True):
                item = records[j]
                assert all(item[k] == v for k, v in row.items())
                assert row["source"] == c.digest(raw)
                assert tuple(item["order"]) == e.prior.occasion(j, s.PUBLIC_KEYS)
                assert set(item["arms"]) == set(s.PUBLIC_KEYS)
                # Reference decoder always composites, including an initially opaque page.
                page = ink.photo(raw)
                assert row["rgb"] == ink.visual_hash(page)
                for name, r in item["arms"].items():
                    assert (
                        row["rgb"] == r["rgb"]
                        and 0 < r["decode_s"] < r["seconds"]
                        and math.isfinite(r["seconds"])
                    )
                    values = broad.compact(z, seen, "independent", r, page)
                    checks[name].update(values)
                    assert np.argmax(r["scores"], axis=1).tolist() == [
                        f["site"] for f in r["fields"]
                    ]
                # The allocator and the pen never see each other's parameters.
                arms = item["arms"]
                for side in ("inside", "outside"):
                    other = "new_assign" if side == "outside" else "new_pen"
                    pen = "new_pen" if side == "outside" else "new_assign"
                    assert arms[side]["scores"] == arms[other]["scores"]
                    assert arms[side]["paths"] == arms[pen]["paths"]
                    for name in (side, other):
                        assert arms[name]["boxes"] == arms["outside"]["boxes"]
                j += 1
        assert len(z.namelist()) == len(seen) == data["members"]
        assert set(z.namelist()) == {h + ".eqg" for h in seen}
    assert (
        all(v["fields"] == 1000 for v in checks.values()) and j == len(records) == 200
    )
    s.publish(
        "seal",
        t,
        b,
        emit=pin,
        complete=True,
        records=data["records"],
        packets=data["packets"],
        members=len(seen),
        cases=j,
        checks=checks,
    )


def opened(pin):
    seal, b = s.read("seal", pin)
    release, h, groups, records = load(seal["emit"])
    assert h.items() <= b.items() and all(
        seal[k] == release[k] for k in ("records", "packets", "members")
    )
    assert seal["complete"] and seal["cases"] == len(records) == 200
    assert all(seal["checks"][k]["fields"] == len(records) * 5 for k in s.PUBLIC_KEYS)
    return b, groups, records


if __name__ == "__main__":
    main(*sys.argv[1:])
