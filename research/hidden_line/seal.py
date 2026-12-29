"""Require a closed four-way roster and every original pixel witness before scoring."""

import math
import sys
from collections import Counter
from zipfile import ZipFile
from equisymbol.visual_dialogue import ink
from research.amount_reader import seal as broad
from research.detector_transfer import seal as known
from . import study as t
from .study import old, prev, c


def opened(pin):
    seal = t.read("seal", pin)
    body = t.read("write", seal["write"])
    c.verify(body["bindings"])
    assert seal["complete"] and body["files"] == seal["files"]
    assert body["count"] == seal["count"] == 200
    assert all(seal["checks"][k]["fields"] == 1000 for k in t.READ)
    t.file(body, t.PACKETS)
    return list(c.consume(t.W / t.MARKS, body["files"][t.MARKS]))


def main(pin):
    tick, b = t.begin(
        "seal", t.path("write"), t.R / "seal.py", prev.R / "seal.py", old.R / "seal.py"
    )
    outputs = t.read("write", pin)
    assert outputs["count"] == 200 and outputs["source"] == prev.SOURCE
    _, h, groups, originals = known.load(t.BASE)
    items = list(c.consume(t.W / t.MARKS, outputs["files"][t.MARKS]))
    assert len(items) == len(originals) == 200
    seen = set()
    checks = {k: Counter() for k in t.READ}
    i = 0
    with ZipFile(t.file(outputs, t.PACKETS)) as store:
        for split in old.FOLDS:
            for row, photo in zip(groups[split], old.pixels(split), strict=True):
                r = items[i]
                reference = originals[i]["arms"]["outside"]
                assert all(r[k] == val == originals[i][k] for k, val in row.items())
                assert row["source"] == c.digest(photo)
                assert tuple(r["order"]) == known.e.prior.occasion(i, t.READ)
                assert set(r["arms"]) == set(t.READ)
                page = ink.photo(photo)
                assert ink.visual_hash(page) == row["rgb"]
                for k, arm in r["arms"].items():
                    assert arm["rgb"] == row["rgb"] and math.isfinite(arm["seconds"])
                    assert 0 < arm["decode_s"] < arm["seconds"]
                    assert (
                        arm["paths"] == reference["paths"]
                        and arm["boxes"] == reference["boxes"]
                    )
                    checks[k].update(
                        broad.compact(store, seen, "independent", arm, page)
                    )
                    assert len(arm["paths"]) == 24 and all(
                        len(p) == 40 for p in arm["paths"]
                    )
                    for f, v in zip(arm["fields"], arm["scores"], strict=True):
                        assert f["site"] == v.index(max(v))
                outside = r["arms"]["outside"]
                assert set(outside) == set(reference)
                assert all(
                    outside[k] == val
                    for k, val in reference.items()
                    if k not in ("seconds", "decode_s")
                )
                i += 1
        assert len(store.namelist()) == len(seen) == outputs["members"]
        assert set(store.namelist()) == {h + ".eqg" for h in seen}
    assert all(q["fields"] == 1000 for q in checks.values()) and i == 200
    t.publish(
        "seal",
        tick,
        b | h | outputs["bindings"],
        [t.MARKS, t.PACKETS],
        write=pin,
        count=i,
        complete=True,
        checks=checks,
        outside_identical=i,
        trace_agreement=i * len(t.READ) * 24,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
