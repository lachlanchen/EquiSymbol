"""Rebuild each posterior, witness, output and threshold decision."""

from collections import Counter
from zipfile import ZipFile
import sys
from research.answer_address import seal as previous
from equisymbol import number_places as g
from . import emit, study as s


def main(pin):
    tick, b = s.begin(
        "freeze",
        s.path("panel"),
        s.path("read"),
        previous.s.R / "seal.py",
        previous.calc.R / "seal.py",
    )
    d = s.read("read", pin)
    panel = s.read("panel", d["panel"])
    assert d["verified"] and panel["verified"]
    counts = Counter()
    actions = {k: Counter() for k in s.ALL}
    with ZipFile(s.file(d, emit.emit.INK)) as bank:
        assert bank.testzip() is None
        assert len(set(bank.namelist())) == len(bank.namelist()) == d["images"]
        images = previous.old.Pictures(bank)
        for row, (meta, p, q) in zip(
            s.rows(d, emit.emit.LOG), emit.sources(panel), strict=True
        ):
            assert all(row[k] == v for k, v in meta.items())
            counts[row["corpus"] + "_" + row["view"]] += 1
            if row.get("error") is not None:
                assert "parts" not in row and row["error"] in ("typeface", "camera")
                for k in s.ALL:
                    actions[k]["failed"] += 1
                continue
            assert p is not None and q is not None and set(row["parts"]) == set(s.ALL)
            text = p if isinstance(p, str) else None
            if text is not None:
                assert row["points"] == [
                    [v.start, v.stop, v.value]
                    for v in list(g.scan(g.spelling(text)))[:80]
                ]
            for k in s.ALL:
                actions[k][
                    previous.check(row["parts"][k], row, images, d["cuts"], text)
                ] += 1
    assert sum(counts.values()) == d["views"]
    n = panel["coverage"]["transfer"]
    assert counts["math_typed"] == counts["math_pictured"] == n["retained"]
    assert counts["math_moved"] == (n["retained"] if n["patterns"] > 1 else 0)
    assert (
        counts["switch_typed"]
        == counts["switch_pictured"]
        == 2 * panel["coverage"]["switch"]["selected"]
    )
    s.finish(
        "freeze",
        tick,
        b,
        verified=True,
        read=pin,
        files=d["files"],
        outputs=d["outputs"],
        previous=d["previous"],
        panel=d["panel"],
        packets=len(images.known),
        counts=counts,
        actions=actions,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
