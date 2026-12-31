"""Reconstruct all reported decisions and emitted streams before joining grades."""

from collections import Counter
from zipfile import ZipFile
import sys
from equisymbol import number_places as g
from research.answer_address import seal as previous
from . import emit, study as s


def main(pin):
    tick, b = s.begin("freeze", *emit.dependencies(), s.path("read"))
    d = s.read("read", pin)
    for k in d["files"]:
        s.file(d, k)
    course = s.read("course", d["course"])
    assert d["verified"] and course["verified"]
    observed = Counter()
    labels = {k: Counter() for k in s.ALL}
    with ZipFile(s.file(d, emit.INK)) as bank:
        assert bank.testzip() is None
        assert len(set(bank.namelist())) == len(bank.namelist()) == d["stored"]
        images = previous.old.Pictures(bank)
        for row, (meta, p, q) in zip(
            s.rows(d, emit.LOG), emit.cases(course), strict=True
        ):
            assert all(row[k] == v for k, v in meta.items())
            observed[row["corpus"]] += 1
            models = s.ALL if row["corpus"] == "switch" else s.ARMS
            if row.get("error") is not None:
                assert "parts" not in row and row["error"] in ("typeface", "camera")
                for k in models:
                    labels[k]["failed"] += 1
                continue
            assert p is not None and q is not None
            assert len(row["points"]) <= 80 and set(row["parts"]) == set(models)
            text = p if isinstance(p, str) else None
            if text is not None:
                assert len(text) == row["length"]
                assert row["points"] == [
                    [x.start, x.stop, x.value]
                    for x in list(g.scan(g.spelling(text)))[:80]
                ]
            for k in models:
                name = previous.check(row["parts"][k], row, images, d["cuts"], text)
                labels[k][name] += 1
        assert len(images.known) > 0
    n = course["details"]["rows"]
    assert observed["drop"] == 383 and observed["en"] + observed["zh"] == 504
    assert observed["report"] == 42 and observed["switch"] == 3 * n
    assert (
        sum(observed.values()) == d["views"]
        and sum(sum(a.values()) for a in labels.values()) == d["outputs"]
    )
    s.finish(
        "freeze",
        tick,
        b,
        read=pin,
        course=d["course"],
        files=d["files"],
        weights=d["weights"],
        outputs=d["outputs"],
        observations=dict(observed),
        counts=labels,
        carriers=len(images.known),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
