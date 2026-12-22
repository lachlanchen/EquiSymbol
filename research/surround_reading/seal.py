"""Reopen every image, response, training checksum and score before grading."""

from collections import Counter
from zipfile import ZipFile
import sys

import numpy as np
from radial.stream_folio import Glyph
from equisymbol.visual_dialogue import reading, binding_eyes as v, ink
from research.word_binding import seal as before, source
from . import emit, study as s
from .study import c, base


def check(pin):
    record, b = s.read("emit", pin)
    assert set(record["files"]) == set(emit.FILES)
    assert tuple(record["order"]) == emit.LABELS
    fit, more = s.read("fit", record["fit"])
    for i in s.SEEDS:
        for k in s.model.ARMS:
            key = f"{i}/{k}"
            expected = fit["fits"][str(i)][k]["sha"]
            c.check(s.selector(i, k), expected)
            assert record["weights"][key] == expected
    assert len(record["weights"]) == 18
    for name, h in record["files"].items():
        c.check(s.W / name, h)
    return record, b | more


def entries(record):
    return c.consume(s.W / emit.OUTPUT, record["files"][emit.OUTPUT])


def predecessor():
    info, b = base.read("recount", s.SCORED)
    assert info["passed"] and info["rows"] == 1584
    meta, p = base.read("result", info["result"])
    archived, m = base.read("seal", meta["seal"])
    assert archived["passed"]
    r, f = before.opened(archived["emit"])
    return before.records(r), b | p | m | f


def validate(item, old, rows, src, photo, fd, z, seen):
    for k in ("ordinal", "id", "rgb", "size"):
        assert item[k] == src[k] == old[k]
    assert item["queries"] == old["queries"]
    for label, i in (("intact", src["ordinal"]), ("exchanged", src["donor"])):
        image = source.picture(rows[i])
        _, boxes, n = v.windows(image)
        assert item["queries"][label] == dict(
            id=rows[i]["id"], picture=ink.visual_hash(image), boxes=boxes, count=n
        )
    n = len(item["boxes"])
    assert 1 <= n <= 96 and set(item["arms"]) == set(emit.LABELS)
    blocks = np.asarray(item["boxes"], dtype=np.int64)
    assert blocks.shape == (n, 4) and (blocks[:, :2] < blocks[:, 2:]).all()
    assert (blocks[:, :2] >= 0).all() and (blocks[:, 2:] <= photo.size).all()
    codes = np.asarray(item["paths"])
    assert codes.shape == (n, 16) and (codes >= 0).all() and (codes <= 37).all()
    confidence = np.asarray(item["confidence"])
    assert (
        confidence.shape == (n,) and (confidence >= 0).all() and (confidence <= 1).all()
    )
    assert (np.diff(confidence) <= 0).all()
    stats = Counter(
        questions=1,
        proposals=n,
        old_candidates=int(old["boxes"] == item["boxes"]),
        old_spelling_paths=int(old["paths"] == item["paths"]),
        old_confidence=int(old["confidence"] == item["confidence"]),
    )
    scores = before.values(fd, item["scores"], len(emit.LABELS), n)
    local = {}
    for j, name in enumerate(emit.LABELS):
        a = item["arms"][name]
        choice = int(scores[j].argmax())
        assert (
            choice == a["index"]
            and a["box"] == item["boxes"][choice]
            and a["spell"] == codes[choice].tolist()
        )
        assert (a["reading"], a["stop"]) == v.reading(a["spell"])
        key = a["packet"]
        if choice not in local:
            local[choice] = Glyph.from_image(photo.crop(a["box"]))
        crop = local[choice]
        if key not in seen:
            blob = z.read(key + ".eqg")
            assert c.digest(blob) == key
            decoded = reading.opaque(blob)
            assert len(decoded.cells) == 1 and np.array_equal(
                decoded.cells[0].pixels(), crop.pixels()
            )
            seen[key] = decoded.cells[0].digest
        assert seen[key] == a["glyph"] == crop.digest
        stats.update(decisions=1, ties=int((scores[j] == scores[j, choice]).sum() > 1))
    return stats


def main(pin):
    t = s.start("seal", False)
    r, b = check(pin)
    prior, p = predecessor()
    b |= p | s.bind(s.R / "seal.py", base.R / "seal.py")
    rows = base.inputs()
    total = Counter()
    seen = {}
    with ZipFile(base.pages.IMAGES) as photos, ZipFile(s.W / emit.PIXELS) as z, (
        s.W / emit.VALUES
    ).open("rb") as fd:
        for item, old, src in zip(entries(r), prior, rows, strict=True):
            photo = base.pages.member(photos, src)
            total.update(validate(item, old, rows, src, photo, fd, z, seen))
        assert not fd.read(1)
        assert sorted(z.namelist()) == sorted(k + ".eqg" for k in seen)
    total["packets"] = len(seen)
    for key, count in r["counts"].items():
        assert total[key] == count
    assert total["questions"] == 1584 and total["decisions"] == 42768
    print(dict(total), flush=True)
    s.publish(
        "seal",
        t,
        b,
        emit=pin,
        fit=r["fit"],
        passed=True,
        counts=dict(total),
        previous=s.SCORED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
