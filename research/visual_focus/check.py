"""Re-open the private emissions before consulting the requested answer sequences."""

from collections import Counter
import sys
from zipfile import ZipFile
from radial.stream_folio import png
from equisymbol.visual_dialogue import fovea as f, shape_names, subject
from .replies import ledger, library, responses, c, v, ink
from . import replies as r


def spot(image, entry, z, seen, eye):
    where = f.Where(**entry["point"])
    if not (0 <= where.visible <= 1 and 0 <= where.weight <= 1.000001):
        raise ArithmeticError("Invalid point mass")
    if where.accepted:
        box, crop = f.extract(image, where.x, where.y)
        h = entry["file"]
        raw = z.read(h + ".png")
        assert raw == png(crop.original()) and c.digest(raw) == h
        seen.add(h)
        if eye is not None:
            read = eye.read(image, where.x, where.y)
            assert read == shape_names.Reading(**entry["match"])
        else:
            read = None
    else:
        assert "file" not in entry
        box, crop, read = None, None, None
    p = subject.Point(where, box, crop, read)
    assert p.record() == {k: v for k, v in entry.items() if k != "file"}
    return p


def verify_row(z, seen, book, abc, panel, item, row, count):
    assert row["rank"] == item["rank"] and row["panel"] == panel
    for j, (q, turn) in enumerate(zip(item["questions"], row["turns"], strict=True)):
        image = ledger.picture(q)
        assert turn["question"] == q["question"]
        loc = spot(image, turn["focus"], z, seen, abc)
        old = responses.replay(z, turn["generated"], seen)
        new = loc.title or old
        shared = new is old or (old.complete and new.text == old.text)
        assert turn["reused"] == shared and set(turn["arms"]) == set(r.ARMS)
        if shared:
            assert turn["arms"]["generated"] == turn["arms"]["point"]
        for name, title in zip(r.ARMS, (old, new), strict=True):
            table, status = library.read_page(book, title)
            rec = turn["arms"][name]
            assert status == rec["status"]
            if table is None:
                assert rec["answer"] is None and rec["input"] is None
            else:
                assert rec["input"] == ledger.summary(table)
                ledger.replay(z, seen, rec["answer"], table)
            count[name] += 1
        if panel == "fresh" and item["pool"] == "sign":
            _, changed, digest = r.localized(book, item, q, j)
            alt = turn["altered"]
            assert (
                alt["source"] == ink.visual_hash(changed) and alt["drawing"] == digest
            )
            spot(changed, alt["focus"], z, seen, None)
            count["altered"] += 1
        else:
            assert "altered" not in turn
        count[panel] += 1


def seal(pin):
    start = c.start()
    out, model = r.verified(pin)
    abc = r.alphabet.load(model["alphabet"])
    data = r.lists(model)
    seen = set()
    counts = Counter()
    sequence = c.consume(r.DEST / r.FILES[0], out["files"][r.FILES[0]])
    with v.library() as book, ZipFile(r.DEST / r.FILES[1]) as z:
        for panel, rows in data.items():
            for i, item in enumerate(rows):
                verify_row(z, seen, book, abc, panel, item, next(sequence), counts)
                if (i + 1) % 32 == 0:
                    print("checked", panel, i + 1, len(seen), flush=True)
        assert next(sequence, None) is None
        assert len(seen) == out["members"] == len(z.namelist())
    assert out["counts"] == {s: counts[s] for s in r.PANELS}
    assert counts["generated"] == counts["point"] == sum(out["counts"].values())
    record = dict(
        emit=pin,
        fit=out["fit"],
        bindings=out["bindings"],
        files=out["files"],
        counts=counts,
        members=len(seen),
        cost=c.cost(start),
    )
    print("sealed", c.save(r.SEAL, record), counts, record["cost"])


if __name__ == "__main__":
    seal(*sys.argv[1:])
