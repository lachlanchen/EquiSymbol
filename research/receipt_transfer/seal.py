"""Check image, position, raw emission, role, mark and carrier before grading."""

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np

from research.amount_reader import seal as witness
from equisymbol.visual_dialogue import reading
from . import study as s, contract as l, emit
from .contract import api
from .study import c


def transcribe(events, alphabet):
    if len(events) != 40 or any(
        isinstance(i, bool) or not isinstance(i, int) or i < 0 or i > len(alphabet)
        for i in events
    ):
        raise ValueError("Malformed visual events")
    return "".join(
        alphabet[i - 1] for i, j in zip(events, [0] + events[:-1]) if i and i != j
    )


def validate(record, alphabet, page, z, seen):
    logits = np.array(record["scores"], float)
    assert logits.shape == (5, 25) and np.isfinite(logits).all()
    assigned = logits.argmax(axis=1).tolist()
    boxes = record["boxes"]
    codes = record["paths"]
    assert (
        len(boxes) == len(codes) == 24 and record["seconds"] >= record["decode_s"] > 0
    )
    for x, y, r, d in boxes:
        assert 0 <= x <= r <= page.width and 0 <= y <= d <= page.height
    names = [transcribe(v, alphabet) for v in codes]
    packets = record["packets"]
    used = set()
    stats = Counter(pages=1, paths=len(names))
    table = reading.lexicon().alphabet.spelling
    for name, j, f in zip(api.m.NAMES, assigned, record["fields"], strict=True):
        assert (f["name"], f["site"]) == (name, j)
        value = names[j - 1] if j else "?"
        assert f["value"] == (value or None)
        if value:
            assert f["answer"] == name + ".eqg"
            used.add(f["answer"])
            marks = witness.get(z, seen, packets[f["answer"]])
            assert marks == table.render(value.encode()).strip_labels()
            stats["answers"] += 1
        else:
            assert f["answer"] is None
        supported = False
        if j:
            a, b, r, d = boxes[j - 1]
            if r > a and d > b:
                assert f["witness"] == name + "-source.eqg"
                used.add(f["witness"])
                native = witness.get(z, seen, packets[f["witness"]])
                assert len(native) == 1
                pix = native.cells[0].original()
                expected = page.crop((a, b, r, d)).convert("RGBA")
                assert (
                    pix.mode == expected.mode
                    and pix.size == expected.size
                    and pix.tobytes() == expected.tobytes()
                )
                supported = True
                stats["witnesses"] += 1
        if not supported:
            assert f["witness"] is None
        status = (
            "absent" if not j else ("complete" if supported and value else "incomplete")
        )
        assert f["status"] == status
        stats[status] += 1
    assert used == set(packets)
    return stats


def opened(h):
    doc = l.read("emit", h)
    assert (
        doc["n"] == 347
        and doc["weights"]
        == emit.weights(doc["prepare"], doc["preflight"], doc["states"])[0]
    )
    a = c.check(emit.PACK, doc["packets"])
    p = c.check(emit.LEDGER, doc["records"])
    return doc, a, p


def closed(h):
    doc = l.read("seal", h)
    assert doc["verified"] and doc["n"] == 347
    d, a, p = opened(doc["emit"])
    assert (d["packets"], d["records"]) == (doc["packets"], doc["records"])
    data = list(c.consume(p, d["records"]))
    assert len(data) == doc["n"]
    return d, data


def main(h):
    t, b = s.begin(
        "seal",
        s.R / "seal.py",
        s.R / "emit.py",
        s.path("emit"),
        s.cord.R / "seal.py",
        *l.bindings(),
    )
    doc, a, p = opened(h)
    seen = set()
    stats = {k: Counter() for k in emit.SYSTEMS}
    total = Counter()
    with ZipFile(a) as z:
        for i, ((meta, raw), data) in enumerate(
            zip(emit.inputs(), c.consume(p, doc["records"]), strict=True)
        ):
            assert all(data[k] == v for k, v in meta.items()) and set(
                data["arms"]
            ) == set(emit.SYSTEMS)
            assert tuple(data["order"]) == emit.writer.occasion(i, emit.SYSTEMS)
            page = s.photo(raw)
            assert (
                list(page.size) == meta["size"]
                and c.digest(raw) == meta["source"]
                and s.rgb(page) == meta["rgb"]
            )
            for method, d in data["arms"].items():
                assert d["rgb"] == meta["rgb"]
                stats[method].update(
                    validate(
                        d,
                        api.m.ALPHABET if method == "outside" else api.ALPHABET,
                        page,
                        z,
                        seen,
                    )
                )
            total[meta["split"]] += 1
        assert len(z.namelist()) == len(seen) == doc["members"]
        assert set(z.namelist()) == {k + ".eqg" for k in seen}
    assert [total[k] for k in emit.FOLDS] == [100, 100, 147] and sum(
        total.values()
    ) == 347
    for v in stats.values():
        assert (
            v["pages"] == 347
            and sum(v[k] for k in ("absent", "incomplete", "complete")) == 347 * 5
        )
    print(stats)
    s.finish(
        "seal",
        t,
        b | c.pins([a, p]),
        emit=h,
        split=l.SPLIT,
        packets=doc["packets"],
        records=doc["records"],
        n=doc["n"],
        members=len(seen),
        details=stats,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
