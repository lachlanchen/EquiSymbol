"""Verify every issued crop, score, decision and participant before grading."""

from __future__ import annotations

from collections import Counter
import sys
from zipfile import ZipFile
import numpy as np
from research.bilingual_evidence import (
    edition,
    source,
    frame,
    seal as original,
    study as est,
)
from . import emit, study as s
from .study import c


def groups(ids):
    row, col = np.divmod(ids.astype(np.int64), 80)
    return (row // 5) * 16 + (col // 5)


def audit(turn, d, photo, answer, logits, t):
    assert set(emit.ARMS) == set(answer["arms"]) and np.isfinite(logits).all()
    for k in ("sites", "arrays", "donor"):
        assert answer[k] == turn[k]
    assert answer["fields"] == c.digest(logits.tobytes())
    assert answer["cue"] == [turn["cue"][k]["sha"] for k in ("question", "foreign_q")]
    assert len(answer["features"]) == 8
    seen = {}
    ids = d["ids"]
    cells = groups(ids)
    for k in answer["replayed_changes"]:
        t["changed_" + k] += 1
    t["nonempty_groups"] += int(np.unique(cells).size)
    for name in emit.ARMS:
        rec = answer["arms"][name]
        correct = "foreign_q" if name == "exchanged" else "question"
        z = d["blank"].astype(np.float64) + d[correct]
        if name != "eye":
            z += logits[emit.LEARNED.index(name)][cells]
        j = int(np.flatnonzero(z == z.max())[0])
        assert j == rec["choice"] and rec["site"] == int(ids[j])
        assert d["boxes"][j].tolist() == rec["box"]
        original.verify_crop(photo, rec, seen)
        t["rounding"] += int(rec["rounded_tie"])
    old = turn["arms"]["question"]
    new = answer["arms"]["eye"]
    t["control_indices"] += int(old["choice"] == new["choice"])
    t["control_pixels"] += int(
        old["glyph"] == new["glyph"] and old["box"] == new["box"]
    )
    return len(seen)


def main(pin):
    t = s.begin("seal")
    meta, h = s.read("emit", pin)
    assert (
        meta["no_test_reference"]
        and meta["questions"] == est.N
        and meta["arms"] == list(emit.ARMS)
    )
    _, rows, dense, extra = emit.restored(meta["fit"], meta["previous"])
    assert extra.items() <= h.items()
    file = c.check(emit.FIELDS, meta["fields"])
    z = np.memmap(file, dtype="<f4", mode="r", shape=(len(rows), *emit.LAYOUT))
    returns = c.consume(emit.RESULT, meta["issued"])
    sites = count = distinct = 0
    verified = Counter()
    names = set()
    with ZipFile(edition.original("test.zip")) as photos, ZipFile(
        c.check(emit.CHANGES, meta["changes"])
    ) as amendments:
        for (row, item, raw), answer, logits in zip(
            emit.batches(rows, dense), returns, z, strict=True
        ):
            frame.aligned(row, answer)
            assert row["language"] == answer["language"]
            d = emit.amend(answer, raw, amendments)
            distinct += audit(
                item, d, np.asarray(source.photo(photos, row)), answer, logits, verified
            )
            names.update(f"{row['ordinal']}/{k}" for k in answer["replayed_changes"])
            count += 1
            sites += len(d["ids"])
            if count % 500 == 0:
                print(count, sites, flush=True)
        assert sorted(names) == sorted(amendments.namelist())
    assert count == est.N and sites == meta["sites"]
    if verified["control_indices"] != count or verified["control_pixels"] != count:
        raise ArithmeticError(f"Optical control did not reproduce {verified!r}")
    bound = h | s.bind(s.R / "seal.py", est.R / "seal.py")
    s.publish(
        "seal",
        t,
        bound,
        emission=pin,
        fit=meta["fit"],
        previous=meta["previous"],
        issued=meta["issued"],
        fields=meta["fields"],
        changes=meta["changes"],
        questions=count,
        sites=sites,
        checks=dict(verified),
        activations=sites * len(emit.LEARNED),
        comparisons=count * len(emit.ARMS),
        distinct_within_question=distinct,
        verified=True,
        no_test_reference=True,
    )


def close(pin):
    meta, h = s.read("seal", pin)
    assert meta["verified"] and meta["no_test_reference"] and meta["questions"] == est.N
    c.check(emit.FIELDS, meta["fields"])
    c.check(emit.CHANGES, meta["changes"])
    rows = list(c.consume(emit.RESULT, meta["issued"]))
    assert len(rows) == est.N
    return meta, h, rows


if __name__ == "__main__":
    main(*sys.argv[1:])
