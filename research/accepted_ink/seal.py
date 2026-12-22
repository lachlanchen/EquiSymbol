"""Verify every issued crop, score, decision and participant before grading."""

from __future__ import annotations

import math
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


def audit(turn, d, photo, answer, baseline, probe, logits):
    if set(emit.ARMS) != set(answer["arms"]):
        raise ValueError("Incomplete returns")
    for k in ("sites", "arrays", "donor"):
        assert answer[k] == turn[k]
    assert answer["fields"] == c.digest(logits.tobytes())
    assert answer["features"] == c.digest(emit.observed_inputs(turn, d).tobytes())
    assert np.isfinite(logits).all()
    seen = {}
    ids = d["ids"]
    err = 0.0
    for name in emit.ARMS:
        record = answer["arms"][name]
        if name in emit.LEARNED:
            field = logits[emit.LEARNED.index(name), ids]
            high = float(np.max(field))
            pick = int(np.flatnonzero(field == high)[0])
            # Compare the decision on raw log odds, including the exact tie at zero.
            assert high == record["logit"]
            keep = high > 0
            if name == "binary":
                p = 0.5 + 0.5 * math.tanh(high / 2)
            else:
                p = math.exp(min(0.0, high - math.log(2)))
            err = max(err, abs(p - record["forecast"]))
            assert record["offer"] == keep and 0 <= record["forecast"] <= 1
        else:
            base = baseline["question_top" if name == "peak" else "question"]
            pick = base["choice"]
            top = probe["peak_weight" if name == "peak" else "winner"]
            t = probe["total"]
            assert record["mass"] == top and record["total"] == t
            assert record["offer"] == (t - top < top) and record["forecast"] == top / t
            assert (base["box"], base["glyph"]) == (record["box"], record["glyph"])
        assert record["choice"] == pick and int(ids[pick]) == record["site"]
        assert d["boxes"][pick].tolist() == record["box"]
        original.verify_crop(photo, record, seen)
    if err > 1e-13:
        raise ArithmeticError("Inconsistent score")
    return len(seen), err


def main(pin):
    start = s.begin("seal")
    meta, h = s.read("emit", pin)
    assert (
        meta["no_test_reference"]
        and meta["questions"] == est.N
        and meta["arms"] == list(emit.ARMS)
    )
    _, rows, dense, issued, probes, extra = emit.restored(meta["fit"], meta["previous"])
    assert extra.items() <= h.items()
    file = c.check(emit.FIELDS, meta["fields"])
    z = np.memmap(
        file, dtype="<f4", mode="r", shape=(len(rows), len(emit.LEARNED), emit.m.SITES)
    )
    batch = emit.batches(rows, dense, issued, probes)
    returns = c.consume(emit.RESULT, meta["issued"])
    sites = count = distinct = 0
    err = 0.0
    with ZipFile(edition.original("test.zip")) as photos:
        for (r, item, d, base, p), answer, logits in zip(
            batch, returns, z, strict=True
        ):
            frame.aligned(r, answer)
            assert r["language"] == answer["language"]
            n, drift = audit(
                item, d, np.asarray(source.photo(photos, r)), answer, base, p, logits
            )
            err = max(err, drift)
            distinct += n
            count += 1
            sites += len(d["ids"])
    assert count == est.N and sites == meta["sites"]
    bound = h | s.bind(s.R / "seal.py", est.R / "seal.py")
    s.publish(
        "seal",
        start,
        bound,
        emission=pin,
        fit=meta["fit"],
        previous=meta["previous"],
        issued=meta["issued"],
        fields=meta["fields"],
        questions=count,
        sites=sites,
        activations=sites * len(emit.LEARNED),
        comparisons=count * len(emit.ARMS),
        distinct_within_question=distinct,
        max_probability_error=err,
        verified=True,
        no_test_reference=True,
    )


def close(pin):
    meta, h = s.read("seal", pin)
    assert meta["verified"] and meta["no_test_reference"] and meta["questions"] == est.N
    c.check(emit.FIELDS, meta["fields"])
    rows = list(c.consume(emit.RESULT, meta["issued"]))
    assert len(rows) == est.N
    return meta, h, rows


if __name__ == "__main__":
    main(*sys.argv[1:])
