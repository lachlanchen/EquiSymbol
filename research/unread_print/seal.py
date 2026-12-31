"""Replay both physical inputs, the trained decisions and every saved output glyph."""

from collections import Counter
from zipfile import ZipFile
import math
import sys
import torch

from equisymbol import ink_choice as ink, setup_reader, reading_switch as app
from research.ink_choice import study as fitted, seal as checked
from research.reading_switch.seal import identity
from . import study as s, media
from .study import c


def inputs(pin):
    doc = s.read("emit", pin)
    assert doc["fit"] == s.WEIGHTS
    rows, raw = media.inputs(doc["media"])
    replies = list(c.consume(s.WORK / s.ITEMS, doc["replies"]))
    assert len(replies) == doc["returns"]
    by = {}
    for (i, method, view, page, q), v in zip(s.plan(rows), replies, strict=True):
        question = raw[q] if rows[i]["screen"] else q
        assert (v["index"], v["method"], v["view"]) == (i, method, view)
        assert v["ns"] > 0 and v["page"] == page and v["question"] == c.digest(question)
        by[i, view, method] = v
    assert len(by) == len(replies)
    return doc, rows, raw, by


@torch.inference_mode()
def main(pin):
    from transformers import AutoTokenizer

    t, b = s.next_stage(
        "seal",
        "emit",
        pin,
        s.ROOT / "seal.py",
        s.ROOT / "media.py",
        fitted.ROOT / "seal.py",
        "research/reading_switch/seal.py",
        fitted.NET,
    )
    doc, rows, raw, by = inputs(pin)
    setup_reader.verify(setup_reader.base.ROOT)
    tok = AutoTokenizer.from_pretrained(setup_reader.base.ROOT, local_files_only=True)
    fit = fitted.read("fit", s.WEIGHTS)
    eye = ink.restore("photo", fit["sha"]["photo"], "cpu")
    seen = set()
    decisions = Counter()
    kinds = Counter()
    differences = Counter(cpu=0, replay=0)
    delta = 0.0
    with ZipFile(c.check(s.WORK / s.MARKS, doc["streams"])) as z:
        for (i, view, method), ret in by.items():
            assert (i, view, method) == (ret["index"], ret["view"], ret["method"])
            row = rows[i]
            origin = ret["page"]
            question = raw[ret["question"]] if row["screen"] else row["q"]
            q = app.observe(question)
            p = app.observe(raw[origin])
            assert p.marks is None
            code = None if q.marks is None else app.tag(q.marks.payload)
            assert ret["question_ink"] == code
            out = ret["reply"]
            kinds[checked.glyphs(tok, z, seen, out, p, question)] += 1
            if out["region"]:
                assert len(out["region"]) == out["original"]["marks"]
            if method != "switch":
                assert (
                    ret["logit"] is None
                    and ret["decision"] == "fixed"
                    and method == out["engine"]
                )
                continue
            pred = ret["logit"]
            score = eye.measure(p.source)
            assert math.isfinite(score) and math.isfinite(pred)
            differences["cpu"] += int((pred > 0) != (score > 0))
            delta = max(delta, abs(score - pred))
            decisions[ret["decision"]] += 1
            if pred > 0:
                assert out["engine"] == "general" and ret["decision"] == "scan"
            elif ret["decision"] == "rejected":
                assert out["engine"] == "general"
            else:
                assert (
                    out["engine"] == "native"
                    and ret["decision"] == "lines"
                    and out["stop"] != "rejected"
                )
            if view == "original":
                original = by[i, "original", "native"]["reply"]
                route, expected = checked.agent(pred, original, False)
                assert ret["decision"] == route and out["engine"] == expected
                differences["replay"] += int(
                    identity(out) != identity(by[i, "original", expected]["reply"])
                )
        assert (
            len(z.namelist()) == len(seen) == doc["packets"]
            and set(z.namelist()) == seen
        )
    s.end(
        "seal",
        t,
        b,
        run=pin,
        media=doc["media"],
        decisions=decisions,
        checks=kinds,
        differences=differences,
        logit_delta=delta,
        packets=len(seen),
        units=len(rows),
        returns=len(by),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
