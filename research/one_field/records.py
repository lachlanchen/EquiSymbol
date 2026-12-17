"""Attach every prediction to the original marks and to the projected reply."""

from __future__ import annotations
from hashlib import sha256
import math
from time import perf_counter_ns
import torch
from equisymbol.field_system import View
from radial.ilm.language import Lens
from research.document_reading import witness, enroll as doc
from research.emit_stream_glance import serialize

MODES = ("auto", "erased", "exchange")
CAMERAS = ("lines", "scan")


def route(raw, net):
    view = net.route(raw)
    if view.source is not raw or view.camera not in CAMERAS or not math.isfinite(view.logit):
        raise ValueError("Original uncropped image required")
    return dict(camera=view.camera, logit=view.logit)


def record(output, store):
    camera = output["camera"]
    assert camera in CAMERAS
    if camera == "scan":
        return store.record(output)
    if output["status"] != "ok":
        assert output["stop"] == "missing" and not output["text"] and "original" not in output
        return output
    ans = {k: v for k, v in output.items() if k not in ("original", "visual")}
    first, last = ans["start"], ans["end"]
    assert 0 <= first < last <= 960 and last - first <= 96 and 0 <= ans["probability"] <= 1.00001
    assert len(ans["locations"]) == last - first and ans["stop"] == "interval"
    for k in ("original", "visual"):
        view = output[k]
        assert len(view) == last - first
        ans[k] = store.glyphs(view)
        ans[k + "_flow"] = sha256(serialize(view)).hexdigest()
    return ans


def glyphs(store, stamp):
    raw = store.z.read(stamp)
    assert not store.writing and doc.token(raw) == stamp
    store.seen.add(stamp)
    return witness.restore(raw)


def verify(store, row):
    if row["status"] != "ok":
        assert row["stop"] == "missing" and not row["text"] and not {"visual", "original"} & row.keys()
        return
    assert row["stop"] == "interval"
    a, b = [glyphs(store, row[k]) for k in ("original", "visual")]
    n = len(a)
    assert len(b) == n == len(row["locations"]) == row["end"] - row["start"] and 1 <= n <= 96
    if row["camera"] == "lines":
        from radial.ilm.tokens import lexicon

        text = Lens(tuple(lexicon().known(g) for g in b.cells))
        assert text.text == row["text"] and list(text.holes) == row["unknown"]
        for k, v in (("original", a), ("visual", b)):
            assert row[k + "_flow"] == sha256(serialize(v)).hexdigest()
    else:
        assert row["camera"] == "scan"
        p = witness.p
        codes = p.project(b.cells, unknown=row["unknown"])
        assert row["codes"] == witness.codes(codes) and p.terminal(codes) == row["text"]


def old_match(reply, old):
    """Equivalence of displayed answers, original locations and model scores."""
    assert reply["camera"] == "lines"
    if old["error"]:
        return (
            reply["status"] == ("width" if old["error"] == "width" else old["reason"])
            and reply["stop"] == "missing"
        )
    return (
        reply["status"] == "ok"
        and reply["start"] == old["left"]
        and reply["end"] == old["right"]
        and reply["probability"] == old["score"]
        and reply["visual_flow"] == old["visual"]
        and reply["original_flow"] == old["evidence"]
        and reply["unknown"] == old["holes"]
        and reply["text"] == old["spelling"]
    )


def timed(net, question, raw):
    """A fresh invocation. The clock includes image decoding, layout and printing the question."""
    torch.cuda.synchronize(net.device)
    t = perf_counter_ns()
    result = net.read(question, raw)
    torch.cuda.synchronize(net.device)
    ns = perf_counter_ns() - t
    return result, ns


def predictions(net, store, expected, raw, q, *, intended, sheet=None, erase=False):
    """For diagnosis only, emit the other view on camera errors. Never fall back in the score."""
    assert intended in CAMERAS

    def call(camera):
        data = sheet if camera == "scan" and sheet is not None else raw
        view = View(camera, data, expected["logit"])
        return record(net.read_view(q, view, erased=erase), store)

    answer = call(expected["camera"])
    assert all(answer[k] == v for k, v in expected.items())
    out = dict(auto=answer)
    if expected["camera"] != intended:
        out["prescribed"] = call(intended)
    return out


def programmed(result):
    return result.get("prescribed", result["auto"])
