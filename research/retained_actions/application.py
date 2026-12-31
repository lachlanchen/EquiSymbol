"""Cold CPU delivery of both answers without bringing the annotated spans."""

import sys
from base64 import b64decode
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.day import follow as reader
from equisymbol.day import questions
from equisymbol.linked_question import marks
from equisymbol.number_places import decimal
from research.answer_bridge import emit
from research.number_desk.replay import field
from research.visual_desk.browser import unpack

from . import emit as fresh
from . import study as s
from .study import c

DESIGN = "c51e7405514f8d24e86872b60ba66b7f2231c231477cf2cd9c0fa77e5d17e1af"
BODY = "application-requests.jsonl.gz"
U = Path("equisymbol/day")


def check_region(ref, folio):
    assert len(folio) == ref["marks"] and folio.fingerprint == ref["fingerprint"]
    assert c.digest(folio.framed(columns=min(32, len(folio)))) == ref["png"]


def verify(reply, item):
    kind, meta, _, _, expected, packet, frame = item
    assert (
        reply["native"]
        and reply["reader"] == reader.KEY
        and reply["release"] == reader.PIN
    )
    assert not reply["offered_previous"] and not reply["used_previous"]
    gate, ref = expected["gate"], expected["response"]
    assert (ref is None) == gate["declined"]
    assert reply["gate"]["language"] == ("en", "zh")[gate["script"]]
    assert reply["gate"]["threshold"] == gate["cutoff"]
    blobs, ink = unpack(reply)
    strips = reply["strips"]
    assert ink and blobs
    drift = abs(reply["gate"]["score"] - gate["log_odds"])
    if ref is None:
        assert reply["action"] == "declined" and "answer" not in strips
        assert (
            not reply["locations"] and reply["mass"] is None and packet is frame is None
        )
    else:
        drift = max(drift, abs(reply["mass"] - gate["probability"]))
        assert ref["stop"] == "complete" and reply["action"] == ref["operation"]
        assert packet == blobs[strips["answer"]["packet"]]
        assert ref["output"]["packet"] == strips["answer"]["packet"]
        assert ink["answer"].framed(columns=min(32, len(ink["answer"]))) == frame
        check_region(ref["output"], ink["answer"])
        for where, saved in zip(reply["locations"], ref["operands"], strict=True):
            a, b = saved["start"], saved["stop"]
            assert (a, b) == (where["start"], where["stop"])
            assert where["operand"] == (
                decimal(saved["units"]) if saved["units"] is not None else None
            )
            assert where["kind"] == ("quote" if saved["units"] is None else "operand")
            for name, key in [
                ("page", "source"),
                ("view" if "view" in ink else "page", "read"),
            ]:
                marks = reader.workbook.Folio(ink[name].cells[a:b])
                check_region(saved[key], marks)
    assert np.isfinite(drift) and drift < 1.0e-6
    return dict(
        group=kind,
        index=meta["i"],
        view=meta["view"],
        action=reply["action"],
        strips=len(strips),
        packets=sum(x["marks"] for x in strips.values()),
        drift=float(drift),
        page=strips["page"]["packet"],
        question=strips["question"]["packet"],
        answer=strips["answer"]["packet"] if ref else None,
        display=strips["answer"]["png"] if ref else None,
        restore=reply["restore_s"],
        warm=reply["warm_s"],
        seconds=reply["seconds"],
    )


def answer(desk, images, case, name, ref, page, ask):
    try:
        got = desk.answer(
            dict(
                mode="lens",
                reader=reader.KEY,
                page=field(page),
                question=field(ask),
                previous=None,
            )
        )
    except ValueError as fault:
        assert ref.get("error") == "camera" and ref["reason"] == str(fault)
        return dict(
            action="unavailable", group=name, view=case["view"], index=case["i"]
        ), None
    assert "event" in ref
    h = ref["event"]
    text = h["response"]
    packet, frame = (
        (None, None)
        if text is None
        else tuple(images.read(text["output"][k]) for k in ("packet", "png"))
    )
    rec = verify(got, (name, case, page, ask, h, packet, frame))
    box = got["strips"]
    for key, seen in [
        ("page", "page"),
        ("proposed", "view" if "view" in box else "page"),
        ("prompt", "question"),
    ]:
        raw = b64decode(got["blobs"][box[seen]["packet"]], validate=True)
        assert marks(raw, 4096) == marks(images.read(ref[key]), 4096)
    if packet is not None:
        payload = b64decode(got["blobs"][box["answer"]["packet"]], validate=True)
        assert payload == packet
        return rec, payload
    return rec, None


def main(pin):
    torch.set_num_threads(1)
    tick, b = s.begin(
        "application",
        c.check(s.A / "application.md", DESIGN),
        c.check(s.path("check"), pin),
        *[
            s.path(t)
            for t in ("result", "weights", "freeze", "read", "panel", "preserve")
        ],
        s.R / "application.py",
        s.R / "emit.py",
        *emit.dependencies(),
        "research/number_desk/replay.py",
        "research/visual_desk/browser.py",
        "tools/ilm-follow",
        "equisymbol/linked_question.py",
        "equisymbol/responsive_page.py",
        *[
            U / (k + ".py")
            for k in ("workbook", "reader", "questions", "follow", "unified_answers")
        ],
    )
    v = s.read("check", pin)
    assert v["choice"] == reader.METHOD and v["verified"] and pin == reader.VERIFIED
    scored = s.read("result", v["result"])
    sealed = s.read("freeze", scored["freeze"])
    logs = s.read("read", sealed["read"])
    assert logs["files"] == sealed["files"]
    weights = s.read("weights", logs["weights"])
    assert (
        Path(weights["indices"][reader.METHOD]).resolve() == reader.INDEX.resolve()
        and weights["hashes"][reader.METHOD] == reader.PIN
    )
    population = s.read("panel", logs["panel"])
    cases = fresh.requests(population)
    results = iter(s.rows(logs, emit.LOG))
    table = []
    fail = Counter()
    submitted = 0
    desk = reader.Desk()
    assert desk.about()["lens"]["default"] == reader.KEY
    with ZipFile(s.file(population, emit.data.MEDIA)) as pages, ZipFile(
        s.file(logs, emit.INK)
    ) as old:
        for view in emit.VIEWS:
            for t, x in enumerate(cases):
                y = next(results)
                assert (y["i"], y["view"], y["id"]) == (t, view, x["id"])

                def payload(k):
                    return emit.payload(x, pages, k, view)

                def ref(k):
                    return y["rows"][k][reader.METHOD]

                def run(name, p, q):
                    r, out = answer(desk, old, y, name, ref(name), p, q)
                    table.append(r)
                    return out

                token = run("first", payload("first"), payload("prompt"))
                if token is None:
                    assert ref("via")["error"] == "no_bridge"
                    fail[view + "/no_bridge"] += 1
                else:
                    try:
                        reply = desk.answer(
                            dict(
                                mode="insert",
                                before=x["prefix"],
                                after=x["suffix"],
                                strip=field(token),
                            )
                        )
                    except questions.BadInput:
                        assert ref("via")["error"] == "insertion"
                        fail[view + "/insertion"] += 1
                    else:
                        raw = b64decode(
                            reply["blobs"][reply["strip"]["packet"]], validate=True
                        )
                        assert (
                            c.digest(token)
                            == reply["from_packet"]
                            == ref("via")["bridge"]
                        )
                        assert [reply["start"], reply["stop"]] == ref("via")["interval"]
                        assert raw == old.read(ref("via")["submitted"])
                        submitted += 1
                        run("via", payload("second"), raw)
                run("direct", payload("together"), payload("whole"))
                if not (t + 1) % 16:
                    print(view, t + 1, len(table), flush=True)
    assert next(results, None) is None
    assert submitted + sum(fail.values()) == 2 * len(cases)
    assert len(table) == 4 * len(cases) + submitted
    warm = [x["warm"] for x in table if "warm" in x]
    assert c.cost(tick)["wall_s"] < 7200
    s.finish(
        "application",
        tick,
        b,
        model=reader.METHOD,
        pin=pin,
        release=reader.PIN,
        verified=True,
        requests=len(table),
        cases=len(cases) * 2,
        transfers=submitted,
        blocked=dict(fail),
        actions=dict(Counter(t["action"] for t in table)),
        errors=sum(t["action"] == "unavailable" for t in table),
        max_drift=max(x["drift"] for x in table if "drift" in x),
        warm_seconds=sum(warm),
        warm_median=float(np.median(warm)),
        warm_p95=float(np.quantile(warm, 0.95)),
        load=sum(x.get("restore", 0) for x in table),
        files={BODY: c.rows(s.W / BODY, table)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
