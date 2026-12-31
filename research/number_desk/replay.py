"""Compare every sealed number answer with the CPU visual desk, including declines."""

from collections import Counter
from itertools import chain
import sys
from zipfile import ZipFile

import numpy as np
import torch

from equisymbol.day import reader
from equisymbol.immediate import encode
from equisymbol.number_places import decimal
from research.return_value import emit, study as s
from research.return_value.study import c
from research.visual_desk.browser import unpack
from . import PATH, PLAN

TRACE = "desk-replay.jsonl.gz"
ASSETS = [
    PATH / "__init__.py",
    PATH / "replay.py",
    "tools/ilm-reader",
    "equisymbol/day/reader.py",
    "equisymbol/day/styles.py",
    "equisymbol/day/visual.py",
    "equisymbol/day/workbook.py",
    "equisymbol/day/unified_answers.py",
    "equisymbol/day/workbook_models.py",
    "equisymbol/page_packets.py",
    "equisymbol/immediate.py",
    "research/visual_desk/browser.py",
]


def cases(pin, small=False):
    check = s.read("check", pin)
    result = s.read("result", check["result"])
    assert check["verified"] and result["decision"]["release"]
    frozen = s.read("freeze", result["freeze"])
    written = s.read("read", frozen["read"])
    course = s.read("course", written["course"])
    assert frozen["files"] == written["files"]
    assert s.file(written, "cloze.json").resolve() == reader.INDEX.resolve()
    assert written["files"]["cloze.json"] == reader.PIN and reader.VERIFIED == pin
    total = course["details"]["rows"]
    assert total == 1152 and set(course["coverage"]["test"]["selected"].values()) == {
        192
    }
    logged = s.rows(written, emit.LOG)
    entries = (o for o in logged if o["corpus"] in ("switch", "report"))
    jobs = chain(emit.pairs(course), emit.old.examples())
    i = 0
    with ZipFile(s.file(written, emit.INK)) as bank:
        for (meta, p, q), obs in zip(jobs, entries, strict=True):
            assert all(obs[k] == v for k, v in meta.items()) and "error" not in obs
            if meta["corpus"] == "switch":
                if meta["view"] != "pictured":
                    continue
                idx = i
                i += 1
                if small and idx % 384 > 1:
                    continue
                kind = s.GROUPS[idx // 384]
            else:
                if small and meta["i"] not in (2, 3, 5):
                    continue
                kind = meta["group"]
            assert (c.digest(p), c.digest(q)) == (obs["page"], obs["prompt"])
            fresh = obs["parts"]["cloze"]
            out = fresh["response"]
            if out is not None:
                packet, frame = (bank.read(out["output"][k]) for k in ("packet", "png"))
            else:
                packet = frame = None
            yield (kind, meta, p, q, fresh, packet, frame)
    assert i == total


def field(v):
    return (
        dict(kind="text", data=v)
        if isinstance(v, str)
        else dict(kind="pixels", data=encode(v))
    )


def request(item):
    return dict(
        mode="lens",
        reader=reader.KEY,
        page=field(item[2]),
        question=field(item[3]),
        previous=None,
    )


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
    assert np.isfinite(drift)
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


def main(pin):
    assert __debug__
    torch.set_num_threads(1)
    t, b = s.begin(
        "application",
        c.check(s.A / "application.md", PLAN),
        c.check(s.path("check"), pin),
        *[s.path(k) for k in ("result", "freeze", "read", "cloze", "course")],
        *ASSETS,
    )
    desk = reader.Desk()
    assert desk.about()["lens"]["default"] == "cited"
    rows = []
    for item in cases(pin):
        r = verify(desk.answer(request(item)), item)
        rows.append(r)
        if len(rows) % 64 == 0:
            print(len(rows), "requests", round(c.cost(t)["wall_s"], 1), flush=True)
    count = Counter(x["group"] for x in rows)
    assert count == Counter(en=21, zh=21, calculation=384, mixed=384, retrieval=384)
    assert sum(x["restore"] > 0 for x in rows) == 1
    assert c.cost(t)["wall_s"] < 6000
    assert not (s.W / TRACE).exists()
    files = {TRACE: c.rows(s.W / TRACE, rows)}
    s.finish(
        "application",
        t,
        b,
        verified=True,
        check=pin,
        files=files,
        requests=len(rows),
        groups=dict(count),
        stages=dict(Counter(x["action"] for x in rows)),
        strips=sum(x["strips"] for x in rows),
        marks=sum(x["packets"] for x in rows),
        maximum_score_drift=max(x["drift"] for x in rows),
        restoration=rows[0]["restore"],
        warm_p50_p95=np.percentile([x["warm"] for x in rows], [50, 95]).tolist(),
        model=reader.PIN,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
