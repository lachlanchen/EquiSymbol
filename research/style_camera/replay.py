"""Reopen two published styles with the deployed CPU reader.

The application sees text, image bytes and the preceding question's actual
returned EQG. All comparisons take place after the foreground request.
"""

from collections import Counter
from itertools import islice
import sys
import numpy as np
import torch

from equisymbol.day import styles
from equisymbol.immediate import encode
from research.reading_chain import emit, study as s
from research.visual_desk.browser import unpack
from . import PATH, PROTOCOL
from research.reading_chain.study import c


TRACE = "application-requests.jsonl.gz"
ASSETS = [
    PATH / "__init__.py",
    PATH / "replay.py",
    "tools/ilm-styles",
    "equisymbol/day/styles.py",
    "equisymbol/day/visual.py",
    "equisymbol/day/workbook.py",
    "equisymbol/page_packets.py",
    "equisymbol/stream_camera.py",
    "equisymbol/immediate.py",
    "research/visual_desk/browser.py",
    s.R / "emit.py",
    "research/writing_hands/emit.py",
]


def field(raw):
    if isinstance(raw, str):
        return dict(kind="text", data=raw)
    return dict(kind="pixels", data=encode(raw))


def readings(pin, sample=False):
    verify = s.read("check", pin)
    assert verify["decision"]["qualified"] and verify["decision"]["order"]
    experiment = s.read("result", verify["result"])
    seal = s.read("seal", experiment["seal"])
    original = s.read("read", seal["read"])
    trained = s.read("fit", original["training"])
    assert (
        trained["optics"] == styles.CAMERA
        and trained["files"]["transitions.npz"] == styles.PAIRS
    )
    assert original["model"] == styles.ANSWER and styles.VERIFIED == pin
    _, _, record = s.anchor()
    docs = emit.e.records(s.hx.ROSTER)
    table = emit.hx.sheets.read(s.hx.read("sheets", record["sheets"]), docs)
    addresses = iter(s.rows(original, emit.LOG))
    ordinal = Counter()
    for (swapped, _), (r, face, kind, page, qs) in emit.schedule(docs, table):
        group = list(islice(addresses, 3))
        assert {v["method"] for v in group} == set(s.ARMS)
        trial = next(u for u in group if u["method"] == "forward")
        assert (
            trial["view"],
            trial["arm"],
            trial["source"],
            trial["questions"],
            trial["id"],
            trial["displaced"],
        ) == (face, kind, c.digest(page), [c.digest(q) for q in qs], r["id"], swapped)
        if swapped:
            continue
        lang = r["key"][:2]
        new = face in emit.hx.sheets.STYLES
        idx = ordinal[lang, face, kind]
        ordinal[lang, face, kind] += 1
        if sample:
            if idx or not new and (lang != "en" or face != emit.hx.e.VIEW[0]):
                continue
        elif not new and idx >= 16:
            continue
        yield lang, face, kind, idx, page, qs, trial
    assert next(addresses, None) is None
    assert len(ordinal) == 8 and set(ordinal.values()) == {128}


def verify(reply, reference, turn):
    assert (
        reply["native"]
        and reply["reader"] == styles.KEY
        and reply["release"] == styles.VERIFIED
    )
    assert reply["offered_previous"] == (turn == 1)
    assert reference["stop"] == "complete" and reference["turn"] == turn + 1
    assert reply["used_previous"] == bool(reference["previous"])
    fragments, decoded = unpack(reply)
    assert decoded and fragments
    parts = reply["strips"]
    for name, item in (
        ("view" if "view" in parts else "page", "page"),
        ("question", "question"),
        ("answer", "answer"),
        ("original" if "original" in parts else "answer", "original"),
    ):
        pred = parts[name]
        ref = reference[item]
        assert pred["packet"] == ref["sha"] and pred["marks"] == ref["marks"], item
        if "image" in ref:
            assert pred["png"] == ref["image"], item
    for kind, name in (("cuts", "page"), ("query_cuts", "capture")):
        if reference[kind] is None:
            assert name not in parts
        else:
            geometry = np.asarray(parts[name]["boxes"], dtype="<i4").tobytes()
            assert c.digest(geometry) == reference[kind], name
    selected = [
        (r["start"], r["stop"]) for r in reply["locations"] if r["kind"] == "quote"
    ]
    if reference["word"] is None:
        assert reply["action"] == "quote"
        assert selected == [(reference["start"], reference["end"])]
        a, b = selected[0]
        assert parts["page"]["boxes"][a:b] == reference["boxes"]
    else:
        assert reply["action"] == "learned" and not selected
    assert np.isfinite(reply["mass"]) and 0 <= reply["mass"] <= 1.000001
    return dict(
        answer=parts["answer"]["packet"],
        question=parts["question"]["packet"],
        matched=True,
        turn=turn,
        action=reply["action"],
        marks=parts["answer"]["marks"],
        changed=len(reply["changed"]),
        strips=len(parts),
        mass_distance=abs(reply["mass"] - reference["probability"]),
        warm=reply["warm_s"],
        restore=reply["restore_s"],
        seconds=reply["seconds"],
    )


def run(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "application",
        c.check(s.A / "application.md", PROTOCOL),
        c.check(s.path("check"), pin),
        *[s.path(k) for k in ("fit", "read", "seal", "result")],
        *ASSETS,
    )
    desk = styles.Desk()
    assert desk.about()["lens"]["default"] == "cited"
    log = []
    counts = Counter()
    for lang, face, kind, idx, page, qs, trial in readings(pin):
        prior = None
        for turn, (q, expected) in enumerate(zip(qs, trial["events"], strict=True)):
            reply = desk.answer(
                dict(
                    mode="lens",
                    reader=styles.KEY,
                    page=field(page),
                    question=field(q),
                    previous=prior,
                )
            )
            summary = verify(reply, expected, turn)
            prior = dict(kind="pixels", data=reply["blobs"][summary["question"]])
            counts[lang + "_" + kind] += 1
            log.append(
                dict(language=lang, face=face, channel=kind, index=idx, **summary)
            )
        if len(log) % 64 == 0:
            print(len(log), dict(counts), round(c.cost(t)["wall_s"], 2), flush=True)
    assert counts == Counter(en_typed=64, zh_typed=576, zh_stream=512)
    assert len(log) == 1152 and all(v["matched"] for v in log)
    assert c.cost(t)["wall_s"] < 6000
    assert sum(v["restore"] > 0 for v in log) == 1
    assert not (s.W / TRACE).exists()
    files = {TRACE: c.rows(s.W / TRACE, log)}
    warm = np.asarray([z["warm"] for z in log])
    s.finish(
        "application",
        t,
        b,
        check=pin,
        verified=True,
        requests=len(log),
        groups=dict(counts),
        files=files,
        stages=dict(Counter(z["action"] for z in log)),
        packets=sum(z["strips"] for z in log),
        letters=sum(z["marks"] for z in log),
        mass_max=max(z["mass_distance"] for z in log),
        load=log[0]["restore"],
        median=float(np.median(warm)),
        p95=float(np.quantile(warm, 0.95)),
        total=float(warm.sum()),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
