"""Verify the selected reader against original images, cuts and answer strips."""

from collections import Counter
from itertools import islice
from pathlib import Path
import sys
import numpy as np
import torch

from equisymbol.day import questions, surrounding, styles
from research.style_camera.replay import field
from research.two_sided_ink import emit, study as s
from research.visual_desk.browser import unpack
from research.two_sided_ink.study import c

TRACE = "application-requests.jsonl.gz"
A = Path("research/side_desk")
DESIGN = "9a6edd6f1483f66a89a71e661c4bbab5b4202cf70271a25d67db117b9bf2da95"
ASSETS = [
    A / "replay.py",
    "research/style_camera/replay.py",
    "tools/ilm-link",
    "equisymbol/day/questions.py",
    "equisymbol/day/surrounding.py",
    "equisymbol/day/styles.py",
    "equisymbol/day/reader.py",
    "equisymbol/day/visual.py",
    "equisymbol/day/workbook.py",
    "equisymbol/page_packets.py",
    "equisymbol/stream_camera.py",
    "research/visual_desk/browser.py",
]


def readings(pin, sample=False):
    assert surrounding.CERTIFICATE == pin
    verify = s.read("check", pin)
    assert verify["selection"] == "dense" and verify["verified"]
    assert verify["lines"] == c.sha(s.path("lines"))
    table = s.read("lines", verify["lines"])
    scores = s.read("result", table["result"])
    seal = s.read("seal", scores["seal"])
    release = s.read("read", seal["read"])
    model = s.read("dense", release["dense"])
    assert model["files"]["dense.safetensors"] == surrounding.DENSE
    assert release["model"] == styles.ANSWER
    graph = emit.old.s.read("fit", s.GRAPH)
    assert (
        graph["optics"] == styles.CAMERA
        and graph["files"]["transitions.npz"] == styles.PAIRS
    )
    log = iter(s.rows(release, emit.LOG))
    count = Counter()
    for group, displaced, where, (row, face, channel, page, qs) in emit.schedule():
        trials = list(islice(log, 4))
        assert {v["method"] for v in trials} == set(emit.MODES)
        trial = next(v for v in trials if v["method"] == "dense")
        assert (
            trial["view"],
            trial["arm"],
            trial["source"],
            trial["questions"],
            trial["id"],
            trial["displaced"],
            trial["read"],
            trial["group"],
        ) == (
            face,
            channel,
            c.digest(page),
            [c.digest(q) for q in qs],
            row["id"],
            displaced,
            where,
            group,
        )
        if displaced:
            continue
        idx = count[group, face, channel]
        count[group, face, channel] += 1
        if sample and (group != "story" or idx):
            continue
        if group != "story" and idx >= 16:
            continue
        yield group, face, channel, idx, page, qs, trial
    assert next(log, None) is None
    assert Counter(count.values()) == {226: 2, 128: 6}


def verify(reply, reference, turn):
    assert (
        reply["native"]
        and reply["reader"] == surrounding.KEY
        and reply["release"] == surrounding.CERTIFICATE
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
        c.check(s.A / "application.md", DESIGN),
        c.check(s.path("check"), pin),
        *[s.path(k) for k in ("dense", "read", "seal", "result", "lines")],
        *ASSETS,
    )
    desk = questions.Desk()
    assert desk.about()["lens"]["default"] == "cited"
    log = []
    counts = Counter()
    for lang, face, kind, idx, page, qs, trial in readings(pin):
        prior = None
        for turn, (q, expected) in enumerate(zip(qs, trial["events"], strict=True)):
            reply = desk.answer(
                dict(
                    mode="lens",
                    reader=surrounding.KEY,
                    page=field(page),
                    question=field(q),
                    previous=prior,
                )
            )
            summary = verify(reply, expected, turn)
            prior = dict(kind="pixels", data=reply["blobs"][summary["question"]])
            counts[lang + "_" + kind] += 1
            log.append(dict(group=lang, face=face, channel=kind, index=idx, **summary))
        if len(log) % 64 == 0:
            print(len(log), dict(counts), round(c.cost(t)["wall_s"], 2), flush=True)
    assert counts == Counter(
        en_typed=64, zh_typed=64, stream_stream=64, story_stream=904
    )
    assert len(log) == 1096 and all(v["matched"] for v in log)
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
