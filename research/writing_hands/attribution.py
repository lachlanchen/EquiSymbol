"""Substitute a recorded GPU visual stream into the CPU language reader."""

from collections import Counter, defaultdict
import sys
from zipfile import ZipFile

import numpy as np
import torch
from equisymbol import stream_camera as sc, handwriting_page as app
from . import study as s, grade, emit, delivery as replay
from .study import c

DESIGN = "b39b3d93bc7eb9b2b308720699da6766d9c0053e3a5e32ea0cd49346ec7d7512"
LOG = "attribution.jsonl.gz"


def restored(z, source, event):
    assert event["stop"] == "complete"
    original = sc.photo(source)
    block = z.read(event["cuts"])
    assert c.digest(block) == event["cuts"]
    bounds = tuple(
        tuple(map(int, row)) for row in np.frombuffer(block, "<i4").reshape(-1, 4)
    )
    pixels = sc.Folio(
        tuple(sc.Glyph.from_image(original.crop(rect)) for rect in bounds)
    )
    view = z.read(event["page"]["sha"])
    assert c.digest(view) == event["page"]["sha"]
    proposed = sc.Carrier.receive(sc.lexicon(), view).ink.strip_labels()
    assert len(bounds) == len(proposed) == event["page"]["marks"]
    # Inserted is not consumed by the reader. All recorded boxes and both tapes are kept.
    return sc.Observation(original, pixels, proposed, bounds, ())


def actual(engine, req, z, hist, replace):
    local = {}

    def add(raw, compact=False):
        key = c.digest(raw)
        local[key] = raw
        return key

    if replace:
        img = restored(z, req[3], hist[0])
        session = engine.open(img)
        rows = []
        for q in req[4]:
            step = session.ask(q)
            reply = emit.e.source.packet(step, add)
            assert reply["page"] == hist[0]["page"] and reply["cuts"] == hist[0]["cuts"]
            rows.append(reply)
    else:
        data = emit.e.source.run_case(engine, *req, add, lambda: None)
        rows = data["events"]
    return rows, local


def score(txt, ref, d, i):
    options = [d["passage"][a:b] for a, b in ref["targets"][i]]
    return bool(grade.prev.evaluate(txt, options, d["key"][:2])[0])


def main(pin):
    t, b = s.begin(
        "attribution",
        s.R / "attribution.py",
        s.R / "delivery.py",
        s.R / "grade.py",
        c.check(s.A / "attribution.md", DESIGN),
        c.check(s.path("delivery"), pin),
        "research/paired_type/grade.py",
        "research/two_questions/registered.py",
        "research/paired_type/delivery.py",
        "research/stream_camera/delivery.py",
        "equisymbol/handwriting_page.py",
        "equisymbol/stream_camera.py",
        "radial/stream_folio.py",
        c.check(grade.prev.SHEET.OUT, grade.prev.REFERENCE),
    )
    cpu = s.read("delivery", pin)
    assert not cpu["interchangeable"] and cpu["same"] == 2034
    check = s.read("check", cpu["check"])
    report = s.read("result", check["result"])
    data, docs, refs = grade.references(report["seal"])
    assert cpu["base"] == data["model"]
    table = emit.sheets.read(s.read("sheets", data["sheets"]), docs)
    torch.set_num_threads(1)
    engine = sc.Reader.load(sensor=app.camera(cpu["optics"]))
    counts = Counter()
    by = defaultdict(Counter)
    results = []
    items = ((tag, req) for tag, req in emit.schedule(docs, table) if tag[0] == "hands")
    old = (v for v in s.rows(data, emit.LOG) if v["method"] == "hands")
    with ZipFile(s.file(data, emit.ZIP)) as z:
        for saved, (tag, req), source in zip(
            s.rows(cpu, "cpu.jsonl.gz"), items, old, strict=True
        ):
            d, face, _, img, qs = req
            changed = any(i["answer"] for i in saved["turns"])
            assert source["position"] == d["ordinal"] == saved["ordinal"]
            assert saved["displaced"] == tag[1] == source["displaced"]
            assert saved["view"] == face == source["view"]
            assert saved["source"] == source["source"] == c.digest(img)
            assert [c.digest(q) for q in qs] == source["questions"]
            name = (
                "swapped"
                if tag[1]
                else (face if face in emit.sheets.STYLES else d["key"][:2])
            )
            counts["sessions"] += 1
            if changed:
                counts["rerun_sessions"] += 1
                here, local = actual(engine, req, z, source["events"], False)
                swapped, packets = actual(engine, req, z, source["events"], True)
            for j, (a, h) in enumerate(
                zip(saved["turns"], source["events"], strict=True)
            ):
                assert a["stop"] == h["stop"] == "complete"
                output = h
                recovery = h
                crossed = []
                if changed:
                    output = here[j]
                    recovery = swapped[j]
                    answer, diff, _ = replay.compare(output, h, local, z)
                    assert answer == a["answer"] and diff == a["differences"]
                    crossed, _, _ = replay.compare(recovery, h, packets, z)
                else:
                    assert not a["answer"]
                    assert h["answer"]["sha"] == c.digest(z.read(h["answer"]["sha"]))
                assert a["complete"][:2] == [
                    output[label]["sha"] for label in ("original", "answer")
                ]
                if changed:
                    assert a["complete"][2] == output["page"]["sha"]
                flags = [
                    score(ev["answer"]["text"], refs[d["id"]], d, j)
                    for ev in (h, output, recovery)
                ]
                drift = bool(a["answer"])
                v = dict(
                    n=1,
                    gpu=int(flags[0]),
                    cpu=int(flags[1]),
                    candidate_diff=int(drift),
                    returned_text_diff=int(
                        h["answer"]["text"] != output["answer"]["text"]
                    ),
                    gains=int(flags[1] and not flags[0]),
                    losses=int(flags[0] and not flags[1]),
                )
                if changed:
                    v.update(
                        tested=1,
                        recovered=int(flags[2]),
                        after=int(bool(crossed)),
                        repair=int(drift and not crossed),
                        introduced=int(not drift and bool(crossed)),
                        page_changed=int(output["page"]["sha"] != h["page"]["sha"]),
                        only_cuts=int(
                            "cuts" in a["differences"]
                            and "page" not in a["differences"]
                        ),
                    )
                counts.update(v)
                by[name].update(v)
                results.append(
                    dict(
                        session=counts["sessions"] - 1,
                        turn=j,
                        group=name,
                        values=v,
                        delta=a["differences"],
                        after=crossed,
                    )
                )
    assert (
        counts["n"] == 2048
        and counts["candidate_diff"] == 14
        and counts["sessions"] == 1024
    )
    assert counts["gpu"] == sum(
        report["summary"][k][method]["all"]["hits"]
        for k, method in [
            ("en", "hands"),
            ("zh", "hands"),
            ("other", "hands"),
            ("other", "hands_other"),
        ]
    )
    files = {LOG: c.rows(s.W / LOG, results)}
    s.finish("attribution", t, b, delivery=pin, files=files, totals=counts, groups=by)


if __name__ == "__main__":
    main(sys.argv[1])
