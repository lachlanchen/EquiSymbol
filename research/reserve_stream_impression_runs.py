"""Reassemble optical observations without opening the answer masks."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
from dataclasses import replace
from time import perf_counter
from zipfile import ZipFile
import sys
import json
import numpy as np
from radial import stream_impression_reader as app
from radial.stream_folio import Folio
from radial.stream_selection_base import lexicon
from radial.stream_shaping import UnavailableOutline
from research import prepare_stream_cut_pointer as cuts
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

data = cuts.data
base = cuts.base
PUBLIC = Path("evidence/stream-v1/page-encoder/glance/impressions/")
PRIVATE = Path(".local/stream-v1/page-encoder/glance/impressions/")
OUT = PUBLIC / "inputs.json"
PROTOCOL = "a77d5885e5bc2130a0ab4d569c53f8c8b98ad906d37a9f8cfc0d2638c5d3cd6e"
SOURCES = "dde71bd48be5a4a2128ac9cba75202051a6ab924423dd039ada10e377d0eaac3"
PREVIOUS = "e7fac73499365a2350434ac361ec1e64a738c66db6b9c8ff88daeee61d70e149"
CODE = (
    "research/reserve_stream_impression_runs.py",
    "radial/stream_impression.py",
    "radial/stream_impression_reader.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_shaping.py",
    "tests/test_stream_impression.py",
    "tests/test_stream_impression_reader.py",
)


def bind():
    if (
        not __debug__
        or sha(PUBLIC / "design.md") != PROTOCOL
        or sha(cuts.DOC) != SOURCES
        or sha(cuts.OUT / "result.json") != PREVIOUS
        or sha(base.OUT) != cuts.MEASURED
    ):
        raise ValueError("Use the reserved method, sources and originals")
    past = read(base.OUT)
    # The old glob is larger today. Authenticate every original dependency,
    # including the previous roster and both complete observation archives.
    assert all(sha(k) == v for k, v in past["bindings"].items())
    assert set(base.bindings()) - set(past["bindings"]) == {"radial/glyph_input.py"}
    assert all(sha(base.ROOT / k) == v for k, v in past["files"].items())
    return dict(
        plan=PROTOCOL,
        observations=cuts.MEASURED,
        orders=SOURCES,
        comparison=PREVIOUS,
        files={p: sha(p) for p in CODE},
    )


def roster():
    plans, questions = cuts.requests(SOURCES)
    pages = load_rows(base.ROOT / "pages.jsonl.gz", read(base.OUT)["files"]["pages.jsonl.gz"])
    assert len(plans) == 344 and len(questions) == 172
    for plan, page in zip(plans, pages, strict=True):
        assert all(page[k] == plan[k] for k in ("id", "source", "source_fp", "image", "edition"))
        stripped = {
            k: page[k]
            for k in (
                "layout",
                "source",
                "source_fp",
                "transcript",
                "id",
                "image",
                "edition",
                "angle",
                "deskew",
                "plane",
            )
        }
        q = questions[page["id"]]
        assert q["images"][page["edition"]] == page["image"] and len(q["questions"]) == 2
        yield plan, stripped, q["questions"]


def ordered(plan, page, z, joint):
    source = cuts.field(joint, z, page)
    keep = tuple(plan["positions"])
    assert keep == tuple(sorted(set(keep))) and len(keep) == plan["retained"]
    assert source.take(keep).fingerprint == plan["fingerprint"]
    assert all(page["layout"][i][0] is None for i in set(range(len(source))) - set(keep))
    result = []
    for i in keep:
        box, method, line, suggestion, confidence = page["layout"][i]
        form = source.cells[i].anonymous()
        if box is None:
            c = page["transcript"][i]
            assert c in (" ", "\n") and method == "layout" and joint.known(form) == c
            result.append(replace(form, method=method, line=line, text=c))
        else:
            assert method in ("ink", "midpoint") and suggestion == page["transcript"][i]
            result.append(
                replace(
                    form,
                    box=tuple(box),
                    method=method,
                    line=line,
                    suggested=suggestion,
                    confidence=confidence,
                )
            )
    after = Folio(tuple(result))
    assert after.strip_labels().fingerprint == plan["fingerprint"]
    return after


def cases(font):
    _, joint = lexicon()
    stamp = app.render(font)
    with ZipFile(base.ROOT / "ink.zip") as z:
        for j, (plan, obs, queries) in enumerate(roster()):
            page = app.prepare(ordered(plan, obs, z, joint), stamp)
            for slot, text in enumerate(queries):
                try:
                    q = font(text).cells.strip_labels()
                except UnavailableOutline:
                    q = None
                reason = (
                    "outline"
                    if q is None
                    else "length"
                    if len(q) + len(page.source) > app.fast.MAX
                    else None
                )
                yield (
                    dict(
                        photo=j,
                        slot=slot,
                        problem=reason,
                        source=page.source.fingerprint,
                        reprint=page.reprint.fingerprint,
                        probabilities=data.digest(np.asarray(page.chance, "<f8").tobytes()),
                        query=q.fingerprint if q else None,
                    ),
                    q,
                    page,
                )


def verify(pin):
    if not pin or sha(OUT) != pin or read(OUT)["bindings"] != bind():
        raise ValueError("Missing input record")
    return read(OUT)


def main(plan):
    start = perf_counter()
    cg = cpu()
    if plan != PROTOCOL or OUT.exists():
        raise ValueError("Check registration and keep original")
    pins = bind()
    h = sha256()
    counts = Counter()
    for j, (r, q, page) in enumerate(cases(app.Shaper())):
        h.update(json.dumps(r, sort_keys=True).encode() + b"\n")
        counts[r["problem"] or "supported"] += 1
        if not r["slot"]:
            p = np.array(page.chance)
            counts["positions"] += len(p)
            counts["uncertain"] += int(((p > 0) & (p < 1)).sum())
            counts["kept"] += int((p == 0).sum())
            counts["hard"] += int((p == 1).sum())
        if j % 128 == 0:
            print(j, flush=True)
    assert j + 1 == 688 and pins == bind()
    cost = receipt(cg, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(OUT, dict(bindings=pins, order=h.hexdigest(), counts=counts, cost=cost))
    print(sha(OUT), counts, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
