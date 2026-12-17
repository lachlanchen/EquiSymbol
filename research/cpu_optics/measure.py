"""Single-core, alternating, image-to-glyph and image-to-answer measurements."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import json
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.extended_reading import Extended
from equisymbol.phrase_system import System
from equisymbol.point_page import open_cpu
from research.context_words import requests as q
from research.emit_stream_inline import cpu, receipt
from research.overlap_reading import inputs as p
from research.stream_legend import read, sha, write

PUBLIC = Path("evidence/stream-v1/visual-phrases/cpu")
OUT = PUBLIC / "result.json"
POLICY = "71dbfd99245bfd1ee915b3827389ce1795d0499cbbd59a654a13548d11e3514f"
ROSTER = "0ce05cb2bdad284912fae963fbd93461b806ba9d61e53371baab78a8a0297635"
ROUTES = ("ordinary", "point")
SETS = ("development", "long")


def inputs():
    data = read(q.OUT)
    assert sha(q.OUT) == ROSTER
    assert data["bindings"] == q.binding(data["bindings"]["selection"], data["bindings"]["exposure"])
    docs = q.verified(data["bindings"])
    assert sha(q.LEDGER) == data["pages"]
    photos = read(q.LEDGER)
    assert len(docs) == len(photos) == 385
    leaders = {}
    for row, pic in zip(docs, photos, strict=True):
        assert row["id"] == pic["id"]
        leaders.setdefault(row["key"], (row, pic))
    assert len(leaders) == 4
    selected = [k for k, _ in leaders.values()]
    first = leaders["en-news"][0]
    selected.append(
        dict(
            first, passage=" ".join([first["passage"]] * 4), id="long", questions=first["questions"][:1]
        )
    )
    prints, pages = q.paint(selected)
    calls = []
    for page, pic in zip(selected, prints, strict=True):
        long = page["id"] == "long"
        if not long:
            assert pic == leaders[page["key"]][1]
        for view in q.r.VIEWS:
            raw = pages[pic[view]]
            refs = dict(
                group="long" if long else "development",
                photo=pic[view],
                width=pic["sizes"][view][0],
                height=pic["sizes"][view][1],
                kind=page["key"],
                view=view,
                length=len(page["passage"]),
                questions=[sha256(x.encode()).hexdigest() for x in page["questions"]],
            )
            assert refs["photo"] == sha256(raw).hexdigest()
            calls.append((refs, raw, page["questions"]))
    return calls


def bind(pin):
    if not __debug__ or sha(PUBLIC / "protocol.md") != pin or pin != POLICY or sha(p.BOUND) != p.MODEL:
        raise ValueError("Require the original method registration and model")
    files = [
        f"equisymbol/{f}.py"
        for f in (
            "point_page",
            "phrases",
            "open_page",
            "phrase_system",
            "alphabet_attention",
            "page_flow",
            "phrase_execution",
            "extended_reading",
            "overlap_law",
            "visual_cache",
            "reading_session",
        )
    ]
    return dict(
        policy=pin,
        model=p.MODEL,
        development=ROSTER,
        benchmark=sha(__file__),
        code={file: sha(file) for file in files},
        torch=str(torch.__version__),
        cores=1,
    )


def signature(x):
    return sha256(
        json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()
    ).hexdigest()


def bits(x):
    v = x.detach().contiguous().numpy() if torch.is_tensor(x) else np.ascontiguousarray(x)
    return signature((str(v.dtype), v.shape, sha256(v.tobytes()).hexdigest()))


def view(page):
    raw = page.native.field.base
    optical = page.native.optical
    return dict(
        n=len(page),
        boxes=bits(raw.boxes),
        slots=bits(raw.choices),
        probability=bits(raw.confidence),
        originals=page.slice(0, len(page), original=True).fingerprint,
        working=page.slice(0, len(page)).fingerprint,
        measurements=None
        if optical is None
        else {k: bits(getattr(optical, k)) for k in ("keys", "gaps", "norm", "mean")},
    )


def replies(page, questions, long):
    if long:
        assert len(page) >= 960 and len(questions) == 1
        read = Extended(page).score(questions[0])
        out = read.report(read.combine(methods=("raw",)), "raw")
        return [out]
    assert len(page) < 960
    result = []
    for query in questions:
        state = page.observe(query)
        for erase in (False, True):
            result.append(state.answer(page.model.attention, erase=erase))
    return result


def compare(name, model, raw, questions, long):
    started = perf_counter()
    page = model.open(raw) if name == "ordinary" else open_cpu(model, raw)
    opened = perf_counter()
    answers = replies(page, questions, long)
    done = perf_counter()
    output = [
        signature(
            (
                a.left,
                a.right,
                a.probability,
                a.boxes,
                a.evidence.fingerprint,
                a.visual.fingerprint,
                a.spelling().text,
                a.spelling().holes,
            )
        )
        for a in answers
    ]
    return dict(open=opened - started, answer=done - opened, total=done - started), dict(
        view=view(page), answers=output
    )


def summarize(rows):
    groups = {}
    for tag in SETS:
        results = {}
        for route in ROUTES:
            passes = []
            for j in range(3):
                durations = [r["calls"][route] for r in rows if r["group"] == tag and r["pass_id"] == j]
                assert len(durations) == (8 if tag == SETS[0] else 2)
                passes.append({key: sum(v[key] for v in durations) for key in durations[0]})
            results[route] = dict(
                passes=passes, median={k: median(p[k] for p in passes) for k in passes[0]}
            )
        ratio = {
            k: results["ordinary"]["median"][k] / results["point"]["median"][k]
            for k in ("open", "total")
        }
        groups[tag] = dict(seconds=results, ratio=ratio)
    identical = all(row["match"] for row in rows)
    return dict(
        groups=groups,
        identical=identical,
        passed=identical and all(v["ratio"]["open"] > 1 for v in groups.values()),
    )


def main(pin):
    root = cpu()
    start = perf_counter()
    binding = bind(pin)
    if OUT.exists():
        raise ValueError("Trial is already closed")
    data = inputs()
    assert torch.get_num_threads() == 1
    t0 = perf_counter()
    m = System.load(p.BOUND, p.MODEL, device="cpu")
    t1 = perf_counter()
    warm = q.paint(
        [
            dict(
                id="warm",
                key="en-news",
                passage="A gray cat sits on a bench outside the café and watches two passers-by.",
            )
        ]
    )
    check = next(iter(warm[1].values()))
    costs = []
    for method in ROUTES:
        timing, record = compare(method, m, check, ["Where is the cat?"], False)
        if costs:
            assert record == costs[0]["record"]
        costs.append(dict(method=method, timing=timing, record=record))
    t2 = perf_counter()
    print("opened", round(t1 - t0, 3), round(t2 - t1, 3), flush=True)
    baseline = {}
    results = []
    for j in range(3):
        for i, (meta, raw, questions) in enumerate(data):
            names = ROUTES[:: (-1 if (i + j) % 2 else 1)]
            clock, records = {}, {}
            for name in names:
                elapsed, value = compare(name, m, raw, questions, meta["group"] == "long")
                clock[name] = elapsed
                records[name] = value
            saved = baseline.setdefault(meta["photo"], records["ordinary"])
            same = all(value == saved for value in records.values())
            results.append(
                dict(
                    **meta,
                    order=list(names),
                    pass_id=j,
                    match=same,
                    calls=clock,
                    signatures={k: signature(v) for k, v in records.items()},
                )
            )
            print(j, i, meta["group"], same, *(round(clock[k]["open"], 4) for k in ROUTES), flush=True)
    metrics = summarize(results)
    assert bind(pin) == binding and len(baseline) == 10
    cost = receipt(root, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        OUT,
        dict(
            bindings=binding,
            fit_read_seconds=t1 - t0,
            warm_seconds=t2 - t1,
            warm=costs,
            signatures=baseline,
            calls=results,
            summary=metrics,
            cost=cost,
        ),
    )
    print("terminal", metrics["passed"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
