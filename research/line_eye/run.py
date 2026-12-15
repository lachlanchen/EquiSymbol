"""Seal whole page observations before reading a single subject or paragraph reference."""

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter

import torch

from equisymbol.lines import LineReader
from equisymbol.relations import alphabet
from equisymbol.library import Dictionary, library
from equisymbol.optics import press
from radial.ilm.paper import photo
from radial.stream_deictic import LIMIT
from research.line_eye import train, reading, sources as data
from research import read_ilm_screens as former
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_runtime import job

PARAGRAPHS = "1415aec4fa4e71d2dfe3393b91fd708839e5fcdd472dc51f5c1abd2232cfc14e"
COHORTS = ("earlier", "browser", "paragraph")
VIEWS = ("direct", "working")
MODULES = (
    "research/line_eye/run.py",
    "research/line_eye/reading.py",
    "radial/ilm/line_boxes.py",
    "equisymbol/lines.py",
)
NOTE = data.PUBLIC / "freeze.json"
COUNT = 4720


def path(arm):
    if arm not in train.net.METHODS:
        raise ValueError("Unregistered method")
    return data.LOCAL / (arm + ".jsonl.gz")


def verify_fits(pins):
    if len(pins) != len(train.net.METHODS):
        raise ValueError("Supply symbol, predict, exchange and flat in order")
    out = {k: train.verified(k, pin) for k, pin in zip(train.net.METHODS, pins, strict=True)}
    ref = out["symbol"]
    assert ref["parameters"]["total"] == 247220 and out["flat"]["parameters"]["total"] == 3004930
    assert out["predict"]["teacher"] == out["exchange"]["teacher"]
    for row in out.values():
        assert row["initial"] == ref["initial"]
        for u, v in zip(row["history"], ref["history"], strict=True):
            for k in ("order", "rng", "epoch", "steps", "learning_rate"):
                assert u[k] == v[k]
            for k in ("positions", "hidden"):
                assert u["stats"][k] == v["stats"][k]
    return out


def binding(pins):
    a = verify_fits(pins)
    assert sha(reading.NOTE) == PARAGRAPHS
    return dict(
        plan=train.PLAN,
        study=train.BROWSER,
        history=former.bindings(data.HISTORY),
        prose=PARAGRAPHS,
        code={k: sha(k) for k in MODULES},
        limit=LIMIT,
        training={
            k: dict(receipt=pin, binary=a[k]["weights"])
            for k, pin in zip(train.net.METHODS, pins, strict=True)
        },
    )


def roster():
    for row, face, key, png in data.old.sources(data.HISTORY):
        yield "earlier", row["example"], face, key, png
    for j, (case, png) in enumerate(data.impressions(train.BROWSER)):
        yield "browser", j, case["face"], case["png"], png
    for i, face, key, png in reading.pages(PARAGRAPHS):
        yield "paragraph", i, face, key, png


def signature(c, i, face, key):
    return dict(cohort=c, index=i, face=face, png=key)


def address(q, reader, cohort):
    state = q.working
    a = dict(ink=state.fingerprint)
    if cohort == "paragraph":
        return a
    if len(state) > LIMIT:
        return dict(**a, status="too_long")
    if cohort == "earlier":
        v = q.visit(reader)
        r = v.reference
        a.update(
            entry=v.entry.identity if v.entry else None,
            page=v.entry.page.fingerprint if v.entry else None,
        )
    else:
        r = reader.select(state)
    source = q.restore(r)
    a.update(
        status="ok",
        reference=r.record(),
        crop=source.visual.fingerprint,
        boxes=[k["box"] for k in source.origin],
    )
    return a


def measure(reader, eye, cohort, png):
    start = perf_counter()
    try:
        q = eye.local(png)
    except ValueError as err:
        if str(err) not in ("No lines detected", "No glyphs detected", "Image band exceeds limit"):
            raise
        return dict(status=str(err), seconds=perf_counter() - start)
    local = perf_counter()
    z = eye.refine(q)
    refined = perf_counter()
    assert z.original is q.original
    # Each lens can choose a different slot, but the physical evidence must be identical.
    assert all(v is None for a in (q.original, q.working, z.working) for v in a.doc.readings)
    h = address(q, reader, cohort)
    g = address(z, reader, cohort)
    selected = perf_counter()
    index = [[r["line"], [list(b) for b in r["boxes"]]] for r in q.original.doc.index]
    decisions = [
        [
            t.time,
            t.center,
            t.advance,
            t.presence,
            t.space,
            t.digits,
            t.errors,
            t.confidence,
            t.local,
            t.uncertain,
            t.slot,
            None
            if t.optical is None
            else (
                t.optical.position,
                t.optical.score,
                t.optical.other,
                t.optical.runner_up,
                t.optical.gap,
            ),
        ]
        for t in z.hits
    ]
    pix = photo(png)
    full = sha256(pix.tobytes()).hexdigest()
    assert all(doc["source"] == full for doc in q.original.doc.index)
    return dict(
        status="ok",
        size=pix.size,
        source=full,
        raw=q.original.fingerprint,
        rectangles=index,
        letters=decisions,
        direct=h,
        working=g,
        local=local - start,
        secondary=refined - local,
        queries=selected - refined,
        seconds=selected - start,
    )


def stream(reader, eye, counters, arm):
    counts = Counter()
    for j, (c, i, face, key, png) in enumerate(roster()):
        assert sha256(png).hexdigest() == key
        obs = measure(reader, eye, c, png)
        counts[c] += 1
        counters["all"] += 1
        counters[obs["status"]] += 1
        if obs["status"] == "ok":
            counters["regions"] += len(obs["letters"])
            counters["offered"] += sum(int(v[9]) for v in obs["letters"])
            counters["optical"] += sum(int(v[11] is not None and v[11][-1] > 0) for v in obs["letters"])
            for k in ("local", "secondary", "queries"):
                counters[k] += obs[k]
        yield dict(**signature(c, i, face, key), **obs)
        if (j + 1) % 128 == 0:
            print(arm, j + 1, counts, flush=True)
    assert counts == dict(zip(COHORTS, (2048, 2048, 624), strict=True))


def seal(pin):
    if not pin or sha(NOTE) != pin:
        raise ValueError("Expected signed observations")
    m = read(NOTE)
    signed = m["bindings"]
    assert binding([signed["training"][k]["receipt"] for k in train.net.METHODS]) == signed
    assert all(
        m["methods"][k]["stats"]["all"] == COUNT and sha(path(k)) == m["methods"][k]["sha"]
        for k in train.net.METHODS
    )
    return m


def records(m, k):
    return load_rows(path(k), m["methods"][k]["sha"])


def main(*pins):
    start = perf_counter()
    if NOTE.exists() or any(path(k).exists() for k in train.net.METHODS):
        raise FileExistsError("Preserve the original readings")
    binds = binding(pins)
    results = {}
    with job(0.7) as gpu, Dictionary(former.DIR) as library_data:
        assert gpu.world == 1
        before = energy(gpu.gpus)
        reader = library(library_data, device=gpu.device)
        canonical = press()
        assert canonical.fingerprint == train.REF
        symbols = alphabet(canonical, device=gpu.device)
        assert symbols.slots == tuple(range(train.net.ALPHABET - 1))
        start_read = perf_counter()
        print("ready", start_read - start, flush=True)
        for k in train.net.METHODS:
            t = perf_counter()
            eye = LineReader(
                train.files(k)[1],
                binds["training"][k]["binary"],
                device=gpu.device,
                reference=canonical,
                index=symbols,
            )
            collect = Counter()
            digest = save_rows(path(k), stream(reader, eye, collect, k))
            torch.cuda.synchronize()
            assert sha(path(k)) == digest and collect["all"] == COUNT
            results[k] = dict(stats=dict(collect), seconds=perf_counter() - t, sha=digest)
            print("complete", k, results[k], flush=True)
        cost = resources(start)
        after = energy(gpu.gpus)
        assert cost["wall_seconds"] < 10800 and cost["allocated"] < 18 * (1 << 30) and cost["swap"] == 0
        assert binding(pins) == binds
        write(
            NOTE,
            dict(
                bindings=binds,
                methods=results,
                board=[before, after],
                startup=start_read - start,
                cost=cost,
            ),
        )
    print("terminal", sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
