"""Rebuild the integer activation, project both channels, and intervene on every letter."""

from __future__ import annotations
from hashlib import sha256
from time import perf_counter
from collections import defaultdict, Counter
import sys

import numpy as np
import torch

from radial.stream_brush_carrier import Camera, COUNT, Q, OFFSET
from radial.stream_field import walsh
from research import measure_stream_brush_memory as m
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.emit_stream_inline import cpu, receipt

PLAN = "757ec5a7a78bf245b1c33948307fc5d56f36220f91eb31646ab8f893a6637532"
PUB = m.OUT.parent / "carrier"
HOME = m.HOME.parent / "carrier"
BASE = m.OUT / "result.json"


def digest(v):
    return sha256(v).hexdigest()


def pins(prior):
    if not __debug__ or sha(PUB / "plan.md") != PLAN or sha(BASE) != prior:
        raise ValueError("Unrecognized projection")
    lock = read(BASE)
    assert lock["bound"] == m.bind() and lock["n"] == 7020
    files = [
        __file__,
        "radial/stream_brush_carrier.py",
        "research/measure_stream_brush_memory.py",
        "radial/stream_folio.py",
        "tests/test_stream_brush_carrier.py",
    ]
    return dict(
        plan=PLAN,
        projection=prior,
        original=m.bind(),
        code={str(f).split("/")[-1]: sha(f) for f in files},
        implementation="deferred" if lock["desktop"] else "expanded",
    )


def tally(rows):
    previous = {}
    pairs = 0
    distinct = set()
    changes = Counter()
    sample = {}
    for r in rows:
        g = r["before"]["guesses"]
        if g:
            sample.setdefault(g[0], r["file"])
            if r["file"] != sample[g[0]] and r["rgba"] != previous[g[0]]:
                pairs += 1
                distinct.add(g[0])
            previous.setdefault(g[0], r["rgba"])
        changes[r["after"]["decision"]] += 1
    return dict(
        n=len(rows),
        exact=sum(r["identical"] for r in rows),
        interventions=sum(r["edit"] is not None for r in rows),
        changed=sum(r["edit"] is not None and r["edit"]["altered"] for r in rows),
        invalid=sum(not r["parity"] for r in rows),
        vs_archive=sum(not r["old"] for r in rows),
        decision=changes,
        same_winner_different_raster=pairs,
        shared_names=len(distinct),
        worst={k: max(r[k] for r in rows) for k in ("logit_error", "error", "confidence")},
        bytes={
            k: dict(
                total=sum(r[k] for r in rows),
                minimum=min(r[k] for r in rows),
                maximum=max(r[k] for r in rows),
                median=float(np.median([r[k] for r in rows])),
            )
            for k in ("raw", "wire", "activation")
        },
        blocks=Counter(r["blocks"] for r in rows),
        duration={
            k: dict(
                total=sum(r["seconds"][k] for r in rows),
                median=float(np.median([r["seconds"][k] for r in rows])),
            )
            for k in rows[0]["seconds"]
        },
    )


def check(layer, predicted, r, raw, ref):
    t = perf_counter()
    field = layer.capture(predicted)
    t1 = perf_counter()
    check = layer.inspect(field)
    t2 = perf_counter()
    wire = check.to_bytes()
    t3 = perf_counter()
    replay = layer.from_bytes(wire)
    field2 = replay.field
    t4 = perf_counter()
    before = predicted.summary()
    answer = check.reading.summary()
    assert replay.reading.summary() == answer and replay.changed is None
    assert np.array_equal(field, field2)
    assert before["rgba"] == r["rgba"] == digest(raw) and r["size"] == before["size"]
    equal = check.reading.glyph.rgba == replay.reading.glyph.rgba == raw and r["size"] == answer["size"]
    assert equal
    err = m.delta(before, answer)
    maximum = 0.0
    intervention = None
    if predicted.field is not None:
        logits = walsh(predicted.field[None])[0, :COUNT].numpy()
        maximum = float(np.abs(check.logits - logits).max())
        assert maximum <= 0.5 / Q
        winner = layer.indices[answer["guesses"][0]]
        index = (winner + 1) % COUNT
        target = layer.letters[index]
        edited = layer.intervene(field2, target)
        readout = layer.inspect(edited)
        assert readout.reading.text == readout.reading.guesses[0] == target and readout.changed == index
        assert readout.raster == check.raster and readout.reading.glyph.rgba == raw
        diff = readout.coefficients - replay.coefficients
        assert np.count_nonzero(diff) == 1 and diff[index] == OFFSET
        assert np.array_equal(layer.intervene(edited), field)
        intervention = dict(
            index=index,
            altered=readout.reading.guesses[0] != answer["guesses"][0],
            edited=digest(edited),
            status=readout.reading.decision,
        )
    t5 = perf_counter()
    return dict(
        index=ref["index"],
        file=r["sha"],
        dataset=r["corpus"],
        before=before,
        after=answer,
        rgba=r["rgba"],
        parity=err["identity"],
        old=m.identity(ref["reading"]) == m.identity(answer),
        identical=equal,
        logit_error=maximum,
        error=err["difference"],
        confidence=err["confidence"],
        raw=len(raw),
        activation=field.nbytes,
        blocks=len(field),
        contents=digest(field),
        wire=len(wire),
        packet=digest(wire),
        edit=intervention,
        seconds=dict(
            pack=t1 - t, inspect=t2 - t1, encode=t3 - t2, restore=t4 - t3, audit_and_edit=t5 - t4
        ),
    )


@torch.inference_mode()
def main(prior):
    t0 = perf_counter()
    cg = cpu()
    out = PUB / "result.json"
    private = HOME / "checks.jsonl.gz"
    assert not out.exists() and not private.exists()
    bound = pins(prior)
    camera = Camera(m.BACKENDS[bound["implementation"]].load(m.MODEL, m.CARD), m.CARD)
    rows = []
    totals = defaultdict(list)
    elapsed = 0

    def chunk(batch):
        nonlocal elapsed
        st = perf_counter()
        readings = camera.reader.batch([im for _, im, _ in batch], field=True)
        elapsed += perf_counter() - st
        for (entry, im, ref), predicted in zip(batch, readings, strict=True):
            assert entry["sha"] == ref["file"] and ref["index"] == len(rows)
            got = check(camera.layer, predicted, entry, im.convert("RGBA").tobytes(), ref)
            totals[entry["corpus"]].append(got)
            rows.append(got)

    batch = []
    for item, v in zip(
        m.image_rows(m.SOURCE), load_rows(m.PRIOR, read(m.FROZEN)["answers"]), strict=True
    ):
        batch.append((*item, v))
        if len(batch) == 32:
            chunk(batch)
            batch = []
            if len(rows) % 320 == 0:
                print(len(rows), round(perf_counter() - t0, 3), flush=True)
    if batch:
        chunk(batch)
    assert len(rows) == 7020 and bound == pins(prior)
    HOME.mkdir(exist_ok=True, parents=True)
    summary = tally(rows)
    ok = (
        summary["exact"] == 7020
        and summary["invalid"] == summary["vs_archive"] == 0
        and summary["changed"] == summary["interventions"]
    )
    write(
        out,
        dict(
            inputs=bound,
            total=summary,
            by_dataset={k: tally(group) for k, group in totals.items()},
            reader_seconds=elapsed,
            private=save_rows(private, rows),
            resources=receipt(cg, t0),
            eligible=ok,
        ),
    )
    print("checked", ok, sha(out), summary["invalid"], summary["worst"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
