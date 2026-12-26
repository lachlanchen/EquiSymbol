"""Actual unmarked scans and ordinary automatic page decomposition.

Capture both views with the same detections. The frozen order, inferred
geometry and generated answers suffice for the offline verifier.
"""

from collections import Counter
from io import BytesIO
from zipfile import ZipFile
import torch
from PIL import Image

from radial.stream_folio import png
from equisymbol.visual_dialogue import (
    reading,
    reading_edition as e,
    reading_windows as w,
    glyph_citations,
    ink,
)
from research.inline_glyphs import traces
from research.visual_library import ledger
from . import study as s
from .study import choose, c


def geometric(boxes):
    if not boxes:
        return dict(status="empty", n=0)
    if len(boxes) > 8192:
        return dict(status="oversized", n=len(boxes))
    n = len(boxes)
    optimal = w.partition(boxes)
    k = len(optimal)
    groups = [w.envelope(boxes, i * n // k, (i + 1) * n // k) for i in range(k)]
    a = max(g.need for g in optimal)
    b = max(g.need for g in groups)
    assert a <= b
    return dict(
        status="ok",
        n=n,
        k=k,
        best=a,
        equal=b,
        breaks=[g.end for g in optimal],
        areas=[list(g.box) for g in optimal],
    )


def record(archive, seen, model, sheet, request, clock):
    if sheet is None:
        return dict(status="unavailable", request=c.digest(request))
    r = model._gate.base
    start = s.tick()
    question = reading.take(request)
    q = e.question(r.proc, question)
    seen_steps = []
    ans = glyph_citations.write(
        r.net,
        r.proc,
        q,
        sheet,
        limit=192,
        before_feedback=lambda n, v: seen_steps.append(v),
    )
    assert ans.mixed.path == tuple(seen_steps)
    cost = s.tick() - start
    clock["answer_s"] += cost
    aligned = e.verify(sheet, ans)
    proof, boxes = e.printed(ans.mixed.packet)
    metadata = dict(
        status="written",
        request=c.digest(request),
        photo=ink.visual_hash(question.picture()),
        seconds=cost,
        mode=ans.mode,
        input=ledger.summary(sheet),
        answer=traces.archive(archive, seen, ans.mixed),
        inputs=ans.inputs,
        sites=ans.citations,
        aligned=aligned,
        proof=c.digest(proof),
        boxes=boxes,
    )
    return metadata


@torch.inference_mode()
def page(
    model, archive, seen, clock, index, source, photo, questions, *, shipping=False
):
    r = model._gate.base
    start = s.tick()
    expected = photo.convert("RGB")
    submitted = png(expected)
    subject = r.inspect(submitted)
    assert subject.page is not None
    raster = subject.picture()
    if raster.size != expected.size or raster.tobytes() != expected.tobytes():
        raise ValueError("Loss in submitted photograph")
    bounds = [p.box for p in subject.positions]
    read = s.tick()
    clock["ingest_s"] += read - start
    cost = geometric(bounds)
    cuts = s.tick()
    clock["partition_s"] += cuts - read
    leaf = model.columns.read(submitted)
    camera = s.tick()
    clock["camera_s"] += camera - cuts
    rows = {}
    for name in ("automatic",) if shipping else s.VIEWS:
        before = s.tick()
        if shipping:
            if leaf.status == "ready":
                sheet = e.printed_column(leaf)
            else:
                sheet = e.scan(subject, model._desk.letters.detector)
        else:
            sheet = e.printed_column(leaf, name) if leaf.status == "ready" else None
        spec = None if sheet is None else sheet.describe()
        clock["arrange_s"] += s.tick() - before
        turns = [record(archive, seen, model, sheet, q, clock) for q in questions]
        rows[name] = dict(sheet=spec, turns=turns)
    elapsed = s.tick() - start
    print(
        "sheet",
        index,
        leaf.status,
        len(leaf.items),
        len(bounds),
        round(elapsed, 3),
        flush=True,
    )
    return dict(
        index=index,
        source=source,
        submitted=c.digest(submitted),
        camera=leaf.evidence(),
        bounds=bounds,
        geometry=cost,
        views=rows,
        wall_s=elapsed,
    )


def main():
    start = s.begin("write", True)
    public = s.install()
    files = s.install(True)
    bound = s.bind(
        *files,
        s.R / "write.py",
        "research/inline_glyphs/traces.py",
        "research/visual_library/ledger.py",
        "research/sightline/checkout.py",
    )
    src = c.read(choose.OUT, s.SOURCE)
    c.verify(src["bindings"])
    assert len(src["cases"]) == 64
    results = []
    seen = set()
    gpu = {}
    clock = Counter()
    archive = s.W / "packets.zip"
    with s.opened(gpu) as model, ZipFile(archive, "x") as z, model._gate.turn():
        glyph_citations.alphabet().check(model._gate.base.proc)
        for i, (row, image) in enumerate(choose.pictures(src)):
            assert i == row["ordinal"]
            results.append(page(model, z, seen, clock, i, row["png"], image, s.pair(i)))
        for i, (path, prompts) in enumerate(s.shipping()):
            raw = path.read_bytes()
            with Image.open(BytesIO(raw)) as im:
                results.append(
                    page(
                        model,
                        z,
                        seen,
                        clock,
                        64 + i,
                        c.digest(raw),
                        im,
                        prompts,
                        shipping=True,
                    )
                )
    assert len(results) == 68
    counts = Counter()
    for row in results:
        for view in row["views"].values():
            for turn in view["turns"]:
                counts["requests"] += 1
                counts[turn["status"]] += 1
                if "inputs" in turn:
                    counts["decisions"] += len(turn["inputs"])
                    counts["pictures"] += len(turn["sites"])
                    counts["caps"] += turn["answer"]["record"]["stop"] == "cap"
    assert counts["requests"] == 264

    def stats(fs):
        return dict(count=len(fs), bytes=sum(p.stat().st_size for p in fs))

    s.publish(
        "write",
        start,
        bound,
        outputs=c.rows(s.W / "answers.jsonl.gz", results),
        packets=c.sha(archive),
        unique_packets=len(seen),
        gpu=gpu,
        counts=dict(counts),
        seconds=clock,
        public_install=stats(public),
        with_local_camera=stats(files),
    )


if __name__ == "__main__":
    main()
