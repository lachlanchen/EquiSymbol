"""Repeat the two physical routes on the four complete, prespecified corpora.

Read the same unlabelled glyphs and then the same uncut PNG. One geometry,
including every blank, is used for all four readers on each source.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.anchor_reader import AnchorReader
from research.answer_transfer import emit as large, sources
from research.visual_anchors import emit as camera
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import emit, train


RULE = "0f1d2057c8060698b56e72d60f5fe89c938fdb5e8061c8b99ff4c5c2d17828a5"
ROOT = train.PUBLIC / "transfer"
ARCHIVE = train.PRIVATE / "transfer"
FREEZE = ROOT / "freeze.json"
NAMES = emit.NAMES
VIEWS = camera.VIEWS
CODE = sorted(set((*camera.CODE, *emit.CODE, "research/pooled_reader/transfer.py")))
FILES = ("rows.gz", "answers.zip")


def inputs(freeze, anchor):
    if (
        not __debug__
        or sha(train.PUBLIC / "transfer.md") != RULE
        or sha(emit.FREEZE) != freeze
        or sha(camera.OUT) != anchor
    ):
        raise ValueError("Supply the joint image and glyph releases")
    trained = read(emit.FREEZE)["bindings"]
    assert emit.bindings(trained["trial"], trained["terminals"].values()) == trained
    prior = read(camera.OUT)["bindings"]
    assert prior == camera.verify_input(prior["fit"], prior["earlier"])
    assert prior["cohort"] == large.COHORT
    return dict(
        rule=RULE,
        readers=freeze,
        camera=anchor,
        models=trained,
        earlier=prior,
        cohort=large.COHORT,
        code={f: sha(f) for f in CODE},
    )


def models(binding, device):
    b = binding["models"]
    eye = camera.train.load(binding["earlier"]["fit"], device)
    return {
        arm: AnchorReader(train.restore(arm, pin, b["trial"], device), eye)
        for arm, pin in b["terminals"].items()
    }


def group(pipe, press, source, pictures, answers, seen, device):
    typed, q, image, _ = press.item(source)
    raw = large.png(image)
    raster = sha256(raw).hexdigest()
    assert pictures.read(raster) == raw
    original = pipe["aligned"]
    scene = original.layer.prepare(typed)
    assert scene.original.visual == typed and scene.working.visual == typed

    def record(q, scene, condition):
        results = {}
        for k, m in pipe.items():
            r = large.reading(m, q, scene, condition, device)
            if "data" in r:
                r["rgba"] = large.put(answers, seen, r.pop("data"))
            results[k] = r
        return results

    glyph = [
        dict(slot=i, ask=a, outputs=record(q[i], scene, a)) for i, a in product(range(2), large.ASK)
    ]
    try:
        scan = original.scan(raw)
        error = None
    except ValueError as e:
        error = str(e)
        scan = None
    layout = dict(error=error, visible=0)
    photos = []
    if scan is not None:
        reading = original.layer.eye.match(scan)
        layout.update(
            boxes=large.boxes(reading),
            visible=len(reading),
            spaces=list(scan.spaces),
            original=reading.original.fingerprint,
        )
    for slot, view in product(range(2), VIEWS):
        key = camera.pick(slot, view)
        details = dict(slot=slot, arm=view, link=key)
        im = None
        if scan is not None:
            start = perf_counter()
            reading = original.layer.eye.match(scan, q[key] if key is not None else None)
            im = reading.scene()
            details.update(
                assignment=list(reading.assignment),
                confidence=list(reading.confidence),
                count=sum(a is not None for a in reading.assignment),
                working=reading.working.fingerprint,
                match_ns=round((perf_counter() - start) * 1e9),
            )
        photos.append(
            dict(**details, outputs=record(q[slot], im, "erased" if view == "erased" else "aligned"))
        )
    return dict(
        id=source["id"],
        key=source["key"],
        raster=raster,
        questions=[a.fingerprint for a in q],
        image=layout,
        typed=typed.fingerprint,
        glyph=glyph,
        image_rows=photos,
    )


def for_arm(doc, name):
    if name not in NAMES:
        raise ValueError(name)
    records = []
    for row in doc["image_rows"]:
        rec = {k: v for k, v in row.items() if k != "outputs"}
        records.append(dict(**rec, result=row["outputs"][name]))
    return {k: doc[k] for k in ("id", "key", "raster", "questions", "image")} | dict(records=records)


def signals(page):
    """All learned camera decisions without elapsed time or answer proposals."""
    rows = [{k: v for k, v in x.items() if k not in ("match_ns", "result")} for x in page["records"]]
    return page | dict(records=rows, image={k: v for k, v in page["image"].items() if k != "scan_ns"})


def frozen(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Require transfer SHA before comparison")
    proof = read(FREEZE)
    b = proof["bindings"]
    assert b == inputs(b["readers"], b["camera"])
    assert proof["files"] == {k: sha(ARCHIVE / k) for k in FILES}
    return proof, list(load_rows(ARCHIVE / "rows.gz", proof["files"]["rows.gz"]))


@torch.inference_mode()
def main(freeze, anchor):
    begin = perf_counter()
    if FREEZE.exists() or ARCHIVE.exists():
        raise FileExistsError(FREEZE)
    train.bounds(20, True)
    large.old.prior.base.previous.fit.data.lens.numerical()
    b = inputs(freeze, anchor)
    records = sources.inputs(b["cohort"])
    _, previous = camera.closed(anchor)
    press = large.Press()
    with train.job(0.64) as gpu, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert gpu.world == 1
        initial = train.energy(gpu.gpus)
        pipe = models(b, gpu.device)
        assert tuple(pipe) == NAMES
        folder = Path(tmp)
        seen = set()
        docs = []
        counts = Counter()
        with ZipFile(large.STORE / "pages.zip") as pictures, ZipFile(
            folder / "answers.zip", "x", compression=ZIP_DEFLATED
        ) as answers:
            for j, (source, ref) in enumerate(zip(records, previous, strict=True), 1):
                doc = group(pipe, press, source, pictures, answers, seen, gpu.device)
                assert signals(for_arm(doc, "aligned")) == signals(ref)
                for r in (*doc["glyph"], *doc["image_rows"]):
                    assert tuple(r["outputs"]) == NAMES
                    counts.update(a.get("error", "response") for a in r["outputs"].values())
                docs.append(doc)
                if j % 32 == 0:
                    print("returned", j, counts.total(), round(perf_counter() - begin, 3), flush=True)
            assert set(pictures.namelist()) == {d["raster"] for d in docs}
        assert len(docs) == 256 and counts.total() == 12288
        save_rows(folder / "rows.gz", docs)
        assert b == inputs(freeze, anchor)
        record = dict(
            bindings=b,
            pages=len(docs),
            calls=counts.total(),
            totals=dict(counts),
            distinct=len(seen),
            files={k: sha(folder / k) for k in FILES},
            board=[initial, train.energy(gpu.gpus)],
            cost=train.original.guard(begin),
        )
        folder.rename(ARCHIVE)
        write(FREEZE, record)
        print("transfer", dict(counts), sha(FREEZE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
