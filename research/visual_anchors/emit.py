"""Use the pinned terminal reader with four camera conditions before grading."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.anchor_reader import AnchorReader
from research.answer_transfer import emit as large, sources
from research.answer_prediction import train as reader
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, write, sha
from . import train

VIEWS = ("linked", "raw", "swapped", "erased")
OUT = train.PUBLIC / "freeze.json"
STORE = train.PRIVATE / "answers"
FILES = ("rows.gz", "answers.zip")
CODE = sorted(
    set([*large.CODE, *train.CODE, "equisymbol/anchor_reader.py", "research/visual_anchors/emit.py"])
)


def verify_input(fit, earlier):
    if not __debug__ or sha(train.FIT) != fit or sha(large.OUT) != earlier:
        raise ValueError("Need the fitted camera and the original rendered comparison")
    model = read(train.FIT)
    assert model["bindings"] == train.bindings(train.PROTOCOL)
    assert model["weights"] == sha(train.WEIGHTS) and model["steps"] == train.SCHEDULE
    prior = read(large.OUT)
    b = prior["bindings"]
    assert b == large.binding(large.COHORT, b["earlier"])
    assert prior["files"]["pages.zip"] == sha(large.STORE / "pages.zip")
    return dict(
        fit=fit,
        earlier=earlier,
        reader=b["models"]["terminals"]["predict"],
        trial=b["models"]["trial"],
        cohort=b["cohort"],
        code={p: sha(p) for p in CODE},
    )


def restore(b, device):
    camera = train.load(b["fit"], device)
    selector = reader.restore("predict", b["reader"], b["trial"], device)
    return AnchorReader(selector, camera)


def pick(slot, mode):
    return slot if mode == "linked" else 1 - slot if mode == "swapped" else None


def conditions(scan, pipe, q, im, slot, arm, device):
    link = pick(slot, arm)
    controls = "erased" if arm == "erased" else "aligned"
    if scan is None:
        return dict(slot=slot, arm=arm, link=link, result=dict(error="camera"))
    large.time.sync(device)
    start = perf_counter_ns()
    reading = pipe.layer.eye.match(scan, q[link] if link is not None else None)
    scene = reading.scene()
    large.time.sync(device)
    attach = perf_counter_ns() - start
    assert scene.original is scan.original and len(im["boxes"]) == len(reading)
    ans = large.reading(pipe, q[slot], scene, controls, device)
    return dict(
        slot=slot,
        arm=arm,
        link=link,
        match_ns=attach,
        count=sum(a is not None for a in reading.assignment),
        assignment=reading.assignment,
        confidence=reading.confidence,
        working=reading.working.fingerprint,
        result=ans,
    )


def page(pipe, queries, png, record, device, archive, seen):
    large.time.sync(device)
    start = perf_counter_ns()
    try:
        scan = pipe.scan(png)
        error = None
    except ValueError as ex:
        scan = None
        error = str(ex)
    large.time.sync(device)
    im = dict(error=error, scan_ns=perf_counter_ns() - start, visible=0)
    if scan is not None:
        raw = pipe.layer.eye.match(scan, None)
        im.update(
            boxes=large.boxes(raw),
            visible=len(raw),
            spaces=scan.spaces,
            original=raw.original.fingerprint,
        )
    records = []
    for slot in range(2):
        for arm in VIEWS:
            row = conditions(scan, pipe, queries, im, slot, arm, device)
            out = row["result"]
            if "data" in out:
                out["rgba"] = large.put(archive, seen, out.pop("data"))
            records.append(row)
    return dict(
        id=record["id"],
        key=record["key"],
        raster=sha256(png).hexdigest(),
        questions=[q.fingerprint for q in queries],
        image=im,
        records=records,
    )


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Need pinned outputs")
    doc = read(OUT)
    b = doc["bindings"]
    assert b == verify_input(b["fit"], b["earlier"])
    assert doc["files"] == {k: sha(STORE / k) for k in FILES}
    return doc, list(load_rows(STORE / "rows.gz", doc["files"]["rows.gz"]))


@torch.inference_mode()
def main(fit, earlier):
    t = perf_counter()
    if OUT.exists() or STORE.exists():
        raise FileExistsError(OUT)
    train.PRIVATE.mkdir(exist_ok=True, parents=True)
    train.bounds(20, True)
    large.old.prior.base.previous.fit.data.lens.numerical()
    bound = verify_input(fit, earlier)
    inputs = sources.inputs(bound["cohort"])
    with reader.job(0.64) as gpu, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert gpu.world == 1
        before = reader.energy(gpu.gpus)
        press = large.Press()
        device = gpu.device
        large.time.sync(device)
        now = perf_counter()
        pipe = restore(bound, device)
        large.time.sync(device)
        delay = perf_counter() - now
        folder = Path(tmp)
        answers = []
        seen = set()
        with ZipFile(large.STORE / "pages.zip") as pictures, ZipFile(
            folder / "answers.zip", "x", compression=ZIP_DEFLATED
        ) as archive:
            pages = set()
            for i, item in enumerate(inputs, 1):
                _, qs, image, _ = press.item(item)
                png = large.png(image)
                r = page(pipe, qs, png, item, device, archive, seen)
                assert pictures.read(r["raster"]) == png
                pages.add(r["raster"])
                answers.append(r)
                if i % 32 == 0:
                    print("pages", i, round(perf_counter() - t, 2), flush=True)
            assert set(pictures.namelist()) == pages
        counts = Counter(
            r["result"].get("error", "response") for item in answers for r in item["records"]
        )
        assert len(answers) == 256 and counts.total() == len(answers) * 8
        save_rows(folder / "rows.gz", answers)
        doc = dict(
            bindings=bound,
            files={k: sha(folder / k) for k in FILES},
            pages=len(answers),
            returns=counts.total(),
            cases=dict(counts),
            distinct=len(seen),
            load_seconds=delay,
            board=[before, reader.energy(gpu.gpus)],
            cost=train.guard(t),
        )
        assert bound == verify_input(fit, earlier)
        folder.rename(STORE)
        write(OUT, doc)
        print(sha(OUT), counts, doc["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
