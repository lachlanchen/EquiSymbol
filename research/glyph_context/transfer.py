"""Repeat the two physical routes on the four complete, prespecified corpora.

Read the same unlabelled glyphs and then the same uncut PNG. One geometry,
including every blank, is used for all four readers on each source.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.anchor_reader import AnchorReader
from research.answer_transfer import emit as large, sources
from research.visual_anchors import emit as camera
from research.pooled_reader.transfer import signals
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import emit, train


RULE = train.index.METHOD
ROOT = train.PUBLIC / "transfer"
ARCHIVE = train.PRIVATE / "transfer"
FREEZE = ROOT / "freeze.json"
NAMES = emit.NAMES
VIEWS = large.VIEWS
CODE = sorted(
    set(
        (
            *camera.CODE,
            *emit.CODE,
            "research/glyph_context/transfer.py",
            "research/pooled_reader/transfer.py",
        )
    )
)
FILES = ("rows.gz", "answers.zip")


def inputs(freeze, anchor):
    if (
        not __debug__
        or sha(train.PUBLIC / "methods.md") != RULE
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
    earlier = binding["models"]
    layer = large.VisualInput(device=device, match=False)
    nets = {k: train.restore(k, v, earlier["trial"], device) for k, v in earlier["terminals"].items()}
    lines = {k: large.AnswerPipeline(m, device=device, layer=layer) for k, m in nets.items()}
    small = camera.train.load(binding["earlier"]["fit"], device)
    sense = AnchorReader(nets["shared"], small)
    return lines, sense


def unchanged(photo, previous):
    return {k: v for k, v in photo.items() if k != "ns"} == {
        k: v for k, v in previous.items() if k != "ns"
    }


def group(pipe, alternate, press, source, pictures, answers, seen, device):
    typed, q, image, _ = press.item(source)
    raw = large.png(image)
    raster = sha256(raw).hexdigest()
    assert pictures.read(raster) == raw
    layer = pipe["shared"].layer
    glyph = layer.prepare(typed)
    assert glyph.original.visual == typed and glyph.working.visual == typed
    photo, layout = large.observation(layer, raw, device)
    if photo is not None:
        check = image.convert("RGBA")
        assert all(
            large.Glyph.from_image(check.crop(b)) == c
            for b, c in zip(layout["boxes"], photo.original.cells, strict=True)
        )
    items = []
    for view, i, condition in product(VIEWS, range(2), large.ASK):
        scene = glyph if view == "glyph" else photo
        arms = {}
        for name, m in pipe.items():
            result = large.reading(m, q[i], scene, condition, device)
            if "data" in result:
                result["rgba"] = large.put(answers, seen, result.pop("data"))
            arms[name] = result
        items.append(dict(view=view, slot=i, question=condition, arms=arms))
    other = camera.page(alternate, q, raw, source, device, answers, seen)
    return dict(
        id=source["id"],
        key=source["key"],
        typed=typed.fingerprint,
        raster=raster,
        questions=[p.fingerprint for p in q],
        image=layout,
        records=items,
        small=other,
    )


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
    _, base = large.closed(b["earlier"]["earlier"])
    press = large.Press()
    with train.job(0.64) as gpu, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert gpu.world == 1
        initial = train.energy(gpu.gpus)
        pipe, alternate = models(b, gpu.device)
        assert tuple(pipe) == NAMES
        folder = Path(tmp)
        seen = set()
        docs = []
        counts = Counter()
        with ZipFile(large.STORE / "pages.zip") as pictures, ZipFile(
            folder / "answers.zip", "x", compression=ZIP_DEFLATED
        ) as answers:
            for j, (source, ref, old) in enumerate(zip(records, previous, base, strict=True), 1):
                doc = group(pipe, alternate, press, source, pictures, answers, seen, gpu.device)
                assert all(doc[k] == old[k] for k in ("id", "key", "typed", "raster", "questions"))
                assert unchanged(doc["image"], old["image"])
                assert signals(json.loads(json.dumps(doc["small"]))) == signals(ref)
                for r in doc["records"]:
                    assert tuple(r["arms"]) == NAMES
                    counts.update(a.get("error", "response") for a in r["arms"].values())
                counts.update(r["result"].get("error", "response") for r in doc["small"]["records"])
                docs.append(doc)
                if j % 32 == 0:
                    print("returned", j, counts.total(), round(perf_counter() - begin, 3), flush=True)
            assert set(pictures.namelist()) == {d["raster"] for d in docs}
        assert len(docs) == 256 and counts.total() == 10240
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
