"""Collect all test decisions without opening response annotations."""

from __future__ import annotations
import os
import sys
from time import perf_counter_ns as clock
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from equisymbol.visual_dialogue import latent_return as m
from research.bilingual_evidence import frame, source, edition, study as est
from research.conditional_ink import emit as observed, seal as previous
from research.reading_field import study as gpu
from . import fit, study as s
from .study import c

LEARNED = (*m.ARMS, "exchanged", "rotated")
ARMS = (*LEARNED, "eye")
RESULT = s.W / "issued.jsonl.gz"
FIELDS = s.W / "fields.f32"
LAYOUT = (len(LEARNED), m.GROUPS)


def restored(training, release):
    meta, h = fit.fitted(training)
    rows, dense, b = previous.closed(release)
    assert dense["fit"] == s.PINS[str(previous.s.path("fit"))]
    bound = (
        h
        | b
        | s.bind(
            s.R / "emit.py",
            "research/conditional_ink/seal.py",
            "research/conditional_ink/emit.py",
        )
    )
    assert all(inputs.items() <= bound.items() for inputs in (h, b))
    return meta, rows, dense, bound


def batches(rows, dense):
    for batch, path in frame.groups(observed.PATH, rows, dense, pixels=True):
        with ZipFile(path) as z:
            for turn in batch:
                i = turn["ordinal"]
                row = rows[i]
                frame.aligned(row, turn)
                assert turn["donor"] == row["donor"]
                d = observed.arrays(z, i, turn["arrays"])
                yield row, turn, d


def stamp_tensor(x):
    return c.digest(x.detach().cpu().numpy().tobytes())


CHANGES = s.W / "optical-differences.zip"
BASE = ("boxes", "blank", "question", "foreign_q")


def verify_grid(i, record, original, rows, z):
    """Keep all numerical differences from a repeated optical pass without duplicating exact fields."""
    if not np.array_equal(original["ids"], rows["ids"]):
        raise ValueError("Inconsistent eligibility")
    k = []
    for name in BASE:
        array = rows[name].astype(original[name].dtype, copy=False)
        if array.shape != original[name].shape or not np.isfinite(array).all():
            raise ValueError("Invalid repeated field")
        raw = array.tobytes()
        if raw != original[name].tobytes():
            from zipfile import ZipInfo

            k.append(name)
            z.writestr(ZipInfo(f"{i}/{name}"), raw)
    record["replayed_changes"] = k


def amend(x, raw, z):
    d = {k: raw[k] for k in ("ids", *BASE)}
    for key in x["replayed_changes"]:
        assert key in BASE
        old = raw[key]
        b = z.read(str(x["ordinal"]) + "/" + key)
        d[key] = np.frombuffer(b, dtype=old.dtype).reshape(old.shape)
        assert b != old.tobytes()
    return d


@torch.inference_mode()
def issue(row, donor, img, eye, dino, heads):
    a = clock()
    view = m.inspect(eye, dino, img)
    plane = view.page
    cache = clock()
    qs = [m.ask(eye, view, observed.question(source)) for source in (row, donor)]
    data = dict(
        ids=plane.ids,
        boxes=plane.boxes,
        blank=plane.blank,
        question=qs[0].change,
        foreign_q=qs[1].change,
    )
    entries = {}
    ink = observed.Original(img)
    fields = []
    qtime = clock()
    for name in ARMS:
        net = heads.get(name, heads["predict"])
        ask = qs[int(name == "exchanged")]
        if name == "eye":
            ix, rounded = int(ask.scores.argmax()), False
        else:
            z = m.predict(
                net, view, ask, no_scene=name == "no_scene", rotate=name == "rotated"
            )
            fields.append(z)
            ix, rounded = m.choose(plane.ids, ask.scores, z)
        entries[name] = dict(
            choice=ix,
            site=int(plane.ids[ix]),
            rounded_tie=rounded,
            **ink.take(plane.boxes[ix]),
        )
    end = clock()
    packed = np.stack(fields).astype("<f4", copy=False)
    assert packed.shape == LAYOUT
    return (
        dict(
            **frame.record(row),
            language=row["language"],
            donor=row["donor"],
            sites=len(plane.ids),
            cue=[c.digest(q.tile.tobytes()) for q in qs],
            features=[stamp_tensor(item) for q in qs for item in q.seen],
            context=stamp_tensor(view.patches),
            fields=c.digest(packed.tobytes()),
            arms=entries,
            ns=dict(
                page=cache - a, both_questions=qtime - cache, all_heads=end - qtime
            ),
        ),
        packed,
        data,
    )


def main(training, release):
    t = s.begin("emit")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    meta, rows, dense, bound = restored(training, release)
    info = {}
    total = n = 0
    with gpu.device(info) as device:
        eye = m.field.load(device=device, sha=dense["weights"])
        dino = m.scene.load(device)
        heads = {k: m.head(k, device, meta["arms"][k]["weights"]) for k in m.ARMS}
        assert (
            sum(
                t.numel()
                for net in (eye, dino, heads["predict"])
                for t in net.parameters()
            )
            == meta["combined"]
        )

        def stream():
            nonlocal total, n
            with ZipFile(edition.original("test.zip")) as photos, FIELDS.open(
                "xb"
            ) as fd, ZipFile(CHANGES, "x") as z:
                for row, turn, d in batches(rows, dense):
                    assert row["ordinal"] == n
                    photo = source.photo(photos, row)
                    record, outputs, values = issue(
                        row, rows[row["donor"]], photo, eye, dino, heads
                    )
                    verify_grid(n, record, d, values, z)
                    record["arrays"] = turn["arrays"]
                    fd.write(outputs.tobytes())
                    total += len(values["ids"])
                    n += 1
                    yield record
                    if n % 250 == 0:
                        print(n, total, flush=True)
                fd.flush()
                os.fsync(fd.fileno())

        digest = c.rows(RESULT, stream())
    assert n == est.N and FIELDS.stat().st_size == 4 * n * np.prod(LAYOUT)
    s.publish(
        "emit",
        t,
        bound,
        fit=training,
        previous=release,
        issued=digest,
        fields=c.sha(FIELDS),
        changes=c.sha(CHANGES),
        arms=list(ARMS),
        questions=n,
        sites=total,
        gpu=info,
        no_test_reference=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
