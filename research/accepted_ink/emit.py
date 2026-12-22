"""Read the two printed inputs without using spelling, answer cues or annotations."""

from __future__ import annotations
import os
import sys
from time import perf_counter_ns as clock
from zipfile import ZipFile

import numpy as np
import torch
from equisymbol.visual_dialogue import accepted_ink as m
from research.bilingual_evidence import frame, source, edition, study as est
from research.conditional_ink import emit as observed, seal as previous
from research.surface_decision import seal as agreed
from . import fit, study as s
from .study import c

LEARNED = (*m.NAMES, "exchanged")
ARMS = (*LEARNED, "peak", "overlap")
RESULT = s.W / "issued.jsonl.gz"
FIELDS = s.W / "logits.f32"


def restored(training, release):
    meta, h = fit.fitted(training)
    prior, b, issued, probes = agreed.close(release)
    rows, dense, bind = previous.closed(prior["field"])
    assert dense["fit"] == s.PINS[str(previous.s.path("fit"))]
    bound = h | b | bind | s.bind(s.R / "emit.py", "research/surface_decision/seal.py")
    assert all(inputs.items() <= bound.items() for inputs in (h, b, bind))
    return meta, rows, dense, issued, probes, bound


def batches(rows, dense, issued, probes):
    for batch, path in frame.groups(observed.PATH, rows, dense, pixels=True):
        with ZipFile(path) as z:
            for turn in batch:
                i = turn["ordinal"]
                r = rows[i]
                for item in (probes[i], issued[i], turn):
                    frame.aligned(r, item)
                assert (
                    turn["arrays"] == issued[i]["arrays"]
                    and turn["donor"] == r["donor"] == issued[i]["donor"]
                )
                d = observed.arrays(z, i, turn["arrays"])
                yield r, turn, d, issued[i]["arms"], probes[i]["supports"]["question"]


def observed_inputs(turn, d):
    boxes, ids = d["boxes"], d["ids"]
    return np.stack(
        [
            m.features(turn["size"], turn["paper"], ids, boxes, d["blank"], d[k])
            for k in ("question", "foreign_q")
        ]
    )


@torch.inference_mode()
def answer(heads, x, ids):
    # Use exactly the same singleton observation layout as the public command.
    sample = torch.from_numpy(x)
    outputs = []
    arms = {}
    for name in LEARNED:
        key, slot = ("reference", 1) if name == "exchanged" else (name, 0)
        scores = heads[key](sample[slot : slot + 1])[0].cpu().numpy()
        outputs.append(scores)
        arms[name] = m.action(key, scores, ids)
    batch = np.array(outputs, dtype="<f4")
    if batch.shape != (len(LEARNED), m.SITES) or not np.isfinite(batch).all():
        raise ArithmeticError("Invalid readout")
    return arms, batch


def issue(turn, d, photo, heads, original, probes):
    ids, boxes = d["ids"], d["boxes"]
    start = clock()
    x = observed_inputs(turn, d)
    features = clock() - start
    a = clock()
    choices, outputs = answer(heads, x, ids)
    neural = clock() - a
    for name, key, k in (
        ("peak", "question_top", "peak_weight"),
        ("overlap", "question", "winner"),
    ):
        j = original[key]["choice"]
        total = probes["total"]
        support = probes[k]
        choices[name] = dict(
            choice=j,
            site=int(ids[j]),
            forecast=support / total,
            offer=2 * support > total,
            mass=support,
            total=total,
        )
    photo = observed.Original(photo)
    for v in choices.values():
        v.update(photo.take(boxes[v["choice"]]))
    return dict(
        **frame.record(turn),
        donor=turn["donor"],
        sites=turn["sites"],
        arrays=turn["arrays"],
        features=c.digest(x.tobytes()),
        fields=c.digest(outputs.tobytes()),
        arms=choices,
        ns=dict(features=features, heads=neural),
    ), outputs


def main(training, release):
    t = s.begin("emit")
    meta, rows, dense, issued, probes, bound = restored(training, release)
    torch.set_num_threads(1)
    heads = {k: m.load(fit.asset(k), meta["arms"][k]["weights"]) for k in m.NAMES}
    total = 0
    n = 0

    def stream():
        nonlocal total, n
        with ZipFile(edition.original("test.zip")) as photos, FIELDS.open("xb") as fd:
            for row, turn, d, original, p in batches(rows, dense, issued, probes):
                photo = source.photo(photos, row)
                record, outputs = issue(turn, d, photo, heads, original, p)
                record["language"] = row["language"]
                fd.write(outputs.tobytes())
                total += len(d["ids"])
                n += 1
                yield record
                if n % 500 == 0:
                    print(n, total, flush=True)
            fd.flush()
            os.fsync(fd.fileno())

    digest = c.rows(RESULT, stream())
    assert n == est.N and FIELDS.stat().st_size == 4 * n * m.SITES * len(LEARNED)
    s.publish(
        "emit",
        t,
        bound,
        fit=training,
        previous=release,
        issued=digest,
        fields=c.sha(FIELDS),
        arms=list(ARMS),
        questions=n,
        sites=total,
        no_test_reference=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
