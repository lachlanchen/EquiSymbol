"""Round trip both optical readers on authenticated training input, before any held image."""

from hashlib import sha256
import sys
import numpy as np
import torch
from . import learn, draw, batch, study as s
from .study import c

SAME = (
    "initial",
    "first_gpu",
    "course",
    "atlas",
    "starts",
    "images",
    "labels",
    "steps",
    "examples",
    "exposures",
)


def joint(flat, parts):
    left, right = s.read("flat", flat), s.read("parts", parts)
    assert right["previous"] == flat and left["previous"] is None
    assert all(left[k] == right[k] for k in SAME)
    for fit in (left, right):
        assert fit["readback"]["reopened"]
        assert fit["readback"]["rows"] == draw.BATCH
        assert fit["examples"] == draw.STEPS * draw.BATCH and fit["steps"] == draw.STEPS
        assert fit["terminal"] != fit["initial"]
    assert left["terminal"] != right["terminal"]
    return {k: left[k] for k in SAME}


def main(flat, parts):
    t, b = s.begin(
        "match",
        s.R / "match.py",
        s.path("flat"),
        s.path("parts"),
        s.path("batches"),
        *learn.sources(),
        gpu=True,
    )
    board = learn.energy.energy()
    same = joint(flat, parts)
    plan = s.read("batches", same["course"])
    pop = s.read("population", plan["population"])
    rows = batch.load(plan)
    lesson = batch.verify(pop, rows)
    assert (
        plan["letters"] == lesson["letters"]
        and plan["recombinable"] == lesson["recombinable"]
    )
    expected = np.ascontiguousarray(rows[:, :, 1:])
    label = sha256(expected.tobytes()).hexdigest()
    assert label == same["labels"]
    del expected
    first = torch.tensor(rows[0].astype("<i8"), device="cuda")
    tray = draw.Tray.make("cuda")
    assert tray.sha == same["atlas"] == plan["atlas"]
    drawing = tray.draw(first, 1).cpu()
    assert same["first_gpu"] == c.digest(drawing.numpy().tobytes())
    verify = {}
    for key, pin in (("flat", flat), ("parts", parts)):
        fresh, fit = learn.restore(key, pin)
        on_disk = learn.cpu_check(
            key, fresh, drawing, first[:, 1:].cpu(), s.file(fit, learn.release(key))
        )
        assert on_disk["decisions"] == fit["readback"]["decisions"]
        assert on_disk["edits"] == fit["readback"]["edits"]
        assert on_disk["exact"] == fit["readback"]["exact"]
        steps = list(s.rows(fit, key + ".jsonl.gz"))
        assert [x["step"] for x in steps] == list(range(1, draw.STEPS + 1))
        assert all(
            learn.schedule(x["step"]) == x["lr"]
            and np.isfinite(x["nll"] + x["gradient"])
            for x in steps
        )
        verify[key] = dict(
            **on_disk,
            identical_logits=on_disk["logits"] == fit["readback"]["logits"],
            steps=len(steps),
        )
    print("all training inputs and CPU decisions agree", verify, flush=True)
    s.finish(
        "match",
        t,
        b,
        board=board,
        flat=flat,
        parts=parts,
        shared=same,
        population=plan["population"],
        verified_cpu=verify,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
