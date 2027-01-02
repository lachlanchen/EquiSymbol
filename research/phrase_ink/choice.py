"""Decide the one application setting entirely on the calibration split."""

from time import perf_counter
from statistics import mean
import sys
from safetensors.torch import load_file
import torch

from research.ink_translation.grade import measures
from equisymbol.ink_translation.addresses import Surface
from equisymbol.phrase_ink import restore, write
from . import study as s, learn, course
from .study import c

LABELS = "selection.jsonl.gz"
BATCH = 24
RULES = ("run", "mark")
METHODS = tuple(w + "_" + m for w in ("frozen", "adapted") for m in RULES)


def load(abc, fit):
    net = restore.restore(abc)
    if learn.signature(net) != fit["initial"] or net.count() != fit["params"]:
        raise ValueError("Unexpected starting weights")
    net.load_delta(load_file(s.file(fit, learn.WEIGHTS)))
    if learn.signature(net) != fit["terminal"]:
        raise ValueError("Wrong terminal adapter")
    return net


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "choice",
        *learn.BINDINGS,
        s.R / "choice.py",
        s.R / "fit.py",
        s.initial.R / "grade.py",
        c.check(s.path("fit"), pin),
        gpu=True,
    )
    fit = s.read("fit", pin)
    doc = s.read("course", fit["course"])
    ix, data, abc = course.open_data(doc)
    board = s.earlier.energy.energy()
    eye = Surface(s.old.inventory()["grid"])
    branches = write.Branches(abc.paths)
    net = load(abc, fit)
    start = perf_counter()
    after = learn.replay(net, ix, data, fit["cap"])
    net.enable(False)
    before = learn.replay(net, ix, data, fit["cap"])
    for key, z in (("frozen", before), ("adapted", after)):
        orig = fit["calibration"][key]
        assert (
            z["targets"] == orig["targets"]
            and abs(z["mean_nats"] - orig["mean_nats"]) < 1.0e-6
        )
    yes = fit["updated"]
    assert yes == (after["mean_nats"] < before["mean_nats"])
    net.enable(yes)
    print(
        "terminal calibration",
        yes,
        before,
        after,
        round(perf_counter() - start, 3),
        flush=True,
    )
    values = ix[ix[:, 0] % 1024 == 0][:128]
    rows = []
    for lo in range(0, len(values), BATCH):
        use = values[lo : lo + BATCH].tolist()
        prompts = [tuple(data[u : u + x].tolist()) for _, u, x, *_ in use]
        readings = {m: write.write(net, abc, branches, eye, prompts, m) for m in RULES}
        for j, (i, u, x, y, n, _) in enumerate(use):
            gold = data[u + x : u + x + y - 1]
            marks = [g for k in gold for g in abc.paths[k]]
            assert len(marks) == n and data[u + x + y - 1] == 0
            target = eye.display(eye.packet(marks))
            row = dict(id=i)
            for mode in RULES:
                result = readings[mode][j]
                row[mode] = dict(
                    score=measures(result["text"], target)["order"],
                    stop=result["stop"],
                    ink=c.digest(result["packet"] or b""),
                )
            rows.append(row)
    totals = {m: mean(row[m]["score"] for row in rows) for m in RULES}
    mode = max(RULES, key=lambda z: totals[z])
    method = ("adapted_" if yes else "frozen_") + mode
    assert len(rows) == 128 and len(set(z["id"] for z in rows)) == 128
    print(totals, method, flush=True)
    s.finish(
        "choice",
        t,
        b,
        board=board,
        fit=pin,
        bank=fit["bank"],
        weights=fit["terminal"],
        updated=yes,
        method=method,
        scores=totals,
        batch=BATCH,
        chosen=mode,
        cases=len(rows),
        different=sum(z["run"]["ink"] != z["mark"]["ink"] for z in rows),
        files={LABELS: c.rows(s.W / LABELS, rows)},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
