"""Singleton glyph-in, glyph-out timing on the original paper reader panel."""

from contextlib import nullcontext
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import os
import sys
import torch

from research import time_stream_glance as old, grade_stream_anchors as grade
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

run = grade.run
ORIGINAL = "9b123c11baa735b55756a8c46f1d948641dbd82db03c225f927ebcb5f874760c"
OBSERVED = "aa2065884736e9e838a62df48b1cd72a02ee64d2e0c0ab0752559790af13d96c"
TAPE = "dcbea60ba51b12860a1b518ba54a50c8f1ddddfb4dbb6256c9de82a0f1319cac"
CHECK = "8935d06efcdfe03b9bec38d2af743fe3b2274f1220c92a39a08f3d83da585042"


def sample():
    past = old.OUT / "cpu" / "result.json"
    assert sha(past) == OBSERVED
    old.bnd(ORIGINAL, TAPE, CHECK)
    xs = old.choose(ORIGINAL)
    assert [old.info(x) for x in xs] == read(past)["pages"]
    return [
        (i, lang, q, p, {k: marks["pages"] if k == "pages" else None for k in run.ALL})
        for i, lang, q, p, marks in xs
    ]


def time_panels(nets, xs, device):
    seq = [a + "/plain" for a in run.ALL]
    samples = []
    order = []
    for i in range(6):
        j = i % len(seq)
        for name in seq[j:] + seq[:j]:
            arm = name.split("/")[0]
            rows, report = old.sweep(name, nets[arm], xs, "plain", device, i)
            for key, row in zip(xs, rows, strict=True):
                if i == 0 and arm != "pages":
                    key[-1][arm] = row["answer"]
                    row.update(expected=row["answer"], match=True)
                if i and row["answer"] != key[-1][arm] and arm != "pages":
                    raise ValueError("Reading changed on repeated identical request")
            samples.extend(rows)
            order.append(dict(arm=name, round=i, **report))
            print(i, arm, sum(x["ns"] for x in rows), flush=True)
    timing = old.summary(samples, seq, order)
    for k, v in timing.items():
        if not k.startswith("pages/"):
            v["warmup_self_matches"] = v.pop("primary_image_matches")
        trace = [v for v in samples if v["arm"] == k.split("/")[0]]
        assert len(trace) == 384
        assert all(
            len({z["answer"] for z in trace if z["index"] == n}) == 1
            for n in {z["index"] for z in trace}
        )
    return timing, order, samples


def main(hardware, pin, score):
    start = perf_counter()
    target = run.PUBLIC / hardware
    if hardware not in ("cpu", "cuda") or len(os.sched_getaffinity(0)) != 1 or target.exists():
        raise ValueError("Use one pinned CPU and a fresh output")
    assert __debug__ and sha(grade.RESULT) == score
    report = read(grade.RESULT)
    assert report["freeze"] == pin and report["verified"] == sha(grade.audit.CHECK)
    assert sha(run.FREEZE) == pin and sha(grade.__file__) == report["script"]
    torch.set_num_threads(1)
    if hardware == "cpu":
        cg = cpu()
    bound = read(run.FREEZE)["bindings"]
    assert bound == run.authenticate(**bound["pins"])
    rows = sample()
    run.base.previous.fit.data.lens.numerical()
    with TemporaryDirectory(dir=run.PUBLIC) as tmp, (
        run.train.job(0.64) if hardware == "cuda" else nullcontext()
    ) as owner:
        device = torch.device("cpu") if not owner else owner.device
        t = perf_counter()
        models = run.readers(bound, device)
        assert sha(run.original.FREEZE) == report["prior"]
        models["more"] = run.data.control.load("more", report["more"], device=device)
        models["pages"] = run.base.whole.load(run.base.PAGES, device=device)
        assert models["pages"].joint is None
        old.sync(device)
        loads = perf_counter() - t
        opening = run.train.energy(owner.gpus) if owner else None
        with torch.inference_mode():
            timing, cycles, samples = time_panels(models, rows, device)
        close = run.train.energy(owner.gpus) if owner else None
        folder = Path(tmp)
        record = dict(
            hardware=hardware,
            cpu=next(iter(os.sched_getaffinity(0))),
            torch=str(torch.__version__),
            freeze=pin,
            score=score,
            original=ORIGINAL,
            panel=OBSERVED,
            script=sha(__file__),
            implementation=sha(old.__file__),
            load_seconds=loads,
            timing=timing,
            ledger=save_rows(folder / "times.gz", samples),
            cycles=cycles,
            energy=[opening, close],
            cost=run.train.guard(start, 5400) if owner else receipt(cg, start),
        )
        write(folder / "result.json", record)
        print(sha(folder / "result.json"), record["cost"])
        folder.rename(target)


if __name__ == "__main__":
    main(*sys.argv[1:])
