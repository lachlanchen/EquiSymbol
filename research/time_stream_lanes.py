"""Single-request, interleaved checks from two glyph inputs to original ink."""

from collections import defaultdict
from contextlib import nullcontext
from statistics import median
from time import perf_counter
from hashlib import sha256
import os
import sys

import cv2
import torch

from radial import quote_lanes
from research import grade_stream_lanes as grade
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

run = grade.run
ARMS = ("more", "lanes", "more/pooled", "lanes/pooled")
N = 32


def inputs(freeze, score):
    if sha(grade.RESULT) != score or read(grade.RESULT)["freeze"] != freeze:
        raise ValueError("Timing follows the frozen comparison")
    info, rows = run.frozen(freeze)
    stored = load_rows(grade.ROW, read(grade.RESULT)["rows"])
    groups = defaultdict(list)
    for r, snap, (m, q, p) in zip(stored, rows, run.prior.requests(), strict=True):
        assert all(m[k] == r[k] == snap[k] for k in m)
        name = "/".join([r.get("panel", r["section"]), r["view"], r["language"]])
        if name in grade.PRIMARY and len(groups[name]) < N:
            groups[name].append((q, p, snap))
    assert all(len(groups[k]) == N for k in grade.PRIMARY)
    return info["bindings"], [groups[k][i] for i in range(N) for k in grade.PRIMARY]


def span(answer):
    return answer.start, answer.stop, answer.pictures.fingerprint, sha256(answer.coordinate).hexdigest()


@torch.no_grad()
def measure(rows, bind, device):
    journals = []
    signatures = {}
    nets = {}

    def now():
        if device.type == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    for a in ARMS:
        arm = a.split("/")[0]
        nets[a] = quote_lanes.load(
            arm, bind["fit" if arm == "lanes" else "baseline"], device=device, pooled="/" in a
        )
    for r in range(9):
        offset = r % 4
        for a in ARMS[offset:] + ARMS[:offset]:
            calls = []
            response = nets[a]
            t = now()
            for q, p, meta in rows:
                calls.append(response.select(q, p))
            seconds = now() - t
            result = [span(o) for o in calls]
            assert result == signatures.setdefault(a, result)
            original = [
                x["answers"][a.split("/")[0]]["returns"][4 if "/" in a else 0] for q, p, x in rows
            ]
            comparable = sum(
                out[:3] == (e["left"], e["right"], e["sha256"])
                for out, e in zip(result, original, strict=True)
            )
            journals.append(
                dict(
                    arm=a,
                    sweep=r,
                    seconds=seconds,
                    outputs=[list(item) for item in result],
                    matched=comparable,
                )
            )
    stats = {}
    for a in ARMS:
        sample = [v for v in journals if v["arm"] == a and v["sweep"] > 0]
        stats[a] = dict(
            ms=1000 * median(v["seconds"] for v in sample) / len(rows),
            times=[v["seconds"] for v in sample],
            matched=sample[0]["matched"],
        )
    return stats, journals


def main(hardware, freeze, gradepin):
    start = perf_counter()
    if not __debug__ or hardware not in ("cuda", "cpu") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("One host core required")
    dest = run.HOME / (hardware + ".json")
    journal = run.DEST / (hardware + ".jsonl.gz")
    if dest.exists() or journal.exists():
        raise ValueError("Keep timing")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if hardware == "cpu":
        cg = cpu()
    bindings, panel = inputs(freeze, gradepin)
    run.prior.base.previous.fit.data.lens.numerical()
    with run.training.job(0.64) if hardware == "cuda" else nullcontext() as owner:
        device = owner.device if owner else torch.device("cpu")
        before = run.training.energy(owner.gpus) if owner else None
        stats, data = measure(panel, bindings, device)
        after = run.training.energy(owner.gpus) if owner else None
        h = save_rows(journal, data)
        assert list(load_rows(journal, h)) == data
        ratio = stats["lanes"]["ms"] / stats["more"]["ms"]
        cost = run.training.study.guard(start) if owner else receipt(cg, start)
        assert perf_counter() - start < 5400 and sha(grade.RESULT) == gradepin
        write(
            dest,
            dict(
                hardware=hardware,
                freeze=freeze,
                result=gradepin,
                program=sha(__file__),
                runtime=sha("radial/quote_lanes.py"),
                journal=h,
                ratio=ratio,
                eligible=ratio <= 1.1,
                statistics=stats,
                rows=len(panel),
                passes=len(data),
                cells=sum(len(q) + len(p) for q, p, _ in panel),
                board=[before, after],
                affinity=sorted(os.sched_getaffinity(0)),
                cost=cost,
            ),
        )
        print(sha(dest), ratio, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
