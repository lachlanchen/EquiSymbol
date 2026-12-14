"""Evaluate the cost and fidelity of an optional first-order cross-print matcher."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from radial import stream_print_link as metric, stream_glance_cpu as native
from radial.stream_folio import Folio
from radial.stream_ink_sheet import sheet
from research import time_stream_glance as bench, grade_stream_link as grade
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt

trial = grade.job
data = trial.data
OUT = data.PUBLIC / "cpu.json"
LOG = data.PUBLIC / "durations.jsonl.gz"
ARMS = ("exact", "learned")
BOUND = (
    "research/time_stream_link.py",
    "research/time_stream_glance.py",
    "radial/quote_glance_cpu.py",
    "radial/stream_glance_cpu.py",
    "radial/stream_print_link.py",
    "radial/stream_glance_cpu.cpp",
    "radial/stream_thumbnail.cpp",
    *grade.BOUND,
)


def run(net, link, arm, entries, pass_no):
    trace = []
    for (request, q, p, _), row, scores in entries:
        t = perf_counter()
        obs = net.observe(q, p)
        t1 = perf_counter()
        if arm == "learned":
            obs, links = link.apply(obs)
        else:
            links = {}
        t2 = perf_counter()
        out = native.decode(net.logits(obs), p)
        end = perf_counter()
        # Nothing from a grade or previous answer is read inside the time interval.
        gold = scores["answers"][arm]
        saved = row["arms"][arm]
        edges = trial.base.transfer.readback(p, saved)
        expected = [] if arm == "exact" else row["relation"]["links"]["learned"]
        assert expected == [list(z) for z in links.items()]
        assert (
            request["id"] == row["id"] == scores["id"]
            and request["view"] == row["view"] == scores["view"]
        )
        assert gold["digest"] == saved["sha256"] == edges.fingerprint
        assert out.pictures == p.take(range(out.start, out.stop)) and out.coordinate
        intervals = out.start == gold["left"] and out.stop == gold["right"]
        assert not intervals or out.pictures == edges
        trace.append(
            dict(
                arm=arm,
                round=pass_no,
                case=request["id"],
                view=request["view"],
                language=request["language"],
                seconds=end - t,
                observe=t1 - t,
                link=t2 - t1,
                final=end - t2,
                address=intervals,
                original=out.pictures == edges,
                links=len(links),
                selected=[out.start, out.stop],
                returned=out.pictures.fingerprint,
                coordinate=sha256(out.coordinate).hexdigest(),
                confidence_error=abs(out.probability - saved["probability"]),
            )
        )
    return trace


def command(case, place, fit, link):
    (r, q, p, _), row, _ = case
    here = place / (r["language"] + "-" + r["view"])
    here.mkdir()
    a, b = here / "question.html", here / "source.html"
    a.write_bytes(sheet(q))
    b.write_bytes(sheet(p))
    argv = [
        "radial.quote_glance_cpu",
        "--fit",
        fit,
        "--link",
        link,
        "--question-sheet",
        a,
        "--source-sheet",
        b,
    ]
    dest = here / "result"
    record, picture, slot = bench.cli(argv, dest)
    report = read(dest / "answer.json")
    assert (
        report["projection"] is None
        and not report["torch_imported"]
        and report["link"] == link
        and report["parameters"] == native.PARAMETERS + metric.PARAMETERS
        and report["question"] == q.fingerprint
        and report["source"] == p.fingerprint
    )
    assert slot.subset(p) == picture == Folio.read((dest / "answer.png").read_bytes())
    assert report["stop"] == "edge" and slot.left == report["start"]
    record.update(
        case=r["id"],
        view=r["view"],
        language=r["language"],
        same=picture == trial.base.transfer.readback(p, row["arms"]["learned"])
        and slot.left == row["arms"]["learned"]["left"],
        timing=report["seconds"],
        new_links=len(report["new_correspondences"]),
    )
    return record


def reduce(rows, n):
    result = {}
    for arm in ARMS:
        times = [r for r in rows if r["arm"] == arm]
        assert len(times) == 4 * n
        measured = [r for r in times if r["round"]]
        sweeps = [sum(r["seconds"] for r in measured if r["round"] == k) for k in (1, 2, 3)]
        result[arm] = dict(
            all=len(times),
            measured=len(measured),
            samples=n,
            passes_seconds=sweeps,
            seconds_per_request=median(sweeps) / n,
            median_seconds=median(r["seconds"] for r in measured),
            median_compare_seconds=median(r["link"] for r in measured),
            mean_compare_seconds=sum(r["link"] for r in measured) / len(measured),
            median_camera_seconds=median(r["observe"] for r in measured),
            median_decode_seconds=median(r["final"] for r in measured),
            addresses=sum(r["address"] for r in times),
            pictures=sum(r["original"] for r in times),
            comparable=all(r["address"] and r["original"] for r in times),
            added_per_sweep=sum(r["links"] for r in times if r["round"] == 1),
            largest_confidence_change=max(r["confidence_error"] for r in times),
        )
    return result


def main(pin, tape):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or sha(grade.OUT) != pin or LOG.exists() or OUT.exists():
        raise ValueError("Unverified assessment or previously timed")
    assert len(os.sched_getaffinity(0)) == 1
    score = read(grade.OUT)
    assert score["freeze"] == tape
    rows, info = trial.authenticated(tape)
    shift = info["bindings"]["shift"]
    fit = info["bindings"]["matcher"]
    supplied = list(data.inputs(trial.training.SOURCE))
    entries = list(zip(supplied, rows, load_rows(grade.STORE, score["ledger"]), strict=True))
    t = perf_counter()
    compiled = native.native()
    s = perf_counter()
    net = native.Reader.load(shift, lib=compiled)
    elapsed = perf_counter() - s
    s = perf_counter()
    linker = metric.Link.load(fit)
    extra = perf_counter() - s
    load = dict(kernel=compiled.compile_seconds, reader=elapsed, matcher=extra, total=perf_counter() - t)
    groups = Counter()
    cold = []
    with TemporaryDirectory() as folder:
        for entry in entries:
            r = entry[1]
            tag = r["language"] + "_" + r["view"]
            if not groups[tag]:
                cold.append(command(entry, Path(folder), shift, fit))
            groups[tag] += 1
    assert len(groups) == len(cold) == 5
    trace = []
    for j in range(4):
        for arm in ARMS[::-1] if j % 2 else ARMS:
            trial_rows = run(net, linker, arm, entries, j)
            trace.extend(trial_rows)
            print(j, arm, sum(r["seconds"] for r in trial_rows), flush=True)
    summary = reduce(trace, len(rows))
    for item in cold:
        obs = next(
            r
            for r in trace
            if r["arm"] == "learned" and r["case"] == item["case"] and r["view"] == item["view"]
        )
        assert obs["returned"] == item["answer"] and obs["coordinate"] == item["edge"]
        assert obs["links"] == item["new_links"]
    files = [native.FOLDER / "find-shift.json", metric.FOLDER / "fit.json"]
    files.extend([Path(read(f)["file"]) for f in files])
    use = receipt(cg, start)
    assert (
        use["seconds"] < 5400
        and not use["swap_bytes"]
        and sha(grade.OUT) == pin
        and sha(trial.FREEZE) == tape
    )
    write(
        OUT,
        dict(
            grade=pin,
            emissions=tape,
            source={str(k): sha(k) for k in BOUND},
            files={str(f): sha(f) for f in files},
            assets=sum(f.stat().st_size for f in files),
            weights=sum(f.stat().st_size for f in files[2:]),
            parameters=metric.PARAMETERS + native.PARAMETERS,
            reference=40566178,
            package_overhead=Path("radial/stream_print_link.py").stat().st_size,
            compiler=compiled.digest,
            cpu=next(iter(os.sched_getaffinity(0))),
            footprint=load,
            groups=groups,
            cold=cold,
            observations=save_rows(LOG, trace),
            stats=summary,
            comparable=all(r["same"] for r in cold) and summary["learned"]["comparable"],
            cost=use,
        ),
    )
    print(sha(OUT), summary, use)


if __name__ == "__main__":
    main(*sys.argv[1:])
