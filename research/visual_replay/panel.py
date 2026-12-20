"""Paired, single-request GPU measurements from actual book, photograph and chart inputs."""

import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import gc
import sys
import torch

from equisymbol.visual_dialogue import layout, surface
from research.visual_dialogue import common as c, device, prepare, responses, single
from research.train_stream_corpus import energy
from . import trial as t


def verify_rows(doc, arm, indices):
    folder = single.PRIVATE
    f = arm + ".jsonl.gz"
    cases = list(c.consume(folder / f, doc["files"][f]))
    assert [x["row"] for x in cases] == indices and len(cases) == 52
    with ZipFile(c.check(folder / (arm + ".zip"), doc["files"][arm + ".zip"])) as z:
        seen = set()
        for point in cases:
            responses.replay(z, point, seen)
        assert len(seen) == len(z.infolist())
    return cases


def source(row, frames):
    return tuple(frames.read(row[name] + ".png") for name in ("page", "question"))


def observations(base, candidate, rows, originals, planes):
    traces = []
    outputs = []
    for row, (page, q) in zip(rows, originals, strict=True):
        prompt = planes.prompt(planes.turns[row["row"]]["variants"]["photograph"])
        pair = []
        for model in (base, candidate):
            with model.stream(page, reuse=False) as opened:
                view, req, past = opened.request(q)
                assert past is None and row["n"] == len(req.ids)
                assert (
                    opened.source.hash == row["page"] and view.hash == row["question"]
                )
                single.compare(req, prompt)
                pair.append(t.observe(opened, view, limit=row["limit"]))
        measured = t.compare(*pair)
        traces.append(dict(i=row["row"], **measured))
        outputs.append([x[0].answer for x in pair])
    return traces, outputs


def timed(owner, model, rows, originals):
    answers = []
    times = []
    start_energy = energy(owner)
    prior = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = device.tick()
    for row, (page, q) in zip(rows, originals, strict=True):
        start = device.tick()
        with model.stream(page, reuse=False) as opened:
            view, req, past = opened.request(q)
            ready = device.tick()
            y = opened.write(view, limit=row["limit"])
            answers.append(y.answer)
        stop = device.tick()
        if (
            y.reused
            or past
            or len(req.ids) != row["n"]
            or y.prompt_positions != row["n"]
        ):
            raise AssertionError("Wrong visual input")
        times.append(
            dict(
                input_s=ready - start,
                reply_s=stop - ready,
                total_s=stop - start,
                n=len(y.answer.feedback),
                source=row["n"],
            )
        )
    total = device.tick() - t0
    final = energy(owner)
    stats = dict(
        panel_s=total,
        decisions=sum(x["n"] for x in times),
        input_positions=sum(x["source"] for x in times),
        input_s=sum(x["input_s"] for x in times),
        reply_s=sum(x["reply_s"] for x in times),
        peak_bytes=torch.cuda.max_memory_allocated(),
        prior_peak=prior,
        energy_start=start_energy,
        energy_end=final,
        joules=device.difference(start_energy, final),
    )
    return answers, times, stats


def summary(s):
    panel = [e["panel_s"] for e in s]
    js = [e["joules"] for e in s]
    return dict(
        passes=len(s),
        panel_s=panel,
        median_s=median(panel),
        inputs=median(e["input_positions"] for e in s),
        decisions=median(e["decisions"] for e in s),
        whole_panel_j=median(js) if None not in js else None,
        reply_s=median(e["reply_s"] for e in s),
        input_s=median(e["input_s"] for e in s),
        peak=max(e["peak_bytes"] for e in s),
    )


def archive(z, seen, answer, source):
    """The limit belongs to the request and cannot be inferred from the reply."""
    out = responses.archive(z, seen, answer)
    out["limit"] = source["limit"]
    return c.orjson.loads(c.orjson.dumps(out))


def do_arm(root, trunk, arm, info, proc, sensor, rows, originals, planes, board):
    base, fast, build = t.make(trunk, arm, info, proc, sensor)
    traces, pairs = observations(base, fast, rows, originals, planes)
    details = []
    count = [[], []]
    label = ("standard", "replay")
    passed = all(x["exact"] and x["positions_equal"] for x in traces)
    timed_same = 0
    historical = [0, 0]
    with ZipFile(root / (arm + ".zip"), "w") as z:
        seen = set()

        def record(a, row):
            return archive(z, seen, a, row)

        sides = []
        for i, (row, p) in enumerate(zip(rows, pairs, strict=True)):
            a, b = [record(item, row) for item in p]
            eq = single.change(a, b)
            passed &= eq["all"]
            for j, out in enumerate((a, b)):
                historical[j] += int(single.change(row, out)["all"])
            sides.append(
                dict(observation=traces[i], ordinary=a, fast=b, identity=eq, timed=[])
            )
        for repetition in range(4):
            for j in (0, 1) if repetition % 2 == 0 else (1, 0):
                answers, times, stats = timed(board, (base, fast)[j], rows, originals)
                count[j].append(stats)
                details.append(
                    dict(arm=arm, method=label[j], repeat=repetition, **stats)
                )
                for case, a, cost, row in zip(sides, answers, times, rows, strict=True):
                    result = record(a, row)
                    same = single.change(case["ordinary"], result)
                    passed &= same["all"]
                    timed_same += int(same["all"])
                    case["timed"].append(
                        dict(
                            repeat=repetition,
                            method=label[j],
                            answer=result,
                            equal=same,
                            cost=cost,
                        )
                    )
                print(
                    arm,
                    repetition,
                    label[j],
                    round(stats["panel_s"], 3),
                    stats["decisions"],
                    timed_same,
                    flush=True,
                )
    ledger = root / (arm + ".jsonl.gz")
    pin = c.rows(ledger, sides)
    with ZipFile(root / (arm + ".zip")) as z:
        mapped = set()
        for record in c.consume(ledger, pin):
            for out in (
                record["ordinary"],
                record["fast"],
                *(a["answer"] for a in record["timed"]),
            ):
                responses.replay(z, out, mapped)
        assert len(mapped) == len(z.infolist())
    before, after = map(summary, count)
    speed = before["median_s"] / after["median_s"]
    matching = sum(x["n_same"] for x in traces)
    return dict(
        program=build,
        pairs=len(sides),
        historical=dict(zip(label, historical)),
        probe_score_count=sum(x["comparisons"] for x in traces),
        probe_exact_scores=matching,
        probe_max_abs=max(x["max_abs"] for x in traces),
        probe_outputs=sum(x["identity"]["all"] for x in sides),
        timed_equal=timed_same,
        total_timed=len(sides) * 8,
        passes=details,
        ordinary=before,
        replay=after,
        speedup=speed,
        matched=passed,
        eligible=passed and speed > 1,
    )


def run(trial, singles):
    clk = c.start()
    dst = t.E / "result.json"
    tab = t.W / "records"
    if dst.exists() or tab.exists():
        raise FileExistsError(dst)
    pre = c.read(t.E / "trial.json", trial)
    doc, refs, info = t.inputs(t.RULE, singles)
    if pre["bindings"] != refs or not pre["passed"]:
        raise ValueError("Replay has not passed the developer check")
    refs.update(c.pins([t.R / "panel.py", t.E / "trial.json"]))
    frozen = c.closed("freeze.json", doc["freeze"])
    indices = list(single.chosen(c.roster(frozen["panel"])))
    if doc["rows"] != indices:
        raise ValueError("Original order changed")
    t.W.mkdir(parents=True, exist_ok=True)
    arms = {}
    gpu = {}
    with (
        TemporaryDirectory(dir=t.W) as tmp,
        ZipFile(c.frames(frozen["panel"])) as frames,
        prepare.Planes("panel", frozen["planes"]) as planes,
    ):
        folder = tab
        root = Path(tmp) / "checked"
        root.mkdir()
        board = [int(i) for i in os.environ["CUDA_VISIBLE_DEVICES"].split(",")]
        with device.open_reader(gpu) as trunk:
            proc = device.pp.processor()
            sensor = layout.detector(trunk.device)
            surface.partner()
            for arm in t.ARMS:
                rows = verify_rows(doc, arm, indices)
                originals = [source(row, frames) for row in rows]
                arms[arm] = do_arm(
                    root, trunk, arm, info, proc, sensor, rows, originals, planes, board
                )
                gc.collect()
                torch.cuda.synchronize()
        # A new maximum counter was started for each timed pass.
        gpu["allocation_all_phases"] = max(
            [gpu["allocated_peak"]]
            + [
                max(d["prior_peak"], d["peak_bytes"])
                for a in arms.values()
                for d in a["passes"]
            ]
        )
        assert gpu["allocation_all_phases"] <= 19 << 30
        c.verify(refs)
        files = {p.name: c.sha(p) for p in root.iterdir()}
        root.rename(folder)
    out = dict(
        bindings=refs,
        files=files,
        rows=indices,
        models=arms,
        eligible=all(a["eligible"] for a in arms.values()),
        gpu=gpu,
        cost=c.cost(clk),
    )
    print("matched", out["eligible"], c.save(dst, out), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
