"""Measure matched, preloaded, one-question calls with the released 8B model."""

from itertools import islice
from collections import Counter
from statistics import median
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import torch

from equisymbol import sightline_model as app
from equisymbol.check_answer import Panel
from equisymbol.visual_dialogue import checked_answers, ink, reading
from radial.stream_folio import png
from research.ink_prediction import study as photo, sources
from research.visual_dialogue import common as c
from research.follow_ink import machine
from . import study as s

COUNT = 64
ORDER = ("short", "full", "single")


def questions(seal):
    cache = photo.read("sealed", seal)
    visited = set()
    with sources.Transfer(cache["inputs"]) as planes:
        for i, src in enumerate(sources.source_rows()):
            item = planes.turns[i]
            if item["rgb"] in visited:
                continue
            raw = src["image"]["bytes"]
            assert (c.digest(raw), c.digest(src["question"])) == (
                item["source"],
                item["question"],
            )
            try:
                image = ink.photo(raw)
            except ValueError:
                image = sources.decode(raw)
                raw = png(image)
            if ink.visual_hash(image) != item["rgb"]:
                raise ValueError("Image changed")
            visited.add(item["rgb"])
            yield i, item["rgb"], src["question"], raw


def output(probe):
    trace = {"-".join(k): v.answer.record() for k, v in probe.replies.items()}
    answer = probe.answer
    return dict(
        status=probe.decision.status,
        selected=probe.decision.selected,
        answer=answer.record() if answer is not None else None,
        trace=trace,
    )


def reopen(probe):
    with TemporaryDirectory(dir=s.W) as root:
        folder = Path(root) / "new"
        info = probe.save(folder)
        c.verify({str(folder / k): v for k, v in info["files"].items()})
        for k, reply in probe.replies.items():
            addr = folder / "-".join(k) / "answer.eqg"
            if reading.opaque(addr.read_bytes()) != reply.answer.displayed.ink:
                raise ValueError("Drift in archived marks")
        if probe.answer is None:
            assert not (folder / "answer.eqg").exists()
        else:
            assert (
                folder / "answer.eqg"
            ).read_bytes() == probe.answer.displayed.payload
        return c.sha(folder / "reply.json")


def time_case(j, request, panel, baseline):
    idx, rgb, question, photo_bytes = request
    seen = {}
    times = {}
    for key in ORDER if j % 2 == 0 else ORDER[::-1]:
        start = machine.now()
        if key == "single":
            delta = panel.deltas["ink"]
            with panel.reader.lock, delta.apply_to(panel.reader.net.model):
                result = panel.reader.photograph(
                    question, page=photo_bytes, sight=True, phrase=True, limit=32
                )
        else:
            result = panel.ask(question, page=photo_bytes, full=key == "full")
        times[key] = machine.now() - start
        seen[key] = result
    short = seen["short"]
    full = seen["full"]
    if (
        not short.decision.two_views
        or not full.decision.two_views
        or len(full.replies) != 6
    ):
        raise ValueError("Original question failed to reenter")
    speed = output(short)
    all_readings = output(full)
    single = seen["single"].answer.record()
    matched = {"-".join(k): v for k, v in baseline.items() if k[1] != "shuffle"}
    assert set(matched) == set(all_readings["trace"])
    within = Counter()
    archive = Counter()
    for cell, q in all_readings["trace"].items():
        for what in ("visible", "text", "stop", "feedback"):
            archive[what] += q[what] != matched[cell][what]
            if cell in speed["trace"]:
                within[what] += q[what] != speed["trace"][cell][what]
    frozen = checked_answers.decide(lambda v, a: baseline[v, a])
    original = baseline[frozen.selected] if frozen.selected else None

    def word(x):
        return (x["visible"], x["text"], x["stop"]) if x is not None else None

    return dict(
        row=idx,
        rgb=rgb,
        short=speed,
        full=all_readings,
        single=single,
        times=times,
        within=within,
        archive=archive,
        stopped_agree=word(speed["answer"]) == word(all_readings["answer"]),
        selected_agree=short.decision.selected == full.decision.selected,
        archived_agree=word(all_readings["answer"]) == word(original),
        single_agree=single == all_readings["trace"]["photograph-ink"],
        calls=len(short.replies),
        reopened=reopen(short),
    )


def summarize(rows):
    stats = {}
    for k in ORDER:
        vals = [r["times"][k] for r in rows]
        stats[k] = dict(seconds=sum(vals), median_s=median(vals))
    return dict(
        times=stats,
        early_ratio=stats["full"]["seconds"] / stats["short"]["seconds"],
        vs_single=stats["short"]["seconds"] / stats["single"]["seconds"],
        early_calls=sum(x["calls"] for x in rows),
        full_calls=6 * len(rows),
        histogram=Counter(x["calls"] for x in rows),
        matching={
            k: sum(x[k] for x in rows)
            for k in (
                "stopped_agree",
                "selected_agree",
                "archived_agree",
                "single_agree",
            )
        },
        mismatches={
            k: {
                m: sum(r[k][m] for r in rows)
                for m in ("visible", "text", "stop", "feedback")
            }
            for k in ("within", "archive")
        },
    )


def main(result, recount):
    tick = s.start("sessions", gpu=True)
    check = c.read(s.A / "recount.json", recount)
    scored = c.read(s.A / "result.json", result)
    assert check["result"] == result and check["questions"] == photo.N
    c.verify(check["bindings"])
    c.verify(scored["bindings"])
    inputs = scored["evidence"]
    data, bind = s.source(**inputs)
    cases = list(islice(questions(inputs["seal"]), COUNT))
    assert len(cases) == COUNT == len({r[1] for r in cases})
    for name in s.ARMS:
        if name != "original":
            target = photo.read("fit-" + name, bind[str(photo.path("fit-" + name))])
            assert tuple(app.ADAPTATIONS[name]) == (
                target["weights"],
                target["trainable"],
            )
    assert s.ARMS == checked_answers.SETTINGS
    bind.update(
        c.pins(
            [
                s.A / "result.json",
                s.A / "recount.json",
                s.R / "run.py",
                "equisymbol/check_answer.py",
                "equisymbol/sightline_model.py",
                "equisymbol/sightline.py",
                c.M / "shared_reader.py",
                c.M / "sightline.py",
                c.M / "reading.py",
                c.M / "ink_writer.py",
                "research/follow_ink/machine.py",
            ]
        )
    )
    before = machine.sample(0)
    t = perf_counter()
    with app.opened() as base:
        loaded = machine.now()
        panel = Panel(base)
        ready = machine.now()
        armed = machine.sample(0)
        rows = []
        for i, case in enumerate(cases):
            credit, baseline = data[case[0]]
            assert credit["photo"] == case[1]
            rows.append(time_case(i, case, panel, baseline))
            if not (i + 1) % 8:
                print("requests", i + 1, round(machine.now() - ready, 2), flush=True)
        stats = summarize(rows)
        description = panel.model
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        device = torch.cuda.get_device_name()
        elapsed = machine.now() - ready
        end = machine.sample(0)
    ledger = c.rows(s.W / "sessions.jsonl.gz", rows)
    s.write(
        "sessions",
        tick,
        bind,
        count=len(cases),
        device=device,
        model=description,
        ledger=ledger,
        restore_s=loaded - t,
        updates_s=ready - loaded,
        sessions_s=elapsed,
        stats=stats,
        allocated=allocated,
        reserved=reserved,
        samples=[before, armed, end],
        whole_board_j=machine.consumed(before, end),
        session_j=machine.consumed(armed, end),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
