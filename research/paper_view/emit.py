"""Four conditions on each original receipt. No reader of test labels."""

from __future__ import annotations
from dataclasses import asdict
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import cv2
import torch
from equisymbol import reading
from equisymbol.visual_dialogue import ink, paper_view as v
from research.follow_ink import generate, machine
from research.visual_dialogue import responses
from .study import (
    ARMS,
    DESIGN,
    D,
    FILES,
    M,
    PAGES,
    R,
    W,
    LIMIT,
    QUESTIONS,
    c,
    originals,
    seal,
    start,
)


def cycle(i):
    a = list(ARMS)
    return a[i % 4 :] + a[: i % 4]


def reading_views(reader, raw, rank, counter):
    first = rank < 32
    current = {}
    for key in cycle(rank):
        adapt, cap = ARMS[key]
        if not first and cap in current and not current[cap][1]:
            yield key, dict(shared=current[cap][0]), None, None
            continue
        before = machine.sample(0)
        t = machine.now()
        page = v.view(reader, raw, adaptive=adapt, budget=cap)
        read = machine.now()
        turns = {}
        for q, question in QUESTIONS.items():
            reply = reader.read(question, page=page.stream, limit=LIMIT)
            turns[q] = reply
        end = machine.now()
        after = machine.sample(0)
        # A full page alone never establishes whether trimming would be safe.
        # For orders starting with the full page, measure a second view even
        # on identical pictures. The first 32 are all measured in either order.
        if adapt:
            current[cap] = key, page.field.selected
            counter["changed_views"] += int(page.field.selected)
        metrics = dict(
            prepared=read - t,
            write_s=end - read,
            total=end - t,
            board=(before, after),
            joules=machine.consumed(before, after),
        )
        yield key, metrics, page, turns


def append(row, folder, marks, views, maps, seen):
    name, meta, page, turns = row
    if not page:
        return meta
    files = {}
    for k, data in page.stream.assets().items():
        views.writestr(folder + "/" + k, data)
        files[k] = c.digest(data)
    visible = ink.visual_hash(page.stream.picture())
    replies = {}
    for q, call in turns.items():
        reply = call.turn.result.answer
        if (
            call.trail is None
            or call.trail.rgb != visible
            or call.trail.weights.shape != (len(reply.feedback), page.positions)
            or call.turn.question.spelling() != QUESTIONS[q]
        ):
            raise ValueError("Changed question, page or output marks")
        replies[q] = dict(
            **responses.archive(marks, seen, reply),
            limit=LIMIT,
            request=c.digest(QUESTIONS[q]),
            active=call.turn.result.prompt_positions,
            trace=generate.record(maps, call.trail.weights),
        )
    return dict(
        **meta,
        field=asdict(page.field),
        source=page.source,
        positions=page.positions,
        files=files,
        visual=visible,
        original=page.boxes,
        answers=replies,
    )


def run(folder, reader):
    rows = []
    seen = set()
    counter = Counter()
    t = machine.now()
    with ZipFile(folder / FILES[1], "x") as marks, ZipFile(
        folder / FILES[2], "x"
    ) as views, (folder / FILES[3]).open("xb") as maps:
        for i, (scan, raw) in enumerate(originals()):
            arms = {}
            for row in reading_views(reader, raw, i, counter):
                name = row[0]
                arms[name] = append(row, f"{i}/{name}", marks, views, maps, seen)
                counter["queries"] += 2
                if "shared" not in arms[name]:
                    counter["actual"] += 2
            rows.append(dict(i=i, scan=scan, arms=arms))
            if i % 10 == 0:
                print(i + 1, dict(counter), round(machine.now() - t, 2), flush=True)
    if len(rows) != PAGES or counter["queries"] != 8 * PAGES:
        raise ArithmeticError("Missing trials")
    c.rows(folder / FILES[0], rows)
    return dict(
        counter=counter,
        packets=len(seen),
        elapsed_s=machine.now() - t,
        files={k: c.sha(folder / k) for k in FILES},
    )


def source_only(release):
    file = c.BASE / "reader-access" / "page.json"
    state = c.read(file, release)
    if state["model"] != "page" or state["acceleration"] != "replay":
        raise ValueError("Use the measured page model")
    c.verify(state["bindings"])
    return state


def main(release):
    tick = start("emit", True)
    expected = source_only(release)
    if D.exists():
        raise FileExistsError(D)
    W.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files = [
        Path("equisymbol/reading.py"),
        *sorted(M.glob("*.py")),
        R / "emit.py",
        "research/follow_ink/machine.py",
        "research/follow_ink/generate.py",
        "research/visual_dialogue/responses.py",
        c.BASE / "reader-access" / "page.json",
    ]
    c.verify(DESIGN)
    pins = c.pins(files)
    with TemporaryDirectory(dir=W) as step:
        folder = Path(step) / "runs"
        folder.mkdir()
        # The first synchronization must happen after exclusive device admission.
        begin = perf_counter()
        with reading.open_reader(device="0", model="page", replay=True) as reader:
            loaded = machine.now() - begin
            state = reader.model.about
            if (
                state["adapter"] != expected["about"]["adapter"]
                or state["parameters"] != expected["about"]["parameters"]
            ):
                raise ValueError("Incorrect model")
            first = machine.sample(0)
            summary = run(folder, reader)
            last = machine.sample(0)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("GPU budget")
            info = dict(
                reader=state,
                release=release,
                peak=peak,
                restore_s=loaded,
                board=[first, last],
                joules=machine.consumed(first, last),
                **summary,
            )
        c.verify(pins)
        folder.rename(D)
    seal("emit", tick, info, files)


if __name__ == "__main__":
    main(*sys.argv[1:])
