"""Time one complete answer at a time. No reuse of earlier question encodings."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter
from zipfile import ZipFile

import torch
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, write
from . import inputs as box, preflight
from .inputs import steps, c, user, free


PIXELS = box.PRIVATE / "ink.zip"


def save(pictures, unique, film):
    record = []
    for frame in film.pages():
        code = sha256(frame).hexdigest()
        if code not in unique:
            pictures.writestr(code + ".png", frame)
            unique.add(code)
        record.append(code)
    return record


def measure(model, core, requests, owner, version, sweep, pictures, unique):
    rows = []
    events = Counter(core.counts())
    torch.cuda.synchronize()
    before = c.old.energy(owner.gpus)
    z = perf_counter()
    for case in requests:
        current = events
        start = perf_counter()
        ans = model(*case.parts, maximum=case.maximum)
        # This projection follows the entire visual response. Both the
        # surface and its independent optical spelling are now in host memory.
        spelling = ans.reply.trace["reading"].project()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        events = Counter(core.counts())
        rows.append((elapsed, dict(events - current), ans, spelling))
    wall = perf_counter() - z
    after = c.old.energy(owner.gpus)
    serialized = []
    for request, (seconds, counts, ans, spelling) in zip(requests, rows, strict=True):
        result = preflight.reply(ans)
        assert spelling == result["fields"]["string"]
        serialized.append(
            dict(
                case=request.identity(),
                sweep=sweep,
                implementation=version,
                elapsed=seconds,
                counts=counts,
                frames=save(pictures, unique, ans.visual),
                **result,
            )
        )
    total = sum(x[0] for x in rows)
    return serialized, dict(
        version=version,
        sweep=sweep,
        energy=[before, after],
        joules=c.base.joules(before, after),
        wall=wall,
        duration=total,
        count=len(rows),
        overhead=wall - total,
    )


def main(trial, decision, interface):
    start = perf_counter()
    root = c.src.bounds(20, True)
    approval = box.authorize(trial, decision, interface)
    if box.CLOSURE.exists() or box.PRIVATE.exists():
        raise FileExistsError("Retain original measurements")
    bind = box.bind(preflight.__file__, __file__)
    cases = box.panel()
    args = user.parser().parse_args(
        ["--sha256", approval["writer"], "--device", "cuda", "--output", str(box.PRIVATE)]
    )
    free.original.numerical()
    box.PRIVATE.mkdir(parents=True, exist_ok=False)
    with c.old.job(0.72) as owner, torch.inference_mode(), ZipFile(PIXELS, "x") as pictures:
        assert owner.world == 1
        clock = perf_counter()
        baseline = user.restore(args)
        torch.cuda.synchronize()
        restore = perf_counter() - clock
        inventory = baseline.inventory()
        allocation = torch.cuda.memory_allocated()
        clock = perf_counter()
        compiled = steps.recorded(baseline)
        torch.cuda.synchronize()
        capture = perf_counter() - clock
        delta = torch.cuda.memory_allocated() - allocation
        core = compiled.writer.writer
        assert inventory == compiled.inventory()
        choices = {"ordinary": baseline, "recorded": compiled}
        raw, passes = [], []
        unique = set()
        for i in range(4):
            for version in box.ORDER[::-1] if i == 2 else box.ORDER:
                record, stats = measure(
                    choices[version], core, cases, owner, version, i, pictures, unique
                )
                print("pass", i, version, stats["duration"], stats["joules"], flush=True)
                raw.extend(record)
                passes.append(stats)
                preflight.cost(root, start)
        resident = core.state_bytes()
        total = core.counts()
    mark = save_rows(box.REQUESTS, raw)
    assert len(raw) == 1536 and bind == box.bind(preflight.__file__, __file__)
    assert approval == box.authorize(trial, decision, interface)
    write(
        box.CLOSURE,
        dict(
            approval=approval,
            binding=bind,
            restore=restore,
            capture=capture,
            inventory=inventory,
            allocation=allocation,
            additional=delta,
            arrays=resident,
            counts=total,
            passes=passes,
            records=mark,
            pictures=sha(PIXELS),
            frames=len(unique),
            cost=preflight.cost(root, start),
        ),
    )
    print("terminal", sha(box.CLOSURE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
