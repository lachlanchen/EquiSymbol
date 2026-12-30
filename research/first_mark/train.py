"""One fixed-budget language adaptation, with a single terminal state."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from safetensors.torch import save_file
from . import study as s, learning as l
from .study import c, m
from equisymbol import strip_author as pen

LEDGER = "fit/updates.jsonl.gz"
STATE = "fit/" + pen.WEIGHTS


def main(pin):
    start = s.start("train", *l.deps(), s.path("preflight"), gpu=True)
    prev = s.read("preflight", pin)
    course = prev["course"]
    assert prev["verified"]
    book, rows = l.curriculum(course)
    batches = l.plan(rows)
    trunk, delta, model, opt = l.setup()
    assert l.digest(delta) == prev["initial"] and model == prev["model"]
    dist = m.Distribution(book, "cuda:0")
    events = []
    torch.cuda.synchronize()
    begin = perf_counter()
    with delta.apply_to(trunk):
        for j, b in enumerate(batches):
            record = l.step(
                trunk,
                delta,
                opt,
                book,
                dist.ids,
                [rows[k] for k in b],
                j,
                len(batches),
                j in {0, len(batches) - 1},
            )
            record["seconds"] = perf_counter() - begin
            if j % 50 == 0 or j + 1 == len(batches):
                print(
                    j + 1,
                    len(batches),
                    round(record["nats"], 4),
                    round(record["seconds"], 2),
                    flush=True,
                )
            events.append(record)
    torch.cuda.synchronize()
    spent = perf_counter() - begin
    assert len(events) == prev["steps"]
    assert not delta.in_use
    finished = l.digest(delta)
    assert finished != prev["initial"]
    stats = l.summary(events)
    assert stats["examples"] == s.TRAIN * l.EPOCHS
    assert stats["target"] == s.read("course", course)["training"]["target"] * l.EPOCHS
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp) / "fit"
        folder.mkdir()
        save_file(delta.state_dict(), folder / pen.WEIGHTS)
        files = {
            STATE: c.sha(folder / pen.WEIGHTS),
            LEDGER: c.rows(Path(tmp) / LEDGER, events),
        }
        target = s.W / "fit"
        assert not target.exists()
        folder.rename(target)
    del opt
    for p in delta.parameters():
        p.grad = None
    # Restore the serialized matrices into a newly constructed update.
    from equisymbol.visual_dialogue.network import Update

    replay = pen.restore(
        Update(trunk, blocks=pen.BLOCKS, rank=pen.RANK), s.W / STATE, files[STATE]
    )
    assert l.digest(replay) == finished
    s.finish(
        "train",
        start,
        course=course,
        preflight=pin,
        files=files,
        model=model,
        original=prev["initial"],
        terminal=finished,
        updates=stats,
        seconds=spent,
        package_bytes=(s.W / STATE).stat().st_size,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
