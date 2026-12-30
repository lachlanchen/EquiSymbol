"""A single terminal fit with reset initialization and unaltered visual evidence."""

import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory
import sys

import torch
from safetensors.torch import load_file, save_file

from . import learning as l, study as s
from .study import c
from . import accelerator

TABLES = "weights.safetensors"
LEDGER = "steps.jsonl"


def run(previous, arm):
    assert arm in ("restart", "continue")
    carry = arm == "continue"
    start = accelerator.start(
        arm,
        *l.dependencies(),
        s.path("preflight"),
        *([s.path("restart")] if carry else []),
        gpu=True,
    )
    prior = s.read("restart", previous) if carry else None
    limit = prior["preflight"] if carry else previous
    check = s.read("preflight", limit)
    assert check["passed"] and check["estimated_both"] <= 4 * 3600
    data = s.read("materials", check["materials"])
    root = l.reader()
    reader = root.system.attention.scorer
    assert l.original.signature(reader) == check["reader"]
    net = l.initial(data, carry)
    before = l.original.signature(net)
    parameters = sum(p.numel() for p in net.parameters())
    assert before == check["lessons"][0]["models"][carry]["common"]
    opt = l.optimizer(net)
    stages = []
    step = 0
    with TemporaryDirectory(dir=s.W) as tmp:
        work = Path(tmp)
        with (work / LEDGER).open("x") as out:
            for stage, (key, repeats, peak) in enumerate(l.PROGRAM):
                lesson = l.Selection(data, key)
                test = check["lessons"][stage]
                assert (
                    test["phase"] == key
                    and test["drawings"] == lesson.answer_count
                    and test["rows"] == lesson.active
                )
                steps = sum(test["epochs"])
                count = 0
                for epoch in range(repeats):
                    plan = lesson.plan(epoch + 100 * stage)
                    order = l.fingerprint(plan)
                    assert (
                        order == test["order"][epoch]
                        and len(plan) == test["epochs"][epoch]
                    )
                    then = time.monotonic()
                    stats = []
                    votes = []
                    rows = 0
                    for j, p in enumerate(plan):
                        values, _ = lesson.signals(root, p)
                        lr = l.ramp(count, steps, peak)
                        scores = l.update(net, opt, values, lr, p.letters)
                        votes.append(
                            (
                                step,
                                stage,
                                epoch,
                                j,
                                lr,
                                len(p.row),
                                len(p.batch.windows),
                                p.letters,
                            )
                        )
                        stats.append(scores)
                        rows += len(p.row)
                        count += 1
                        step += 1
                        if len(stats) == 128 or j + 1 == len(plan):
                            a = torch.stack(stats)
                            assert torch.isfinite(a).all() and a.min() >= -1e-5
                            for step_row, result in zip(votes, a.tolist(), strict=True):
                                out.write(
                                    json.dumps(
                                        [*step_row, *result],
                                        allow_nan=False,
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                            out.flush()
                            stats.clear()
                            votes.clear()
                            if step // 512 != (step - len(a)) // 512 or j + 1 == len(
                                plan
                            ):
                                print(
                                    arm,
                                    key,
                                    epoch,
                                    j + 1,
                                    len(plan),
                                    step,
                                    round(time.monotonic() - then, 2),
                                    round(float(scores[0]) / p.letters, 5),
                                    flush=True,
                                )
                    assert rows == lesson.active
                    stages.append(
                        dict(
                            phase=key,
                            epoch=epoch,
                            order=order,
                            steps=len(plan),
                            rows=rows,
                            marks=lesson.answer_count,
                            seconds=time.monotonic() - then,
                        )
                    )
                assert count == steps
                del lesson
        assert all(
            int(opt.state[t]["step"]) == step and torch.isfinite(t).all()
            for t in net.parameters()
        )
        assert l.original.signature(reader) == check["reader"]
        assert l.original.signature(net) != before
        save_file(net.state_dict(), str(work / TABLES))
        restored = l.initial(data, carry, device="cpu")
        restored.load_state_dict(load_file(str(work / TABLES)))
        final = l.original.signature(restored)
        assert final == l.original.signature(net)
        if prior is not None:
            assert prior["initial"] == before and prior["parameters"] == parameters
            assert prior["updates"] == step and prior["terminal"] != final
            assert all(
                r["order"] == q["order"]
                for r, q in zip(stages, prior["epochs"], strict=True)
            )
        dest = s.W / arm
        assert not dest.exists()
        dest.mkdir()
        for filename in (TABLES, LEDGER):
            (work / filename).rename(dest / filename)
    files = {str(p.relative_to(s.W)): c.sha(p) for p in dest.iterdir()}
    s.finish(
        arm,
        start,
        files=files,
        initial=before,
        terminal=final,
        conditions=l.PROGRAM,
        reader=check["reader"],
        updates=step,
        epochs=stages,
        parameters=parameters,
        reader_parameters=sum(p.numel() for p in reader.parameters()),
        steps_sha256=files[f"{arm}/{LEDGER}"],
        weights=files[f"{arm}/{TABLES}"],
        control=previous if carry else None,
        preflight=limit,
        materials=check["materials"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
