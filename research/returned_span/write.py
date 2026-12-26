"""Choose the suffix only after the frozen blocks have seen an actual request."""

from contextlib import ExitStack
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from research.writing_span import write as previous, study as ws
from equisymbol.visual_dialogue import reading_gain as g, surface
from research.ink_prediction import emit, learner, study as old
from research.reading_field import study as d
from research.reading_rotation import write as schedule, study as rot
from research.visual_dialogue import common as c, prepare, responses
from . import replay, study as s


def root(arm, task, i):
    if arm != "ordered" or task not in emit.STUDIES or i < 0 or i % emit.PART:
        raise ValueError("Unregistered generation")
    return s.W / "output" / task / f"{i:05d}"


def issue(net, engine, task, cache, tag):
    seq = emit.schedule(cache, task)
    groups = emit.PART
    rows, reused = [], []
    total = 0
    begin = perf_counter()
    for i in range(0, len(seq), groups):
        dest = root("ordered", task, i)
        dest.parent.mkdir(exist_ok=True, parents=True)
        batch = seq[i : i + groups]
        if dest.exists():
            row = c.read(dest / "part.json")
            for key, pin in row["files"].items():
                c.check(dest / key, pin)
            reused.append(i)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                p = Path(tmp)
                row = previous.part(p, net, engine, cache, batch, i, tag)
                c.save(p / "part.json", row)
                p.rename(dest)
        emit.validate(row, batch, i, tag)
        total += row["cases"]
        rows.append(row)
        print(
            task,
            total,
            "of",
            sum(map(len, seq)),
            round(perf_counter() - begin, 2),
            flush=True,
        )
    return dict(
        schedule=responses.order(seq),
        chunks=rows,
        reused=reused,
        model_s=sum(sum(r["batch_s"]) for r in rows),
        groups=len(seq),
        cases=total,
    )


def main(pin):
    t = s.begin("write", True)
    check = s.read("replay", pin)
    fit = s.read("fit", check["fit"])
    plane = rot.read("fit-plane", fit["plane"])
    preflight = old.read("preflight", plane["preflight"])
    assert preflight["passed"] and check["passed"] and check["checks"]["restored"]
    bound = check["bindings"] | s.bind(
        s.path("replay"),
        s.R / "write.py",
        ws.R / "write.py",
        rot.R / "write.py",
        old.R / "emit.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
    )
    tag = schedule.stamp("ordered", bound)
    gpu = {}
    with ExitStack() as stack:
        caches = emit.stages(preflight["sources"], stack)
        with d.restore(old.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            surface.partner()
            engine = replay.runtime(net, fit)
            stamps = replay.previous.hooks(net)
            reports = {
                task: issue(net, engine, task, caches[task], tag)
                for task in emit.STUDIES
            }
            assert (
                replay.previous.hooks(net) == stamps
                and not engine.busy
                and not engine.plane.in_use
            )
            assert g.identity(g.snapshot(net.model)) == plane["base"]
    assert sum(r["cases"] for r in reports.values()) == 13271
    s.publish(
        "write",
        t,
        bound,
        arm="ordered",
        replay=pin,
        fit=check["fit"],
        reports=reports,
        stamp=tag,
        gpu=gpu,
        sources=preflight["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
