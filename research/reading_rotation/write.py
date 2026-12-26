"""Write both forms of every question through the unchanged physical interpreter."""

from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.visual_dialogue import common as c, prepare, responses
from research.reading_field import study as device
from research.ink_prediction import emit, study as original, learner
from equisymbol.visual_dialogue import surface, reading_gain as g
from equisymbol.visual_dialogue import reading_rotation as r
from . import study as s
from research.visual_dialogue import learn


def root(arm, task, i):
    if arm not in r.ARMS or task not in emit.STUDIES or i < 0 or i % emit.PART:
        raise ValueError("Unregistered generation")
    return s.W / "output" / arm / task / f"{i:05d}"


def stamp(arm, bindings):
    return c.digest(c.orjson.dumps([arm, bindings], option=c.orjson.OPT_SORT_KEYS))


def issue(net, arm, task, cache, tag, *, destination=root, delta=None):
    seq = emit.schedule(cache, task)
    resumed = []
    rows = []
    total = 0
    base = perf_counter()
    for i in range(0, len(seq), emit.PART):
        dest = destination(arm, task, i)
        dest.parent.mkdir(exist_ok=True, parents=True)
        batch = seq[i : i + emit.PART]
        if dest.is_dir():
            row = c.read(dest / "part.json")
            for key, pin in row["files"].items():
                c.check(dest / key, pin)
            resumed.append(i)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                folder = Path(tmp) / "response"
                folder.mkdir()
                row = emit.write(folder, net, delta, cache, batch, i, tag)
                c.save(folder / "part.json", row)
                folder.rename(dest)
        emit.validate(row, batch, i, tag)
        rows.append(row)
        total += row["cases"]
        print(
            "written",
            arm,
            task,
            total,
            "of",
            sum(map(len, seq)),
            round(perf_counter() - base, 2),
            flush=True,
        )
    return dict(
        schedule=responses.order(seq),
        chunks=rows,
        reused=resumed,
        model_s=sum(sum(r["batch_s"]) for r in rows),
        groups=len(seq),
        cases=total,
    )


def main(arm, pin):
    path = s.trained(arm)
    name = "write-" + arm
    start = s.begin(name, True)
    check = s.read("replay-" + arm, pin)
    record = s.read("fit-" + arm, check["fit"])
    previous = original.read("preflight", check["preflight"])
    if arm not in r.ARMS or not check["passed"] or not previous["passed"]:
        raise ValueError("Training verification required")
    bound = check["bindings"] | s.bind(
        s.path("replay-" + arm),
        s.R / "write.py",
        original.R / "emit.py",
        c.R / "responses.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
    )
    tag = stamp(arm, bound)
    gpu = {}
    delta = r.read(arm, file=path, digest=record["weights"])
    assert (
        check["exact"]
        and check["removed"]
        and learn.digest(delta.state_dict()) == record["terminal"]
    )
    # This is a source-only projection of the two panels.
    with ExitStack() as stack:
        caches = emit.stages(previous["sources"], stack)
        with device.restore(original.FOLDER, gpu) as (net, proc):
            prepare.address(proc)
            learner.classifier(net)
            surface.partner()
            with r.install(net.model, delta, origin=record["base"]):
                reports = {
                    task: issue(net, arm, task, caches[task], tag)
                    for task in emit.STUDIES
                }
            assert (
                not net.lm_head._forward_pre_hooks
                and g.identity(g.snapshot(net.model)) == record["base"]
            )
    assert sum(r["cases"] for r in reports.values()) == 13271
    s.publish(
        name,
        start,
        bound,
        arm=arm,
        replay=pin,
        fit=check["fit"],
        weight=record["weights"],
        reports=reports,
        stamp=tag,
        gpu=gpu,
        sources=previous["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
