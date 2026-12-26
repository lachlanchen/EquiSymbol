"""Serial text-free page inference, preserving every visible stroke and stop."""

from contextlib import nullcontext

import sys
from zipfile import ZipFile
from research.visual_dialogue import responses
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from equisymbol.visual_dialogue import surface, reading_rotation as rotate
from research.visual_dialogue import learn, prepare, common as c
from research.ink_prediction import emit, learner, study as old
from research.twin_print import engine
from research.parallel_pages.write import verified, stamp
from . import project, study as s

PART = s.PART


def directory(name, i):
    if name not in s.MODES or i < 0 or i % PART or i >= 4 * 192 * len(s.MODES[name]):
        raise ValueError("Invalid output group")
    return s.W / "outputs" / name / f"{i:04d}"


def run(net, cache, name, tag, delta=None):
    parts = []
    reused = []
    tick = perf_counter()
    with cache as source:
        for i in range(0, len(source.seq), PART):
            batch = source.seq[i : i + PART]
            dst = directory(name, i)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                meta = c.read(dst / "part.json")
                for path, h in meta["files"].items():
                    c.check(dst / path, h)
                reused.append(i)
            else:
                with TemporaryDirectory(dir=dst.parent) as tmp:
                    folder = Path(tmp) / "stream"
                    folder.mkdir()
                    meta = emit.write(folder, net, delta, source, batch, i, tag)
                    emit.validate(meta, batch, i, tag)
                    c.save(folder / "part.json", meta)
                    folder.rename(dst)
            emit.validate(meta, batch, i, tag)
            parts.append(meta)
            if (i + len(batch)) % 128 == 0:
                print(name, i + len(batch), round(perf_counter() - tick, 3), flush=True)
    return dict(parts=parts, reused=reused, stamp=tag, elapsed=perf_counter() - tick)


def walk(cache, arm, report):
    for start, part in zip(
        range(0, len(cache.seq), PART), report["parts"], strict=True
    ):
        batch = cache.seq[start : start + PART]
        emit.validate(part, batch, start, report["stamp"])
        folder = directory(arm, start)
        if c.read(folder / "part.json") != part:
            raise ValueError("Changed part")
        rows = c.consume(folder / emit.ITEMS, part["files"][emit.ITEMS])
        seen = set()
        with ZipFile(
            c.check(folder / emit.PACKETS, part["files"][emit.PACKETS])
        ) as archive:
            for i, ((call,), row) in enumerate(zip(batch, rows, strict=True), start):
                assert i == call.i
                addr = emit.address(cache.turns[i], call, i)
                assert all(row[k] == v for k, v in addr.items())
                output = responses.replay(archive, row, seen)
                assert row["record"]["valid"] == output.complete
                if output.text is not None:
                    assert output.text == "".join(output.displayed.characters)
                yield row, output
            assert len(seen) == part["assets"] == len(archive.namelist())
            assert set(archive.namelist()) == {x + ".eqg" for x in seen}


def main(pin, arm):
    name = "write-" + arm
    tick = s.begin(name, True)
    assert arm in s.MODES
    study = s.read("data", pin)
    plane, _ = verified(s.ROTATION)
    prior = engine.prior
    bind = study["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        prior.path("recount"),
        prior.path("fit-plane"),
        prior.trained("plane"),
        prior.M,
        prior.R / "trial.py",
        prior.R / "study.py",
        prior.gain.M,
        old.R / "emit.py",
        old.R / "learner.py",
        c.M / "surface.py",
        c.M / "ink_writer.py",
        "research/twin_print/engine.py",
        "research/parallel_pages/write.py",
        "research/reading_field/study.py",
    )
    gpu = {}
    with engine.device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        engine.trial.check_clean(net, plane["base"])
        change = nullcontext()
        if arm == "plane":
            recovery = rotate.read(
                "plane", file=prior.trained("plane"), digest=plane["weights"]
            )
            assert learn.digest(recovery.state_dict()) == plane["terminal"]
            change = rotate.install(net.model, recovery, origin=plane["base"])
        with change:
            output = run(net, project.source(study, arm), arm, stamp(arm, bind))
    count = sum(k["cases"] for k in output["parts"])
    assert count == study["cases"] * len(s.MODES[arm])
    seconds = sum(sum(k["batch_s"]) for k in output["parts"])
    s.publish(
        name,
        tick,
        bind,
        arm=arm,
        weight=plane["weights"] if arm == "plane" else None,
        data=pin,
        cert=s.ROTATION,
        output=output,
        model_s=seconds,
        gpu=gpu,
        cases=count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
