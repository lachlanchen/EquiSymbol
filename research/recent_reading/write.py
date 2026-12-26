"""One reader per fresh process. No reference-file access."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter
from equisymbol.visual_dialogue import (
    surface,
    reading_rotation as rotation,
    visual_values,
)
from research.parallel_pages.write import stamp
from research.ink_prediction import study as old, fit, emit, learner
from research.reading_field import study as device
from research.reading_rotation import study as prior, trial
from research.visual_values import study as memory
from research.visual_dialogue import common as c, prepare, learn
from research.printed_language import study as language, write as original
from . import study as s, project

PART = 12


def directory(arm, i):
    if arm not in s.ARMS or i < 0 or i % PART:
        raise ValueError("Unknown output group")
    return s.W / "outputs" / arm / f"{i:04d}"


def issue(net, arm, delta, cache, tag):
    pieces = []
    reused = []
    start = perf_counter()
    for i in range(0, len(cache.seq), PART):
        dest = directory(arm, i)
        dest.parent.mkdir(exist_ok=True, parents=True)
        group = cache.seq[i : i + PART]
        if dest.exists():
            meta = c.read(dest / "part.json")
            emit.validate(meta, group, i, tag)
            for name, sha in meta["files"].items():
                c.check(dest / name, sha)
            reused.append(i)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                block = Path(tmp) / "writing"
                block.mkdir()
                meta = emit.write(block, net, delta, cache, group, i, tag)
                emit.validate(meta, group, i, tag)
                c.save(block / "part.json", meta)
                block.rename(dest)
        pieces.append(meta)
        print(
            arm,
            i + len(group),
            "of",
            len(cache.seq),
            round(perf_counter() - start, 3),
            flush=True,
        )
    assert sum(p["cases"] for p in pieces) == len(cache.seq)
    return dict(
        parts=pieces,
        reused=reused,
        stamp=tag,
        model_s=sum(sum(p["batch_s"]) for p in pieces),
    )


def main(arm, pin, pilot):
    if arm not in s.ARMS:
        raise ValueError(arm)
    name = "write-" + arm
    t = s.begin(name, True)
    data = s.read("data", pin)
    receipt = language.read("recount", pilot)
    assert receipt["passed"] and receipt["responses"] == 864
    earlier = language.read(
        "write-" + arm, receipt["bindings"][str(language.path("write-" + arm))]
    )
    cert, proof = earlier["rotations"], earlier["values"]
    plane, ink, detail = original.checked(cert, proof)
    bound = data["bindings"] | s.bind(
        s.path("data"),
        language.path("recount"),
        language.R / "write.py",
        language.R / "study.py",
        s.R / "write.py",
        "research/parallel_pages/write.py",
        prior.path("recount"),
        prior.path("fit-plane"),
        prior.M,
        prior.R / "trial.py",
        prior.R / "study.py",
        prior.trained("plane"),
        memory.path("recount"),
        memory.path("fit-detail"),
        memory.M,
        memory.R / "study.py",
        memory.trained("detail"),
        old.path("fit-ink"),
        old.R / "emit.py",
        old.R / "learner.py",
        old.R / "fit.py",
        fit.trained("ink"),
        c.R / "responses.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        prior.gain.M,
        "research/reading_field/study.py",
    )
    gpu = {}
    with project.Cache(data) as cache, device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        trial.check_clean(net, plane["base"])
        manager = nullcontext()
        if arm == "plane":
            recovery = rotation.read(
                "plane", file=prior.trained("plane"), digest=plane["weights"]
            )
            assert learn.digest(recovery.state_dict()) == plane["terminal"]
            manager = rotation.install(net.model, recovery, origin=plane["base"])
            delta = None
        elif arm == "detail":
            delta = visual_values.read(
                "detail", detail["weights"], net.lm_head.weight.device
            )
            assert learn.digest(delta.state_dict()) == detail["terminal"]
        else:
            delta = emit.activate(net, arm, ink if arm == "ink" else {})
        with manager:
            report = issue(net, arm, delta, cache, stamp(arm, bound))
        trial.check_clean(net, plane["base"])
    s.publish(
        name,
        t,
        bound,
        arm=arm,
        data=pin,
        pilot=pilot,
        rotations=cert,
        values=proof,
        gpu=gpu,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
