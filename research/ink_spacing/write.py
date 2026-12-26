"""Issue exactly one free translation in every condition, in length-sorted batches."""

import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from equisymbol.visual_dialogue import surface
from research.ink_prediction import emit, learner, study as old
from research.reading_field import study as d
from research.reading_rotation import trial, study as rotation
from research.parallel_pages.write import stamp, verified
from research.visual_dialogue import common as c, prepare
from . import study as s, project

PART = 24


def directory(i):
    if i < 0 or i % PART:
        raise ValueError("Unexpected batch")
    return s.W / "original" / f"{i:05d}"


def issue(net, cache, tag):
    parts = []
    reused = []
    start = perf_counter()
    for i in range(0, len(cache.seq), PART):
        dest = directory(i)
        dest.parent.mkdir(exist_ok=True)
        group = cache.seq[i : i + PART]
        if dest.exists():
            meta = c.read(dest / "part.json")
            emit.validate(meta, group, i, tag)
            for name, h in meta["files"].items():
                c.check(dest / name, h)
            reused.append(i)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                from pathlib import Path

                block = Path(tmp) / "writing"
                block.mkdir()
                meta = emit.write(block, net, None, cache, group, i, tag)
                emit.validate(meta, group, i, tag)
                c.save(block / "part.json", meta)
                block.rename(dest)
        parts.append(meta)
        print(
            "written",
            i + len(group),
            "of",
            len(cache.seq),
            round(perf_counter() - start, 2),
            flush=True,
        )
    assert sum(x["cases"] for x in parts) == s.TOTAL
    return dict(
        parts=parts,
        resumed=reused,
        stamp=tag,
        model_s=sum(sum(x["batch_s"]) for x in parts),
    )


def main(pin, prior):
    t = s.begin("write", True)
    data = s.read("data", pin)
    plane, _ = verified(prior)
    bound = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        rotation.path("recount"),
        rotation.R / "trial.py",
        old.R / "emit.py",
        old.R / "learner.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        c.M / "reading_gain.py",
        "research/reading_field/study.py",
        "research/parallel_pages/write.py",
    )
    gpu = {}
    with project.Cache(data) as cache, d.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        trial.check_clean(net, plane["base"])
        info = issue(net, cache, stamp("original", bound))
        trial.check_clean(net, plane["base"])
    s.publish("write", t, bound, data=pin, prior=prior, gpu=gpu, **info)


if __name__ == "__main__":
    main(*sys.argv[1:])
