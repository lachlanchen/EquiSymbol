"""Generate six transformed views serially, without reference transcriptions."""

from pathlib import Path
import sys
from time import perf_counter
from tempfile import TemporaryDirectory
from equisymbol.visual_dialogue import surface
from research.parallel_pages.write import stamp
from research.ink_prediction import study as old, emit, learner
from research.reading_field import study as device
from research.visual_dialogue import common as c, prepare
from . import study as s, project

PART = 12


def directory(arm, i):
    if arm != "original" or i < 0 or i % PART:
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
    assert sum(p["cases"] for p in pieces) == project.N
    return dict(
        parts=pieces,
        reused=reused,
        stamp=tag,
        model_s=sum(sum(p["batch_s"]) for p in pieces),
    )


def main(pin):
    t = s.begin("write", True)
    data = s.read("data", pin)
    bound = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        "research/parallel_pages/write.py",
        old.R / "emit.py",
        old.R / "learner.py",
        old.R / "study.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        "research/reading_field/study.py",
    )
    gpu = {}
    with project.Cache(data) as cache, device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        report = issue(net, "original", None, cache, stamp("original", bound))
    s.publish("write", t, bound, data=pin, gpu=gpu, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
