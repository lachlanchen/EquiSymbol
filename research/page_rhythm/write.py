"""Generate alternatives as free-standing glyph streams. No response labels."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from equisymbol.visual_dialogue import surface
from research.ink_prediction import study as old, emit, learner
from research.reading_field import study as device
from research.reading_rotation import study as prior
from research.visual_dialogue import common as c, prepare
from . import study as s, project


def directory(offset):
    return s.OUTPUT / f"{offset:05d}"


def stamp(bindings):
    return c.digest(
        c.orjson.dumps(["original", bindings], option=c.orjson.OPT_SORT_KEYS)
    )


def issue(net, total_cases, cache, tag):
    parts = []
    reused = []
    total = 0
    start = perf_counter()
    for at in range(0, len(cache.seq), emit.PART):
        dest = directory(at)
        dest.parent.mkdir(parents=True, exist_ok=True)
        group = cache.seq[at : at + emit.PART]
        if dest.is_dir():
            meta = c.read(dest / "part.json")
            emit.validate(meta, group, at, tag)
            for name, h in meta["files"].items():
                c.check(dest / name, h)
            reused.append(at)
        else:
            with TemporaryDirectory(dir=dest.parent) as tmp:
                folder = Path(tmp) / "part"
                folder.mkdir()
                meta = emit.write(folder, net, None, cache, group, at, tag)
                emit.validate(meta, group, at, tag)
                c.save(folder / "part.json", meta)
                folder.rename(dest)
        parts.append(meta)
        total += meta["cases"]
        print(
            "original",
            total,
            "of",
            total_cases,
            round(perf_counter() - start, 2),
            flush=True,
        )
    assert total == total_cases
    return dict(
        cases=total,
        stamp=tag,
        parts=parts,
        reused=reused,
        model_s=sum(sum(p["batch_s"]) for p in parts),
    )


def main(pin):
    t = s.begin("write", True)
    data = s.read("data", pin)
    files = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        prior.R / "trial.py",
        prior.R / "study.py",
        old.R / "emit.py",
        old.R / "learner.py",
        c.M / "ink_writer.py",
        c.M / "surface.py",
        "research/reading_field/study.py",
    )
    gpu = {}
    with project.Cache(data) as cache, device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        report = issue(net, data["cases"], cache, stamp(files))
    s.publish("write", t, files, inputs=pin, gpu=gpu, report=report)


if __name__ == "__main__":
    main(*sys.argv[1:])
