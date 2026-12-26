"""Generate alternatives as free-standing glyph streams. No response labels."""

from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from equisymbol.visual_dialogue import surface, reading_rotation as rotation
from research.ink_prediction import study as old, emit, fit, learner
from research.reading_field import study as device
from research.reading_rotation import study as prior, trial
from research.visual_dialogue import common as c, prepare, learn
from . import study as s, project


def directory(arm, offset):
    if arm not in s.ARMS or offset < 0 or offset % emit.PART:
        raise ValueError("Unexpected condition")
    return s.W / "outputs" / arm / f"{offset:05d}"


def stamp(arm, bindings):
    return c.digest(c.orjson.dumps([arm, bindings], option=c.orjson.OPT_SORT_KEYS))


def verified(pin):
    # Every earlier control has a complete independent packet recount.
    count = prior.read("recount", pin)
    assert count["passed"] and count["distinct"] == 66355
    result = prior.read("result", count["result"])
    fixed = prior.read("sealed", result["sealed"])
    plane = prior.read("fit-plane", fixed["fit"]["plane"])
    ink = old.read("fit-ink", plane["full"])
    assert (
        ink["prefix"] == plane["prefix"]
        and ink["trainable"] == 148 * plane["trainable"]
    )
    c.check(fit.trained("ink"), ink["weights"])
    c.check(prior.trained("plane"), plane["weights"])
    return plane, ink


def issue(arm, net, adapter, cache, tag):
    parts = []
    reused = []
    total = 0
    start = perf_counter()
    for at in range(0, len(cache.seq), emit.PART):
        dest = directory(arm, at)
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
                meta = emit.write(folder, net, adapter, cache, group, at, tag)
                emit.validate(meta, group, at, tag)
                c.save(folder / "part.json", meta)
                folder.rename(dest)
        parts.append(meta)
        total += meta["cases"]
        print(
            arm,
            total,
            "of",
            4 * len(cache.turns),
            round(perf_counter() - start, 2),
            flush=True,
        )
    assert total == 4 * len(cache.turns)
    return dict(
        cases=total,
        stamp=tag,
        parts=parts,
        reused=reused,
        model_s=sum(sum(p["batch_s"]) for p in parts),
    )


def main(pin, cert):
    t = s.begin("write", True)
    data = s.read("data", pin)
    plane, ink = verified(cert)
    files = data["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        prior.path("recount"),
        prior.path("fit-plane"),
        prior.M,
        prior.R / "trial.py",
        prior.R / "study.py",
        prior.trained("plane"),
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
    recovery = rotation.read(
        "plane", file=prior.trained("plane"), digest=plane["weights"]
    )
    assert learn.digest(recovery.state_dict()) == plane["terminal"]
    summaries = {}
    gpu = {}
    with project.Cache(data) as cache, device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        trial.check_clean(net, plane["base"])
        for arm in s.ARMS:
            if arm == "plane":
                manager = rotation.install(net.model, recovery, origin=plane["base"])
                delta = None
            else:
                manager = nullcontext()
                delta = emit.activate(net, arm, ink if arm == "ink" else {})
            with manager:
                summaries[arm] = issue(arm, net, delta, cache, stamp(arm, files))
            del delta
            trial.check_clean(net, plane["base"])
    s.publish(
        "write",
        t,
        files,
        inputs=pin,
        confirm=cert,
        weights=dict(original=None, ink=ink["weights"], plane=plane["weights"]),
        gpu=gpu,
        reports=summaries,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
