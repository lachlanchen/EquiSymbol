"""Run both Original conditions and three Flow conditions with one shared backbone."""

from contextlib import nullcontext
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from equisymbol.visual_dialogue import (
    surface,
    reading_gain as gain,
    reading_rotation as rotate,
)
from research.visual_dialogue import common as c, learn, prepare
from research.ink_prediction import emit, learner, study as old
from research.parallel_pages.write import stamp, verified
from research.twin_print import engine
from . import project, study as s


PART = 12


def directory(name, i):
    if name not in s.PLANS or i < 0 or i % PART or i >= s.N:
        raise ValueError("Invalid output group")
    return s.W / "outputs" / name / f"{i:04d}"


def run(net, data, name, tag):
    parts = []
    reused = []
    tick = perf_counter()
    with project.inputs(data, name) as source:
        for i in range(0, s.N, PART):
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
                    meta = emit.write(folder, net, None, source, batch, i, tag)
                    emit.validate(meta, batch, i, tag)
                    c.save(folder / "part.json", meta)
                    folder.rename(dst)
            emit.validate(meta, batch, i, tag)
            parts.append(meta)
            if (i + len(batch)) % 48 == 0:
                print(name, i + len(batch), round(perf_counter() - tick, 3), flush=True)
    return dict(parts=parts, reused=reused, stamp=tag, elapsed=perf_counter() - tick)


def main(pin):
    t = s.begin("write", True)
    record = s.read("data", pin)
    fit = s.base.read("fit", record["fit"])
    base = record["bindings"] | s.bind(s.path("data"), s.R / "write.py")
    assert fit["data"] == record["experiment"] and fit["first_verified"]
    prior = engine.prior
    plane, _ = verified(fit["cert"])
    gpu = {}
    outputs = {}
    with engine.device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        engine.trial.check_clean(net, plane["base"])
        for name in s.PLANS[:2]:
            outputs[name] = run(net, record, name, stamp(name, base))
        recovery = rotate.read(
            "plane", file=prior.trained("plane"), digest=plane["weights"]
        )
        assert learn.digest(recovery.state_dict()) == plane["terminal"]
        assert (
            plane["weights"] == fit["gpu"]["plane"]
            and plane["base"] == fit["gpu"]["origin"]
        )
        with rotate.install(net.model, recovery, origin=plane["base"]):
            for arm in s.base.ARMS:
                name = arm + "-flow"
                manager = nullcontext()
                if arm in s.base.FITS:
                    ref = fit["updates"][arm]
                    state = gain.read(engine.file(arm), digest=ref["sha"])
                    assert gain.identity(state) == ref["terminal"]
                    manager = gain.install(net.model, state, origin=plane["base"])
                with manager:
                    outputs[name] = run(net, record, name, stamp(name, base))
    assert list(outputs) == list(s.PLANS)
    s.publish(
        "write",
        t,
        base,
        data=pin,
        output=outputs,
        gpu=gpu,
        replies=sum(r["cases"] for x in outputs.values() for r in x["parts"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
