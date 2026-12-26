"""One shared Plane model and every full or magnified request."""

import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

from equisymbol.visual_dialogue import surface, reading_rotation as rotate
from research.visual_dialogue import learn, prepare, common as c
from research.ink_prediction import emit, learner, study as old
from research.twin_print import engine
from research.parallel_pages.write import verified, stamp
from . import project, study as s

PART = 12


def directory(name, i):
    if name not in ("plane",) or i < 0 or i % PART or i >= project.N:
        raise ValueError("Invalid output group")
    return s.W / "outputs" / name / f"{i:04d}"


def run(net, data, name, tag):
    parts = []
    reused = []
    tick = perf_counter()
    with project.Cache(data) as source:
        for i in range(0, project.N, PART):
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


def main(pin, cert):
    t = s.begin("write", True)
    record = s.read("data", pin)
    plane, _ = verified(cert)
    b = record["bindings"] | s.bind(
        s.path("data"),
        s.R / "write.py",
        engine.prior.path("recount"),
        "research/parallel_pages/write.py",
        "research/twin_print/engine.py",
        "research/ink_prediction/emit.py",
        c.M / "reading_rotation.py",
    )
    gpu = {}
    with engine.device.restore(old.FOLDER, gpu) as (net, proc):
        prepare.address(proc)
        learner.classifier(net)
        surface.partner()
        engine.trial.check_clean(net, plane["base"])
        recovery = rotate.read(
            "plane", file=engine.prior.trained("plane"), digest=plane["weights"]
        )
        assert learn.digest(recovery.state_dict()) == plane["terminal"]
        with rotate.install(net.model, recovery, origin=plane["base"]):
            outputs = run(net, record, "plane", stamp("plane", b))
    count = sum(x["cases"] for x in outputs["parts"])
    assert count == project.N
    s.publish(
        "write",
        t,
        b,
        data=pin,
        cert=cert,
        output=outputs,
        gpu=gpu,
        plane=plane["weights"],
        cases=count,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
