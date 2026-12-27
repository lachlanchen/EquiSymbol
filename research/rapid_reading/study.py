"""Common pins, constraints and saved endpoint restores."""

from pathlib import Path

from research.late_cuts import study as previous
from research.united_reading import study as u
from research.united_reading.study import b, w, c, s

A = c.BASE / "rapid-reading"
W = c.HOME / "rapid-reading"
R = Path("research/rapid_reading")
ARM = ("concurrent", "direct", "recheck")
STATE = ("whole", "transfer")
RULE = "4c16ff9dac8fe64220a1c81fc734bb687af1e5e622c8502d467c12e986053801"
PROOF = "174fa3f4b2de40f10d2742c7465315fda9dcc7941eac93216c3a348c1ca2fd09"
SOURCE = (
    Path("equisymbol/rapid_reading.py"),
    Path("equisymbol/rapid_reading.cpp"),
    Path("equisymbol/parallel_ink.py"),
    previous.SPEED,
    Path("equisymbol/visual_dialogue/print_run.py"),
    Path("radial/stream_exchange.py"),
    Path("radial/stream_folio.py"),
    Path("radial/ilm/tokens.py"),
)


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more, gpu=False):
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "rapid-" + stage,
        R / "__init__.py",
        R / "study.py",
        A / "protocol.md",
        path("proof"),
        Path("research/formal/RapidReading.lean"),
        w.R / "study.py",
        w.path("whole"),
        w.path("course"),
        u.R / "study.py",
        u.path("transfer"),
        b.R / "study.py",
        previous.R / "study.py",
        *(
            s.S / n
            for n in ["eye.py", "camera.py", "answer.py", "interval.py", "context.py"]
        ),
        s.EYE,
        *SOURCE,
        *more,
        gpu=gpu,
    )


def emit(stage, t, bound, **details):
    c.verify(bound)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, cost=c.cost(t), bindings=bound, **details)
        ),
        flush=True,
    )


def read(stage, pin):
    data = c.read(path(stage), pin)
    assert data["stage"] == stage and data["bindings"][str(A / "protocol.md")] == RULE
    c.verify(data["bindings"])
    return data


def states(transfer):
    results = {
        "whole": w.read("whole", b.WHOLE),
        "transfer": u.read("transfer", transfer),
    }
    assert all(row["total"] == 85836590 for row in results.values())
    assert results["whole"]["course"] == u.SPAN
    for name, row in results.items():
        c.check(weights(name), row["state"])
    return results


def weights(name):
    assert name in STATE
    return (w.W if name == "whole" else u.W) / (name + ".safetensors")


def restore(name, results):
    from equisymbol.ink_span.answer import Model

    data = w.read("course", u.SPAN)
    assert data["scan"] == w.OPTICS
    scan = s.load("scan", data["scan"])
    return Model.restore(
        s.EYE, scan["state"], weights(name), results[name]["state"], "cuda"
    )
