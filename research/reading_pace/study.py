"""Release and admission for the separately timed paths."""

from pathlib import Path
import os

from research.reading_refocus import study as refocus
from research.press_test import cmrc
from research.visual_dialogue import common as c

A = c.BASE / "reading-pace"
W = c.HOME / "reading-pace"
R = Path("research/reading_pace")
RULE = "c97efb34989f5288ae70bffaa413bd8ccef7e40e2a0a6a597c48c51aa21fff75"
REPEAT = 3
SEED = 512244
PATHS = ("standard", "overlap")
PRIOR = refocus.QUESTIONS
FORMS = refocus.FORMS


def path(name):
    return A / (name + ".json")


def begin(name, *dependencies, gpu=False):
    t = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (16 if gpu else 11) << 30
    os.umask(0o077)
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    assert (
        not path(name).exists()
        and not W.is_symlink()
        and W.stat().st_uid == os.getuid()
    )
    assert W.stat().st_mode & 0o077 == 0
    files = [
        c.check(A / "protocol.md", RULE),
        A / "kernel.json",
        "research/formal/PictureSeams.lean",
        R / "study.py",
        R / "__init__.py",
        cmrc.s.R / "cmrc.py",
        cmrc.s.R / "study.py",
        refocus.R / "study.py",
        *dependencies,
    ]
    return t, c.common() | c.pins(files)


def read(name, pin):
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == RULE
    c.verify(d["bindings"])
    return d


def publish(name, t, b, **details):
    c.verify(b)
    pin = c.save(path(name), dict(stage=name, bindings=b, cost=c.cost(t), **details))
    read(name, pin)
    print(name, pin, flush=True)


def admit(review, focus):
    with cmrc.edition() as q:
        original = q.read("review", review)
        assert original["verified"] and original["questions"] == 192
        score = q.read("result", original["result"])
        assert score["source"] == PRIOR
        need = original["decision"]["alignment"] or any(
            score["summary"]["transfer/" + form]["first_site_fraction"] < 0.9
            for form in ("serif", "jpeg")
        )
    weights = ["original"]
    if need:
        report = refocus.read("review", focus)
        assert report["verified"] and report["source"] == PRIOR
        results = refocus.read("result", report["result"])
        verified = refocus.read("seal", results["seal"])
        earlier = refocus.read("write", verified["write"])
        assert earlier["decision"]["review"] == review and verified["verified"]
        assert report["decision"] == results["decision"]
        if report["decision"]["offer"]:
            weights.append("focus1")
    else:
        assert focus == "none"
    return dict(
        review=review,
        focus=focus,
        source=PRIOR,
        weights=weights,
        old_result=original["result"],
    )


def asset(d, name):
    return c.check(W / name, d["files"][name])
