from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.reading_conversation import study as first
from research.document_eye import study as z

R = Path("research/page_questions")
A = c.BASE / "page-questions"
W = c.HOME / "page-questions"
S = z.S
PLAN = "fca057a15266175fcf58aa0b225b19ce7ca3bd68c9f9db78b994fc70af50c683"
EARLIER = "6dd8844cc76344f09562064cf6fd55b264f223a46240b62c0752bd42fc3aa628"
CROSS = "cfd0f79243b74ec23e2bbd495d3e64b8f8daf25ae6ba76f60f419c6851ba9e23"
BRANCHES = ("intact", "exchanged")
LABELS = ("page", "earlier", "single", "exchanged", "motion")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *sources, gpu=False):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 11) << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    assert not path(stage).exists()
    return tick, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PLAN),
            c.check(first.path("check"), EARLIER),
            first.R / "study.py",
            S / "page_dialogue.py",
            R / "study.py",
            R / "__init__.py",
            S / "conversation.py",
            *sources,
        ]
    )


def issue(stage, tick, bindings, **values):
    c.verify(bindings)
    print(
        stage,
        c.save(
            path(stage),
            dict(stage=stage, bindings=bindings, cost=c.cost(tick), **values),
        ),
        flush=True,
    )


def read(stage, pin):
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def file(report, key):
    return c.check(W / key, report["files"][key])


def rows(report, key):
    return list(c.consume(W / key, report["files"][key]))


def name(i):
    return f"outputs/story-{i:03d}.zip"
