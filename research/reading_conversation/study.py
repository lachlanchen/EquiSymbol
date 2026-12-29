from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.picture_conversation import data
from research.document_eye import study as z

R = Path("research/reading_conversation")
A = c.BASE / "reading-conversation"
W = c.HOME / "reading-conversation"
S = z.S
PANEL = "bcd0b25cbc3777fde3b3d5cf4d5c8b3a6defb0411235d70d89c1eb8b244246ad"
PLAN = "537e1705d0cb971596ed100bdc8b81ea397485856eae588beb6400e8c9eb8d8c"
OFFICIAL = "d42f70d686abc724a9169947a487f4509087ee69804277cc73950682cb700b4d"
BRANCHES = ("intact", "single", "exchanged")
SEED = 512121
PER = 20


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
            c.check(data.PUBLIC, PANEL),
            data.CODE,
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


def panel():
    stories, archive = data.panel(PANEL)
    by = {(r["domain"], r["index"]): i for i, r in enumerate(stories)}
    changed = [by[r["domain"], (r["index"] + 1) % PER] for r in stories]
    assert len(by) == len(stories) == 100 and sorted(changed) == list(range(100))
    for j, (s, other) in enumerate(zip(stories, changed, strict=True)):
        assert s["ordinal"] == j and s["page"] != stories[other]["page"]
    return stories, archive, changed


def file(report, key):
    return c.check(W / key, report["files"][key])


def rows(report, key):
    return list(c.consume(W / key, report["files"][key]))


def name(i):
    return f"outputs/story-{i:03d}.zip"
