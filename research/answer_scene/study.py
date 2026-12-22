"""Public codes, paper versions and source identities used by the local UI check."""

from pathlib import Path
from zipfile import ZipFile
import os
from research.visual_dialogue import common as c
from research.printed_address import product as demo
from research.conditional_ink import seal as prev, study as u
from research.bilingual_evidence import write, source, edition, frame
from research.survey_reader import study as survey

A = c.BASE / "answer-scene"
W = c.HOME / "answer-scene"
R = Path("research/answer_scene")
LIST = Path("answer-scene-files.txt")
PLAN = "38184fc005633d872937677a8d2360c829dac540d9499b453d2d01e075f650db"
EXAMPLE = "16064b5fe26632f38fdeea0249f251c2c018175ba1568f956cbffc4fe7855f25"
DEMO = ("mercer", "whitty", "en-A", "zh-A")


def path(stage):
    if stage not in ("replay", "browser", "check", "display"):
        raise ValueError(stage)
    return A / (stage + ".json")


def start(stage, device):
    if os.getenv("CUDA_VISIBLE_DEVICES", "") != ("0" if device else ""):
        raise ValueError("Check the device")
    if path(stage).exists():
        raise FileExistsError(stage)
    return c.start()


def pages():
    items = {str(A / "protocol.md"): PLAN, str(demo.s.A / "examples.json"): EXAMPLE}
    c.verify(items)
    return items | c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            LIST,
            "research/visual_dialogue/common.py",
            "research/printed_address/product.py",
        ]
    )


def cohort(trained, desk):
    prior, b = u.read("service", trained)
    _, sb = survey.load("result", desk)
    rows, release, more = prev.closed(b[str(u.path("seal"))])
    earlier, issued, _ = write.release(release["writer"])
    assert earlier == rows and len(rows) == 4525
    keep = {}
    old = {"en": set(), "zh": set()}
    for r in rows:
        group = old[r["language"]]
        if len(group) < 16 and r["rgb"] not in group:
            group.add(r["rgb"])
            keep[r["ordinal"]] = r
    assert len(keep) == 32
    plan, pics = demo.acquire(EXAMPLE)
    assert tuple(v["key"] for v in plan["examples"][:4]) == DEMO
    return (
        rows,
        keep,
        issued,
        release,
        plan,
        pics,
        pages() | sb | b | more | c.pins(list(pics.values())),
    )


def stage_inputs(folder, stage, keep, plan, pics):
    tasks = []
    if stage == "replay":
        with ZipFile(edition.original("test.zip")) as photos:
            for i, r in keep.items():
                source.photo(photos, r)
                name = f"private-{i:04d}"
                raw = photos.read(r["member"])
                assert c.digest(raw) == r["source"]
                (folder / (name + ".jpg")).write_bytes(raw)
                tasks.append(dict(key=name, ask=r["question"], image=name))
    for t in plan["examples"]:
        if stage == "browser" and t["key"] not in DEMO:
            continue
        tasks.append({k: t[k] for k in ("key", "ask", "image")})
    for k, p in pics.items():
        os.link(p, folder / (k + ".jpg"))
    c.save(folder / "requests.json", tasks)
    return tasks


def collect(rows, keep, issued, release):
    records = {}
    for d, path in ((issued, write.PATH), (release, prev.emit.PATH)):
        for batch, _ in frame.groups(path, rows, d, pixels=True):
            for r in batch:
                if r["ordinal"] in keep:
                    records.setdefault(r["ordinal"], []).append(r)
    assert set(keep) == set(records)
    return records


def load(stage, pin):
    if not pin:
        raise ValueError("External source required")
    rec = c.read(path(stage), pin)
    if not pages().items() <= rec["bindings"].items() or rec["stage"] != stage:
        raise ValueError("Wrong source")
    c.verify(rec["bindings"])
    return rec, rec["bindings"] | {str(path(stage)): pin}


def ledger(stage, key):
    file = W / stage / "run.json"
    return c.read(file, key)


def save(stage, t, b, **fields):
    cost = c.cost(t)
    if cost["wall_s"] >= 3600 or int(cost["memory.swap.peak"]):
        raise RuntimeError(cost)
    if not pages().items() <= b.items():
        raise ValueError("Missing source")
    c.verify(b)
    h = c.save(path(stage), dict(stage=stage, cost=cost, bindings=b, **fields))
    path(stage).chmod(0o644)
    print(stage, h, round(cost["wall_s"], 3), flush=True)
