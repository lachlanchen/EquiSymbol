"""Read all eight release rows per question only after the photographic recount."""

import os
from pathlib import Path
from research.ink_prediction import assess, study as photo
from research.visual_dialogue import common as c

A = c.BASE / "checked-answers"
W = c.HOME / "checked-answers"
R = Path("research/checked_answers")
PLAN = "179c98f54d3faf9812f38899275d35be299f666ff7a04a0049dc31044ac558fa"
PROOF = "050e37a5d21c1bb4bfdd5ac8c83b15c4c1e084a001f971604881883bae4681dc"
SEED = 1200424
DRAWS = 10000
VIEWS = photo.MODES
ARMS = ("ink", "original", "answer")
ALL = (*ARMS, "shuffle")


def start(stage, gpu=False):
    t = c.start()
    if not gpu and (
        int(c.cost(t)["memory.max"]) > 8 << 30
        or os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    ):
        raise RuntimeError("Use the registered CPU job")
    if (A / (stage + ".json")).exists():
        raise FileExistsError(stage)
    c.check(A / "protocol.md", PLAN)
    c.check(A / "proof.json", PROOF)
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    return t


def source(seal, grade, recount):
    verification = photo.read("recount", recount)
    scored = photo.read("result", grade)
    if (
        verification["result"] != grade
        or scored["sealed"] != seal
        or verification["matched"] != 53084
    ):
        raise ValueError("Compare the complete authenticated releases")
    manifest, all_outputs = assess.authenticate(seal)
    table = all_outputs["textvqa"]
    scores = list(c.consume(assess.LEDGER, scored["files"][assess.LEDGER.name]))
    assert len(scores) == photo.N
    data = []
    for i, credits in enumerate(scores):
        assert credits["row"] == i
        records = {}
        for a in ALL:
            for v in VIEWS:
                result = table[a][i, v]
                m = result["record"]
                s = credits["scores"][a][v]
                assert (
                    result["id"] == credits["id"]
                    and result["images"][0] == credits["photo"]
                )
                assert s["visible"] == m["visible"] and s["stop"] == m["stop"]
                assert s["decisions"] == len(m["feedback"])
                records[v, a] = m
        data.append((credits, records))
    bound = manifest["bindings"] | c.pins(
        [photo.path(x) for x in ("sealed", "result", "recount")]
        + [
            A / "protocol.md",
            A / "proof.json",
            photo.R / "assess.py",
            photo.R / "audit.py",
            R / "study.py",
            c.M / "checked_answers.py",
        ]
    )
    return data, bound


def write(stage, t, pins, **report):
    c.verify(pins)
    sha = c.save(
        A / (stage + ".json"),
        dict(stage=stage, bindings=pins, cost=c.cost(t), **report),
    )
    print(stage, sha, round(c.cost(t)["wall_s"], 3), flush=True)
