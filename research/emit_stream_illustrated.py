"""Emit all literal visits and answer actions before any model has a reference join."""

from __future__ import annotations
import base64
import os
import sys
import time
import cv2
import torch

from radial.stream_exchange import dumps, loads
from radial.stream_unified import Model
from radial.stream_illustrated_writer import Illustrator, ARMS, ANSWERS
from radial.stream_edition import portfolio
from research.stream_illustrated_panel import PUBLIC, LOCAL, PANEL, inputs, validate
from research.stream_history_pairs import decode, h
from research.stream_exam_kit import save_rows, load_rows
from research.train_stream_illustrate import CHOICE, verified, pin
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.emit_stream_history import DEPLOY, save
from research.emit_stream_entry_pairs import contract

BASE = "original"
METHODS = (BASE, *ARMS)
ORDER = {"standard": ("typed", "drawing"), "change": ("typed", "drawing", "direct")}
EXTERNAL = {
    PANEL: "37e2d2de593c755452f88ff253612ed9f8696bad915d23dd68b6685a28aad4f0",
    PUBLIC / "bridge.json": "eacd27d7037690e46228851b665bfe50c675f21f4aec7674abb3a88553865d4c",
    PUBLIC / "preflight.json": "eabc9e5afbde61e31f717ed0e3d3702bbbf3a877c5b5491f6325f1f8da69328f",
    PUBLIC / "training.md": "d18a17b33c7c57942d6f15ada36df46ae6bbe76896c006ac4c27f68e9faeb4a4",
}
CODES = [
    "research/emit_stream_illustrated.py",
    "research/grade_stream_illustrated.py",
    "research/emit_stream_history.py",
    "research/grade_stream_history.py",
    "radial/stream_mixed_writer.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_edition.py",
    "radial/stream_exchange.py",
    "radial/stream_unified.py",
    "radial/stream_tape.py",
]
FREEZE = PUBLIC / "freeze.json"


def receipt(arm):
    if arm not in METHODS:
        raise KeyError(arm)
    return PUBLIC / f"answers-{arm}.json"


def settings(source, choice, package):
    if (
        not __debug__
        or source != EXTERNAL[PANEL]
        or any(sha(k) != d for k, d in EXTERNAL.items())
        or sha(CHOICE) != choice
    ):
        raise ValueError("Unverified panel, comparison or weights")
    a = read(CHOICE)
    sizes = {}
    for arm in ARMS:
        b = verified(arm, a["arms"][arm])
        if sha(pin(arm)) != a["arms"][arm] or b["data"] != a["data"] or b["loss"] != a["loss"][arm]:
            raise ValueError("Changed calibration")
        sizes[arm] = b["n"]
    if a["choice"] != min(ARMS, key=lambda k: (a["loss"][k], sizes[k])):
        raise ValueError("Development loss did not determine release")
    cfg = contract("native", package)
    if read(PUBLIC / "bridge.json")["production"] != sha("radial/stream_illustrated_writer.py"):
        raise ValueError("Local interface drift")
    return dict(
        panel=source,
        choice=choice,
        package=package,
        parent=cfg,
        limit=ANSWERS,
        files={str(k): sha(k) for k in [*CODES, *EXTERNAL]},
        mode=a["choice"],
    )


def roster(source):
    parts = validate(source)["samples"]
    result = []
    for part, views in ORDER.items():
        for i, (sample, c) in enumerate(zip(inputs(source, part), parts[part]["cases"], strict=True)):
            if part == "change" and h(sample["direct"]) != c["direct"]:
                raise ValueError("Changed sentence")
            for v in views:
                inp = (
                    {
                        "question": sample["question"],
                        "image": sample["image"],
                        "source_sha": sample["source_sha"],
                        "rgba": sample["rgba"],
                    }
                    if v == "drawing"
                    else (
                        {"question": sample["question"], "word": sample["typed"]}
                        if v == "typed"
                        else {"sentence": sample["direct"]}
                    )
                )
                result.append((dict(kind=part, view=v, ordinal=i, id=c["id"]), inp))
    if len(result) != 320:
        raise ValueError("Unexpected enrollment")
    return result


def intake(agent, tag, s):
    if tag["view"] == "direct":
        return agent.see(s["sentence"])
    if tag["view"] == "drawing":
        return agent.see(decode(s), s["question"])
    return agent.see(s["word"], s["question"])


def location(arm, i):
    if arm not in METHODS or not 0 <= i < 320:
        raise ValueError("Wrong partition")
    p = LOCAL / ("answers-" + arm) / (f"{i:04d}.jsonl.gz")
    return p, p.with_suffix(".seal")


def wire(joint, visual):
    payload = dumps(joint.encode(visual))
    restored = joint.read(loads(payload, joint)).cells
    if len(restored) != len(visual) or any(
        (a.width, a.height, a.rgba) != (b.width, b.height, b.rgba)
        for a, b in zip(restored.cells, visual.cells, strict=True)
    ):
        raise ArithmeticError("Changed pixels in portable answer")
    return base64.b64encode(payload).decode()


def capture(q):
    return dict(
        carriers=q.carriers,
        kind=q.seen.kind,
        reading=q.seen.view.text,
        folio=q.seen.folio.fingerprint,
        ask=q.query.view.text,
    )


def store(agent, answer):
    trace = answer.trace(full=True)
    return dict(
        trace=trace,
        title=wire(agent.joint, answer.visit.title.result.visual),
        page=wire(agent.joint, answer.answer.source),
        visual=wire(agent.joint, answer.visual),
    )


def collect(agent, author, tag, s):
    tick = time.perf_counter()
    q = intake(agent, tag, s)
    cam = time.perf_counter()
    a = capture(q)
    if author is None:
        t = agent.native(q, limit=ANSWERS, wire=False)
        z = time.perf_counter()
        return dict(
            tag=tag, source=a, original=save(agent, t), seconds=dict(camera=cam - tick, answer=z - cam)
        )
    visit = author.consult(q)
    t = time.perf_counter()
    answer = author.write(q, visit)
    u = time.perf_counter()
    extra = bool(visit.page and len(portfolio(visit.page)) > 1)
    shifted = author.write(q, visit, moved=True) if extra else None
    v = time.perf_counter()
    return dict(
        tag=tag,
        source=a,
        original=store(agent, answer),
        shifted=store(agent, shifted) if extra else None,
        seconds=dict(camera=cam - tick, title=t - cam, answer=u - t, moved=v - u if extra else 0),
    )


def verify_one(plan, arm, i, tag):
    p, s = location(arm, i)
    r = read(s)
    if (
        r["plan"] != plan
        or r["arm"] != arm
        or r["tag"] != tag
        or sha(p) != r["outputs"]
        or not r["owner"]
    ):
        raise ValueError("Incomplete arm or changed request")
    return sha(s)


def verify_arm(plan, arm, expected, requests):
    if sha(receipt(arm)) != expected:
        raise ValueError("Arm hash changed")
    chart = read(receipt(arm))
    if (
        chart["plan"] != plan
        or chart["arm"] != arm
        or chart["parts"] != [verify_one(plan, arm, i, tag) for i, (tag, _) in enumerate(requests)]
    ):
        raise ValueError("Unverified output archive")
    for i, (tag, _) in enumerate(requests):
        p, s = location(arm, i)
        (item,) = load_rows(p, read(s)["outputs"])
        if item["tag"] != tag:
            raise ValueError("Changed recipient")


def seal(source, choice, package, *arms):
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    cfg = settings(source, choice, package)
    requests = roster(source)
    seals = dict(zip(METHODS, arms, strict=True))
    for k, d in seals.items():
        verify_arm(cfg, k, d, requests)
    write(FREEZE, dict(settings=cfg, arms=seals, visits=len(requests)))
    print("all arms", sha(FREEZE))


@torch.inference_mode()
def run(arm, source, choice, package):
    if receipt(arm).exists() or FREEZE.exists():
        raise FileExistsError(receipt(arm))
    start = time.perf_counter()
    cv2.setNumThreads(1)
    cfg = settings(source, choice, package)
    requests = roster(source)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    with job(0.78) as gpu:
        if gpu.world != 1:
            raise ArithmeticError("One GPU")
        agent, card = Model.load(DEPLOY, device=gpu.device, expected=cfg["parent"]["card"])
        owner = os.environ["INVOCATION_ID"]
        auth = None if arm == BASE else Illustrator.attach(agent, card, choice, arm=arm)
        parts = []
        try:
            for i, (tag, inp) in enumerate(requests):
                f, s = location(arm, i)
                if not s.exists():
                    y = collect(agent, auth, tag, inp)
                    write(s, dict(tag=tag, arm=arm, owner=owner, plan=cfg, outputs=save_rows(f, [y])))
                parts.append(verify_one(cfg, arm, i, tag))
                if i in (0, 1) or not (i + 1) % 16:
                    print(arm, i + 1, round(time.perf_counter() - start, 3), parts[-1], flush=True)
        finally:
            agent.close()
        cost = resources(start)
        if (
            settings(source, choice, package) != cfg
            or cost["swap"]
            or cost["allocated"] > 19 * 2**30
            or cost["wall_seconds"] > 10800
        ):
            raise RuntimeError("Changed sources or resource allowance")
        write(receipt(arm), dict(parts=parts, arm=arm, plan=cfg, cost=cost, owner=owner))
        print("terminal", sha(receipt(arm)), cost)


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
