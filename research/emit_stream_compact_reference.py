"""CPU precision comparison on the complete, precommitted illustrated panel. No reference keys."""

from __future__ import annotations
from pathlib import Path
import os
import tempfile
import statistics
import sys
import time
import torch
import cv2
from radial.stream_reference import save
from radial.stream_illustrated_writer import Illustrator
from radial.stream_compact_words import CARD, INT8
from radial.stream_compact_reference import CompactIllustrator
from radial.stream_unified import Model
from radial.stream_edition import portfolio
from research.emit_stream_illustrated import roster, settings, intake, capture, store, DEPLOY
from research.stream_illustrated_panel import PUBLIC, LOCAL
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

OUT = PUBLIC.parent / "portable" / "illustrated"
DIR = LOCAL.parent / "portable" / "illustrated"
PLAN = OUT / "plan.md"
FREEZE = OUT / "freeze.json"
TRIAL = OUT / "speed.json"
PATHS = [
    "research/emit_stream_compact_reference.py",
    "radial/stream_reference.py",
    "radial/stream_compact_reference.py",
    "radial/stream_compact_words.py",
    "radial/stream_precision.py",
    "radial/stream_illustrated_writer.py",
    "radial/stream_illustrate.py",
    "radial/stream_mix_decode.py",
]


def config(panel, choice, package):
    if (
        sha(PLAN) != "38123122161512dc6825747c55f5ab3b4a497d35a01be9ccaa45ff1af38d9b03"
        or sha(CARD) != INT8
    ):
        raise ValueError("Unexpected comparison")
    return dict(
        base=settings(panel, choice, package),
        plan=sha(PLAN),
        card=INT8,
        inputs={k: sha(k) for k in PATHS},
    )


def files(i):
    folder = DIR / f"{i:04d}"
    return folder / "answer.jsonl.gz", folder / "receipt.json"


def verify(cfg, i, tag):
    path, card = files(i)
    r = read(card)
    if not r["invocation"] or r["tag"] != tag or cfg != r["config"] or sha(path) != r["sha"]:
        raise ValueError("Tag mismatch")
    return sha(card)


def readback(i):
    path, card = files(i)
    (x,) = load_rows(path, read(card)["sha"])
    return x


def output(m, w, tag, inp):
    t = time.perf_counter()
    q = intake(m, tag, inp)
    cam = time.perf_counter()
    visit = w.consult(q)
    addressed = time.perf_counter()
    answer = w.write(q, visit)
    done = time.perf_counter()
    moved = bool(visit.page and len(portfolio(visit.page)) > 1)
    shifted = w.write(q, visit, moved=True) if moved else None
    finish = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        path = Path(tmp) / "export"
        r = save(path, m, q, answer, state={"precision": 8})
        if r["streams"]["answer"]["fingerprint"] != answer.visual.fingerprint or not all(
            sha(path / name) == v for name, v in r["files"].items()
        ):
            raise ValueError("Portable export failed")
        record = dict(streams=r["streams"], files=r["files"])
    return dict(
        tag=tag,
        source=capture(q),
        original=store(m, answer),
        shifted=store(m, shifted) if shifted else None,
        exported=record,
        seconds=dict(
            camera=cam - t,
            title=addressed - cam,
            answer=done - addressed,
            moved=finish - done if moved else 0,
        ),
    )


def restore(cfg, compact=True):
    if compact:
        m, c = Model.load(CARD, expected=INT8, basis="int8")
        cls = CompactIllustrator
    else:
        m, c = Model.load(DEPLOY, expected=cfg["base"]["parent"]["card"])
        cls = Illustrator
    try:
        writer = cls.attach(m, c, cfg["base"]["choice"])
    except BaseException:
        m.close()
        raise
    return m, writer, c


def sizing(m, writer, card):
    file = card["language"]["file"]
    adapter = read(PUBLIC / (writer.arm + ".json"))
    if sha(file) != card["bindings"][file] or sha(adapter["file"]) != adapter["weights"]:
        raise ValueError("Size of unknown model")
    return dict(
        backbone_bytes=Path(file).stat().st_size,
        backbone_count=adapter["parent"]["params"],
        learned=writer.module.learned,
        adapter_bytes=Path(adapter["file"]).stat().st_size,
        sensors=sum(p.numel() for p in m.model.camera.parameters()),
        descriptors=sum(p.numel() for p in writer.reader.model.parameters()),
    )


@torch.inference_mode()
def emit(panel, choice, package):
    t = time.perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    cfg = config(panel, choice, package)
    cases = roster(panel)
    DIR.mkdir(parents=True, exist_ok=True)
    m, w, c = restore(cfg)
    ready = time.perf_counter()
    finished = 0
    seen = []
    try:
        package_size = sizing(m, w, c)
        for i, (tag, inp) in enumerate(cases):
            path, card = files(i)
            if not card.exists():
                r = output(m, w, tag, inp)
                h = save_rows(path, [r])
                write(card, dict(config=cfg, sha=h, tag=tag, invocation=os.environ["INVOCATION_ID"]))
                finished += 1
            seen.append(verify(cfg, i, tag))
            if (i + 1) % 20 == 0 or i == 0:
                print(i + 1, len(cases), round(time.perf_counter() - ready, 1), flush=True)
    finally:
        m.close()
    write(
        FREEZE,
        dict(
            config=cfg,
            receipts=seen,
            sizing=package_size,
            setup=ready - t,
            computed=finished,
            resources=receipt(cg, t),
        ),
    )
    print("verified", sha(FREEZE))


def check(pin):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Wrong external seal")
    r = read(FREEZE)
    c = r["config"]
    s = c["base"]
    if config(s["panel"], s["choice"], s["package"]) != c:
        raise ValueError("Changed package")
    cases = roster(s["panel"])
    if [verify(c, i, x[0]) for i, x in enumerate(cases)] != r["receipts"]:
        raise ValueError("Incomplete cases")
    return c, cases


@torch.inference_mode()
def speed(pin):
    t = time.perf_counter()
    cg = cpu()
    cv2.setNumThreads(1)
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    cfg, cases = check(pin)
    chosen = [(i, k, r) for i, (k, r) in enumerate(cases) if k["ordinal"] < 2]
    if len(chosen) != 10:
        raise ValueError("Request cohort changed")
    engines = {}
    sizes = {}
    times = []
    hashes = {}
    try:
        for name in ("float", "packed"):
            m, w, c = restore(cfg, name == "packed")
            engines[name] = m, w
            sizes[name] = sizing(m, w, c)
            _, k, r = chosen[0]
            w.answer(intake(m, k, r))
        for j in range(3):
            for h, (i, tag, inp) in enumerate(chosen):
                for name in list(engines)[:: (-1 if (h + j) % 2 else 1)]:
                    m, w = engines[name]
                    start = time.perf_counter()
                    q = intake(m, tag, inp)
                    answer = w.answer(q)
                    seconds = time.perf_counter() - start
                    ids = (
                        answer.visit.title.result.actions,
                        answer.answer.result.actions,
                        answer.visual.fingerprint,
                    )
                    if name == "packed":
                        item = readback(i)
                        if store(m, answer)["visual"] != item["original"]["visual"]:
                            raise ValueError("Warm output changed")
                    if hashes.setdefault((i, name), ids) != ids:
                        raise ValueError("Nondeterministic action")
                    times.append(
                        dict(i=i, run=j, mode=name, elapsed=seconds, actions=len(ids[1]) + len(ids[0]))
                    )
    finally:
        for m, _ in engines.values():
            m.close()
    data = {}
    for name in engines:
        rows = [u for u in times if u["mode"] == name]
        data[name] = dict(
            median=statistics.median(u["elapsed"] for u in rows),
            seconds=sum(u["elapsed"] for u in rows),
            actions=sum(u["actions"] for u in rows),
        )
    write(TRIAL, dict(freeze=pin, cost=receipt(cg, t), measurements=times, summary=data, sizes=sizes))
    print("verified", sha(TRIAL))


if __name__ == "__main__":
    {"emit": emit, "speed": speed}[sys.argv[1]](*sys.argv[2:])
