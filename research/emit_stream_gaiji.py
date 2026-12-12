"""Blind reflowed paragraph scan. Only pixels enter the trained components."""

from __future__ import annotations
import time
import sys
import numpy as np
from radial.stream_unified import Model
from radial.stream_paragraph import original_bounds, combine
from radial.stream_inline import Mark
from radial.stream_exchange import loads, dumps
from research.emit_stream_inline import OPTICS, BASE, CARD
from research.stream_legend import EVIDENCE
from research.stream_exam_kit import save_rows
from research.emit_stream_print import record
from research.replay_stream_script_switch import PIN, restore
from research.stream_gaiji import PUBLIC, LOCAL, inputs, digest, sha, read, write, cpu, receipt

PANEL = "543c40ff9622356a30e9fba64ac0b41e8fa58333b344e377a9cb8d0cfbb59a0e"
RAW = LOCAL / "emissions.jsonl.gz"
OUT = PUBLIC / "freeze.json"
ARMS = ("regions", "contrast", "switch")


def checked_files():
    if sha(EVIDENCE / "optical-lock.json") != OPTICS or sha(CARD) != BASE:
        raise ValueError("Frozen camera required")
    return {
        s: sha(s)
        for s in (
            "radial/stream_capture.py",
            "radial/stream_vision.py",
            "radial/stream_unified.py",
            "radial/stream_paragraph.py",
            "radial/stream_script_switch.py",
            "research/emit_stream_gaiji.py",
            "research/replay_stream_script_switch.py",
            "research/emit_stream_print.py",
        )
    }


def evaluate(agent, switch, image):
    begin = time.perf_counter()
    method, prob = switch.gate.route(image)
    gate = time.perf_counter()
    marks = switch.experts[method].candidates(image)
    elapsed = time.perf_counter() - gate
    arms = {method: record(image, marks, agent.joint)}
    for key, model in switch.experts.items():
        if key != method:
            arms[key] = record(image, model.candidates(image), agent.joint)
    arms["switch"] = arms[method]
    t = time.perf_counter()
    seen = agent.camera(image)
    cost = time.perf_counter() - t
    if seen.kind != "camera" or seen.plane is None:
        raise ValueError("Unrecognized page")
    seen.verify()
    coordinates = tuple(original_bounds(seen, image))
    allboxes = [Mark(b, 1.0) for b in coordinates if b]
    cells = record(image, allboxes, agent.joint)
    run = combine(image, seen, marks, agent.joint.alphabet.spelling)
    tape = dumps(agent.joint.encode(run.surface))
    back = agent.joint.read(loads(tape, agent.joint)).cells
    if back.strip_labels() != run.surface.strip_labels():
        raise ValueError("Changed paragraph")
    assert sorted(arms[method]["marks"][j]["rgba"] for j in range(len(marks))) == sorted(
        back.cells[j].digest for j in run.positions
    )
    return dict(
        arms=arms,
        selected=method,
        probability=prob,
        all=cells,
        slots=len(back),
        carrier=digest(tape),
        positions=run.positions,
        origins=run.origins,
        bounds=run.boxes,
        seconds=dict(
            gate=gate - begin, detector=elapsed, camera=cost, total=time.perf_counter() - begin
        ),
    )


def main(pin, gate):
    start = time.perf_counter()
    cg = cpu()
    if pin != PANEL or gate != PIN or OUT.exists():
        raise ValueError("Expected original new data")
    codes = checked_files()
    switch = restore(gate)
    agent, _ = Model.load(CARD, expected=BASE, books=False, with_shelf=False)
    rows = []
    try:
        for addr, pic in inputs(pin):
            rows.append(dict(**addr, **evaluate(agent, switch, pic)))
            if len(rows) % 20 == 0:
                print("hidden", len(rows), round(time.perf_counter() - start, 2))
    finally:
        agent.close()
    assert codes == checked_files()
    reserved = save_rows(RAW, rows)
    write(
        OUT,
        dict(
            source=pin,
            gate=gate,
            camera=OPTICS,
            card=BASE,
            bindings=codes,
            n=len(rows),
            archive=reserved,
            median={k: float(np.median([r["seconds"][k] for r in rows])) for k in rows[0]["seconds"]},
            cost=receipt(cg, start),
        ),
    )
    print("frozen", sha(OUT), len(rows), read(OUT)["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
