"""Exercise the real production bridge on a FIT page, with no parameter updates."""

from __future__ import annotations

import orjson
import sys
import time
import torch

from radial.stream_unified import Model
from radial.stream_mixed_writer import ADAPTER
from radial.stream_illustrated_writer import Illustrator, Consultation
from radial.stream_exchange import dumps, loads
from research.emit_stream_inline import cpu, receipt
from research.package_stream_chat import DEPLOY
from research.stream_legend import write, sha
from research.train_stream_illustrate import model, verify, STROKE, load_reader, DIR, VIS, PUBLIC

PIN = "e9a54e35e12f22ba3a0f013723ceebbde2fe7056f86559a15031a203b50de608"
RESULT = PUBLIC / "bridge.json"


@torch.inference_mode()
def run(data, replay):
    t = time.perf_counter()
    cg = cpu()
    if RESULT.exists() or sha(ADAPTER) != VIS:
        raise ValueError("Existing release or changed implementation")
    verify(data, replay)
    with (DIR / "fit.jsonl").open("rb") as fp:
        first = next(x for x in map(orjson.loads, fp) if x["subject"] and x["kind"] == "pair")
    agent, _ = Model.load(DEPLOY, device="cpu", expected=PIN)
    torch.manual_seed(33)
    try:
        author = Illustrator(
            agent,
            model(agent.model.language.cfg, "cpu", "pointer"),
            load_reader(STROKE, "cpu"),
            "pointer",
        )
        typed = agent.see(first["head"], first["question"])
        page = agent.model.shelf.lookup(first["head"])
        visit = author.consult(typed)
        # Only a mechanics check. The untrained title cannot determine which
        # of the three paths the fixture exercises.
        rows = []
        for entry, rotate in [(None, False), (page, False), (page, True)]:
            reply = author.write(typed, Consultation(visit.title, None, entry), moved=rotate)
            a = reply.answer
            evidence = agent.joint.read(loads(dumps(agent.joint.encode(a.source)), agent.joint)).cells
            assert evidence.fingerprint == a.source.fingerprint
            assert len(a.positions) == (len(first["order"]) if entry else 0)
            assert len(reply.trace()["illustrations"]) == len(a.positions)
            rows.append(
                dict(
                    page=a.source.fingerprint,
                    words=len(a.prompt),
                    drawings=len(a.positions),
                    emissions=len(a.steps),
                )
            )
        assert rows[1]["page"] != rows[2]["page"]
    finally:
        agent.close()
    write(
        RESULT,
        dict(
            data=data,
            replay=replay,
            production=sha("radial/stream_illustrated_writer.py"),
            file=sha(__file__),
            cases=rows,
            fixture_weights=True,
            resources=receipt(cg, t),
        ),
    )
    print("bridge", sha(RESULT))


if __name__ == "__main__":
    run(*sys.argv[1:])
