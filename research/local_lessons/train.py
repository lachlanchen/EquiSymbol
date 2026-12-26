"""Three distinct processes. Restart once, repeat its first update for audit only."""

import sys
from time import perf_counter
import torch
from equisymbol.language import open_model
from equisymbol import learn_pages as learn
from research.train_stream_corpus import energy
from . import study as s
from .study import c

STAGES = {"first": s.MIDDLE, "audit": s.SAMPLE, "terminal": s.STATE}


def main(stage, stamp):
    location = STAGES[stage]
    t = s.begin(stage, True)
    args = [s.R / "train.py", "research/train_stream_corpus.py", s.path("data")]
    if stage == "first":
        prev = middle = resume = None
        data = stamp
    else:
        tag = "first" if stage == "audit" else "audit"
        prev = s.read(tag, stamp)
        middle = prev if stage == "audit" else s.read("first", prev["predecessor"])
        resume = s.MIDDLE
        args += [s.path("first")]
        if stage == "terminal":
            args += [s.path("audit")]
        data = prev["data"]
        learned, _ = learn.restore(resume, middle["summary"]["receipt"])
        assert learned.identity == middle["summary"]["state_sha256"]
    corpus = s.read("data", data)
    assert corpus["ready"]
    c.check(s.TRAIN, corpus["files"]["train"])
    _, names = learn.inspect(s.TRAIN)
    assert c.digest(learn.encoded(names)) == corpus["files"]["order"]
    n = len(names)
    assert n % 16 == 0 and n >= 512
    mid = n // (learn.BATCH * 2)
    bound = s.bind(*args)
    first = energy([0])
    tick = perf_counter()

    def emit(row):
        if row["step"] % 8 == 0 or row["step"] in (1, mid + 1):
            print(
                "update",
                row["step"],
                "of",
                2 * mid,
                "distance",
                round(row["distance"], 6),
                "loss",
                round(sum(r[0] for r in row["measurements"]) / learn.BATCH, 5),
                "s",
                round(perf_counter() - tick, 2),
                "mem",
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )

    with open_model() as model:
        loaded = perf_counter()
        counts = model.about
        info = learn.train(
            model,
            s.TRAIN,
            location,
            recover=resume,
            limit={"first": mid, "audit": 1, "terminal": None}[stage],
            interval=0,
            emit=emit,
        )
        torch.cuda.synchronize()
        elapsed = perf_counter() - loaded
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    last = energy([0])
    brief = learn.brief(info)
    state, _ = learn.restore(location, brief["receipt"])
    assert (
        state.identity == brief["state_sha256"]
        and state.step == {"first": mid, "audit": mid + 1, "terminal": 2 * mid}[stage]
    )
    p = info["progress"]
    assert p["completed"] == (stage == "terminal") and p["length"] == n
    assert p["data"] == corpus["files"]["order"]
    rows = p["updates"]
    if middle:
        assert p["loaded"] == middle["summary"]["state_sha256"]
        assert p["start"] == middle["start"]
    assert len(rows) == state.step and state.examples == len(rows) * learn.BATCH
    if stage == "terminal":
        assert rows[mid]["first_state_sha256"] == prev["summary"]["state_sha256"]
        _, check = learn.restore(s.SAMPLE, prev["summary"]["receipt"])
        assert check["progress"]["updates"] == rows[: mid + 1]
    chain = learn.PLANE
    for j, x in enumerate(rows):
        assert x["step"] == j + 1 and x["examples"] == (j + 1) * learn.BATCH
        chain = c.digest(
            learn.encoded(
                [chain, j + 1, names[j * learn.BATCH : (j + 1) * learn.BATCH]]
            )
        )
        assert chain == x["chain"] and x["distance"] <= learn.RADIUS
    assert chain == state.chain
    stats = [a for x in rows for a in x["measurements"]]
    assert all(1 <= a[2] <= 48 and a[1] > 0 for a in stats)
    s.publish(
        stage,
        t,
        bound,
        predecessor=stamp,
        data=data,
        start=p["start"],
        summary=brief,
        config=info["config"],
        components=counts["components"],
        parameters=counts["parameters"],
        learned=learn.rotate.COUNT,
        board=[first, last],
        joules=s.electricity(first, last),
        peak=peak,
        reserved=reserved,
        elapsed=elapsed,
        load=loaded - tick,
        sizes={k.name: k.stat().st_size for k in location.iterdir()},
        appearance=state.chain,
        completed=p["completed"],
        repeated=stage == "terminal",
        observed=dict(
            turns=len(stats),
            actions=sum(x[2] for x in stats),
            positions=sum(x[1] + x[2] - 1 for x in stats),
            loss=sum(x[0] for x in stats) / len(stats),
            max_radius=max(x["distance"] for x in rows),
            restricted=sum(x["constrained"] for x in rows),
            proposed=max(x["proposed"] for x in rows),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
