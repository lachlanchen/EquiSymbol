"""Single resident process, four readings, no reference bank or previous answer."""

from contextlib import nullcontext
import sys
from time import perf_counter
import torch
from equisymbol import language, learn_pages as learn
from research.train_stream_corpus import energy
from . import study as s
from .study import c


def issue(reader, data, weights):
    count = len(data) * 8
    totals = []
    next_tick = perf_counter()
    for j, (slot, text, key) in enumerate(s.askall(data)):
        idx, q, arm = slot
        path = s.photo(key)
        own = arm in ("local", "exchanged")
        start = perf_counter()
        with learn.personal(
            reader, s.STATE, pin=weights["receipt"]
        ) if own else nullcontext(reader) as engine:
            reply = engine.ask(
                text, page=path, limit=48, **({} if own else dict(arm=arm))
            )
        torch.cuda.synchronize()
        dt = perf_counter() - start
        if own:
            assert reply.report["weights_sha256"] == weights["weights"]
        assert reply.eqg is not None and reply.png
        files = {
            k: b
            for k, b in reply.files.items()
            if k in ("answer.eqg", "answer.png", "decisions.eqg")
            or k.startswith("source/")
        }
        saved = s.OUTPUT / str(j)
        saved.mkdir()
        for k, v in files.items():
            p = saved / k
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(v)
        assert reply.stop
        totals.append(
            dict(
                ordinal=idx,
                id=q,
                arm=arm,
                png=key,
                text=reply.report["text"],
                answer=reply.report["answer"],
                complete=reply.report["complete"],
                grids=reply.report["grids"],
                boxes=reply.report["boxes"],
                visual=reply.report["path"],
                stopped=reply.stop,
                files={k: c.digest(v) for k, v in files.items()},
                seconds=dt,
                positions=len(reply.glyphs),
                report=c.digest(learn.encoded(reply.report)),
            )
        )
        if (j + 1) % 32 == 0:
            print(
                "answers",
                j + 1,
                "of",
                count,
                "seconds",
                round(perf_counter() - next_tick, 2),
                flush=True,
            )
    assert len(totals) == count
    return totals


def main(stamp):
    t = s.begin("writing", True)
    fitted = s.read("terminal", stamp)
    assert fitted["repeated"] and fitted["completed"]
    weights = fitted["summary"]
    # Serving reads only the tensors for prediction and their receipt.
    _, meta = learn.restore(s.STATE, weights["receipt"], training=False)
    assert learn.brief(meta) == weights
    data = s.read("data", fitted["data"])
    panel = list(c.consume(s.PANEL, data["files"]["panel"]))
    assert data["evaluation"]["retained_tables"] == len(panel)
    bound = s.bind(
        s.R / "write.py",
        "research/train_stream_corpus.py",
        s.path("data"),
        s.path("terminal"),
    )
    s.OUTPUT.mkdir()
    first = energy([0])
    tick = perf_counter()
    with language.open_model() as reader:
        load = perf_counter()
        records = issue(reader, panel, weights)
        wall = perf_counter() - load
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    last = energy([0])
    digest = c.rows(s.REPLIES, records)
    s.publish(
        "writing",
        t,
        bound,
        data=fitted["data"],
        terminal=stamp,
        trace=digest,
        count=len(records),
        elapsed=wall,
        load=load - tick,
        peak=peak,
        reserved=reserved,
        board=[first, last],
        joules=s.electricity(first, last),
        payload=sum(f.stat().st_size for f in s.OUTPUT.rglob("*") if f.is_file()),
        time_by_arm={
            a: sum(r["seconds"] for r in records if r["arm"] == a) for a in s.ARMS
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
