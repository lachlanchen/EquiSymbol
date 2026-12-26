"""No key, string questions, coordinates, PDF or edit transform enter the writer."""

import sys
from time import perf_counter

import torch
from equisymbol.language import Source, open_model
from research.train_stream_corpus import energy
from . import study as s
from .study import c


def load(base, fields):
    x = Source.open(base)
    if s.fileset(x) != fields["files"]:
        raise ValueError("The selected ink has changed")
    return x


def write(eye, pages):
    # Use a monotonically increasing index regardless of paper page numbers.
    index = 0
    for i, p in enumerate(pages):
        folder = s.INPUT / str(i)
        questions = [
            load(folder / (r["language"] + str(r["index"])), r) for r in p["questions"]
        ]
        for j, version in enumerate(p["versions"]):
            views = {v: load(folder / str(j) / v, version[v]) for v in s.VIEWS}
            for q, text in zip(questions, p["questions"], strict=True):
                for arm, writer, v, budget in s.order(index):
                    where = s.OUTPUT / str(index) / arm
                    where.mkdir(parents=True)
                    start = perf_counter()
                    reply = eye.ask(
                        q, page=views[v], arm=writer, budget=budget, limit=32
                    )
                    torch.cuda.synchronize()
                    seconds = perf_counter() - start
                    d = reply.report
                    assert d["path"] == "vision" and d["stop"] == d["answer"]["stop"]
                    assert all(
                        reply.files[f"source/page/{k}"] == x
                        for k, x in views[v].files.items()
                    )
                    assert all(
                        reply.files[f"source/question/{k}"] == x
                        for k, x in q.files.items()
                    )
                    fields = {
                        k: reply.files[k]
                        for k in ("answer.eqg", "answer.png", "decisions.eqg")
                    }
                    for k, b in fields.items():
                        (where / k).write_bytes(b)
                    grids = d["grids"]
                    assert len(grids) == 2 and grids[0][0] * grids[0][1] <= budget
                    yield dict(
                        id=index,
                        page=p["page"],
                        variant=j,
                        language=text["language"],
                        item=text["index"],
                        writer=writer,
                        arm=arm,
                        view=v,
                        budget=budget,
                        positions=d["prompt_positions"],
                        grids=grids,
                        stop=reply.stop,
                        complete=d["complete"],
                        answer=d["answer"],
                        elapsed=seconds,
                        reading=s.fileset(views[v]),
                        question=s.fileset(q),
                        files={k: c.digest(b) for k, b in fields.items()},
                    )
                index += 1
        print("page", i + 1, "of", len(pages), "requests", index, flush=True)


def main(pin):
    start = s.begin("writing", True)
    checked = s.read("checked", pin)
    live = s.read("edition", checked["edition"])
    d = s.read("data", live["model"])
    bound = s.bind(
        s.R / "write.py",
        s.path("checked"),
        s.path("edition"),
        s.path("data"),
        "research/train_stream_corpus.py",
    )
    panel = c.read(s.PANEL, d["cases"])
    assert panel == d["roster"]
    assert not (s.TRACE.exists() or s.OUTPUT.exists())
    a = energy([0])
    tick = perf_counter()
    with open_model() as model:
        loaded = perf_counter()
        system = model.about
        rows = list(write(model, panel))
        wall = perf_counter() - loaded
        peak = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    b = energy([0])
    assert len(rows) == d["observations"]
    sig = c.rows(s.TRACE, rows)
    s.publish(
        "writing",
        start,
        bound,
        checkout=pin,
        data=live["model"],
        answers=len(rows),
        rows=sig,
        backbone=system["backbone"],
        revision=system["revision"],
        load_s=loaded - tick,
        questions_s=wall,
        allocated=peak,
        reserved=reserved,
        joules=s.electricity(a, b),
        samples=[a, b],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
