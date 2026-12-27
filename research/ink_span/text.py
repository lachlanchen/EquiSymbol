"""A native tokenizer comparison on the same questions. Frozen output before grading."""

from time import perf_counter
import sys
import torch
from . import study as s, panels, weights, ancestor, read
from .study import c


def main(visual, baseline):
    t, b = s.begin(
        "plain",
        s.file("vision"),
        s.file("ancestor"),
        s.R / "ancestor.py",
        s.R / "text.py",
        s.R / "weights.py",
        s.S / "context.py",
        s.S / "interval.py",
        s.R / "read.py",
        s.R / "panels.py",
        gpu=True,
    )
    a = s.load("vision", visual)
    token = s.load("ancestor", baseline)
    data = s.load("panels", a["roster"])
    texts = panels.sources(data)
    start = s.energy()
    tick = perf_counter()
    state = weights.get()
    plain = ancestor.Plain(
        weights.context(state, range(12)).cuda().requires_grad_(False),
        state["bert.embeddings.word_embeddings.weight"].cuda(),
    )
    torch.cuda.synchronize()
    loading = perf_counter() - tick
    times = {}
    results = []
    for row in texts:
        for j, prompt in enumerate(row["queries"]):
            torch.cuda.synchronize()
            begin = perf_counter()
            ans = plain.read(row["passage"], prompt)
            torch.cuda.synchronize()
            dt = perf_counter() - begin
            times.setdefault(row["corpus"], []).append(dt)
            results.append(
                dict(corpus=row["corpus"], i=row["i"], j=j, answer=ans, time=dt)
            )
    assert len(results) == 550
    digest = c.rows(read.TEXT, results)
    s.publish(
        "plain",
        t,
        b,
        vision=visual,
        ancestor=baseline,
        stock=token["stock"],
        clock=read.cost(times),
        state_load=loading,
        ledger=digest,
        n=len(results),
        device=s.measure(start),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
