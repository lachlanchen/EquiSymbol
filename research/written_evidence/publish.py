"""Name input bindings separately from the output file checksums."""

from .study import E, R, M, c


def seal(name, tick, inputs, **kwargs):
    path = E / (name + ".json")
    sources = [
        E / "protocol.md",
        R / "study.py",
        R / "publish.py",
        M / "written_evidence.py",
        M / "visual_quote.py",
        *inputs,
    ]
    result = dict(**kwargs, cost=c.cost(tick), bindings=c.pins(sources))
    c.save(path, result)
    print("sealed", name, c.sha(path), round(result["cost"]["wall_s"], 2), flush=True)
