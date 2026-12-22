"""Recount the decision events after actual CPU deployment, without rerunning a model."""

from collections import Counter
import sys
from . import score, study as s
from .study import c


def main(pin):
    start = c.start()
    service = c.read(s.A / "service.json", pin)
    c.verify(service["bindings"])
    audit, b = s.read("recount", service["recount"])
    result, h = s.read("result", audit["result"])
    pairs, records, truth, bound = score.open_all(result["seal"], result["previous"])
    replay = c.consume(s.W / "service.jsonl.gz", service["archive"])
    hist = Counter()
    moves = Counter()
    for pair, x, y in zip(pairs, records, replay, strict=True):
        assert list(pair) == y["ordinals"]
        hist["pairs"] += 1
        arms = {}
        for a in ("corrected", "question"):
            arms[a] = {}
            for m in score.RULES:
                same = x["arms"][a][m]
                cpu = y["replay"][a][m]
                arms[a][m] = cpu
                for i, j in zip(same, cpu, strict=True):
                    assert i["choice"] == j["choice"]
                    hist["indices"] += 1
                    if i["glyph"] != j["glyph"]:
                        assert i["box"] != j["box"]
                        hist["changes"] += 1
                        moves[
                            tuple(
                                v - u for u, v in zip(i["box"], j["box"], strict=True)
                            )
                        ] += 1
        old = score.evaluate(pair, x, truth)
        new = score.evaluate(pair, dict(x, arms=arms), truth)
        for a in arms:
            for m in arms[a]:
                v = old["arms"][a][m]
                w = new["arms"][a][m]
                hist["tested"] += 1
                hist["different_values"] += sum(
                    p != q for p, q in zip(v, w, strict=True)
                )
                hist["changed_hits"] += sum(
                    (p >= 0.5) != (q >= 0.5) for p, q in zip(v, w, strict=True)
                )
                hist["changed_events"] += int(score.events(v) != score.events(w))
    assert hist["indices"] == 3712 and hist["pairs"] == 464
    out = s.A / "cpu-grades.json"
    receipt = dict(
        service=pin,
        sha=c.sha(__file__),
        cost=c.cost(start),
        changes=dict(hist),
        edge_displacements=[dict(pixels=list(k), count=n) for k, n in moves.items()],
    )
    assert int(receipt["cost"]["memory.swap.peak"]) == 0
    digest = c.save(out, receipt)
    out.chmod(0o644)
    print(hist, moves, digest)


if __name__ == "__main__":
    main(sys.argv[1])
