"""Restore without page information, recount decisions and challenge the invariant."""

from collections import Counter
import sys
import numpy as np
import torch
from research.conditional_reading import seal
from equisymbol.context_weights import Condition, CLASSES
from . import fit, routes, study as s
from .study import c


def sequence(values):
    current = {}
    for row in values:
        pair = row["panel"], row["i"]
        assert len(current.setdefault(pair, [])) == row["turn"]
        current[pair].append(row["score"])
    partner = seal.stars(current)
    info = Counter()
    acc = [0.0, 0.0]
    prior = [False, False]
    for row in values:
        if not row["index"] or row["index"] == 1:
            acc = [0.0, 0.0]
            prior = [False, False]
        d = partner[row["panel"], row["i"]]
        controls = current[d]
        for index, key in enumerate(("own", "displaced")):
            if row["missing"]:
                assert row[key] is None
                continue
            v = (
                row["score"]
                if index == 0
                else controls[min(row["turn"], len(controls) - 1)]
            )
            acc[index] += v
            use = acc[index] > 0
            assert row[key] == dict(
                total=acc[index], motion=use, entered=use and not prior[index]
            )
            prior[index] = use
            info[key + "_checks"] += 1
    return info


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "verify",
        s.R / "verify.py",
        s.R / "routes.py",
        s.R / "fit.py",
        c.check(s.path("routes"), pin),
    )
    torch.set_num_threads(1)
    record = s.read("routes", pin)
    rows = list(s.rows(record, routes.OUTPUT))
    model = fit.restore(s.read("fit", record["fit"]))
    counts = sequence(rows)
    for r, (source, visible) in zip(rows, routes.clean(), strict=True):
        assert all(r[k] == v for k, v in source.items())
        if r["missing"]:
            assert visible is None and r["score"] == 0
            counts["failed"] += 1
            continue
        n = r["marks"]
        z = torch.as_tensor(visible.astype(np.int64)).view(1, -1)
        view = z[:, :n]
        document = z[:, n:]
        score = Condition.forward(
            model, torch.zeros((1, 1), dtype=torch.long), view
        ).item()
        # Different spelling and length in the page channel.
        other = CLASSES - document.flip(1)
        assert torch.equal(model(other, view), model(other[:, :1], view))
        assert model(other, view).item() == r["score"] == score
        counts["replacement"] += 1
    assert counts["failed"] == 76 and counts["replacement"] == record["calls"] == 10303
    s.finish("verify", t, b, routes=pin, counts=counts, verified=True)


if __name__ == "__main__":
    main(sys.argv[1])
