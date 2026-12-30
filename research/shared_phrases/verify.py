"""Check lengths by explicit propagation of every matching suffix."""

import sys
import numpy as np
import torch
from research.question_policy.verify import sequence
from . import fit, routes, study as s
from .study import c


def diagonal(scene, ask):
    score = np.zeros(len(scene) + 1, dtype=np.uint16)
    answer = []
    for ch in reversed(ask):
        score[:-1] = (score[1:] + 1) * (scene == ch) if ch else 0
        answer.append(min(30, int(score.max())))
    return answer[::-1]


@torch.inference_mode()
def main(pin):
    t, b = s.begin(
        "verify",
        s.R / "verify.py",
        s.R / "fit.py",
        s.R / "routes.py",
        c.check(s.path("routes"), pin),
    )
    torch.set_num_threads(1)
    doc = s.read("routes", pin)
    net = fit.restore(s.read("fit", doc["fit"]))
    records = list(s.rows(doc, routes.OUTPUT))
    totals = sequence(records)
    last = {}
    for saved, (fields, marks) in zip(records, routes.clean(), strict=True):
        assert all(saved[k] == v for k, v in fields.items())
        if marks is None:
            assert saved["missing"] and saved["reverse"] is None
            totals["missing"] += 1
            continue
        n = fields["marks"]
        query = marks[:n]
        for which, scene in (("own", marks[n:]), ("reverse", marks[n:][::-1])):
            prefix = "" if which == "own" else "reverse_"
            spans = diagonal(scene, query)
            assert spans == saved[prefix + "trace"]
            assert (
                net(
                    torch.tensor([spans]), torch.tensor(query.astype(np.int64))[None]
                ).item()
                == saved[prefix + "score"]
            )
            if saved["index"] == 1:
                last[which] = (0, False)
            total, prior = last[which]
            total += saved[prefix + "score"]
            assert saved[which] == dict(
                total=total, motion=total > 0, entered=total > 0 and not prior
            )
            last[which] = total, total > 0
            totals[which + "_marks"] += len(query)
        totals["changed_traces"] += saved["trace"] != saved["reverse_trace"]
        totals["changed_routes"] += saved["own"]["motion"] != saved["reverse"]["motion"]
    assert totals["missing"] == 76 and totals["own_checks"] == doc["calls"] == 10303
    s.finish("verify", t, b, routes=pin, counts=totals, verified=True)


if __name__ == "__main__":
    main(sys.argv[1])
