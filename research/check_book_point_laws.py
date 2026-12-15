"""Additional address verification. The original mixed-precision test stays failed.

Observe each original verify_page call. No logits, predictions, keys or other
model inputs are changed. Recompute the normalized law at both precisions.
"""

from __future__ import annotations

from collections import Counter, deque
from pathlib import Path
import sys

import fitz
import numpy as np
import torch
from safetensors.torch import load_file

from radial.ilm import point
from radial.ilm.language import Input
from research import emit_book_point as run
from research import check_book_point as original
from research.emit_book_point import check, read, sha, unpack, write, HOME, plan
from research.ilm_book_controls import Geometry


def measure(logits, record, stats):
    check(
        logits.dtype == torch.float32 and logits.ndim == 3 and logits.shape[1] == 2,
        "full single precision scores",
    )
    f = torch.softmax(logits, dim=-1)
    d = torch.softmax(logits.double(), dim=-1)
    for x, a, b, y in zip(logits.numpy(), f.numpy(), d.numpy(), record, strict=True):
        for j, (row, ordinary, extended) in enumerate(zip(x, a, b, strict=True)):
            k = int(np.argmax(row))
            loc = -2 if k + 1 == len(row) else k
            check(loc == y["index"][j], "address")
            check(
                float(ordinary.max()) == y["posterior"][j] and float(ordinary[-1]) == y["absent"][j],
                "changed float32 probabilities",
            )
            check(
                np.isfinite(row[k]) and np.isfinite(ordinary).all() and np.isfinite(extended).all(),
                "numerical range",
            )
            w = np.exp(row.astype(np.float64) - float(row[k]))
            z = np.sum(w)
            pair = (float(1.0 / z), float(w[-1] / z))
            worst = 0.0
            for label, q, u, v in zip(
                ("selected", "empty"),
                pair,
                [y["posterior"][j], y["absent"][j]],
                [extended[k], extended[-1]],
                strict=True,
            ):
                diff = abs(q - u)
                worst = max(worst, diff)
                stats[label + "_max"] = max(stats[label + "_max"], diff)
                stats[label + "_over"] = stats[label + "_over"] + int(diff >= 1e-4)
                stats["double_max"] = max(stats["double_max"], float(abs(q - v)))
            stats["laws"] += 1
            stats["over"] += int(worst >= 1e-4)
            stats["sum_error"] = max(stats["sum_error"], abs(float(ordinary.sum(dtype="f8")) - 1))
            stats["double_sum_error"] = max(stats["double_sum_error"], abs(float(extended.sum()) - 1))
            stats["renormalized_max"] = max(
                stats["renormalized_max"],
                abs(float(ordinary[k]) / float(ordinary.sum(dtype="f8")) - pair[0]),
            )
            stats["max"] = max(stats["max"], worst)


class Observer:
    def __init__(self, model):
        self.model = model
        self.ready = deque()
        self.describe = model.describe
        self.stats = Counter()

    def begin(self, target, tag):
        check(not self.ready, "unfinished page")
        for face in run.FACES:
            q = [r for r in target if r["face"] == face]
            for arm in (tag, tag + "-blind"):
                for j in range(0, len(q), 4):
                    self.ready.append([r["arms"][arm] for r in q[j : j + 4]])

    def scores(self, x, lines):
        y = self.model.scores(x, lines)
        check(y.shape[0] == 1, "one page")
        measure(y[0], self.ready.popleft(), self.stats)
        return y


def main(pin, receipt, policy):
    start = run.begin()
    path = HOME / "first-normalization.json"
    check(sha(path) == receipt and sha(HOME / "arithmetic.md") == policy, "independent inputs")
    first = read(path)
    check(
        first["native"] == pin
        and first["error"] == "unexpected posterior or drift"
        and first["exit"] == 1
        and first["max_at_last_log"] >= 1e-4
        and first["checked"] is False
        and first["program"] == sha(Path(original.__file__)),
        "original failure",
    )
    check(not original.VERIFIED.exists(), "existing audit")
    header, files = run.emitted(pin)
    allocation = plan.inputs(read(plan.REG)["ledger"])
    g = header["raw"]
    geo = Geometry(g["ratio"], g["gap"], g["width"])
    observers = {}
    for arm in plan.FITS:
        net = point.Point(arm == "learned")
        net.load_state_dict(load_file(str(plan.paths(arm)[1] / "weights.safetensors")))
        observers[arm] = Observer(net.eval())
    press = Input("trained")
    groups = {}
    maximum = 0.0
    with fitz.open(run.AYTO) as doc:
        for split in run.COHORT:
            leaves = run.roster(sha(run.PREPARE), split)
            pages = [p for p in allocation["pages"] if p["part"] == split]
            rows = header["splits"][split]["pages"]
            heads = {e["id"]: e["head"] for p in leaves for e in p["entries"]}
            stats = Counter()
            for r, p, s in zip(rows, pages, leaves, strict=True):
                file = files[r["page"]]
                cases = list(unpack(file))
                for tag, m in observers.items():
                    m.begin(cases, tag)
                delta, value = original.verify_page(
                    r, p, s, file, doc, press, observers, geo, g["threshold"], heads
                )
                check(all(not m.ready for m in observers.values()), "missing laws")
                stats.update(delta)
                stats["pages"] += 1
                maximum = max(maximum, float(value))
                if stats["pages"] % 4 == 0:
                    record = first["observed"][split][str(stats["pages"])]
                    check(record == [stats["action_pairs"], maximum], "logged mixed-precision replay")
                    print(split, stats["pages"], maximum, flush=True)
            check(
                stats["action_pairs"] == len(heads) * 2 * len(run.FACES) * len(run.METHODS), "all pairs"
            )
            check(
                2 * stats["action_pairs"]
                == sum(
                    stats[k]
                    for k in ("conventional_boxes", "conventional_absence", "returned", "absent")
                ),
                "all actions",
            )
            groups[split] = stats
    laws = {k: dict(obj.stats) for k, obj in observers.items()}
    count = sum(v["float_laws"] for v in groups.values())
    check(count == sum(v["laws"] for v in laws.values()), "all modeled choices")
    check(
        max(v["max"] for v in laws.values()) == maximum >= first["max_at_last_log"],
        "identical mixed-precision error",
    )
    check(
        max(max(v["double_max"], v["double_sum_error"]) for v in laws.values()) < 1e-10, "double error"
    )
    check(sha(run.FREEZE) == pin, "frozen answers")
    write(
        original.VERIFIED,
        dict(
            release=pin,
            checked=True,
            scope="address and same-precision posterior replay",
            original_cross_precision_pass=False,
            initial=receipt,
            policy=policy,
            checker=sha(Path(__file__)),
            counts=groups,
            exact_float32_laws=count,
            max_abs_posterior=maximum,
            by_model=laws,
            cost=run.cost(start),
        ),
    )
    print(sha(original.VERIFIED), count, maximum)


if __name__ == "__main__":
    main(*sys.argv[1:])
