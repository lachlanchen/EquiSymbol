"""Independent count, ordering and checkpoint verification before generation."""

import hashlib
import json
import math
import sys
from collections import Counter
import numpy as np
import torch
from safetensors.torch import load_file
from equisymbol.visible_reply import Carrier
from radial.ilm.paper import BookInput
from . import learning as l, materials, study as s, train
from .study import c


def epoch_cost(sample):
    nll = math.fsum(x[8] for x in sample)
    target = sum(x[7] for x in sample)
    return dict(
        steps=len(sample),
        questions=sum(x[5] for x in sample),
        views=sum(x[6] for x in sample),
        steps_with_clipping=sum(x[10] > 1 for x in sample),
        max_norm=max(x[10] for x in sample),
        decisions=target,
        nats=nll / target,
        auxiliary=math.fsum(x[9] for x in sample) / target,
    )


def table(item, kit):
    name = item["stage"]
    path = s.file(item, name + "/" + train.TABLES)
    assert c.sha(path) == item["weights"]
    weights = load_file(str(path))
    h = hashlib.sha256()
    for key, tensor in sorted(weights.items()):
        assert tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
        h.update(key.encode())
        h.update(tensor.numpy().tobytes())
    assert h.hexdigest() == item["terminal"] and item["terminal"] != item["initial"]
    model = l.initial(kit, name == "continue", device="cpu")
    assert l.original.signature(model) == item["initial"]
    model.load_state_dict(weights, strict=True)
    assert (
        model.training
        and sum(p.numel() for p in model.parameters()) == item["parameters"]
    )
    assert l.original.signature(model) == item["terminal"]
    return path.stat().st_size


def main(pin):
    start = s.start(
        "restore",
        *l.dependencies(),
        s.path("restart"),
        s.path("continue"),
        s.R / "restore.py",
    )
    a = s.read("continue", pin)
    b = s.read("restart", a["control"])
    for key in (
        "initial",
        "materials",
        "parameters",
        "reader",
        "reader_parameters",
        "conditions",
        "preflight",
        "updates",
    ):
        assert a[key] == b[key]
    assert a["terminal"] != b["terminal"]
    pre = s.read("preflight", a["preflight"])
    kit = s.read("materials", a["materials"])
    symbols = BookInput("trained").symbols
    bank = Carrier.receive(symbols, s.file(kit, materials.ALPHABET).read_bytes())
    assert (
        not bank.unidentified
        and not bank.corrections
        and len(bank.ink) == kit["palette"]["letters"]
    )
    hashes = [c.digest(i.rgba) for i in bank.ink.cells]
    assert hashes == sorted(set(hashes))
    assert (
        c.digest(b"".join(i.rgba for i in bank.ink.cells)) == kit["palette"]["glyphs"]
    )
    counts = Counter()
    reports = {}
    order = []
    for item in (b, a):
        name = item["stage"]
        assert item["reader"] == pre["reader"]
        size = table(item, kit)
        with s.file(item, name + "/" + train.LEDGER).open() as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == item["updates"] and all(
            r[0] == i
            and 0 < r[5] <= r[6] <= 32
            and r[7] >= r[5]
            and all(math.isfinite(n) and n >= -1e-5 for n in r[8:11])
            for i, r in enumerate(rows)
        )
        h = hashlib.sha256()
        report = []
        at = 0
        for phase, (tag, repeat, peak) in enumerate(item["conditions"]):
            desc = pre["lessons"][phase]
            assert tag == desc["phase"] and repeat == len(desc["epochs"])
            total = sum(desc["epochs"])
            warm = math.ceil(total * 0.05)
            begin = at
            for epoch, n in enumerate(desc["epochs"]):
                block = rows[at : at + n]
                expected = item["epochs"][len(report)]
                metrics = epoch_cost(block)
                assert n == metrics["steps"] == expected["steps"]
                assert metrics["questions"] == desc["rows"] == expected["rows"]
                assert metrics["decisions"] == desc["drawings"] == expected["marks"]
                assert expected["order"] == desc["order"][epoch]
                for j, r in enumerate(block):
                    assert r[1:4] == [phase, epoch, j]
                    k = r[0] - begin + 1
                    rate = (
                        k / warm
                        if k <= warm
                        else 0.1
                        + 0.9
                        * (1 + math.cos((k - warm) * math.pi / (total - warm)))
                        / 2
                    )
                    assert math.isclose(r[4], rate * peak, rel_tol=1e-12)
                    h.update(np.array(r[:8], dtype="<f8").tobytes())
                at += n
                report.append(metrics)
                counts[name] += metrics["decisions"]
        assert len(report) == 14 and at == len(rows)
        reports[name] = dict(bytes=size, decisions=counts[name], epochs=report)
        order.append(h.hexdigest())
    assert order[0] == order[1] and counts["continue"] == counts["restart"]
    assert counts["continue"] == sum(
        n * k for n, k in zip((2, 12), kit["palette"]["answer_marks"], strict=True)
    )
    print(a["updates"], a["parameters"], counts, flush=True)
    s.finish(
        "restore",
        start,
        measured=reports,
        order=order[0],
        verified=True,
        reader=a["reader"],
        fits={"restart": a["control"], "continue": pin},
        materials=a["materials"],
        source=kit["source"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
