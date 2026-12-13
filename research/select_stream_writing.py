"""Development-only selection for the writing study, prior to external inference."""

from __future__ import annotations
import gc
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F

from radial.stream_brush import GROUP, SCALE, confidence
from radial.stream_packed_brush import PackedBrush, restore
from research.stream_writing_draws import ARMS, STEPS, SEED, SINGLE, GROUPS, OLD, stamp
from research.train_stream_writing import FIT, parent, files, inputs, load_dense, PARENT, CHECK
from research.stream_writing_faces import PUB, LOCAL
from research.stream_legend import sha, read, write
from research.stream_brush_data import verified, HIST
from research.stream_heritage import TARGET, TEMP, roster
from research.stream_exam_kit import save_rows
from research.select_stream_brush import group_tests
from research.emit_stream_inline import cpu, receipt

PICK = PUB / "selection.json"
SEQUENCE = LOCAL / "calibrated.jsonl.gz"
PROGRAMS = (
    "research/select_stream_writing.py",
    "research/select_stream_brush.py",
    "research/stream_heritage.py",
    "radial/stream_packed_brush.py",
    "radial/stream_brush.py",
    "radial/stream_brush_field.py",
    "radial/stream_field.py",
    "radial/stream_factor_code.py",
)
ROUTES = ("parent", *ARMS)
SIZES = {"hand": 2292, "brush": 6763, "history": 13707}


def verify_terminal(pin):
    assert __debug__ and sha(FIT) == pin
    document = read(FIT)
    key = document["pins"]
    arg = key["inputs"]
    programs = inputs(arg["supplement"], arg["audit"], key["order"]) | dict(teacher=key["teacher"])
    assert key == programs and key["parent"] == PARENT
    assert tuple(document["arms"]) == ARMS
    fileset = {"parent": parent()}
    for name, token in document["arms"].items():
        net, path, _ = files(name)
        assert sha(path) == token
        data = read(path)
        assert sha(net) == data["weights"] and key == data["pins"]
        assert data["initial"] == key["initial"] and data["method"] == name
        assert data["parameters"] == document["parameters"] == 4803886
        assert data["steps"] == data["curve"][-1]["step"] == STEPS
        assert (
            data["seed"] == SEED
            and data["singles"] == SINGLE * STEPS
            and data["groups"] == GROUPS * STEPS
        )
        assert data["schedule_used"] == data["order"]["order"]
        first = read(CHECK)["draws"]["repeat" if name == "repeat" else "faces"]
        assert all(first[k] == v for k, v in data["order"].items())
        fileset[name] = net
    return fileset


def selection(pin):
    if not __debug__ or sha(PICK) != pin:
        raise ValueError("missing calibration")
    doc = read(PICK)
    paths = verify_terminal(doc["fit"])
    assert doc["code"] == {p: sha(p) for p in PROGRAMS}
    assert sha(SEQUENCE) == doc["predictions"]
    assert doc["outcome"] == choose(doc["models"])
    return paths, doc


def data():
    assert sha(TEMP) == HIST
    hist = read(TEMP)
    assert all(sha(TARGET / f) == hist["files"][f] for f in ["dev.u8", "dev.jsonl"])
    alphabet, rows, (a, b) = verified(OLD, development=True)
    table = {v: k for k, v in enumerate(alphabet)}
    fields = {}
    labels = {}
    for origin in ("hand", "brush"):
        sub = [r for r in rows if r["origin"] == origin]
        src = np.array([r["i"] for r in sub]) - len(a)
        assert min(src) >= 0
        fields[origin] = torch.from_numpy(b[src])
        labels[origin] = torch.tensor([table.get(r["c"], -1) for r in sub])
        assert torch.equal(labels[origin], torch.tensor([r["label"] for r in sub]))
    histrows = list(roster("dev"))
    fields["history"] = torch.from_numpy(np.fromfile(TARGET / "dev.u8", np.uint8).reshape(-1, 48, 48))
    labels["history"] = torch.tensor([table.get(r["c"], -1) for r in histrows])
    assert {k: len(v) for k, v in fields.items()} == {k: len(v) for k, v in labels.items()} == SIZES
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    group = group_tests(torch.cat((fields["hand"], fields["brush"])), rng, 1024)
    digests = {
        k: dict(
            tiles=stamp(v.numpy()),
            names=stamp(labels[k].numpy()),
            unavailable=int((labels[k] < 0).sum()),
        )
        for k, v in fields.items()
    } | dict(groups=stamp(group.numpy()), seed=SEED + 1)
    return fields, labels, group, digests


def restore_net(name, path):
    net = restore(path, 24956) if name in ("direct", "refit") else load_dense(path)
    return net.eval().requires_grad_(False)


def exact_names(net):
    return F.normalize(
        net.rows(double=True) if isinstance(net, PackedBrush) else net.names.double(), dim=1
    )


def count(id_, y, usable):
    k = int(usable.sum())
    n = len(y)
    valid = int(((id_ == y) & usable).sum())
    return dict(
        n=n,
        accepted=k,
        hits=valid,
        precision=valid / k if k else None,
        coverage=k / n,
        eligible=5 * k >= n and 10 * valid >= 9 * k,
    )


def evaluate(v, labels, groups):
    first = None
    curve = []
    for i in range(101):
        test = {}
        for key in ("hand", "brush"):
            ids, c, group = v[key]
            test[key] = count(ids, labels[key], (c >= i / 100) & ~group)
        if first is None and all(k["eligible"] for k in test.values()):
            first = i / 100
        curve.append(test)
    report = {}
    for key in SIZES:
        ids, c, group = v[key]
        accepted = ~group & (c >= first) if first is not None else torch.zeros_like(group)
        report[key] = count(ids, labels[key], accepted) | dict(
            full_hits=int((ids == labels[key]).sum()),
            accuracy=float((ids == labels[key]).double().mean()),
            multiple=int(group.sum()),
        )
    return dict(
        threshold=first,
        records=report,
        false_singles=int((~groups).sum()),
        group_size=len(groups),
        mean=sum(v["accuracy"] for v in report.values()) / len(report),
        curve=curve,
    )


def qualifies(x, y):
    reasons = {
        k: 1000 * (y["records"][k]["full_hits"] - x["records"][k]["full_hits"]) <= 15 * n
        for k, n in SIZES.items()
    }
    assert x["group_size"] == y["group_size"] == 1024
    reasons["groups"] = 100 * (x["false_singles"] - y["false_singles"]) <= 2 * x["group_size"]
    reasons["confidence"] = x["threshold"] is not None
    return dict(conditions=reasons, eligible=all(reasons.values()))


def choose(values):
    table = {n: qualifies(values[n], values["parent"]) for n in ROUTES}
    eligible = [n for n in ROUTES if table[n]["eligible"]]
    return dict(
        considered=table,
        selected=max(eligible, key=lambda k: values[k]["mean"]) if eligible else "parent",
    )


@torch.inference_mode()
def apply(net, sources, labels, groups):
    table = exact_names(net)
    arrays = {}
    for key, tile in sources.items():
        parts = []
        for batch in tile.split(96):
            z, style = net.features(batch[:, None].float() / 255.0)
            logits = SCALE * F.linear(F.normalize(z.double(), dim=1), table)
            ids, certainty, style_id, _ = confidence(logits, style.double())
            parts.append((ids, certainty, style_id == GROUP))
        arrays[key] = tuple(torch.cat(y) for y in zip(*parts, strict=True))
    # A false singleton is a detector decision. Confidence abstentions are tracked separately.
    multiple = torch.cat([net.features(x)[1].argmax(dim=1) == GROUP for x in groups.split(96)])
    details = {
        k: dict(top=v[0].tolist(), confidence=v[1].tolist(), multiple=v[2].tolist())
        for k, v in arrays.items()
    }
    return evaluate(arrays, labels, multiple), dict(fields=details, multiple=multiple.tolist())


def select(fit):
    start = time.perf_counter()
    cg = cpu()
    assert not PICK.exists() and not SEQUENCE.exists()
    paths = verify_terminal(fit)
    fields, labels, groups, digests = data()
    records = {}
    scores = []
    for n in ROUTES:
        t = time.perf_counter()
        report, obs = apply(restore_net(n, paths[n]), fields, labels, groups)
        records[n] = report
        scores.append(dict(model=n, **obs))
        print(
            n,
            round(time.perf_counter() - t, 2),
            report["threshold"],
            report["false_singles"],
            [v["full_hits"] for v in report["records"].values()],
            flush=True,
        )
        gc.collect()
    verdict = choose(records)
    assert paths == verify_terminal(fit)
    write(
        PICK,
        dict(
            fit=fit,
            code={p: sha(p) for p in PROGRAMS},
            source=digests,
            predictions=save_rows(SEQUENCE, scores),
            models=records,
            outcome=verdict,
            cost=receipt(cg, start),
        ),
    )
    selection(sha(PICK))
    print("sealed", verdict["selected"], sha(PICK), flush=True)


if __name__ == "__main__":
    select(*sys.argv[1:])
