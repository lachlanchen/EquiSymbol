"""Swap visual coordinates and class keys on the original calibration material only."""

from __future__ import annotations
from copy import deepcopy
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from research import select_stream_writing as full
from research import select_stream_packed as pair
from research import select_stream_shared_brush as shared
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

PUB = full.PUB / "separation"
ROOT = full.LOCAL / "separation"
REPORT = PUB / "result.json"
REC = ROOT / "choices.npz"
REG = "ec84c605c5785c88b84f880adb810a7a1104557fdb11b77426ac43a1bb6753d7"
START = "f70099a46ab547c47d742fd12b5f4746a84dafc8555241b662945fd69aef276e"
END = "c099eb289223cddc72ff85aa88aa615e8167803eeeb00d162077d491fa8bf7eb"
KEYS = ("faces", "dense", "direct", "refit", "shared_initial", "shared")
EYES = ("faces", "dense", "refit", "shared")
DIRECT = dict(direct="faces", shared_initial="faces")


def get_sources():
    original, base = full.selection(START)
    path, metrics, _ = pair.frozen(shared.FIRST)
    _, doc = shared.verify(END)
    others, _ = shared.sealed(doc["fit"])
    assert base["outcome"]["selected"] == "faces" and path["faces"] == original["faces"]
    labels = {}
    for j, pin, name in (
        (full.SEQUENCE, base["predictions"], "full"),
        (pair.OBS, read(pair.DECISION)["records"], "pair"),
        (shared.RECORDS, doc["records"], "shared"),
    ):
        for rec in load_rows(j, pin):
            src = rec["model"]
            if name == "full" and src != "faces":
                continue
            key = src if name != "shared" else {"direct": "shared_initial", "refit": "shared"}[src]
            labels[key] = pair.goal(rec)
            if name == "shared":
                metrics[key] = doc["small"][src]
    assert set(labels) == set(KEYS)
    models = {name: full.restore_net(name, path[name]) for name in KEYS[:4]}
    for name, file in zip(KEYS[4:], ("direct", "refit"), strict=True):
        models[name] = shared.restore(others[file], 24956).eval().requires_grad_(False)
        path[name] = others[file]
    for k in DIRECT:
        current = models[k].state_dict()
        for name, v in models["faces"].state_dict().items():
            if name != "names":
                assert torch.equal(v, current[name])
    enrolled = full.data()
    assert enrolled[3] == base["source"]
    return models, labels, metrics, enrolled, {k: sha(path[k]) for k in KEYS}


def intermediate(a, b):
    n = deepcopy(a)
    n.scale.running_mean.copy_(b.scale.running_mean)
    n.scale.running_var.copy_(b.scale.running_var)
    return n.eval()


def paths(c, start, end):
    a, b = DIRECT.get(start, start), DIRECT.get(end, end)
    s = c[a][start]["correct"]
    t = c[b][end]["correct"]
    x = c[b][start]["correct"]
    y = c[a][end]["correct"]
    da, db = x - s, y - s
    joined = t - s - da - db
    return dict(
        first=start,
        last=end,
        total=t - s,
        encoder_first=da,
        encoder_last=t - y,
        keys_first=db,
        keys_last=t - x,
        interaction=joined,
        mean_encoder=da + 0.5 * joined,
        mean_keys=db + 0.5 * joined,
    )


def summaries(charts):
    return [
        paths(charts, k, r)
        for k, r in (
            ("faces", "dense"),
            ("faces", "refit"),
            ("faces", "shared"),
            ("direct", "refit"),
            ("shared_initial", "shared"),
        )
    ]


def scores(z, bank):
    p = F.linear(F.normalize(z.double(), dim=1), bank) * full.SCALE
    a = p.softmax(1)
    assert a.shape == (len(z), 24956) and torch.isfinite(a).all()
    ids = a.topk(5, 1).indices
    winners = a.argmax(1)
    assert torch.equal(ids[:, 0], winners)
    return ids


@torch.inference_mode()
def run(plan):
    c = cpu()
    t = time.perf_counter()
    assert __debug__ and plan == REG == sha(PUB / "plan.md") and not REPORT.exists() and not REC.exists()
    m, labels, metrics, (sources, target, _, roster), digests = get_sources()
    banks = {k: full.exact_names(v) for k, v in m.items()}
    model = {k: m[k] for k in EYES}
    for k in EYES[1:]:
        model[k + "_stats"] = intermediate(model[k], model["faces"])
    graph = {}
    rows = {}
    result = {}
    count = 0
    for src, field in sources.items():
        grid = {}
        y = target[src]
        rows[src] = y.numpy()
        for optic, encoder in model.items():
            f = torch.cat([encoder.features(v[:, None].float() / 255.0)[0] for v in field.split(96)])
            grid[optic] = {}
            rows[f"{src}-{optic}-vectors"] = f.numpy()
            for k, table in banks.items():
                ids = torch.cat([scores(v, table) for v in f.split(96)])
                hits = ids[:, 0] == y
                n = int(hits.sum())
                prior = labels["faces"][src] == y
                if DIRECT.get(k, k) == optic:
                    assert torch.equal(labels[k][src], ids[:, 0])
                    assert n == metrics[k]["records"][src]["full_hits"]
                    count += len(ids)
                rows[f"{src}-{optic}-{k}"] = ids.numpy().astype("u2")
                grid[optic][k] = dict(
                    total=len(ids),
                    correct=n,
                    top_five=int((ids == y[:, None]).any(1).sum()),
                    gains=int((~prior & hits).sum()),
                    losses=int((prior & ~hits).sum()),
                )
            print(
                "cross",
                src,
                optic,
                [w["correct"] for w in grid[optic].values()],
                round(time.perf_counter() - t, 2),
                flush=True,
            )
        graph[src] = grid
        result[src] = summaries(grid)
    assert count == 6 * sum(map(len, target.values()))
    REC.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(REC, **rows)
    with np.load(REC, allow_pickle=False) as raw:
        assert set(raw.files) == set(rows) and all(np.array_equal(a, raw[k]) for k, a in rows.items())
    write(
        REPORT,
        dict(
            source=sha(__file__),
            plan=plan,
            inputs=roster,
            models=digests,
            earlier=[START, shared.FIRST, END],
            grid=graph,
            total_replayed=count,
            contributions=result,
            records=sha(REC),
            cost=receipt(c, t),
        ),
    )
    print("finished", sha(REPORT), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
