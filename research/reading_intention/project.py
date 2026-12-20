"""Project the two *requests* through a single unmodified visual language model.

Only the photographed question will be available at evaluation and in service.
"""

from itertools import islice
from time import perf_counter
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from equisymbol.visual_dialogue import intention as m, prompt
from research.visual_dialogue import device
from . import prepare as p
from .prepare import d, c

VECTOR = d.E / "projection.json"
CACHE = d.W / "vectors"
ROWS = "states.safetensors"
BATCH = 16


def pins(previous):
    t = p.checked(previous)
    files = {
        **t["bindings"],
        **c.pins(
            [
                *device.DEVICE_CODE,
                c.M / "intention.py",
                d.R / "project.py",
                "equisymbol/visual_trace.py",
            ]
        ),
        str(p.FIT): previous,
    }
    return files, t


def windows(allrows, size=BATCH):
    it = iter(allrows)
    while rows := list(islice(it, size)):
        yield rows


def prompts(proc, rows, z):
    pics, typed = [], []
    for r in rows:
        if c.digest(r["text"]) != r["wording"]:
            raise ValueError("Unbound typing")
        im = p.picture(z, r)
        pics.append(m.printed(proc, im))
        typed.append(prompt.request(proc, r["text"], as_picture=False))
    return pics, typed


def signature(q):
    return c.digest(c.orjson.dumps(q.ids)), [list(t.grid) for t in q.planes]


def audit(trunk, qs, x):
    alt = torch.cat([m.states(trunk, [q]) for q in qs])
    delta = (alt.float() - x.float()).abs()
    sim = torch.nn.functional.cosine_similarity(alt.float(), x.float(), dim=-1).amin()
    if sim.item() < 0.99 or not torch.isfinite(delta).all():
        raise ValueError("Inspect single request vs padded projections")
    return dict(max_absolute=delta.max().item(), minimum_cosine=sim.item())


def fit_features(proc, trunk, t):
    rows = p.roster(t, "train")
    assert len(rows) == p.COUNT
    x = torch.empty((len(rows), 4, m.WIDTH), dtype=trunk.dtype)
    labels = torch.empty((len(rows), m.WIDTH), dtype=trunk.dtype)
    started = device.tick()
    trace, checks = [], []
    with p.archive(t) as z:
        for i, batch in enumerate(windows(rows)):
            pix, txt = prompts(proc, batch, z)
            a = m.states(trunk, pix)
            b = m.states(trunk, txt)
            if not i:
                checks.append(
                    dict(
                        photo=audit(trunk, pix[:4], a[:4]),
                        language=audit(trunk, txt[:4], b[:4]),
                    )
                )
            idx = [r["i"] for r in batch]
            x[idx] = a.cpu()
            labels[idx] = b[:, m.LAYERS.index(24)].cpu()
            for r, first, second in zip(batch, pix, txt, strict=True):
                trace.append(
                    dict(
                        i=r["i"],
                        image=r["picture"],
                        wording=r["wording"],
                        photo=signature(first),
                        typed=signature(second),
                        lengths=[len(first.ids), len(second.ids)],
                    )
                )
            if i == 0 or (i + 1) % 64 == 0:
                print(
                    "states", len(trace), round(device.tick() - started, 2), flush=True
                )
    if [r["i"] for r in trace] != list(range(p.COUNT)):
        raise ValueError("Not every picture was encoded")
    if not (torch.isfinite(x).all() and torch.isfinite(labels).all()):
        raise ValueError("Nonfinite features")
    return dict(visible=x, typed=labels), trace, checks


def run(previous):
    start = c.start()
    if VECTOR.exists() or CACHE.exists():
        raise FileExistsError(VECTOR)
    files, t = pins(previous)
    c.verify(files)
    torch.set_num_threads(1)
    proc = device.pp.processor()
    cost = {}
    with device.open_reader(cost) as trunk, torch.inference_mode():
        data, trace, checks = fit_features(proc, trunk, t)
    before = perf_counter()
    with TemporaryDirectory(dir=d.W) as tmp:
        folder = Path(tmp) / "cache"
        folder.mkdir()
        save_file(data, folder / ROWS)
        digest = c.sha(folder / ROWS)
        steps = c.rows(folder / "order.jsonl.gz", trace)
        c.verify(files)
        folder.rename(CACHE)
    doc = dict(
        prepared=previous,
        bindings=files,
        files={ROWS: digest, "order.jsonl.gz": steps},
        shapes={k: list(v.shape) for k, v in data.items()},
        storage_bytes=(CACHE / ROWS).stat().st_size,
        photo_positions=sum(x["lengths"][0] for x in trace),
        language_positions=sum(x["lengths"][1] for x in trace),
        padded_check=checks,
        batch=BATCH,
        save_s=perf_counter() - before,
        gpu=cost,
        cost=c.cost(start),
    )
    print("projection", c.save(VECTOR, doc), checks, flush=True)


def release(pin):
    card = c.read(VECTOR, pin)
    files, training = pins(card["prepared"])
    if card["bindings"] != files:
        raise ValueError("Projection dependencies changed")
    c.verify(files)
    return card, training


def cache(card, device):
    v = load_file(c.check(CACHE / ROWS, card["files"][ROWS]), device=device)
    if {k: list(q.shape) for k, q in v.items()} != card["shapes"] or set(v) != {
        "visible",
        "typed",
    }:
        raise ValueError("Unexpected feature sizes")
    return v


if __name__ == "__main__":
    run(*sys.argv[1:])
