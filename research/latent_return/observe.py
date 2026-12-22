"""Cache the two visible paths, annotation and the two privileged distributions on TRAIN."""

from contextlib import ExitStack
import os
import sys
from time import perf_counter
import math
import numpy as np
import torch

from equisymbol.visual_dialogue import conditional_ink as model, latent_return as m
from research.bilingual_evidence import source, frame
from research.conditional_ink import fit, material, objective
from research.reading_field import study as gpu
from . import study as s
from .study import c

COUNT = 19362
BATCH = 20
DATA = s.W / "train"
SHAPE = dict(
    local=("<f2", (m.GROUPS, m.LOCAL)),
    direction=("<f2", (m.WIDTH,)),
    scene=("<f2", (m.GROUPS, m.scene.D)),
    offset=("<f4", (m.GROUPS,)),
    valid=("?", (m.GROUPS,)),
    direct=("<f4", (m.GROUPS,)),
    real=("<f4", (m.GROUPS,)),
    other=("<f4", (m.GROUPS,)),
)


def inputs(projection, data, base):
    rows, doc, h1 = source.rows(projection, "train")
    m, h2 = material.inspect(data)
    fitted, h3 = fit.loaded(base)
    assert fitted["material"] == data and m["projection"] == projection
    assert len(rows) == m["counts"]["total"] == COUNT and not doc["test_references"]
    roster = c.consume(material.DATA / material.PRIVATE, m["files"][material.PRIVATE])
    for i, (r, x) in enumerate(zip(rows, roster, strict=True)):
        assert i == r["ordinal"] == x["slot"] and not r["held"]
        frame.aligned(r, x)
    add = s.bind(
        s.R / "observe.py",
        "research/conditional_ink/objective.py",
        "research/conditional_ink/material.py",
        "research/conditional_ink/fit.py",
        "research/reading_field/study.py",
        "research/bilingual_evidence/source.py",
        "research/bilingual_evidence/frame.py",
    )
    h = h1 | h2 | h3 | add
    assert all(parts.items() <= h.items() for parts in (h1, h2, h3, add))
    return rows, m, fitted, h


def successors(groups):
    """First subsequent different physical strip, including across the wrap."""
    n = len(groups)
    if len(set(groups)) < 2:
        raise ValueError("Need two distinct visual answers")
    at = 1
    indices = []
    for i in range(n):
        at = max(at, i + 1)
        while groups[at % n] == groups[i]:
            at += 1
        indices.append(at % n)
    return np.array(indices, dtype="<i8")


def privileged(logit, mask, gaussian):
    """Return log cell masses, keeping valid teacher log probabilities even in the tail."""
    prob = logit.float().masked_fill(~mask, -torch.inf).log_softmax(1)
    answer = m.chunks(prob).logsumexp(2)
    combined = torch.logaddexp(gaussian.log(), answer) - math.log(2)
    return combined.masked_fill(~m.chunks(mask).any(2), -1e9)


def batch(eye, dino, x, donors):
    page = eye.page(x["grey"], x["colour"], x["paper"])
    text = x["strips"][:, :3]
    query = eye.observe(page, text, "question")
    obs = m.precompute(page, query)
    photo = m.context(dino, x["grey"], x["colour"])
    truth = objective.target(eye.sites, x["paper"], x["label"], page.valid)[0]
    direct = m.chunks(truth).sum(2)

    def teach(strip):
        answer = eye.observe(page, strip, "answer")
        return privileged(page.blank + answer.delta, page.valid, direct)

    result = dict(
        local=obs.local,
        direction=obs.direction,
        offset=obs.offset,
        valid=obs.valid,
        scene=photo,
        direct=direct,
        real=teach(x["strips"][:, 3:]),
        other=teach(donors),
    )
    if tuple(sorted(result)) != tuple(sorted(SHAPE)):
        raise ArithmeticError("Missing view")
    return {k: v.cpu().numpy() for k, v in result.items()}


def audit(t, d):
    z = d["valid"]
    if not z.any(1).all() or np.any((d["direct"] != 0) & ~z):
        raise ArithmeticError("Invalid cell")
    for key, v in d.items():
        f, shape = SHAPE[key]
        if not (
            v.shape == (len(z), *shape)
            and v.dtype == np.dtype(f)
            and np.isfinite(v).all()
        ):
            raise ArithmeticError(key)
    for key in ("direct", "real", "other"):
        p = d[key].astype(np.float64)
        if key != "direct":
            p = np.exp(p)
        if p.min() < 0 or np.any(p[~z]):
            raise ValueError("Mass assigned to padding")
        t[key] = max(t.get(key, 0.0), float(np.max(abs(p.sum(1) - 1))))
        if t[key] > 2e-5:
            raise ArithmeticError((key, t[key]))


@torch.inference_mode()
def cache(rows, fitted, device):
    eye = model.load(sha=fitted["weights"], device=device)
    dino = m.scene.load(device)
    x = material.tensors(len(rows), device)
    groups = x["groups"][:, 1].cpu().tolist()
    order = successors(groups)
    indices = torch.from_numpy(order).to(device)
    blank = ~(x["strips"][:, 3:] < 238).flatten(1).any(1)
    missing = int(blank.sum().item())
    moved = int(blank[indices].sum().item())

    def counts(model):
        return sum(p.numel() for p in model.parameters())

    started = perf_counter()
    errors = {}
    sites = 0
    DATA.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        files = {k: stack.enter_context((DATA / k).open("xb")) for k in SHAPE}
        for i in range(0, len(rows), BATCH):
            here = slice(i, i + BATCH)
            out = batch(
                eye,
                dino,
                {k: v[here] for k, v in x.items()},
                x["strips"][indices[here], 3:],
            )
            audit(errors, out)
            sites += int(out["valid"].sum())
            for k, buf in out.items():
                files[k].write(buf.tobytes())
            if i % (BATCH * 64) == 0:
                print(
                    "observed", i, sites, round(perf_counter() - started, 3), flush=True
                )
        for f in files.values():
            f.flush()
            os.fsync(f.fileno())
    times = perf_counter() - started
    return dict(
        questions=len(rows),
        eligible_cells=sites,
        seconds=times,
        max_error=errors,
        donor_index=c.digest(order.tobytes()),
        distinct_bitmaps=len(set(groups)),
        missing=missing,
        donor_missing=moved,
        eye=counts(eye),
        scene=counts(dino),
        dino_revision=m.scene.REVISION,
        dino_files=m.scene.FILES,
    )


def main(plan, method, proof, data, base):
    t = s.begin("observe")
    for name, digest in zip(
        ("protocol.md", "method.md", "proof.json"), (plan, method, proof), strict=True
    ):
        assert s.PINS[str(s.A / name)] == digest
    projection = s.PINS["evidence/stream-v1/bilingual-evidence/sources.json"]
    rows, meta, fitted, h = inputs(projection, data, base)
    assert fitted["parameters"] == 16080202 and meta["counts"]["total"] == len(rows)
    perf = {}
    with gpu.device(perf) as device:
        info = cache(rows, fitted, device)
    sizes = {}
    for k, (dt, shape) in SHAPE.items():
        sizes[k] = (DATA / k).stat().st_size
        assert sizes[k] == len(rows) * math.prod(shape) * np.dtype(dt).itemsize
    s.publish(
        "observe",
        t,
        h,
        projection=projection,
        data=data,
        base=base,
        plan=plan,
        method=method,
        proof=proof,
        gpu=perf,
        files={k: c.sha(DATA / k) for k in sizes},
        bytes=sizes,
        batch=BATCH,
        test_references=False,
        **info,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
