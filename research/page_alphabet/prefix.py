"""Prepare a reversible prefix projection. Both fits see exactly the same states.

The 'teacher' slot in the shared activation container holds measured page
contrasts, never classifier targets, reference text or a second model.
"""

from __future__ import annotations
import os
import sys
import shutil
import numpy as np
import torch
from equisymbol.visual_dialogue import prompt, network as n, inline, page_alphabet as p
from research.inline_glyphs import prepare as fit
from research.ink_prediction import learner
from research.reading_rotation import precision
from research.reading_field import study as d
from research.visual_dialogue import blocks, common as c, prepare
from . import study as s, project


def layout(cache, indices, geo):
    batch = []
    spatial = []
    labels = []
    for i in indices:
        r = cache.turns[i]
        g = geo[r["index"]]
        assert (
            r["rank"] == g["rank"]
            and r["index"] == g["index"]
            and len(g["boxes"]) == r["count"]
        )
        req = cache.prompt(r)
        page, question = req.planes
        start = req.ids.index(prompt.IMAGE_ID)
        assert req.ids[start : start + page.length] == (prompt.IMAGE_ID,) * page.length
        spatial.append(p.Geometry(start, p.weights(g["size"], g["boxes"], page.grid)))
        batch.append(req)
        labels.append(r["y"])
    return batch, spatial, labels


@torch.no_grad()
def capture(net, cache, group, geo, frame, *, compare=False):
    batch, spatial, labels = layout(cache, group, geo)
    args, lengths, _ = prompt.batch(
        net.model, batch, device=net.lm_head.weight.device, completion=labels, pad_to=8
    )
    states = n.encode(net.model, args)
    codes, fallback = frame.build(states, spatial, "page")
    verify = {}
    if compare:
        a = learner.select(
            n.complete(net.model, states, args["position_ids"]), lengths, labels
        )[0]
        b = learner.select(n.full(net.model, args).last_hidden_state, lengths, labels)[
            0
        ]
        if not torch.equal(a, b):
            raise ArithmeticError("Broken suffix boundary")
        seen = []

        def observe(m, x):
            seen.append(x[0].detach())

        handle = net.model.language_model.layers[26].register_forward_pre_hook(observe)
        try:
            bare, _, _ = prompt.batch(net.model, batch, device=states.device, pad_to=8)
            n.full(net.model, bare)
        finally:
            handle.remove()
        first = torch.cat(
            [q[:length] for q, length in zip(states, lengths, strict=True)]
        )
        second = torch.cat(
            [q[:length] for q, length in zip(seen[0], lengths, strict=True)]
        )
        # Width-dependent fused kernels can round otherwise equal values differently.
        rel = float((first.float() - second.float()).norm() / first.float().norm())
        cs, fb = frame.build(seen[0], spatial, "page")
        verify = dict(
            full_suffix_exact=True,
            positions=len(first),
            teacher_free_relative=rel,
            teacher_free_code_max=float((codes - cs).abs().max()),
            same_fallback=fallback == fb,
        )
        if (
            not rel < 0.01
            or not verify["same_fallback"]
            or verify["teacher_free_code_max"] > 0.01
        ):
            raise ArithmeticError(verify)
    return states, args["position_ids"], codes, lengths, labels, fallback, verify


def insert(data, i, j, group, res):
    x, pos, frame, q, y, _, _ = res
    if (
        x.dtype != torch.bfloat16
        or pos.dtype != torch.long
        or x.shape[-1] != 4096
        or frame.shape != (len(x), 9, 4096)
    ):
        raise ValueError("Bad prefix shape")
    items = blocks.describe(group, q, y)
    for tag, t in (("x", x), ("pos", pos), ("teacher", frame)):
        items[tag] = t.detach().to(
            device="cpu", copy=True, memory_format=torch.contiguous_format
        )
    for tag, a in items.items():
        k = blocks.key(i, j, tag)
        if k in data:
            raise ValueError("Repeated source index")
        data[k] = a


def size(g, turns):
    width = max(len(turns[i]["ids"]) + len(turns[i]["y"]) - 1 for i in g)
    return len(g) * ((width + 7) // 8 * 8)


def make(net, cache, geo, frame, steps, start, largest):
    tensors = {}
    rank_lost = 0
    checks = []
    measured = 0
    error = 0.0
    for i, groups in enumerate(steps, start):
        for j, g in enumerate(groups):
            verify = (i, j) in {(0, 0), largest}
            res = capture(net, cache, g, geo, frame, compare=verify)
            insert(tensors, i, j, g, res)
            rank_lost += sum(res[5])
            measured += len(g)
            if verify:
                checks.append(dict(step=i, microbatch=j, **res[-1]))
            for k, row in zip(g, res[2].cpu().numpy(), strict=True):
                h = cache.turns[k]["count"]
                a = row[:h].astype(np.float64)
                error = max(error, float(np.max(np.abs(a @ a.T - np.eye(h) + 1 / h))))
    if error > 2e-6:
        raise ArithmeticError("Simplex distortion")
    rec = blocks.export(s.CACHE / blocks.file(start), tensors, start, steps)
    return dict(
        block=rec, fallback=rank_lost, checks=checks, n=measured, gram_error=error
    )


def main(data):
    precision.fixed()
    start = s.begin("prefix", True)
    spec = s.read("data", data)
    bound = spec["bindings"] | s.bind(s.R / "prefix.py", s.path("data"))
    geo = list(c.consume(s.W / "geometry.jsonl.gz", spec["geometry"]))
    assert len(geo) == 3072
    s.CACHE.mkdir(mode=0o700, exist_ok=True)
    saved = s.W / "prefix-blocks"
    saved.mkdir(mode=0o700, exist_ok=True)
    events = []
    gpu = {}
    with fit.Data(s.PLANES) as cache:
        seq, order = project.order(cache.turns)
        assert order == spec["order"]
        sizes = {
            (i, j): size(g, cache.turns)
            for i, step in enumerate(seq)
            for j, g in enumerate(step)
        }
        largest = max(sizes, key=sizes.get)
        needed = sum(sizes.values()) * (8192 + 32) + (3 << 30)
        if shutil.disk_usage(s.CACHE).free < needed + (80 << 30):
            raise OSError("Insufficient project disk")
        with d.restore("8b", gpu) as (net, proc):
            prepare.address(proc)
            ids = inline.ports()
            ids.check(proc)
            frame = p.Alphabet(learner.classifier(net), ids)
            assert gpu["revision"] == spec["revision"]
            then = d.NOW()
            with ids.entered(net.model):
                for i in range(0, len(seq), blocks.STRIDE):
                    steps = seq[i : i + blocks.STRIDE]
                    record = saved / f"{i:04d}.json"
                    if record.exists():
                        item = c.read(record)
                        assert item["data"] == data and item["bindings"] == bound
                        with blocks.reader(
                            s.CACHE / blocks.file(i), item["block"], i, steps
                        ):
                            pass
                    else:
                        t = d.NOW()
                        item = make(net, cache, geo, frame, steps, i, largest)
                        item.update(
                            data=data,
                            bindings=bound,
                            seconds=d.NOW() - t,
                            invocation=os.environ["INVOCATION_ID"],
                        )
                        c.save(record, item)
                    events.append(
                        {k: v for k, v in item.items() if k not in ("bindings", "data")}
                    )
                    if i == 0 or (i + len(steps)) % 32 == 0:
                        print(
                            "prefix",
                            i + len(steps),
                            round(d.NOW() - then, 2),
                            torch.cuda.max_memory_allocated() >> 20,
                            flush=True,
                        )
    assert sum(e["n"] for e in events) == 12288
    s.publish(
        "prefix",
        start,
        bound,
        data=data,
        order=order,
        blocks=events,
        checks=[row for e in events for row in e["checks"]],
        positions=sum(sizes.values()),
        largest=sizes[largest],
        bytes=sum(e["block"]["bytes"] for e in events),
        fallback=sum(e["fallback"] for e in events),
        gram_error=max(e["gram_error"] for e in events),
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
