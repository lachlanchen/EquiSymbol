"""Post-hoc audit of the first batch-sensitive mixed answer. No reference labels."""

import gzip
import json
import time
from pathlib import Path

import torch

from radial.stream_compact_words import PackedAffinity, OPTICS, ADAPTER
from radial.stream_affinity import FIT, joined
from radial.stream_precision import Packed, quantize
from research import emit_stream_packed_words as source
from research.emit_stream_packed_words import PUBLIC, cpu, receipt, write, sha, read

OUT = PUBLIC / "grouping.json"


def archived():
    k = read(source.FREEZE)
    h, pins = source.check(k["plan"])
    assert pins == k["pins"] and k["repeats"] == sha(source.REPEAT)
    with gzip.open(source.REPEAT) as r:
        singles = [json.loads(s) for s in r]
    unique = []
    for j, f in source.FILES.items():
        assert k["files"][j] == sha(f)
        with gzip.open(f) as r:
            batch = [json.loads(s) for s in r]
        for z in singles:
            if z["part"] == j:
                t = batch[z["id"]]
                if z["actions"] != t["actions"]:
                    unique.append((j, z["id"], z["actions"][0], t["actions"][0]))
    [(branch, index, lone, group)] = unique
    return h, branch, index, lone, group


def size(card):
    a = read(Path(ADAPTER))
    t = read(Path(OPTICS))
    h = read(Path(FIT))
    b = h["arms"][h["selected"]]
    states = {
        a["file"]: a["trainable"],
        str(Path(OPTICS).parent / t["file"]): t["parameters"],
        b["path"]: b["n_weights"],
    }
    pooled = sum(Path(p).stat().st_size for p in states)
    return dict(
        extra=states,
        extra_bytes=pooled,
        weight_bytes=card["weight_bytes"] + pooled,
        logical=card["parameters"] + sum(states.values()),
    )


def descriptors(net, images, records):
    # Use the original 256-picture descriptor chunks. No label-dependent indexing.
    ids = sorted({k // 256 for r in records for k in r.objects})
    y = None
    for k in ids:
        block = source.run.first.descriptor(net, images[k * 256 : k * 256 + 256])
        if y is None:
            y = block.new_zeros(len(images), block.shape[1])
        y[k * 256 : k * 256 + len(block)] = block
    return y


def measure(w, records, pos, a, b, log):
    prompt = joined(records, "cpu", a, b)
    count, t = prompt.tokens.shape
    limit = int(prompt.lengths[pos])
    hooks = []

    def tap(name):
        def grab(module, x):
            data = x[0].reshape(count, t, -1)[pos, :limit]
            log[name] = (data.clone(), quantize(data)[0])

        return grab

    for name, m in w.decoder.net.layers.named_modules():
        if isinstance(m, Packed):
            hooks.append(m.register_forward_pre_hook(tap(name)))
    try:
        z = w.decoder.adapter
        h = z.states(w.decoder.net, w.decoder.table, prompt.tokens, prompt.occurrences, cache={})
    finally:
        for handle in hooks:
            handle.remove()
    out = {}
    for code in [True, False]:
        k = z.keys(h, prompt.occurrences, use_field=code)
        last = h[torch.arange(count), prompt.lengths - 1]
        step = z.score(w.decoder.table, last, k)
        table = torch.zeros_like(step.slots[pos])
        table.scatter_add_(0, step.ids[pos], step.slots[pos].softmax(-1))
        p, ix = table.topk(2)
        out["field" if code else "direct"] = dict(
            winner=int(step.best()[0][pos]),
            positions=ix.tolist(),
            mass=p.tolist(),
            margin=float(p[0] - p[1]),
        )
    return dict(n=count, padded=t, actual=limit, **out)


@torch.inference_mode()
def main(pin):
    cg = cpu()
    t = time.perf_counter()
    assert __debug__ and sha(source.FREEZE) == pin and not OUT.exists()
    m, branch, j, lone, group = archived()
    drawings, items = source.run.cohorts(m)[-1][branch]
    records = source.study.prepare(items, "visual")
    ids = next(s for s in source.study.batches(records) if j in s)
    subset = [records[k] for k in ids]
    agent, card = source.load()
    try:
        w = PackedAffinity.attach(agent, card)
        a, b = (descriptors(net, drawings, subset) for net in (w.reader.model, w.metric))
        single, full, copies = {}, {}, {}
        ex = records[j]
        one = measure(w, [ex], 0, a, b, single)
        packed = measure(w, subset, ids.index(j), a, b, full)
        identical = measure(w, [ex] * len(ids), ids.index(j), a, b, copies)
        # Ensure the diagnostic exactly reproduces the observed divergence.
        assert one["field"]["winner"] == lone and packed["field"]["winner"] == group

        def compare(log):
            assert log and single.keys() == log.keys()
            return [
                dict(
                    position=n,
                    err=float((x - log[n][0]).abs().max()),
                    codes=int((ix != log[n][1]).sum()),
                    n=ix.numel(),
                )
                for n, (x, ix) in single.items()
            ]

        out = dict(
            freeze=pin,
            script=sha(__file__),
            branch=branch,
            index=j,
            sizes=size(card),
            single=one,
            batch=packed,
            identical=identical,
            against_batch=compare(full),
            against_copies=compare(copies),
        )
    finally:
        agent.close()
    write(OUT, dict(**out, resources=receipt(cg, t)))
    print(sha(OUT), out["single"], out["batch"], out["identical"])


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
