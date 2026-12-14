"""Pre-interpretation tests of the writer's first projection on real emitted ink."""

from __future__ import annotations
from base64 import b64decode
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import math
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from radial.stream_picture_check import unpack
from radial.stream_visible_reply import DRAW
from research import emit_stream_cursive as raw
from research import stream_cursive_loop as loop
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write


def inventory(seq):
    count = sum(event["verb"] == DRAW for event in seq["trace"])
    if (seq["png"] is None) != (count == 0):
        raise ValueError("Missing or unwarranted drawing")
    if not count:
        return []
    stamps = unpack(b64decode(seq["png"], validate=True))
    if stamps.shape != (1, count, 256):
        raise ValueError("One physical stamp per DRAW")
    return map(bytes, stamps[0].contiguous().numpy())


def collect(arm, registry):
    bank = Counter()
    events = Counter()
    for suite in raw.plan.SUITES:
        for r in raw.saved(arm, suite, registry):
            events["rows"] += 1
            for part in ("call", "continuation"):
                if r[part] is not None:
                    events[part] += 1
                    bank.update(inventory(r[part]))
    assert events["rows"] == 15280
    return bank, events


def census(d, frequencies):
    totals = Counter()
    for i, multiplicity in enumerate(frequencies):
        totals[d[i]] += multiplicity
    n = Counter(d)
    return dict(
        values=len(n),
        ambiguous_values=sum(c > 1 for c in n.values()),
        ambiguous_shapes=sum(c for c in n.values() if c > 1),
        distinct_pairs=sum(c * (c - 1) // 2 for c in n.values()),
        occurrences=sum(count for key, count in totals.items() if n[key] > 1),
    )


def rows(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite representation")
    # Machine equality, including equivalence of positive and negative zero.
    return [bytes(row) for row in (x + 0.0).contiguous().view(torch.uint8).numpy()]


@torch.inference_mode()
def collisions(eye, bank):
    if not bank:
        return dict(shapes=0, occurrences=0, whites=0, representations={})
    shapes = list(bank)
    counts = list(bank.values())
    result = {}
    for dtype in (torch.float32, torch.bfloat16):
        probe = deepcopy(eye).to(device="cpu", dtype=dtype)
        linear = []
        nonlinear = []
        for k in range(0, len(shapes), 1024):
            page = np.frombuffer(b"".join(shapes[k : k + 1024]), dtype=np.uint8).copy().reshape(-1, 256)
            ink = (torch.from_numpy(page).float() / 255.0).to(dtype)
            pre = probe[0](ink)
            linear.extend(rows(pre))
            nonlinear.extend(rows(probe[1:](pre)))
        result[str(dtype).removeprefix("torch.")] = dict(
            linear=census(linear, counts), local=census(nonlinear, counts)
        )
    family = sha256()
    for x, n in sorted(bank.items()):
        family.update(x)
        family.update(n.to_bytes(8, "big"))
    return dict(
        shapes=len(bank),
        occurrences=sum(counts),
        whites=bank[bytes(256)],
        ink_multiset=family.hexdigest(),
        representations=result,
    )


def first_sixteen(schedule):
    """The first sixteen true rows of the first scheduled training passes, in order.

    Preserve actual teacher actions and lane padding. Use clean, canonical
    inputs, leaving out deliberate teacher corruption and random typefaces.
    """
    loop.sched.seal(loop.BATCHES)
    source = loop.sched.Archive()
    atlas = loop.learn.add_views(torch.device("cpu"))
    from research.train_stream_cursive import digest

    batch = loop.sched.merge(loop.sched.stages()[: schedule["selection"]["stages"]])
    assert (digest(batch.rows), digest(batch.batch)) == (schedule["rows"], schedule["updates"])
    at = 0
    for k in range(len(batch.batch)):
        for lane in (0, 1):
            ids, ghost = batch.half(k, lane)
            x, y = source.pack(batch, k, lane)
            n = min(len(ids) - int(ghost), 16 - at)
            if n:
                rec = batch.batch[k]
                pos = int(rec["p"]) + lane * ((int(rec["n"]) + 1) // 2)
                expected = batch.rows[pos : pos + n]
                assert np.array_equal(ids[:n], expected)
                data = loop.learn.observe(
                    x[:n],
                    y[:n],
                    atlas,
                    loop.sched.SEED + 2 * (k + 1) + lane,
                    mode="print",
                    training=False,
                )
                yield ids[:n], data
                at += n
                if at == 16:
                    return
    raise ValueError("Incomplete real training schedule")


def pairs(draw, keep_across_gaps):
    r, t = torch.where(draw)
    use = r[1:] == r[:-1]
    if not keep_across_gaps:
        use &= t[1:] == t[:-1] + 1
    return torch.where(use)[0]


def work(left, right, eye, pen, bias, u, observed):
    """Signed product on byte-valued pictures, expressed in normalized ink units."""
    motor = u.double()
    encoder = eye.double()
    pre = F.linear(motor, pen.double().T, bias.double())
    repeated = (pre.sigmoid() * 255.0).round().byte()
    draws = observed.double() / 255
    dx = draws[right] - draws[left]
    du = motor[right] - motor[left]
    distinct = dx.ne(0).any(-1)
    optical = (F.linear(dx, encoder) * du).sum(-1)
    logit = (dx * (pre[right] - pre[left])).sum(-1)
    alt = (repeated[right].double() - repeated[left].double()) / 255
    shift = (F.linear(alt, encoder) * du).sum(-1)
    same_crop = ~alt.ne(0).any(-1)
    return torch.stack((distinct, optical, logit, ~same_crop, shift), -1), repeated


def review(values):
    keep, product, pixel, repeated, binary64 = values.T
    y = product[keep.bool()]
    alt = binary64[repeated.bool()]

    def dist(v):
        return dict(
            pairs=len(v),
            negative=int((v < 0).sum()),
            zero=int((v == 0).sum()),
            minimum=float(v.min()) if len(v) else None,
            maximum=float(v.max()) if len(v) else None,
        )

    return dict(
        adjacent=len(keep),
        observed=dist(y),
        binary64=dist(alt),
        max_duality_error=float((product - pixel).abs().max()) if len(product) else None,
    )


@torch.inference_mode()
def local(model, output, schedule):
    report = {True: [], False: []}
    motors = []
    original = []
    replay = []
    keys = []
    marker = []
    A = model.page.eye[0].weight
    B = model.inverse if model.arm == "separate" else A
    for ids, batch in first_sixteen(schedule):
        captured = []
        hook = model.stroke.register_forward_hook(lambda _m, _args, y: captured.append(y))
        try:
            _, seen, _, _ = model(batch.pixels, batch.roles, batch.history, batch.first)
        finally:
            hook.remove()
        assert len(captured) == 1
        mask = batch.event == DRAW
        u = captured[0][mask]
        ink = (seen[mask] * 255.0).round().byte()
        for cross in report:
            pick = pairs(mask, cross)
            both, repeat = work(pick, pick + 1, A, B, model.background, u, ink)
            report[cross].append(both)
        motors.append(u)
        original.append(ink)
        replay.append(repeat)
        keys.extend(map(int, ids))
        r, t = torch.where(mask)
        marker.append(torch.stack((r + len(keys) - len(ids), t), -1))
    assert len(keys) == 16
    sequences = torch.cat(motors)
    picked = torch.cat(marker)
    base, second = map(torch.cat, (original, replay))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            requests=np.asarray(keys),
            slots=picked.numpy(),
            motor=sequences.numpy(),
            issued=base.numpy(),
            binary64=second.numpy(),
            adjacent=torch.cat(report[False]).numpy(),
            successive=torch.cat(report[True]).numpy(),
        )
    result = dict(
        requests=len(keys),
        draws=len(base),
        pixels=base.numel(),
        changed_pixels=int((base != second).sum()),
        changed_draws=int((base != second).any(-1).sum()),
        adjacent=review(torch.cat(report[False])),
        successive=review(torch.cat(report[True])),
        saved=sha(output),
    )
    assert all(math.isfinite(v) for v in sequences.flatten().tolist())
    return result


def target(arm):
    return raw.folder(arm) / "separation.json"


@torch.inference_mode()
def main(arm, pin):
    start = perf_counter()
    group = cpu()
    spec, registry = raw.live(arm, pin, verify_weights=True)
    if target(arm).exists():
        raise FileExistsError(target(arm))
    network = raw.pen.Writer.load(arm, spec["fit"])
    ink, counts = collect(arm, registry)
    free = collisions(network.model.page.eye, ink)
    del ink
    print(arm, counts, free, flush=True)
    path = raw.pen.DOC / arm / "schedule.json"
    assert sha(path) == network.spec["schedule"]
    check = local(network.model, raw.directory(arm) / "motors.npz", raw.read(path))
    assert spec == raw.live(arm, pin, verify_weights=True)[0]
    cost = receipt(group, start)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        target(arm),
        dict(
            arm=arm,
            freeze=pin,
            fit=spec["fit"],
            weights=spec["model"],
            bindings={
                str(path): sha(path)
                for path in (
                    "research/measure_stream_signed_ink.py",
                    raw.pen.DOC / "reciprocity.md",
                    "research/formal/StreamCursive.lean",
                )
            },
            actions=counts,
            free=free,
            training=check,
            cost=cost,
        ),
    )
    print(sha(target(arm)), check, cost)


if __name__ == "__main__":
    main(*sys.argv[1:])
