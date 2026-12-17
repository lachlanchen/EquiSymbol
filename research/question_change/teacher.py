"""Project the whole instructor output once, strictly on the signed training set."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import sys
from time import perf_counter

import numpy as np
import torch

from research.answer_prediction.train import guard
from research.glyph_law.inputs import bounds
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import paths as d, align, targets as t

TIMING = d.OUT / "timing.json"
PUBLIC = d.OUT / "signals.json"
LOCAL = d.HOME / "signals"
SIGNALS = ("routes.npy", "mass.npy", "retained.npy", "locations.npy", "vectors.npy")
FILES = ("teacher.py", "targets.py", "align.py", "paths.py")
BLOCK = 32
BATCH = 32
LIMIT = 7200
CHECKPOINT = 559892482
# This release also stores the old 1024 x 1024 sentence pooler. QA uses
# the hidden states at every token. The two tensors are absent by design.
UNUSED = {"roberta.pooler.dense.bias": (1024,), "roberta.pooler.dense.weight": (1024, 1024)}
TALLY = CHECKPOINT - (1024 * 1024 + 1024)


@dataclass
class Panel:
    indices: np.ndarray
    pairs: np.ndarray
    width: int


def plan(table, pairs, ok):
    """Pack both questions in the same forward pass. No pair order is reversed."""
    linked = np.full(len(table), -1, dtype=int)
    ids = np.flatnonzero(ok)
    linked[pairs[ids, 0]] = ids
    linked[pairs[ids, 1]] = -2
    groups = defaultdict(list)
    separate = defaultdict(list)
    for row in np.flatnonzero(table["keep"]):
        i = int(linked[row])
        if i == -1:
            separate[(int(table[row]["width"]) - 1) // BLOCK].append(int(row))
        if i >= 0:
            groups[(int(table["width"][pairs[i]].max()) - 1) // BLOCK].append(i)
    batches = []
    for k in sorted(set(groups) | set(separate)):
        x, y = groups[k], separate[k]
        offsets = singles = 0
        while offsets < len(x) or singles < len(y):
            ab = np.asarray(x[offsets : offsets + BATCH // 2], dtype=np.int32)
            paired = pairs[ab].flatten()
            rest = np.asarray(y[singles : singles + BATCH - len(paired)], dtype=np.int32)
            indices = np.concatenate([paired, rest]).astype(np.int32)
            batches.append(Panel(indices, ab, (k + 1) * BLOCK))
            offsets += len(ab)
            singles += len(rest)
    assert np.array_equal(
        np.sort(np.concatenate([g.indices for g in batches])), np.flatnonzero(table["keep"])
    )
    assert np.array_equal(np.sort(np.concatenate([g.pairs for g in batches])), ids)
    return batches


def signature(batches):
    order = hashlib.sha256()
    for b in batches:
        order.update(
            np.asarray((b.width, len(b.pairs), len(b.indices), *b.pairs, *b.indices), "<i4").tobytes()
        )
    return order.hexdigest()


def tensorize(table, tokens, g):
    piece = np.empty((len(g.indices), g.width), align.PIECE)
    piece["id"].fill(1)
    piece["left"].fill(-1)
    piece["right"].fill(-1)
    for i, item in enumerate(table[g.indices]):
        at, width = int(item["at"]), int(item["width"])
        if not item["keep"] or not 0 < width <= g.width:
            raise ValueError("Unplanned window")
        piece[i, :width] = tokens[at : at + width]
    return piece


def restore(device):
    from transformers import XLMRobertaForQuestionAnswering

    net, details = XLMRobertaForQuestionAnswering.from_pretrained(
        str(d.assets()),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
    )
    if set(details["unexpected_keys"]) != set(UNUSED) or any(
        details.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError("Instructor failed strict restoration")
    from safetensors import safe_open

    with safe_open(str(d.assets() / "model.safetensors"), framework="pt") as weights:
        shapes = {name: tuple(weights.get_slice(name).get_shape()) for name in weights.keys()}
    if shapes != {name: tuple(t.shape) for name, t in net.state_dict().items()} | UNUSED:
        raise ValueError("Expected the complete QA network plus the two archived sentence projections")
    assert sum(p.numel() for p in net.parameters()) == TALLY
    return net.eval().requires_grad_(False).to(device)


def invoke(g, table, tokens, net, matrix):
    rows = tensorize(table, tokens, g)
    ids, left, right = (
        torch.from_numpy(rows[k].astype(np.int64)).to(matrix.device) for k in ("id", "left", "right")
    )
    attention = ids != 1
    h = net.roberta(input_ids=ids, attention_mask=attention, return_dict=True).last_hidden_state
    starts, ends = net.qa_outputs(h).unbind(-1)
    law = t.competing(starts, ends, left, right)
    q = None
    if len(g.pairs):
        q = t.displacements(rows, starts, ends, h, table["first"][g.indices], len(g.pairs), matrix)
    return law.codes.cpu().numpy(), law.mass.cpu().numpy(), law.retained.cpu().numpy(), q


def allocate():
    shapes = (
        (d.COUNT, t.ROUTES),
        (d.COUNT, t.ROUTES),
        (d.COUNT,),
        (d.PAIRS, t.ANCHORS),
        (d.PAIRS, t.ANCHORS, t.DIM),
    )
    files = []
    LOCAL.mkdir(parents=True, exist_ok=False)
    for k, shape, kind, value in zip(
        SIGNALS, shapes, ("<i4", "<f4", "<f4", "<i2", "<f4"), (-1, 0, 0, -1, 0), strict=True
    ):
        f = np.lib.format.open_memmap(LOCAL / k, "w+", kind, shape=shape)
        f.fill(value)
        files.append(f)
    return files


def audit(arrays, index, sites, pairs, keep, usable):
    routes, weights, retained, locations, vectors = arrays
    assert np.isfinite(weights).all() and np.isfinite(retained).all()
    assert ((weights >= 0) & (weights <= 1)).all()
    assert np.allclose(weights.sum(1), usable.astype(float), rtol=2e-6)
    assert (retained[usable] > 0).all() and retained.max() < 1.00001
    assert np.array_equal(retained > 0, usable) and np.array_equal(routes[:, 0] >= 0, usable)
    assert not np.any((routes < 0) & (weights > 0))
    chosen = routes[:, 0]
    baseline = int(np.bincount(sites % d.SPAN).argmax())
    correct = np.zeros(d.COUNT, bool)
    base = np.zeros(d.COUNT, bool)
    pooled = np.zeros(d.COUNT, bool)
    collision = 0
    for lo in range(0, d.COUNT, 4096):
        a = routes[lo : lo + 4096]
        b = index["p"][lo : lo + 4096].astype(np.int64)
        assert ((a < 0) | (a // d.SPAN + a % d.SPAN < b[:, None])).all()
        ordered = np.sort(a)
        duplicates = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(1)
        collision += int(duplicates.sum())
        for r in range(len(a)):
            i = lo + r
            if not usable[i]:
                continue
            at = index[i]["address"]
            accepted = sites[at : at + index[i]["count"]]
            base[i] = baseline in accepted
            correct[i] = chosen[i] in accepted
            pooled[i] = correct[i]
            if duplicates[r]:
                codes, idx = np.unique(a[r], return_inverse=True)
                vote = np.bincount(idx, weights=weights[i])
                pooled[i] = codes[vote.argmax()] in accepted
    assert np.array_equal((locations >= 0).any(1), keep) and np.isfinite(vectors).all()
    assert (locations < index["p"][pairs[:, 0], None].astype(np.int32)).all()
    norm = np.linalg.norm(vectors, axis=2)
    live = (locations >= 0) & (norm > 0)
    supported = live.any(1)
    assert np.all(norm[locations < 0] == 0)
    assert np.max(np.abs(vectors.sum(1))) < 0.002

    def count(rows):
        notempty = rows & usable
        return dict(
            all=int(rows.sum()),
            usable=int(notempty.sum()),
            top=int(correct[rows].sum()),
            pooled=int(pooled[rows].sum()),
            first=int(base[rows].sum()),
            retained=float(retained[notempty].mean(dtype=np.float64)) if notempty.any() else None,
        )

    by = {n: count(index["group"] == i) for i, n in enumerate(d.NAMES)}
    summary = count(np.ones(d.COUNT, bool))
    summary.update(
        earliest_length=baseline + 1,
        route_collisions=collision,
        median_retained=float(np.median(retained[usable])),
        minimum_retained=float(retained[usable].min()),
    )
    variation = dict(
        pairs=int(supported.sum()),
        aligned=int(keep.sum()),
        selected=int((locations >= 0).sum()),
        zero=int(((locations >= 0) & ~live).sum()),
        mean_squared_length=float((norm[live] ** 2).mean(dtype=np.float64)) if live.any() else None,
    )
    languages, enough = align.quality(index, usable, supported.sum())
    return dict(
        collections=by,
        overall=summary,
        languages=languages,
        changes=variation,
        qualified=enough and summary["top"] > summary["first"],
    )


def load(pin):
    output = d.read(PUBLIC, pin)
    if (
        not output["score"]["qualified"]
        or output["code"] != d.source(*FILES)
        or output["plan"] != d.PLAN
    ):
        raise ValueError("Require qualified teacher signals")
    return output, [
        np.load(d.check(LOCAL / f, output["private"][f]), mmap_mode="r", allow_pickle=False)
        for f in SIGNALS
    ]


@torch.inference_mode()
def main(pin, trial=None):
    started = perf_counter()
    bounds(20, True)
    if (PUBLIC if trial else TIMING).exists():
        raise FileExistsError("Instructor release already exists")
    code = d.source(*FILES)
    info, table, tokens, keep = align.load(pin)
    _, index, sites, pairs = d.raw()
    batches = plan(table, pairs, keep)
    projection = t.frame()
    common = dict(
        align=pin,
        code=code,
        model=d.MODEL,
        revision=d.REVISION,
        parameters=TALLY,
        archived_parameters=CHECKPOINT,
        unused_shapes={name: list(shape) for name, shape in UNUSED.items()},
        order=signature(batches),
        steps=len(batches),
        projector=hashlib.sha256(projection.numpy().tobytes()).hexdigest(),
        plan=info["plan"],
        protocol=d.PROTOCOL,
        positions=int(sum(b.width * len(b.indices) for b in batches)),
    )
    if trial:
        ref = d.read(TIMING, trial)
        assert ref["admitted"] and all(ref[k] == v for k, v in common.items())
    with job(0.78) as run:
        assert run.world == 1
        before = energy(run.gpus)
        net = restore(run.device)
        matrix = projection.to(run.device)
        if not trial:
            check = sorted(
                {
                    0,
                    len(batches) - 1,
                    max(range(len(batches)), key=lambda j: batches[j].width * len(batches[j].indices)),
                    max(range(len(batches)), key=lambda j: batches[j].width * len(batches[j].pairs)),
                    *np.linspace(0, len(batches) - 1, 64, dtype=int).tolist(),
                }
            )
            elapsed = []
            for i in check:
                t0 = perf_counter()
                invoke(batches[i], table, tokens, net, matrix)
                torch.cuda.synchronize()
                elapsed.append(perf_counter() - t0)
            forecast = max(float(np.mean(elapsed[1:])), float(np.median(elapsed))) * len(batches)
            d.save(
                TIMING,
                dict(
                    **common,
                    sample=check,
                    seconds=elapsed,
                    forecast=forecast,
                    admitted=bool(forecast <= LIMIT * 0.8),
                    board=[before, energy(run.gpus)],
                    cost=guard(started),
                ),
            )
            return
        arrays = allocate()
        routes, weights, retained, locations, vectors = arrays
        start = perf_counter()
        for i, g in enumerate(batches):
            codes, probs, frac, anchors = invoke(g, table, tokens, net, matrix)
            routes[g.indices], weights[g.indices], retained[g.indices] = codes, probs, frac
            if anchors is not None:
                locations[g.pairs], vectors[g.pairs] = anchors
            if (i + 1) % 250 == 0:
                cost = guard(started)
                if cost["wall_seconds"] >= LIMIT:
                    raise TimeoutError("Measurement ceiling")
                print(
                    "measured",
                    i + 1,
                    len(batches),
                    g.width,
                    round(perf_counter() - start, 2),
                    cost["allocated"],
                    flush=True,
                )
        duration = perf_counter() - start
        for a in arrays:
            a.flush()
        board = [before, energy(run.gpus)]
        score = audit(arrays, index, sites, pairs, keep, table["keep"].astype(bool))
        checks = {f: d.digest(LOCAL / f) for f in SIGNALS}
        nbytes = sum((LOCAL / f).stat().st_size for f in SIGNALS) + sum(
            (align.LOCAL / f).stat().st_size for f in align.FILES
        )
        assert nbytes < 20 * 2**30 and d.source(*FILES) == code
        cost = guard(started)
        if cost["wall_seconds"] >= LIMIT:
            raise TimeoutError("Measurement ceiling")
        d.save(
            PUBLIC,
            dict(
                **common,
                timing=trial,
                inference=duration,
                board=board,
                private=checks,
                bytes=nbytes,
                score=score,
                cost=cost,
            ),
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
