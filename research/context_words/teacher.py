"""Transfer contextual directions to whole groups of physical cells in training only."""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F

from research.answer_prediction.train import guard
from research.glyph_law.inputs import bounds
from research.question_change import align, paths, teacher as previous
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.stream_legend import read, sha, write
from . import reserve, requests

DEPTH = 16
PIECES = 48
MINIMUM = 8
LIMIT = 12
HIDDEN = 1024
WIDTH = 128
SEED = 314717
DEST = reserve.PUBLIC / "targets.json"
LOCAL = reserve.PRIVATE / "targets"
LENGTHS = LOCAL / "intervals.bin"
VECTORS = LOCAL / "directions.bin"


def frame():
    rng = np.random.Generator(np.random.PCG64(SEED))
    return rng.standard_normal((HIDDEN, WIDTH), dtype=np.float32) / np.float32(np.sqrt(WIDTH))


def windows(rows):
    """Stratify by visible piece index, ignoring empty, long and intersecting pieces."""
    left = rows["left"].astype(np.int32)
    right = rows["right"].astype(np.int32)
    if left.ndim != 2 or not left.size:
        raise ValueError("Require a batch of token addresses")
    live = (left >= 0) & (right > left) & (right - left <= LIMIT)
    previous_end = np.maximum.accumulate(np.where(live, right, -1), axis=1)
    overlap = live[:, 1:] & (left[:, 1:] < previous_end[:, :-1])
    # Ordinarily the intersection set is empty. Normalization can create
    # multiple token IDs at an identical location.
    for i in np.flatnonzero(overlap.any(1)):
        end = -1
        for j in np.flatnonzero(live[i]):
            if left[i, j] < end:
                live[i, j] = False
            else:
                end = right[i, j]
    totals = live.sum(1, keepdims=True)
    counts = np.where(totals >= MINIMUM, np.minimum(totals, PIECES), 0)
    k = np.arange(PIECES)[None, :]
    wanted = k < counts
    rank = np.where(wanted, ((2 * k + 1) * totals) // (2 * np.maximum(1, counts)), 0)
    # Nonzero enumerates each row in ascending column order.
    where = np.flatnonzero(live) % left.shape[1]
    offsets = np.cumsum(totals[:, 0])[:, None] - totals
    idx = np.append(where, 0)[np.where(wanted, offsets + rank, len(where))]
    pair = np.stack([np.take_along_axis(m, idx, axis=1) for m in (left, right)], -1)
    pair[~wanted] = -1
    return idx, pair.astype("<i2")


def compute(net, ids):
    return net.roberta(input_ids=ids, attention_mask=ids != 1, return_dict=True).last_hidden_state


def shallow(net, ids):
    """Drop the unused upper stack after comparing with its retained interior value."""
    trunk = net.roberta.encoder
    if len(trunk.layer) != 24:
        raise ValueError("Wrong instructor")
    seen = []

    def save(layer, inp, result):
        y = result if isinstance(result, torch.Tensor) else result[0]
        seen.append(y.detach().clone())

    handle = trunk.layer[DEPTH - 1].register_forward_hook(save)
    try:
        compute(net, ids)
    finally:
        handle.remove()
    trunk.layer = trunk.layer[:DEPTH]
    assert len(seen) == 1 and seen[0].size(-1) == HIDDEN
    torch.testing.assert_close(compute(net, ids), seen[0], rtol=0, atol=0)


def reduce(selected, mask, matrix):
    """Subtract before projecting. Padding and singletons supply no target."""
    x = selected.float().masked_fill(~mask[..., None], 0)
    mu = x.sum(1, keepdim=True) / mask.sum(1)[:, None, None].clamp_min(1)
    y = (x - mu).masked_fill(~mask[..., None], 0) @ matrix
    z = F.normalize(y, dim=-1)
    return z


def invoke(g, table, stream, net, matrix, first):
    rows = previous.tensorize(table, stream, g)
    idx, span = windows(rows)
    ids = torch.as_tensor(rows["id"].astype(np.int64), device=matrix.device)
    if first:
        shallow(net, ids)
    selected = compute(net, ids).gather(
        1, torch.as_tensor(idx, device=ids.device)[..., None].expand(-1, -1, HIDDEN)
    )
    mask = torch.as_tensor(span[..., 0] >= 0, device=ids.device)
    z = reduce(selected, mask, matrix)
    saved = z.half()
    err = (saved.float() - z).abs().amax()
    return span, saved.cpu().numpy(), float(err)


def code():
    names = [
        __file__,
        requests.__file__,
        reserve.__file__,
        previous.__file__,
        align.__file__,
        paths.__file__,
    ]
    return {str(Path(f).resolve().relative_to(Path.cwd())): sha(f) for f in names}


def bindings(pages, pin):
    assert sha(reserve.PUBLIC / "protocol.md") == reserve.DESIGN and sha(requests.OUT) == pages
    assert sha(previous.PUBLIC) == pin
    ref = read(previous.PUBLIC)
    assert (
        ref["score"]["qualified"]
        and ref["plan"] == paths.PLAN
        and ref["code"] == paths.source(*previous.FILES)
    )
    return dict(
        registered=reserve.DESIGN,
        roster=pages,
        signals=pin,
        alignment=ref["align"],
        instructor=paths.MODEL,
        revision=paths.REVISION,
        parameters=previous.TALLY,
        layer=DEPTH,
        width=WIDTH,
        max_selected=PIECES,
        seed=SEED,
        gaussian=sha256(frame().tobytes()).hexdigest(),
        code=code(),
    )


def audit(left, ys, index, table):
    totals = np.zeros(len(index), dtype=np.int32)
    signs = np.zeros(len(index), dtype=np.int32)
    for a in range(0, len(left), 2048):
        span = left[a : a + 2048].astype(np.int32)
        start, stop = span[:, :, 0], span[:, :, 1]
        valid = start >= 0
        n = valid.sum(1)
        assert ((n == 0) | (n >= MINIMUM)).all()
        assert np.array_equal(valid, np.arange(PIECES)[None, :] < n[:, None])
        assert (
            ((stop > start) & (stop <= index["p"][a : a + 2048, None]) & (stop - start <= LIMIT))
            | ~valid
        ).all()
        assert ((stop[:, :-1] <= start[:, 1:]) | ~valid[:, 1:]).all()
        assert (span[~valid] == -1).all()
        values = ys[a : a + 2048].astype(np.float32)
        norm = np.linalg.norm(values, axis=-1)
        assert (
            np.isfinite(values).all()
            and (norm[~valid] == 0).all()
            and (np.abs(norm[valid] - 1) < 0.001).all()
        )
        totals[a : a + 2048] = n
        signs[a : a + 2048] = (stop - start).sum(1)
    used = totals > 0
    assert not np.any(used & ~table["keep"].astype(bool))

    def count(group):
        return dict(
            rows=int(group.sum()),
            supported=int(used[group].sum()),
            pieces=int(totals[group].sum()),
            marks=int(signs[group].sum()),
        )

    return dict(
        **count(np.ones(len(index), bool)),
        groups={name: count(index["group"] == i) for i, name in enumerate(paths.NAMES)},
    )


def arrays(mode):
    return (
        np.memmap(file, dtype=kind, mode=mode, shape=(paths.COUNT, PIECES, d))
        for file, kind, d in [(LENGTHS, "<i2", 2), (VECTORS, "<f2", WIDTH)]
    )


def load(pin):
    record = paths.read(DEST, pin)
    b = record["bindings"]
    if bindings(b["roster"], b["signals"]) != b:
        raise ValueError("Changed teacher input")
    for f in [LENGTHS, VECTORS]:
        paths.check(f, record["files"][f.name])
    return record, tuple(arrays("c"))


@torch.inference_mode()
def main(pages, pin):
    start = perf_counter()
    bounds(20, True)
    if DEST.exists():
        raise FileExistsError(DEST)
    b = bindings(pages, pin)
    requests.inputs(pages)
    _, table, stream, keep = align.load(b["alignment"])
    _, index, _, pairs = paths.raw()
    batches = previous.plan(table, pairs, keep)
    assert previous.signature(batches) == read(previous.PUBLIC)["order"]
    LOCAL.mkdir(parents=True, exist_ok=False)
    span, values = arrays("w+")
    span[:] = -1
    # Unused vectors are zero in a new regular file.
    with job(0.78) as run:
        assert run.world == 1
        before = energy(run.gpus)
        net = previous.restore(run.device)
        projection = torch.from_numpy(frame()).to(run.device)
        worst = 0.0
        t = perf_counter()
        for i, g in enumerate(batches):
            a, y, err = invoke(g, table, stream, net, projection, i == 0)
            worst = max(worst, err)
            span[g.indices] = a
            values[g.indices] = y
            if (i + 1) % 250 == 0:
                cost = guard(start)
                if cost["wall_seconds"] > 7200:
                    raise TimeoutError("Target ceiling")
                print(
                    "projected",
                    i + 1,
                    len(batches),
                    round(perf_counter() - t, 2),
                    cost["allocated"],
                    flush=True,
                )
        seconds = perf_counter() - t
        board = [before, energy(run.gpus)]
        for arr in (span, values):
            arr.flush()
        counts = audit(span, values, index, table)
        files = {f.name: paths.digest(f) for f in (LENGTHS, VECTORS)}
        assert b == bindings(pages, pin) and worst < 0.001
        write(
            DEST,
            dict(
                bindings=b,
                order=previous.signature(batches),
                steps=len(batches),
                counts=counts,
                max_abs_roundoff=worst,
                files=files,
                device_pass_seconds=seconds,
                board=board,
                cost=guard(start),
            ),
        )
        print(counts["supported"], counts["pieces"], sha(DEST), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
