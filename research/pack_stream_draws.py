"""Pack an empirical alphabet of distinct visual decisions with no names in its serving file."""

from __future__ import annotations
from collections import defaultdict
from hashlib import sha256
from time import perf_counter
import sys

import numpy as np
from safetensors.numpy import save_file
from safetensors.torch import load_file
import torch
from radial import stream_print_feedback as baseline
from research import collect_stream_draws as count, stream_visible_training as training
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

ATLAS = count.PRIVATE / "paint.u8"
TABLE = count.PRIVATE / "teacher.safetensors"
RECEIPT = count.PUBLIC / "atlas.json"
CODE = "research/pack_stream_draws.py"
DIRECT = 64
MAXIMUM = 64 + 192 * 256


def quotient(keys, images, counts):
    if (
        keys.ndim != 1
        or keys.shape != counts.shape
        or len(np.unique(keys)) != len(keys)
        or counts.min() < 0
    ):
        raise ValueError("Distinct labels and aligned counts required")
    if images.shape != (len(keys), 256) or images.dtype != np.uint8:
        raise ValueError("Expect one 16 px image per training label")
    classes = defaultdict(list)
    for i, img in enumerate(images):
        classes[img.tobytes()].append(i)
    pooled = {data: int(counts[items].sum()) for data, items in classes.items()}
    ranked = sorted(classes, key=lambda p: (-pooled[p], sha256(p).digest()))
    if len(set(sha256(p).digest() for p in ranked)) != len(ranked):
        raise ValueError("Ambiguous tie order")
    assigned = np.empty(len(keys), dtype=np.int32)
    inverse = np.full(len(ranked), -1, dtype=np.int32)
    for i, ink in enumerate(ranked):
        bucket = classes[ink]
        assigned[bucket] = i
        if len(bucket) == 1:
            inverse[i] = keys[bucket[0]]
    atlas = np.frombuffer(b"".join(ranked), dtype=np.uint8).reshape(-1, 256)
    freq = np.array([pooled[k] for k in ranked], dtype=np.int64)
    assert np.array_equal(atlas[assigned], images)
    assert freq.sum() == counts.sum() and np.array_equal(np.bincount(assigned, weights=counts), freq)
    return atlas, freq, assigned, inverse


def picture_set(freq):
    """Recreate each actual action label from the same views used by training."""
    origin = load_file(str(training.d.TYPED))["keys"][:34840].long()
    outside = np.setdiff1d(np.flatnonzero(freq), origin.numpy())
    keys = torch.cat((origin, torch.from_numpy(outside).long()))
    views = training.add_views("cpu")
    slot = views.lookup[keys].long()
    assert int(slot.min()) >= 0 and not (slot >= views.n).any()
    pictures = []
    for ids in slot.split(2048):
        src = views.views(ids[None], "print", None)[0, :, 128:]
        pictures.append(training.as_bytes(src))
    images = torch.cat(pictures)
    authentic, stock = baseline.standard()
    assert [ord(v) for v in authentic] == origin.tolist()
    assert torch.equal(images[:34840], stock)
    return keys.numpy(), images.numpy()


def open_seal(pin):
    if not __debug__ or sha(RECEIPT) != pin:
        raise ValueError("Need a complete whole-picture release")
    record = read(RECEIPT)
    assert sha(CODE) == record["code"] and record["protocol"] == count.PROTOCOL
    assert record["atlas"] == sha(ATLAS) and record["teacher"] == sha(TABLE)
    return record


def main(pin):
    t = perf_counter()
    root = cpu()
    if RECEIPT.exists() or ATLAS.exists() or TABLE.exists():
        raise FileExistsError("Do not overwrite the original atlas")
    freq = count.restore(pin)
    keys, pixels = picture_set(freq)
    atlas, weights, ids, inverse = quotient(keys, pixels, freq[keys])
    assert len(atlas) <= MAXIMUM and weights.sum() == freq.sum()
    groups = (len(atlas) - DIRECT + 255) // 256
    book = np.full(len(freq), -1, dtype=np.int32)
    book[keys] = ids
    assert np.all(book[freq > 0] >= 0)
    # A separate file permits auditing coverage without introducing label
    # metadata into the actual generation path.
    arrays = dict(labels=book, counts=weights, unambiguous=inverse)
    save_file(arrays, TABLE)
    with ATLAS.open("xb") as f:
        f.write(atlas.tobytes())
    cost = receipt(root, t)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    metric = dict(
        code=sha(CODE),
        source=pin,
        protocol=count.PROTOCOL,
        teacher=sha(TABLE),
        atlas=sha(ATLAS),
        exposure=int(weights.sum()),
        size=int(atlas.nbytes),
        shapes=len(atlas),
        labels=len(keys),
        direct=DIRECT,
        singletons=int((inverse != -1).sum()),
        collisions=int((inverse < 0).sum()),
        ambiguous_exposures=int(weights[inverse < 0].sum()),
        frequent_exposures=int(weights[:DIRECT].sum()),
        unused_physical=int((weights == 0).sum()),
        extra=len(keys) - 34840,
        groups=groups,
        last_group=len(atlas) - DIRECT - (groups - 1) * 256,
        cost=cost,
    )
    write(RECEIPT, metric)
    print(sha(RECEIPT), metric, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
