"""One blind pass on all three query banks after the four classifiers close."""

from __future__ import annotations
import os
import time
import sys
from collections import defaultdict
import numpy as np
import torch
from radial.glyph_sign import outline, PRINT
from radial.stream_sign_index import PictureIndex, BlockHead, READINGS, load_eye, unit, ranking
from research import (
    stream_oracle_fit as work,
    stream_oracle_release as panel,
    compile_stream_oracle as compiler,
)
from research.stream_legend import sha


def physical(images, device):
    packed = np.vstack([np.frombuffer(outline(a), np.uint8) for a in images])
    return torch.as_tensor(np.unpackbits(packed, axis=1), device=device, dtype=torch.float32)


def dice(x, y, sizes):
    # All cells are binary. Their intersections are exact in float32.
    intersection = (x @ y.T).long().cpu().numpy()
    a = x.sum(-1).long().cpu().numpy()
    b = y.sum(-1).long().cpu().numpy()
    raw = (2 * intersection) / np.maximum(1, a[:, None] + b)
    starts = np.cumsum(np.r_[0, sizes[:-1]])
    best = np.maximum.reduceat(raw, starts, axis=1)
    ids, v, _ = ranking(best)
    start = starts[ids[:, 0]]
    delta = np.arange(sizes.max())[None, :]
    scores = np.take_along_axis(raw, (start[:, None] + delta).clip(max=raw.shape[1] - 1), axis=1)
    scores[delta >= sizes[ids[:, 0], None]] = -1
    return ids, v, start + scores.argmax(1)


def add(d, mode, rank, value, p=None, history=None):
    d[mode + "_rank"].append(rank.astype(np.int32))
    d[mode + "_cosines"].append(value)
    if p is not None:
        d[mode + "_confidence"].append(p * history)


def send(d, mode, which, support, a):
    d[mode + "_support"].append(support.astype(np.int32))
    d[mode + "_sha256"].append(a["source"][which[support]])


def baseline(ref, inputs, a, device):
    result = defaultdict(list)
    y = physical(ref, device)
    supports = {k: (y[idx], idx, count) for k, (idx, count) in panel.reserve(a).items()}
    for s in panel.chunks(len(inputs), 256):
        x = physical(inputs[s], device)
        for k, (w, which, count) in supports.items():
            ids, v, j = dice(x, w, count)
            add(result, k, ids, v)
            send(result, k, which, j, a)
    return {k: np.concatenate(v) for k, v in result.items()}


def optical(eye, tiles):
    z = []
    h = []
    for sl in panel.chunks(len(tiles), 512):
        direction, k = eye.see(np.array(tiles[sl], copy=True))
        z.append(direction.cpu().numpy())
        h.append(k.double().softmax(-1)[:, :PRINT].sum(1).clamp(0, 1).cpu().numpy())
    keys = np.concatenate(z)
    if not np.isfinite(keys).all() or np.any(np.abs(np.linalg.norm(keys, axis=-1) - 1) > 2e-5):
        raise ValueError("unexpected feature")
    return keys, np.concatenate(h)


def assemble(z, a):
    return {k: (PictureIndex(z[i], n), i) for k, (i, n) in panel.reserve(a).items()}


def response(keys, confidence, galleries, a, names, compressed):
    result = defaultdict(list)
    dense = unit(names)
    difference = np.linalg.norm(compressed.dense() - dense, axis=1)
    for sl in panel.chunks(len(keys), 192):
        x = keys[sl]
        h = confidence[sl]
        for mode, (lookup, which) in galleries.items():
            ids, cos, p, idx = lookup.search(x)
            add(result, mode, ids, cos, p, h)
            send(result, mode, which, idx, a)
        # Compute each contraction in fixed order, including physically identical queries.
        original = np.einsum("ik,jk->ij", unit(x), dense, optimize=False)
        add(result, "literal", *ranking(original), h)
        short = compressed.scores(x)
        ids, v, p = ranking(short)
        add(result, "short", ids, v, p, h)
        upper = short + difference[None, :]
        upper[np.arange(len(x)), ids[:, 0]] = -np.inf
        gap = v[:, 0] - difference[ids[:, 0]] - upper.max(axis=1)
        safe = gap > 1e-9
        error = float(np.max(np.abs(original - short) - difference[None, :]))
        if error > 1e-9 or (ids[safe, 0] != result["literal_rank"][-1][safe, 0]).any():
            raise ArithmeticError("bad compressed-direction bound")
        result["certificate_margin"].append(gap)
    return {k: np.concatenate(v) for k, v in result.items()} | dict(
        directions=keys, historical=confidence
    )


def main(owner, pin, source):
    if source != panel.SOURCE or panel.FREEZE.exists():
        raise ValueError("wrong panel or already frozen")
    start = time.perf_counter()
    cg = work.setup()
    meta = panel.authenticate()
    record = compiler.verify(pin)
    fits = compiler.study.matched(record["inputs"])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    stored = {}

    def save(name, arrays):
        dest = work.LOCAL / name
        tmp = dest.with_suffix(".writing")
        with tmp.open("wb") as out:
            np.savez(out, **arrays)
        with np.load(tmp, allow_pickle=False) as old:
            if not all(np.array_equal(old[k], v) for k, v in arrays.items()):
                raise ValueError("output check failed")
        os.replace(tmp, dest)
        stored[name] = sha(dest)

    a = panel.anchors()
    save("anchors.npz", a)
    ref = panel.assets(meta, "train")[a["train"]]
    mats = {part: panel.assets(meta, part) for part in panel.SPLITS}
    trainmap, _ = compiler.mapping()
    schedule = {}
    for arm in ("dice", *panel.TAGS):
        setup = time.perf_counter()
        if arm != "dice":
            f, w, t = work.files(arm)
            eye = load_eye(w, fits[arm]["weights"], device=owner.device)
            support_keys, support_k = optical(eye, ref)
            gallery = assemble(support_keys, a)
            names = compiler.directions(arm, trainmap)
            coded = BlockHead.load(compiler.path(arm), record["reports"][arm]["sha256"])
            if len(names) != READINGS:
                raise ValueError("wrong name roster")
        schedule[arm] = {"load_and_enroll": time.perf_counter() - setup}
        for part, images in mats.items():
            begin = time.perf_counter()
            if arm == "dice":
                arrays = baseline(ref, images, a, owner.device)
            else:
                keys, hist = optical(eye, images)
                arrays = response(keys, hist, gallery, a, names, coded)
                if part == "val":
                    arrays["support_features"] = support_keys
            torch.cuda.synchronize()
            end = time.perf_counter()
            save(panel.bookname(part, arm), arrays)
            schedule[arm][part] = dict(total=end - begin, seconds_archive=time.perf_counter() - end)
            print(arm, part, len(images), round(end - begin, 3), flush=True)
        if arm != "dice":
            del eye, gallery, names, coded
    work.publish(
        panel.FREEZE,
        dict(
            source=source,
            review=panel.SOURCE_AUDIT,
            codes=pin,
            arms=record["inputs"],
            population={k: len(v) for k, v in mats.items()},
            pictures=len(ref),
            categories=len(a["sizes"]),
            bindings={k: sha(k) for k in panel.IMPLEMENTATION},
            files=stored,
            schedule=schedule,
            seconds=time.perf_counter() - start,
            **work.measures(owner, cg),
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("signed code tables and source panel")
    with work.single() as owner:
        main(owner, *sys.argv[1:])
