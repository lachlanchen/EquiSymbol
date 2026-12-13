"""Reconstruct the teacher sampling input, supervised spans, visual features and paired batches."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from time import perf_counter
import sys
import random
import json
import gzip
import re
import torch
import numpy as np
from tokenizers import Tokenizer
from safetensors.torch import load_file
from radial.stream_raster import Tiles
from radial.stream_visual_slots import ROOT
from research.stream_teacher_frames import RAW, REPORT, ACCEPT, prompts, frames, STOPS
from research.stream_transfer_books import (
    DIR,
    ARMS,
    AUDIT,
    FIT,
    BASE,
    verify,
    Finder,
    SEED,
    EPOCHS,
    restrictions,
    PAIRS,
)
from research.stream_spot_data import BATCH, HAN
from research.stream_shelf import scan, SHELF
from research.stream_legend import read, sha, write
from research.check_stream_spot_data import count_spans
from research.stream_history_pairs import h
from research.emit_stream_inline import cpu, receipt


def teacher():
    with gzip.open(RAW, "rt", encoding="utf8") as f:
        raw = [json.loads(v) for v in f]
    rec = read(REPORT)
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    mapping = {k: tok.encode(s, add_special_tokens=False).ids for k, s in prompts()}
    keys = set()
    for row in raw:
        idx = tuple(row["index"])
        assert idx not in keys and idx[-1] in range(16)
        keys.add(idx)
        assert mapping[idx[:-1]] == row["prompt"]
        tokens = row["reply"]
        assert 0 < len(tokens) <= 96
        if row["stop"] is None:
            assert len(tokens) == 96
        else:
            assert tokens[-1] == row["stop"] and row["stop"] in STOPS
            tokens = tokens[:-1]
        assert not set(tokens).intersection(STOPS)
        assert tok.decode(tokens, skip_special_tokens=False) == row["text"]
    assert len(keys) == rec["count"] == 12288
    selected, stats, cells = frames(raw)
    assert stats == rec["counts"] and rec["per_cell"] == cells and selected == read(ACCEPT)
    return selected


def roster(ban, absent):
    out = {"fit": [], "dev": []}
    for name, p in scan(SHELF / "fit.db"):
        if not (p.head and p.head.isprintable() and len(p.head) <= 96):
            continue
        if p.group in ban or h(name) in absent:
            continue
        dev = int(h("illustrated-calibration-v1/" + p.group)[:8], 16) % 20 == 0
        out["dev" if dev else "fit"].append((p.head, p.group))
    return out


def bare(q, zh):
    for x in ("ZUNPI", "RELVI"):
        if x not in q:
            continue
        a, b = q.split(x)
        c, d = a.rstrip(), b.lstrip()
        if (
            c
            and d
            and c[-1] + d[0]
            in ('""', "''", "“”", "‘’", "「」", "『』", "《》", "()", "（）", "【】", "[]", "〈〉", "**")
        ):
            a, b = c[:-1], d[1:]
        q = (a.rstrip() if zh else a) + x + (b.lstrip() if zh else b)
    return q


def validate_item(pos, k, source, title, q, n):
    pairs, entries, frames, counters = source
    x, y, slot, remove = map(int, pairs[pos])
    assert n == len(q) and 0 <= x < len(entries) and 0 <= slot < len(frames) and remove in (0, 1)
    frame = frames[slot]
    a, ga = entries[x]
    z, task = frame["index"][:2]
    assert a == title and z == pos % 2
    if task >= 4:
        assert 0 <= y < len(entries)
        b, gb = entries[y]
        assert ga != gb and b in q and a != b
        w = (a, b) if task == 4 else (b, a)
    else:
        assert y == -1
        w = (a,)
    if k == "student":
        s = frame["frame"]
        if remove:
            s = bare(s, z)
        parts = re.split("ZUNPI|RELVI", s)
        assert len(parts) == 1 + len(w)
        assert q == parts[0] + "".join(a + b for a, b in zip(w, parts[1:], strict=True))
        if task == 0 or task >= 4 and (pos // 2) % 2 == 1:
            assert all(len(v) == 1 and HAN.fullmatch(v) for v in w)
        if task == 1 or task >= 4 and (pos // 2) % 2 == 0:
            assert all(v.isascii() and v.isalpha() for v in w)
        counters[z, task] += 1


def pixels():
    with np.load(DIR / "palette.npz") as archive:
        characters = list(map(chr, archive["chars"]))
        images = archive["ink"]
    assert len(set(characters)) == len(characters)
    grid = Tiles.load()
    whole = sha256(b"folio/1")
    tile = np.full((32, 32, 4), 255, dtype="u1")
    for ch, v in zip(characters, images, strict=True):
        channel = grid.tile(ch)
        tile[:, :, :3] = channel[:, :, None]
        # Sum 2x2 boxes using a second implementation of the ink distribution.
        y = (255 - channel.astype("f8")).reshape(16, 2, 16, 2).sum(axis=(1, 3)) / 1020.0
        assert np.array_equal(v, y.ravel().astype("f4"))
        whole.update(sha256(b"\x20\x00\x00\x00" * 2 + tile.tobytes()).digest())
    return characters, whole.hexdigest()


def batch_order(label, lengths, epoch):
    width = ((lengths.astype(np.int64) + 15) // 16) * 16
    rng = random.Random(SEED + epoch)
    schedule = []
    for n in np.unique(width):
        group = np.where(width == n)[0].tolist()
        if label == "fit":
            rng.shuffle(group)
        for i in range(0, len(group), BATCH):
            schedule.append((int(n), group[i : i + BATCH]))
    if label == "fit":
        rng.shuffle(schedule)
    with np.load(DIR / f"{label}{epoch}.npz") as a:
        indices, plan = a["order"], a["shape"]
    offset = 0
    for (n, items), row in zip(schedule, plan.tolist(), strict=True):
        assert row == [n, offset, len(items)] and indices[offset : offset + len(items)].tolist() == items
        offset += len(items)
    assert offset == len(lengths) == len(indices)
    return dict(steps=len(schedule), rows=offset, padded=sum(n * len(k) for n, k in schedule))


def audit(k, letters, held, summary, source=None):
    with np.load(DIR / f"{k}.npz") as a:
        pixels, entries, labels = a["cells"], a["row"], a["valid"]
    assert pixels.min() >= 0 and pixels.max() < len(letters)
    offset = label = 0
    vocabulary = set()
    titles = sha256()
    for start in range(0, len(entries), 8192):
        for pos, (at, n, question, i, n_spans) in enumerate(
            entries[start : start + 8192].tolist(), start
        ):
            assert at == offset and i == label and n_spans > 0 and 0 < question <= n <= 256
            s = "".join(letters[j] for j in pixels[at : at + n].tolist())
            assert h(s[:question]) not in held
            addresses = labels[i : i + n_spans].tolist()
            b, e = addresses[0]
            title = s[b : e + 1]
            assert 0 < len(title) <= 96 and addresses == count_spans(s[:question], s[question:], title)
            if source:
                validate_item(pos, k, source, title, s, question)
            titles.update(title.encode() + b"\0")
            vocabulary.add(title)
            offset += n
            label += n_spans
    assert (
        offset == len(pixels) == summary["cells"]
        and label == len(labels)
        and len(entries) == summary["questions"]
    )

    return (
        vocabulary,
        entries[:, 1].copy(),
        dict(rows=len(entries), spans=len(labels), titles=titles.hexdigest(), distinct=len(vocabulary)),
    )


def main(pin):
    t = perf_counter()
    root = cpu()
    assert not AUDIT.exists() and not FIT.exists()
    record = verify(pin)
    common = read(BASE)
    torch.manual_seed(SEED)
    net = Finder()
    tensors = load_file(str(DIR / "initial.safetensors"))
    assert len(tensors) == len(net.state_dict())
    for k, m in net.state_dict().items():
        assert torch.equal(m, tensors[k])
    samples = teacher()
    letters, render = pixels()
    assert render == record["palette"]["pixels"]
    blocked, held, absent = restrictions()
    lists = roster(blocked, absent)
    assert not set(v for _, v in lists["fit"]) & set(v for _, v in lists["dev"])
    pairs = np.load(DIR / "pairs.npy", allow_pickle=False)
    assert pairs.shape == (PAIRS, 4)
    counters = Counter()
    vocabulary = {}
    widths = {}
    stats = {}
    for k in ("fit", "dev", *ARMS):
        common_row = k in ("fit", "dev")
        view = common["splits"][k] if common_row else record["extra"][k]
        bound = None if common_row else (pairs, lists["fit"], samples, counters)
        words, width, summary = audit(k, letters, held, view, bound)
        if common_row:
            assert words == {w for w, g in lists[k]}
            assert len(set(g for w, g in lists[k])) == view["families"]
        else:
            assert words <= vocabulary["fit"] and record["training"]["titles"] == summary["titles"]
        vocabulary[k] = words
        widths[k] = width
        stats[k] = summary
        print(k, summary, flush=True)
    assert not vocabulary["fit"] & vocabulary["dev"] and vocabulary["student"] == vocabulary["matched"]
    assert counters == {(z, k): n * 32768 for k, n in enumerate((5, 3, 2, 2, 2, 2)) for z in (0, 1)}
    widths["fit"] = np.concatenate([widths["fit"], np.maximum(widths["student"], widths["matched"])])
    checked = {}
    for tag in ("fit", "dev"):
        checked[tag] = [batch_order(tag, widths[tag], i) for i in range(EPOCHS if tag == "fit" else 1)]
    assert checked == record["scheduled"]
    assert verify(pin) == record
    write(
        AUDIT,
        dict(
            inputs=pin,
            program=sha(__file__),
            banks=stats,
            paired=len(pairs),
            rendered=render,
            teacher_frames=len(samples),
            scheduled=checked,
            resources=receipt(root, t),
        ),
    )
    print("verified", sha(AUDIT))


if __name__ == "__main__":
    main(sys.argv[1])
