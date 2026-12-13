"""Independently check source addresses and physical meaning of every training row."""

from __future__ import annotations

import base64
from collections import Counter
import gzip
import hashlib
import struct
import sys
from time import perf_counter
import cv2
import numpy as np
import orjson

from radial.stream_codec import START, PICTURE, END, USER, ASSISTANT, READ, V
from radial.stream_edition import CAPTIONS
from research import stream_excerpt_data as data
from research.emit_stream_inline import cpu, receipt
from research.stream_history_pairs import h
from research.stream_legend import sha, read, write
from research.stream_shelf import SHELF, reader, scan

OUT = data.source.OUT / "training-replay.json"
F = data.FOLDER


def image_checks(db, page, removed):
    """Go straight from the packed book raster to opaque RGBA and the optical plane."""
    from math import isqrt

    imgs = {}
    with db.tiles.open("rb") as records:
        for a in page.pictures:
            stage = a["stage"]
            if stage in imgs or stage not in CAPTIONS or a["c"] != page.head:
                continue
            records.seek(a["offset"])
            raw = records.read(a["size"])
            assert h(raw) == a["sha"]
            side = isqrt(8 * len(raw))
            gray = (1 - np.unpackbits(np.frombuffer(raw, np.uint8))).reshape(side, side) * 255
            rgba = np.full((side, side, 4), 255, dtype="u1")
            rgba[:, :, :3] = gray[:, :, None]
            addr = h(struct.pack("<II", side, side) + rgba.tobytes())
            ink = np.where(gray < 128, 255, 0).astype("u1")
            edges = np.r_[ink[0], ink[-1], ink[:, 0], ink[:, -1]]
            if np.count_nonzero(edges) > len(edges) / 2:
                ink = 255 - ink
            frame = np.zeros((48, 48), dtype="u1")
            if ink.any():
                x, y, u, v = cv2.boundingRect(ink)
                scale = 39 / max(u, v)
                width = max(round(u * scale), 1)
                height = max(round(v * scale), 1)
                x1 = (48 - width) // 2
                y1 = (48 - height) // 2
                frame[y1 : y1 + height, x1 : x1 + width] = cv2.resize(
                    ink[y : y + v, x : x + u],
                    (width, height),
                    interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA,
                )
            assert addr not in removed["raw"] and h(frame.tobytes()) not in removed["planes"]
            imgs[stage] = (addr, frame)
    return imgs


def unpack(row, words, lengths, vocab):
    prompt, expected, offset, objects = row
    assert offset + prompt + expected <= len(words)
    item = words[offset : offset + prompt + expected]
    assert prompt > 0 and expected > 0 and int(item[-1]) == END
    assert prompt + expected - 1 == lengths
    return (tokens(item[:prompt], vocab, objects), tokens(item[prompt:-1], vocab, objects))


def tokens(seq, vocab, objects):
    at = []
    run = bytearray()
    for id_ in seq.tolist():
        if id_ < len(vocab):
            run.extend(vocab[id_])
        else:
            if run:
                at.append(run.decode())
                run.clear()
            if id_ >= V:
                assert id_ < V + objects
            at.append(id_)
    if run:
        at.append(run.decode())
    return at


def joined(fields):
    buf = []
    for item in fields:
        if isinstance(item, int):
            assert item >= 0
            buf.append(V + item)
        elif item:
            if buf and isinstance(buf[-1], str):
                buf[-1] += item
            else:
                buf.append(item)
    return buf


def compare(meta):
    vocab = [base64.b64decode(b) for b in read(data.previous.CODEC)["bytes"]]
    removed = data.exclusions()
    c = data.Data()
    stamps = read(F / "pictures.json")
    pixels = np.load(F / "ink.npy", allow_pickle=False)
    used = set()
    idx = c.idx
    assert len(set(stamps)) == len(pixels) == len(stamps) == meta["images"]
    addresses = 0
    cursor = 0
    totals = Counter()
    hashes = hashlib.sha256()
    tasks = data.previous.TASKS
    with gzip.open(F / "links.jsonl.gz", "rb") as fp, reader() as db:
        rec = iter(orjson.loads(s) for s in fp)
        row = next(rec)
        k = -1
        for i, (_, page) in enumerate(scan(SHELF / "fit.db")):
            if row is None or row[0] != i:
                continue
            totals["pages"] += 1
            assert page.group not in removed["families"] and h(page.head) not in removed["heads"]
            p = page.text()
            sig = h(p)
            assert sig not in removed["records"]
            imgs = image_checks(db, page, removed) if page.pictures else {}
            while row and row[0] == i:
                _, tag, subject, q, lesson, task, z, order, parts, evidence = row
                assert tag == sig and h(q) not in removed["questions"]
                assert subject is None or subject == page.head
                assert len(set(order)) == len(order) and set(order) == set(imgs)
                start = [START]
                if subject:
                    start += [PICTURE, subject, END]
                lookup = (start + [USER, q, END, READ], [page.head])
                surface = [p]
                for b, stage in enumerate(order):
                    en, zh = CAPTIONS[stage]
                    surface.extend(("\n" + en + " / " + zh + " ", b))
                response = (
                    [START, PICTURE] + joined(surface) + [END, USER, q, END, ASSISTANT],
                    joined(parts),
                )
                written = "".join(f if isinstance(f, str) else "\ufffc" for f in parts)
                assert evidence or any(isinstance(x, int) for x in parts)
                for field, section, s in evidence:
                    r = page.sections[section - 1]
                    value = r["facts"][field]
                    assert field in r["facts"] and s in written and value.startswith(s)
                    if s != value:
                        assert field == "glyph origin" and s[-1] in ".!?。？！" and "…" not in s
                        totals["initial_passages"] += 1
                    if lesson == "verbatim":
                        assert len(evidence) == 1 and written == value
                    else:
                        assert f"{s} [{section}]" in written
                    totals["citations_or_values"] += 1
                for case, expected in enumerate((lookup, response)):
                    k += 1
                    index, prompt, reply, base, count, occ, t = (int(j) for j in idx[k])
                    assert (base, index) == (addresses, cursor)
                    assert prompt + (255 if case else 95) <= 1024 and reply <= (256 if case else 96)
                    assert occ == count == (len(order) if case else 0)
                    assert tasks[t] == (task if case else "title")
                    actual = unpack((prompt, reply, index, count), c.ids, int(c.lengths[k]), vocab)
                    assert actual == expected, ("sequence", k)
                    head = c.ids[index : index + prompt + reply]
                    hashes.update(head.tobytes())
                    if case:
                        for name, j in zip(order, c.bank[base : base + count], strict=True):
                            digest, plane = imgs[name]
                            assert stamps[j] == digest and np.array_equal(pixels[j], plane)
                            used.add(int(j))
                        totals["outputs"] += sum(isinstance(s, int) for s in parts)
                    cursor += prompt + reply
                    addresses += count
                row = next(rec, None)
                if (k + 1) % 200000 == 0:
                    print("frames", k + 1, flush=True)
        assert row is None and k + 1 == 2 * meta["requests"] == len(idx) and cursor == len(c.ids)
        assert totals["pages"] == meta["counts"]["pages"]["used"]
        assert totals["outputs"] == meta["counts"]["intermediate"]["n_images_out"]
        assert addresses == len(c.bank) == meta["counts"]["intermediate"]["n_images_in"]
    assert hashes.hexdigest() == meta["assets"]["tokens"] and len(used) == len(pixels)
    assert c.seal(1) == meta["order"]
    return dict(
        frames=k + 1,
        token_digest=hashes.hexdigest(),
        addresses=addresses,
        drawings=len(pixels),
        **totals,
    )


def run(pin):
    start = perf_counter()
    cg = cpu()
    assert not OUT.exists()
    x = data.checked(pin)
    tests = compare(x)
    assert sha(data.FILE) == pin and data.bindings() == x["bindings"]
    write(OUT, dict(data=pin, verifier=sha(__file__), checked=tests, cost=receipt(cg, start)))
    print("sealed", sha(OUT), tests, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
