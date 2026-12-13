"""Audit retained passages and every target multiset before optimization.

Rebuild rectangle equalities without using the training materializer's indexing.
Use an additional check on the actual aligned byte streams on a fixed sample.
"""

from __future__ import annotations
from collections import Counter
from time import perf_counter
from hashlib import sha256
from functools import lru_cache
import sys
import numpy as np

from radial.stream_codec import PICTURE, START, USER, END, READ, GLYPH
from radial.stream_folio import Folio
from research import prepare_stream_visual_selection as data
from research.stream_legend import sha, write, read
from research.emit_stream_inline import cpu, receipt

OUT = data.panel.OUT / "training-replay.json"
SCRIPT = "research/verify_stream_visual_selection.py"


def manifest(pin, proof):
    if not proof or sha(OUT) != proof:
        raise ValueError("Training replay required")
    x = read(OUT)
    assert x["ram"]["seconds"] >= 0 and x["source"] == pin and x["verifier"] == sha(SCRIPT)
    m = data.authenticate(pin)
    assert x["order"] == m["order"] and x["ram"]["swap_bytes"] == m["usage"]["swap_bytes"] == 0
    return m


def samples(codec, joint, visible, q, p, w):
    """Use physical recovery and raw byte-length intervals, without project()."""
    words = [START]

    def visit(cells, flag):
        words.append(flag)
        indices = []
        runs = []

        def commit():
            if not runs:
                return
            text = "".join(runs)
            tokens = codec.encode(text)
            base = len(words)
            ends = np.cumsum([len(codec.vocabulary[w]) for w in tokens])
            chars = np.cumsum([len(c.encode()) for c in text])
            mapping = np.searchsorted(ends, chars)
            left = np.searchsorted(chars, np.r_[0, ends[:-1]], side="right")
            right = np.searchsorted(chars, ends, side="left")
            indices.extend(
                (base + i, int(min(b - left[i], 255) + min(right[i] - b, 255) * 256))
                for b, i in enumerate(mapping.tolist())
            )
            words.extend(tokens)
            runs.clear()

        ans = joint.transfer(Folio(tuple(cells)))[0].cells
        for glyph in ans.cells:
            if glyph.text is None:
                commit()
                indices.append((len(words), 0))
                words.append(GLYPH)
            else:
                runs.append(glyph.text)
        commit()
        words.append(END)
        return indices

    n = len(q)
    a = visit(visible[n:], PICTURE) if p else []
    b = visit(visible[:n], USER)
    if not p:
        words.append(READ)
    assert w.tolist() == words
    return np.asarray(b + a)


def replay(pin):
    tic = perf_counter()
    cg = cpu()
    if OUT.exists():
        raise FileExistsError("Refuse to replace the replay")
    m = data.authenticate(pin)
    d = data.Data()
    plan = d.plan()
    assert plan == m["order"]
    codec, joint = data.prior.language()
    font = data.marks.Face("teach")
    marked = {}
    bank = {}
    reserved = data.held_words()

    @lru_cache(maxsize=65536)
    def glyph(c, anon):
        g = font.cell(c) if anon else joint.alphabet.spelling.cell(c)
        # Use alpha compositing then 2x2 integer boxes for the model image.
        im = np.asarray(g.visual(32).convert("L")).astype(int)
        ink = 1020 - (im[::2, ::2] + im[::2, 1::2] + im[1::2, ::2] + im[1::2, 1::2])
        assert joint.known(g) == (None if anon else c)
        return g, ink.ravel()

    def compare(c, anon, slot):
        key = (c, anon)
        if key not in marked:
            g, ink = glyph(c, anon)
            rid = g.width, g.height, g.rgba
            assert d.table[slot, 0] == int(not anon)
            assert np.array_equal(ink, d.table[slot, 1:])
            assert g.digest not in bank or bank[g.digest] == (slot, rid)
            bank[g.digest] = (slot, rid)
            marked[key] = slot
        return marked[key]

    episodes = Counter()
    views = Counter()
    sample = Counter()
    facts = Counter()
    codes = Counter()
    physical = Counter()
    head = 0
    cells = words = targets = 0
    for task, file, row, q, p, a in data.entries(codec):
        if head == len(d.idx):
            break
        event = d.idx[head]
        if (file, row) != (int(event["source"]), int(event["row"])):
            continue
        assert task == data.NAMES[event["task"]]
        assert q and a and a in (p or q) and len(a) <= 96 and norm_ok(q, p, reserved)
        facts[task] += 1
        account = task == "title"
        plan_turns = (
            (int(data.marks.digest(f"visual-selection/train/{task}/{file}/{row}/pick")[:12], 16) % 5,)
            if account
            else range(4)
        )
        for turn in plan_turns:
            event = d.idx[head]
            start, off, target, j, n, nw, num = map(
                int,
                (
                    event["cells"],
                    event["tokens"],
                    event["targets"],
                    event["source"],
                    event["n"],
                    event["m"],
                    event["count"],
                ),
            )
            assert (start, off, target) == (cells, words, targets)
            assert (event["row"], j, int(event["turn"])) == (row, file, turn)
            assert data.NAMES[event["task"]] == task and event["q"] == len(q)
            assert n == len(q) + len(p) <= 960 and 0 < nw <= 1024 and num > 0
            w = d.words[off : off + nw]
            vis = d.frames[start : start + n]
            assert vis[:, 1].max() < nw
            seq = q + p
            view = ("typed", "mixed", "print", "mixed", "typed")[turn]
            assert view == data.VIEWS[int(event["view"])]
            mask = {}
            for c in set(seq):
                h = sha256(
                    f"visual-selection/mixed/visual-selection/train/{task}/{file}/{row}/{turn}/{c}".encode()
                ).digest()
                mask[c] = view == "print" or (
                    view == "mixed" and not c.isspace() and int.from_bytes(h[:6], "big") % 3 == 0
                )
            slots = vis[:, 0].tolist()
            char_id = {}
            for c, slot in zip(seq, slots, strict=True):
                if c not in char_id:
                    char_id[c] = compare(c, mask[c], slot)
            assert slots == list(map(char_id.__getitem__, seq))
            symbol = {c: chr(i) for c, i in char_id.items()}
            text = "".join(map(symbol.__getitem__, seq))
            word = "".join(map(symbol.__getitem__, a))
            first = len(q) if p else 0
            pos = text.find(word, first)
            allowed = []
            while pos >= 0:
                allowed.append(pos * 96 + len(word) - 1)
                pos = text.find(word, pos + 1)
            assert d.gold[target : target + num].tolist() == allowed
            key = task + "_" + view
            if (
                sample[key] < 32
                or int(data.marks.digest(f"{task}/{file}/{row}/{turn}")[:8], 16) % 1501 == 0
            ):
                shape = [glyph(c, mask[c])[0] for c in seq]
                rebuilt = samples(codec, joint, shape, q, p, w)
                assert np.array_equal(vis[:, 1:], rebuilt)
                sample[key] += 1
            repeats = 1 if account else (2 if turn == 0 else 1) * (1 if task == "en" else 3)
            assert repeats == d.repeat[head]
            episodes.update(
                dict(
                    requests=repeats,
                    visible_cells=n * repeats,
                    language_pieces=nw * repeats,
                    answer_cells=len(a) * repeats,
                    with_multiple_addresses=int(num > 1) * repeats,
                )
            )
            views[key] += repeats
            physical[task] += n
            codes[task] += nw
            cells += n
            words += nw
            targets += num
            head += 1
            if head % 50000 == 0:
                print("checked", head, "cells", cells, "sample", sum(sample.values()), flush=True)
    v = m["training"]
    assert head == len(d.idx) and facts == v["records"] and views == v["presentations"]
    assert len({i for i, _ in bank.values()}) == len(bank)
    assert episodes == v["train"] and dict(cells=cells, tokens=words, targets=targets) == v["stored"]
    result = dict(
        source=pin,
        order=plan,
        records=head,
        counts=dict(facts),
        views=dict(views),
        cells=dict(physical),
        tokens=dict(codes),
        targets=targets,
        totals=dict(episodes),
        palette=len(bank),
        transcriptions=len(marked),
        sample=dict(sample),
        ram=receipt(cg, tic),
        verifier=sha(SCRIPT),
    )
    write(OUT, result)
    print("verified", sha(OUT), result)


def norm_ok(q, p, forbidden):
    return data.norm(q) not in forbidden and (not p or data.norm(p) not in forbidden)


if __name__ == "__main__":
    replay(*sys.argv[1:])
