"""Materialize both streams together. No development or test examples are used as training rows."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import sys
import re

import numpy as np
import orjson

from radial.stream_dialogue_page import article, printed
from radial.stream_foreign_words import bind, FIRST
from radial.stream_partner import CLOSE
from radial.stream_local_words import Line, Message
from radial.stream_shelf import normalized
from research import stream_dialogue_panel as panel, stream_foreign_material as m
from research.stream_dialogue_panel import (
    edition,
    protect,
    OUT,
    LOCAL,
    cpu,
    receipt,
    reader,
    h,
    read,
    write,
    sha,
    views,
    normalize,
    luminance,
    portfolio,
)
from research.train_stream_foreign import Collection, TRAINING, frame

PANEL = "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0"
REG = "c9540a80d9653bf2744caa1a5c134abdc5714671592816c362e60666a72e67ce"
EDITION = "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8"
TASKS = (*edition.TASKS[1:], *m.TASKS)
SOURCE = OUT / "training.json"
MEM = LOCAL / "training"
ARMS = m.ARMS
INDEX = m.INDEX
SEED = 842012
FILES = [
    OUT / "training.md",
    panel.REPORT,
    edition.CORPUS,
    m.ROSTER,
    "radial/stream_dialogue_page.py",
    "radial/stream_foreign_words.py",
    "radial/stream_local_words.py",
    "research/stream_dialogue_data.py",
    "research/train_stream_foreign.py",
    "research/stream_dialogue_panel.py",
]


def bindings():
    if (
        not __debug__
        or sha(FILES[0]) != REG
        or sha(panel.REPORT) != PANEL
        or sha(edition.CORPUS) != EDITION
        or sha(m.ROSTER) != TRAINING
    ):
        raise ValueError("Observation plan changed")
    return {str(f): sha(f) for f in FILES}


def authenticated(pin):
    if not pin or sha(SOURCE) != pin:
        raise ValueError("Need training receipt")
    meta = read(SOURCE)
    if meta["bindings"] != bindings() or not all(sha(MEM / k) == s for k, s in meta["assets"].items()):
        raise ValueError("Training material changed")
    return meta


def serial(widths):
    """Order and update boundaries, with one shorter update if required."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    ranks = rng.permutation(len(widths))
    groups = []
    for block in range(0, len(ranks), 4096):
        indices = ranks[block : block + 4096]
        indices = indices[np.argsort(widths[indices], kind="stable")]
        groups.extend(indices[i : i + 32] for i in range(0, len(indices), 32))
    return [groups[i] for i in rng.permutation(len(groups))]


def sizing(rows):
    sizes = np.stack(
        [rows[arm + "_question"].astype(np.int32) + rows[arm + "_answer"] - 1 for arm in ARMS]
    )
    return sizes, sizes.max(0), np.maximum(*(rows[k + "_answer"] for k in ARMS))


class Builder:
    def __init__(self, folder, stack, planes):
        self.folder = folder
        self.writers = {k: stack.enter_context((folder / k).open("wb")) for k in ARMS}
        self.blocked = planes
        self.pictures = []
        self.table = {}
        self.ink = []
        self.rows = []
        self.lost = Counter()
        self.marks = Counter()
        self.origins = Counter()
        self.books = Counter()
        self.visual = Counter()

    def add(self, j, task, zh, records, cells):
        a, b = records
        n = len(cells)
        assert a.objects == b.objects and len(a.objects) == n == len(set(a.objects))
        assert 1 <= n <= 128 and len(set(k for k, v in cells)) == n
        if max(a.length, b.length) > 1024 or max(len(a.target), len(b.target)) > 320:
            self.lost["outside_common_lengths"] += 1
            return False
        if any(h(v.tobytes()) in self.blocked for _, v in cells):
            self.lost["protected_ink"] += 1
            return False
        addresses = []
        for key, plane in cells:
            slot = self.table.setdefault(key, len(self.ink))
            if slot == len(self.ink):
                assert plane.dtype == np.uint8 and plane.shape == (48, 48)
                self.ink.append(plane)
            else:
                assert np.array_equal(plane, self.ink[slot])
            addresses.append(slot)
        visible = tuple(k for k in a.prompt if k >= FIRST)
        assert visible == tuple(k for k in b.prompt if k >= FIRST)
        assert tuple(dict.fromkeys(visible)) == tuple(range(FIRST, FIRST + n)) and len(visible) <= 128
        assert a.target[-1] == b.target[-1] == CLOSE and max(b.target) < FIRST
        assert all(k < FIRST or k in visible for k in a.target)
        fields = [j, TASKS.index(task), int(zh), len(self.pictures), n, len(visible)]
        self.pictures.extend(addresses)
        for name, item in zip(ARMS, records, strict=True):
            fp = self.writers[name]
            fields.extend((fp.tell() // 4, len(item.prompt), len(item.target)))
            fp.write(np.asarray(item.prompt + item.target, dtype="<u4").tobytes())
        self.rows.append(tuple(fields))
        self.visual[task] += sum(k >= FIRST for k in a.target)
        return True

    def finish(self):
        root = self.folder
        rows = np.array(self.rows, dtype=INDEX)
        np.save(root / "index.npy", rows)
        np.asarray(self.pictures, "<u4").tofile(root / "objects")
        np.save(root / "ink.npy", np.stack(self.ink))
        write(root / "keys.json", list(self.table))
        sizes, width, cost = sizing(rows)
        ids = serial(width)
        order = np.concatenate(ids)
        assert np.array_equal(np.sort(order), np.arange(len(rows)))
        assert len(set(self.pictures)) == len(self.table)
        return dict(
            tasks={t: int((rows["task"] == j).sum()) for j, t in enumerate(TASKS)},
            pictures=dict(self.visual),
            requests=len(rows),
            max_length=int(width.max()),
            max_target=int(cost.max()),
            distinct_ink=len(self.table),
            title_and_illustration_counts=self.marks,
            sources=self.books,
            answers=self.origins,
            dropped=self.lost,
            position_counts={
                k: dict(positions=int(sizes[j].sum()), supervised=int(rows[k + "_answer"].sum()))
                for j, k in enumerate(ARMS)
            },
            schedule=dict(
                seed=SEED, updates=len(ids), order=frame(order), boundaries=frame(list(map(len, ids)))
            ),
        )


def prepare(folder):
    edition.confirm(EDITION)
    m.authenticate(TRAINING)
    forbid, planes, heads = panel.exclude(PANEL)
    prev, old, missing = protect.excluded()
    old.update(x["sha"] for x in panel.inputs(PANEL))
    native, partner = m.lexicons()
    lookup = lru_cache(maxsize=65536)(partner.alphabet.encode)
    with ExitStack() as stack:
        b = Builder(folder, stack, planes)
        shelf = stack.enter_context(reader())
        source = np.load(edition.DIR / "fit.ink.npy", mmap_mode="r", allow_pickle=False)
        checked = set()
        families = set()
        titles = set()

        @lru_cache(maxsize=256)
        def open_page(title):
            page = shelf.lookup(title)
            assert page.head == title
            return page, {p["stage"]: p for p in portfolio(page)}

        @lru_cache(maxsize=32)
        def title_cell(title):
            g = printed(title, native.alphabet.spelling)
            return g.digest, normalize(luminance(g))

        for j, line in enumerate(panel.PRIOR.open("rb")):
            x = orjson.loads(line)
            c, g = x["head"], x["group"]
            if g in forbid or c in heads:
                b.lost["reserved_articles"] += 1
                continue
            if g in prev or h(c) in missing or h(normalized(c)) in missing or h(x["question"]) in old:
                b.lost["earlier_or_shared_question"] += 1
                continue
            p, items = open_page(c)
            assert g == p.group and x["page"] == h(p.text())
            drawing = [items[k] for k in x["order"]]
            cells = []
            for item, (index, digest, original) in zip(drawing, x["images"], strict=True):
                v = source[index]
                if index not in checked:
                    (ink,) = views(shelf, [item])
                    assert ink.digest == digest and h(shelf.picture(item)) == original
                    assert np.array_equal(normalize(luminance(ink)), v)
                    checked.add(index)
                cells.append((digest, v))
            if not drawing:
                assert not items
                cells.append(title_cell(c))
            msg = Message(Line((x["question"],)), article(p, drawing), Line(tuple(x["accepted"])))
            try:
                records = [bind(lookup, msg, handles=k == "handles") for k in ARMS]
            except ValueError as e:
                if str(e) != "local word context exceeded":
                    raise
                b.lost["outside_common_lengths"] += 1
                continue
            assert records[0].objects == tuple(range(len(cells)))
            if b.add(j, x["kind"], bool(re.search(r"[一-鿿]{2}", x["question"])), records, cells):
                families.add(g)
                titles.add(c)
                b.marks["illustrated" if drawing else "printed"] += 1
                b.books.update({s["source"] for s in p.sections})
                b.origins.update(p.sections[i - 1]["source"] for _, i in x["fields"])
            if j % 8192 == 0:
                print("book", j, len(b.rows), flush=True)
        assert j + 1 == 93450 and not families.intersection(forbid | prev)
        mixed = Collection("fit")
        obj = np.load(m.DIRECTORY / "ink.npy", mmap_mode="r", allow_pickle=False)
        info = [orjson.loads(line) for line in (m.DIRECTORY / "originals.jsonl").open("rb")]
        refs = {
            index: orjson.loads(line)[1]
            for index, line in enumerate((m.DIRECTORY / "fit.jsonl").open("rb"))
            if line.startswith(b'["chart-')
        }

        @lru_cache(maxsize=65536)
        def blocked(c):
            p = shelf.lookup(c)
            return c in heads or h(c) in missing or (p is not None and p.group in (forbid | prev))

        for j, r in enumerate(mixed.rows):
            task = m.TASKS[int(r["task"])]
            index = int(r["row"])
            if task == "stages" and blocked(refs[index]):
                b.lost["protected_chart"] += 1
                continue
            records = [mixed.record(j, k) for k in ARMS]
            cells = [(info[i][-1], obj[i]) for i in records[0].objects]
            assert all(info[i][0] == "fit" for i in records[0].objects)
            b.add(index, task, r["zh"], records, cells)
        report = b.finish()
        assert sum(b.lost.values()) + report["requests"] == 93450 + len(mixed.rows)
        return dict(
            **report,
            families=len(families),
            titles=len(titles),
            verified_historical_sources=len(checked),
            exclusion=dict(images=len(planes), titles=len(heads), families=len(forbid)),
        )


def main(pin, protocol):
    start = perf_counter()
    cg = cpu()
    assert pin == PANEL and protocol == REG and not MEM.exists() and not SOURCE.exists()
    pins = bindings()
    with TemporaryDirectory(dir=LOCAL) as tmp:
        path = Path(tmp)
        meta = prepare(path)
        assert pins == bindings()
        assets = {p.name: sha(p) for p in path.iterdir()}
        path.rename(MEM)
    write(SOURCE, dict(**meta, bindings=pins, assets=assets, cost=receipt(cg, start)))
    print("admitted", meta["requests"], meta["schedule"], sha(SOURCE), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
