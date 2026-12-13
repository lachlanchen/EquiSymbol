"""Create one fixed training corpus for two visual, single-line readers."""

from __future__ import annotations
from collections import Counter
from array import array
import hashlib
import time
import random
import torch
import numpy as np
from numba import njit
from safetensors.torch import save_file
from radial.stream_spot import ink
from radial.stream_quotation import LineReader, PAGE, QUESTION
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles
from radial.stream_shelf import normalized
from research.stream_quotation_panel import PUB, PRIVATE, SEAL, observed
from research.stream_entry_pairs import digest
from research.stream_shelf import SHELF, reader, scan, LABELS
from research.stream_spot_data import sources, partition, BLOCK
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt

SELECTION = "0b55b81327ac15ad4766f6c4fc876ecba1e909737b255759426448b3968d1b9b"
PROTOCOL = "4a3ce25f890d0463c931f87b484a599f1b691f48c99f0177c385a639af54e4f1"
PLAN = PUB / "training.md"
MATRIX = PRIVATE / "data"
SET = PUB / "data.json"
INIT = MATRIX / "initial.safetensors"
CHARSET = MATRIX / "shapes.npz"
STEPS = 3
SEED = 74021
BOUND = (
    "radial/stream_quotation.py",
    "radial/stream_spot.py",
    "research/stream_shelf.py",
    "radial/stream_shelf.py",
    "research/stream_quotation_panel.py",
    "research/stream_quotation_data.py",
    "research/stream_spot_data.py",
    "research/stream_illustrated_panel.py",
    "radial/stream_raster.py",
    "radial/stream_actions.py",
    "radial/stream_folio.py",
)


@njit
def profile(page, question, cut):
    # Treat the integer addresses only as an equality relation.
    n = len(page)
    m = len(question)
    out = np.zeros((n, 4), np.int16)
    old = np.zeros(m + 1, np.int16)
    for i in range(n):
        if page[i] != cut:
            out[i, 0] = 1 + (out[i - 1, 0] if i else 0)
        if page[n - 1 - i] != cut:
            out[n - 1 - i, 1] = 1 + (out[n - i, 1] if i else 0)
        for j in range(m - 1, -1, -1):
            if page[i] == question[j]:
                z = min(old[j] + 1, 32)
                old[j + 1] = z
                if z > out[i, 3]:
                    out[i, 3] = z
            else:
                old[j + 1] = 0
    old[:] = 0
    for i in range(n - 1, -1, -1):
        for j in range(m):
            if page[i] == question[j]:
                z = min(old[j + 1] + 1, 32)
                old[j] = z
                if z > out[i, 2]:
                    out[i, 2] = z
            else:
                old[j] = 0
    return out


BANK = (
    (
        "For {t}, retrieve {f} from {s}.",
        "From {s} quote {f} exactly for {t}.",
        "{s}, {t}. Please give {f}.",
        "What did {s} put under {f} for {t}?",
        "{t} in {s}. What is its {f}?",
        "Copy only the {f} for {t} as printed in {s}.",
        "Under the head {t} in {s}, return {f} alone.",
        "Read back the value called {f} in {s} for {t}.",
        "Quote the entry for {t}, section {s}, field {f}.",
        "Can you copy {s} on {t}? I just need {f}.",
    ),
    (
        "从{s}中抄出{t}的{f}。",
        "请查{t}，摘录{s}中的{f}。",
        "{t}的{f}是什么？按{s}中的原文回答。",
        "{s}里面，{t}标的{f}是怎么写的？",
        "把{t}在{s}里的{f}原样给我。",
        "{s}中{t}的{f}，只写原文。",
        "{t}，参考{s}。请填出{f}这一栏。",
        "找一下{t}，我要读{s}里{f}部分。",
        "我需要{t}的{f}，来自{s}。",
        "{f}这一项，{s}对{t}是怎么写的？",
    ),
)


def batches(d, epoch):
    # Close lengths keep the bulk of the update on active images.
    rng = np.random.default_rng(SEED + epoch)
    n = d[:, 1]
    sizes = (n + 63) // 64 * 64
    width = (d[:, 3] + 31) // 32 * 32
    strata = sizes * 512 + width
    out = []
    for k in sorted(set(strata)):
        h, w = divmod(k, 512)
        items = rng.permutation(np.flatnonzero(strata == k))
        count = min(128, 32768 // h)
        for i in range(0, len(items), count):
            out.append((h, w, items[i : i + count]))
    rng.shuffle(out)
    sequence = []
    tasks = []
    for h, w, g in out:
        tasks.append((len(sequence), len(g), h, w))
        sequence.extend(g)
    return np.asarray(sequence, dtype=np.int32), np.asarray(tasks, dtype=np.int32)


def palette(letters):
    s = Spellings(Tiles.load())
    shapes = []
    keys = []
    for i in range(0, len(letters), 1024):
        b = letters[i : i + 1024].encode()
        f = s.render(b)
        assert s.bytes(f) == b
        for g in f.cells:
            shapes.append(ink(g))
            keys.append(g.digest)
    assert len(set(keys)) == len(letters)
    np.savez(CHARSET, cells=np.array([ord(c) for c in letters], np.int32), visual=np.stack(shapes))
    return dict(
        size=len(letters),
        aliases=len(letters) - len(set(map(bytes, shapes))),
        line=keys[0],
        all=hashlib.sha256(bytes.fromhex("".join(keys))).hexdigest(),
    )


def configs():
    if sha(PLAN) != PROTOCOL or sha(SEAL) != SELECTION:
        raise ValueError("Earlier decisions changed")
    return dict(
        program={k: sha(k) for k in BOUND},
        plan=PROTOCOL,
        selection=SELECTION,
        shelf=sha(SHELF / "fit.db"),
        blocked=sha(BLOCK),
    )


def fields(doc, obs, rng):
    present = Counter((LABELS[s["source"]], k) for s in doc.sections for k in s["facts"])
    seen = set()
    good = []
    multiple = []
    values = iter(observed(doc))
    for sec in doc.sections:
        src = sec["source"]
        for name, v in sec["facts"].items():
            who, k, w, a, b = next(values)
            assert (sec["id"], name, v) == (who, k, w)
            pair = (LABELS[src], k)
            done = pair in seen
            seen.add(pair)
            if done or k in sec["abridged"] or not w.strip():
                obs["ineligible_field"] += 1
            else:
                (good if present[pair] == 1 else multiple).append((src, k, a, b))
    rng.shuffle(good)
    rng.shuffle(multiple)
    return good + multiple


class Sample:
    def __init__(self, tag):
        self.tag = tag
        self.groups = set()
        self.row = array("i")
        self.text = array("I")
        self.obs = Counter()
        self.source = Counter()
        self.lang = Counter()
        self.references = hashlib.sha256()

    def push(self, doc, code, rng, banned):
        text = doc.text()
        self.obs["offered"] += 1
        if len(text) > PAGE:
            self.obs["wide"] += 1
            return
        z = rng.randrange(2)
        kept = 0
        for src, k, a, b in fields(doc, self.obs, rng):
            title = rng.choice(
                (doc.head, doc.head, '"' + doc.head + '"', "「" + doc.head + "」", "“" + doc.head + "”")
            )
            question = rng.choice(BANK[z]).format(t=title, f=k, s=LABELS[src])
            if len(question) > QUESTION:
                self.obs["long_prompt"] += 1
                continue
            if digest(question) in banned:
                self.obs["blocked"] += 1
                continue
            assert 0 <= a < b <= len(text) and "\n" not in text[a:b]
            if not kept:
                start = len(self.text)
                self.text.extend(code.setdefault(c, len(code)) for c in text)
                self.groups.add(doc.group)
            self.row.extend((start, len(text), len(self.text), len(question), a, b - 1))
            self.text.extend(code.setdefault(c, len(code)) for c in question)
            self.source[src] += 1
            self.lang[("en", "zh")[z]] += 1
            self.references.update(bytes.fromhex(digest([doc.group, question, digest(text), a, b])))
            self.obs["page_cells"] += len(text)
            self.obs["answer_cells"] += b - a
            kept += 1
            z = 1 - z
            if kept == 2:
                break
        self.obs["kept" + str(kept)] += 1

    def dump(self):
        rows = np.frombuffer(self.row, np.int32).reshape(-1, 6)
        words = np.frombuffer(self.text, np.uint32)
        assert len(rows) == sum(self.lang.values())
        n = int(rows[:, 1].sum())
        print("profile", self.tag, len(rows), n, flush=True)
        file = MATRIX / (self.tag + ".npy")
        meta = np.lib.format.open_memmap(file, "w+", dtype=np.int16, shape=(n, 4))
        at = 0
        for i, (p, m, q, z, a, b) in enumerate(rows):
            value = profile(words[p : p + m], words[q : q + z], 0)
            assert value[a, 0] > 0 and value[a, 1] >= b - a + 1
            meta[at : at + m] = value
            at += m
        del meta
        offsets = np.cumsum(rows[:, 1], dtype=np.int64) - rows[:, 1]
        assert at == n < 2**31
        np.savez(
            MATRIX / (self.tag + ".npz"),
            rows=np.column_stack((rows, offsets)).astype(np.int32),
            cells=words,
        )
        counts = []
        for e in range(STEPS if self.tag == "fit" else 1):
            order, tasks = batches(rows, e)
            counts.append(len(tasks))
            np.savez(MATRIX / (self.tag + str(e) + ".npz"), order=order, tasks=tasks)
        return dict(
            counts=self.obs,
            sources=self.source,
            languages=self.lang,
            groups=len(self.groups),
            in_order=self.references.hexdigest(),
            steps=counts,
            rows=len(rows),
        )


def main():
    start = time.perf_counter()
    cg = cpu()
    if not __debug__ or SET.exists() or MATRIX.exists():
        raise ValueError("Single version only")
    pins = configs()
    denied, banned = sources()
    family = {z["family"] for z in read(SEAL)["cases"]}
    questions = {q["question"] for z in read(SEAL)["cases"] for q in z["questions"]}
    banned |= questions
    data = {name: Sample(name) for name in ("fit", "dev")}
    code = {"\n": 0}
    skip = Counter()
    rng = random.Random(SEED)
    with reader(pictures=False):
        for i, (k, doc) in enumerate(scan(SHELF / "fit.db")):
            assert normalized(doc.head) == k
            if i % 50000 == 0:
                print(i, round(time.perf_counter() - start, 2), flush=True)
            part = partition(doc, denied)
            if part is None:
                skip["held_or_ineligible"] += 1
                continue
            data[part].push(doc, code, rng, banned)
    assert not data["fit"].groups & data["dev"].groups
    assert all(not b.groups & family for b in data.values())
    print("sizes", len(code), {k: len(v.row) // 6 for k, v in data.items()})
    MATRIX.mkdir()
    glyphs = palette("".join(code))
    torch.manual_seed(SEED)
    model = LineReader()
    save_file(model.state_dict(), str(INIT))
    record = {k: d.dump() for k, d in data.items()}
    assert pins == configs()
    write(
        SET,
        dict(
            pins=pins,
            params=sum(p.numel() for p in model.parameters()),
            palette=glyphs,
            ignored=skip,
            panels=record,
            excluded=len(family),
            zero_direct_overlap=len(questions),
            bindings={f.name: sha(f) for f in sorted(MATRIX.iterdir())},
            bill=receipt(cg, start),
        ),
    )
    print("ready", sha(SET))


if __name__ == "__main__":
    main()
