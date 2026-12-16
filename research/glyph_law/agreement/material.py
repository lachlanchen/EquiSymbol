"""Seal the new evaluation views and new physical practice pairs before optimization."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import re
from time import perf_counter

import numpy as np

from equisymbol import lessons
from radial import stream_written_page as native
from research.glyph_law import inputs as src
from research.glyph_law.agreement import sampler as s
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.stream_written_cases import Sources, page_for

PROTOCOL = "cbd37d97f5c28c4978de86cded08cfdaef4ab6df4cbe179fb23e0c1efc1e5e30"
DIAGNOSIS = "d8557d5e88aeafe36dde55302a464cf259ceaa3bde4194b43a476b2255911330"
PARENT = "ed99201b0c30a76536f7b10c378ff2d981467f48b66d77a95b66b6f35e0702e6"
PUBLIC = src.PUBLIC / "agreement"
HOME = src.LOCAL / "agreement"
PREP = PUBLIC / "material.json"
TRAIN = HOME / "material.npz"
QUERIES = HOME / "queries.jsonl.gz"
TRUTH = HOME / "truth.jsonl.gz"
CODE = (
    "research/stream_arithmetic.py",
    "research/stream_numbers_panel.py",
    "research/stream_turns.py",
    "research/stream_written_cases.py",
    "research/glyph_law/agreement/material.py",
    "research/glyph_law/agreement/sampler.py",
    "radial/stream_written_page.py",
    "equisymbol/lessons.py",
)
ARMS = ("isolated", "first", "last")
LIMIT = 80


def bindings():
    if (
        not __debug__
        or sha(PUBLIC / "protocol.md") != PROTOCOL
        or sha(PUBLIC / "diagnosis.json") != DIAGNOSIS
    ):
        raise ValueError("Check the plan and preceding response census")
    assert sha(src.LOCAL / "shared/writer.safetensors") == PARENT
    return {file: sha(file) for file in CODE}


def check(pin):
    if not __debug__ or sha(PREP) != pin:
        raise ValueError("Check the supplied material receipt")
    r = read(PREP)
    assert r["bindings"] == bindings() and r["protocol"] == PROTOCOL and r["parent"] == PARENT
    assert r["train"] == sha(TRAIN) and r["questions"] == sha(QUERIES)
    assert r["qualified"] and r["old"] == sha(s.panel.PANEL)
    return r


def held(pin):
    r = check(pin)
    source = Sources()
    count = 0
    for v in load_rows(QUERIES, r["questions"]):
        if set(v) != {"id", "request", "surface"}:
            raise ValueError("Source text and original identity only")
        folio = source.paper(v["request"])
        assert folio.fingerprint == v["surface"]
        count += 1
        yield page_for(v["id"], 24, folio)
    assert count == r["held"]["rows"]


def edgebank():
    # Register the ten actual physical targets in byte order. Zero means vacant.
    prints = {c: native.read_bytes(lessons.print_answer(c).visual.cells[0]) for c in "0123456789"}
    symbols = sorted(set(prints.values()))
    assert len(symbols) == len(prints)
    book = {row.tobytes(): j for j, row in enumerate(src.pictures().numpy())}
    return (
        {ord(c): symbols.index(tile) + 1 for c, tile in prints.items()},
        np.asarray([book[t] for t in symbols], dtype="<i4"),
        sha256(b"".join(symbols)).hexdigest(),
    )


class Press:
    """Quotient typed inputs by exact anonymous ink, including spelling aliases."""

    def __init__(self, source):
        self.source = source
        self.glyphs = {}
        self.codepoints = []
        self.table = {}

    def __call__(self, text):
        for c in text:
            k = ord(c)
            if k not in self.table:
                g = self.source.typed(c)
                if g not in self.glyphs:
                    self.glyphs[g] = len(self.glyphs) + 1
                    self.codepoints.append(k)
                self.table[k] = self.glyphs[g]
        if len(self.codepoints) > 255 or len(text) > LIMIT:
            raise ValueError("Change physical packing and register before training")
        return text.translate(self.table).encode("latin1")

    def decode(self, seq):
        return tuple(self.source.typed(chr(self.codepoints[i - 1])) for i in seq)


def evaluation(source, press, old):
    new = list(s.reserve(old))
    families = {r["family"] for r in old}
    assert len(families) == 640
    assert families.isdisjoint(v["family"] for v in new)
    assert len({v["id"] for v in old + new}) == len(new) + len(old)
    enrolled = {op: [0, 0, 0] for op in s.panel.OPS}
    for a, b in zip(new[::2], new[1::2], strict=True):
        assert a["family"] == b["family"] and a["family"] not in families
        assert a["answer"] == b["answer"] and (a["language"], b["language"]) == s.LANG
        enrolled[a["operation"]][s.panel.BANDS.index(a["length"])] += 1
        families.add(a["family"])
    denied = set()
    inputs = []
    truth = []
    for no, v in enumerate(old + new):
        q = press(v["request"])
        page = source.paper(v["request"])
        assert page.cells not in denied
        denied.add(page.cells)
        assert page.cells == press.decode(q)
        if no >= len(old):
            inputs.append(dict(id=v["id"], request=v["request"], surface=page.fingerprint))
            truth.append(
                {k: v[k] for k in ("id", "answer", "operation", "length", "language", "family")}
            )
    return (
        denied,
        {bytes.fromhex(f) for f in families},
        dict(
            held=dict(rows=len(new), families=len(new) // 2, counts=enrolled),
            questions=save_rows(QUERIES, inputs),
            truth=save_rows(TRUTH, truth),
            qualified=min(min(t) for t in enrolled.values()) >= 48,
        ),
    )


def prepare(source, press, denied, families):
    digits, bank, seal = edgebank()
    n = s.PACK * s.STEPS
    qs = np.zeros((n, 2, LIMIT), dtype=np.uint8)
    ys = np.zeros((n, s.LIMIT), dtype=np.uint8)
    ab = np.empty((n, 2), dtype="<i4")
    keys = np.empty(n, dtype="V16")
    styles = np.empty(n, dtype=np.uint8)
    witness = {}
    widths = Counter()
    used = set()
    examples = []
    frames = set(s.FRESH) | {"Compute {}. Give the number alone.", "算一下 {}，只给出结果。"}
    template = re.compile(r"[0-9]+ *[-+*/×÷] *[0-9]+")
    for i, (cell, f, x, y, z, style, questions) in enumerate(s.examples()):
        if i % s.PAIRS == 0:
            print("block", cell, "families", len(used), flush=True)
        assert i // s.PAIRS == cell and f[3] >= 20 and f not in families
        used.add(f)
        keys[i], ab[i], styles[i] = f, (x, y), style
        answer = str(z)
        rows = answer.translate(digits).encode("latin1")
        widths[len(rows)] += 1
        ys[i, : len(rows)] = np.frombuffer(rows, dtype=np.uint8)
        assert 0 < len(rows) <= s.LIMIT
        for a, question in enumerate(questions):
            coded = press(question)
            if witness.setdefault(coded, z) != z:
                raise ValueError("Reserved or ambiguous physical question")
            if template.sub("{}", question) in frames or not template.search(question):
                raise ValueError("Check actual prompt frame")
            qs[i, a, : len(coded)] = np.frombuffer(coded, dtype=np.uint8)
            if i % s.PAIRS == 0:
                examples.append([question, i, a])
                assert source.paper(question).cells == press.decode(coded)
    assert i + 1 == n and set(ys.ravel()) == set(range(11))
    assert used.isdisjoint(families)
    permutation, replay = s.schedule()
    assert permutation.size == n and len(np.unique(replay)) == s.STEPS
    raw = keys.tobytes()
    assert len(used) == len(set(raw[i : i + 16] for i in range(0, n * 16, 16)))
    # Encode reserved questions only after closing the training alphabet.
    for query in denied:
        encoded = bytes(press.glyphs.get(g, 0) for g in query)
        if encoded in witness:
            raise ValueError("A reserved physical question occurs in training")
    # Never expose numeric operands or expression strings to model code.
    HOME.mkdir(parents=True, exist_ok=True)
    np.savez(
        TRAIN,
        queries=qs,
        answers=ys,
        source=np.array(press.codepoints, dtype="<i4"),
        bank=bank,
        key=keys,
        terms=ab,
        styles=styles,
        permutation=permutation,
        replay=replay,
    )
    with np.load(TRAIN, allow_pickle=False) as check:
        for field, v in (
            ("queries", qs),
            ("answers", ys),
            ("key", keys),
            ("bank", bank),
            ("replay", replay),
            ("permutation", permutation),
        ):
            assert np.array_equal(check[field], v)
    return dict(
        train=sha(TRAIN),
        bank=seal,
        counts=dict(
            questions=2 * n,
            pairs=n,
            updates=s.STEPS,
            unique_physical_questions=len(witness),
            unique_families=len(used),
            legacy=int((styles == 0).sum()),
            alternative=int(styles.sum()),
            picture_lengths={str(k): widths[k] for k in sorted(widths)},
            decisions=2 * sum((k + 1) * v for k, v in widths.items()),
            distinct_input_names=len(press.table),
            distinct_input_pictures=len(press.codepoints),
            qmax=int((qs != 0).sum(-1).max()),
            examples_verified=len(examples),
            questions_shared_with_either_test=0,
            families_shared_with_either_test=0,
        ),
        permutation=sha256(permutation.tobytes()).hexdigest(),
        replay=sha256(replay.tobytes()).hexdigest(),
    )


def main():
    start = perf_counter()
    cg = src.bounds(8, False)
    if any(p.exists() for p in (PREP, TRAIN, QUERIES, TRUTH)):
        raise FileExistsError("Sealed material already exists")
    code = bindings()
    old = s.panel.verify()
    source = Sources()
    denied, families, panel = evaluation(source, Press(source), old)
    data = prepare(source, Press(source), denied, families)
    cost = src.receipt(cg, start)
    assert cost["seconds"] < 5400 and cost["swap_bytes"] == 0
    write(
        PREP,
        dict(
            protocol=PROTOCOL,
            bindings=code,
            parent=PARENT,
            old=sha(s.panel.PANEL),
            seeds=s.SEEDS,
            cost=cost,
            **panel,
            **data,
        ),
    )
    print("terminal", sha(PREP), flush=True)


if __name__ == "__main__":
    main()
