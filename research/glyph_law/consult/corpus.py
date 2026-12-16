"""Select visual prompts by the recorded first action. Keep their words and addresses private."""

from __future__ import annotations
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

from radial.stream_codec import START, END, USER, ASSISTANT, READ, LIMIT, StreamCodec
from radial.stream_dialogue import ADDRESS, SUPERVISE, ID_MASK
from research.stream_turns import read_index, read_tokens, key
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import EVIDENCE, ROOT, ASSETS, read, write, sha

PUBLIC = Path("evidence/stream-v1/page-encoder/writing/glyph-law/consult/")
LOCAL = Path(".local/stream-v1/page-encoder/writing/glyph-law/consult/")
PROGRAM = Path("research/glyph_law/consult/")
PROTOCOL = "e60497231ab0d0993b0bab32fb777383c5cfa3ddeff8bd4574a034746f11ded6"
ARCHIVE = "cb75a8d640afd143a96e5316396815f6c60e1992ed434d0e2e8031bb373da91b"
PANEL = "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0"
CORPUS = PUBLIC / "corpus.json"
CODEC = ASSETS / "bytes.json"
ROLES = ("direct", "consult")
BUDGET = {"fit": 2048, "check": 512}
SEED = 8126550
MAX_SCAN = 100000
FOLDERS = {
    "shelf": (
        "han-history",
        "han-reading",
        "origin",
        "origin-long",
        "word-meaning",
        "morphology",
        "affix",
        "books",
    ),
    "parallel": ("opus", "ted", "news"),
    "numbers": ("product", "sum"),
    "curated": ("alpaca-en", "alpaca-zh", "cqia-reviewed"),
    "instruct": ("smol-rewrite", "smol-summarize"),
}
TASKS = [f"{k}/{v}" for k, names in FOLDERS.items() for v in names]
CODE = (
    "radial/stream_codec.py",
    "radial/stream_dialogue.py",
    "radial/stream_folio.py",
    "research/stream_written_cases.py",
    "research/stream_turns.py",
    "research/stream_exam_kit.py",
    "research/glyph_law/inputs.py",
    str(PROGRAM / "corpus.py"),
)


class Item(NamedTuple):
    family: bytes
    task: str
    side: str
    positive: bool
    index: int
    drawing: bytes
    size: int


def side(family):
    if len(family) != 16:
        raise ValueError("Family digest has the wrong width")
    return "fit" if int.from_bytes(sha256(family).digest(), "big") % 5 else "check"


def question(tokens, codec):
    """Inspect only the user turn and the first assistant action in archived flags."""
    if len(tokens) < 6 or tokens[0] != START or tokens[1] != USER:
        return None
    ids = []
    for i in range(2, len(tokens)):
        w = int(tokens[i])
        if w == END:
            break
        if w & ~ID_MASK != ADDRESS or (w & ID_MASK) >= LIMIT:
            return None
        ids.append(w & ID_MASK)
    else:
        return None
    if not ids or i + 2 >= len(tokens) or int(tokens[i + 1]) != ASSISTANT:
        return None
    act = int(tokens[i + 2])
    if act & ~ID_MASK != SUPERVISE:
        return None
    first = act & ID_MASK
    if first != READ and first >= LIMIT:
        return None
    try:
        text = codec.decode(ids)
    except (ValueError, UnicodeError):
        return None
    if not 0 < len(text) <= 256:
        return None
    return text, first == READ


def fingerprint(source):
    """Same byte framing as Folio.fingerprint, without re-allocating each page."""
    cell = lru_cache(maxsize=None)(lambda c: bytes.fromhex(source.typed(c).digest))

    def encode(t):
        return sha256(b"folio/1" + b"".join(map(cell, t))).digest()

    return encode


def bind():
    archive = EVIDENCE / "chat/episodes.json"
    panel = EVIDENCE / "glyph-dialogue/panel.json"
    keys = ROOT / "glyph-dialogue/protected.json"
    assert sha(archive) == ARCHIVE and sha(panel) == PANEL and sha(PUBLIC / "protocol.md") == PROTOCOL
    m = read(archive)
    info = read(panel)
    assert sha(keys) == info["protected"] and sha(CODEC) == m["alphabet"]
    denied = {key(("shelf", r["family"])) for r in read(keys)}
    if len(denied) != 256:
        raise ValueError("Require 256 illustrated families")
    records = m["partitions"]["fit"]
    assert sha(records["file"]) == records["sha"]
    offsets = np.load(records["file"], mmap_mode="r", allow_pickle=False)
    assert len(offsets) == records["total"]["rows"]
    result = {}
    for j, r in enumerate(m["sources"]):
        if r["task"] in TASKS and r["part"] == "fit":
            for file, digest in r["files"].items():
                if sha(file) != digest:
                    raise ValueError("Changed interaction archive")
            if r["task"] in result:
                raise ValueError("Duplicate source")
            result[r["task"]] = j
    return offsets, result, denied


def streams(task):
    base = ROOT / "chat" / task
    return read_index(base, "fit"), read_tokens(base, "fit")


def recover(item, files, codec):
    index, tokens = files[item.task]
    row = index[item.index]
    assert bytes(row["family"]) == item.family
    pos = int(row["offset"])
    query, positive = question(tokens[pos : pos + int(row["n"])], codec)
    assert item.positive == positive and item.size == len(query)
    return query


def candidates(offsets, files, ids, denied, codec, encode, stats):
    for task in TASKS:
        if task not in ids:
            continue
        fileset = files[task]
        table, tokens = fileset
        dest = stats[task] = Counter()
        addresses = np.flatnonzero(offsets["file"] == ids[task])
        dest["retained"] = int(len(addresses))
        sample = np.random.Generator(np.random.PCG64(SEED)).permutation(addresses)[:MAX_SCAN]
        dest["scanned"] = int(len(sample))
        for j in sample:
            record = offsets[j]
            k = int(record["row"])
            t = table[k]
            family = bytes(t["family"])
            assert t["offset"] == record["offset"] and t["n"] == record["n"]
            if family in denied:
                dest["excluded_book"] += 1
                continue
            i = int(t["offset"])
            item = question(tokens[i : i + int(t["n"])], codec)
            if item is None:
                continue
            text, positive = item
            tag = side(family)
            dest["eligible_" + tag + "_" + ROLES[positive]] += 1
            yield Item(family, task, tag, positive, k, encode(text), len(text))
        print(task, len(sample), dest["eligible_fit_consult"], dest["eligible_fit_direct"], flush=True)


def reserve(cases, stats):
    """Remove ambiguous messages globally before filling per-task and role quotas."""
    seen = {}
    conflict = set()
    for c in cases:
        ledger = stats[c.task]
        old = seen.setdefault(c.drawing, c)
        if old is not c:
            ledger["repeated"] += 1
            if old.positive != c.positive:
                conflict.add(c.drawing)
    used = defaultdict(set)
    ordered = []
    for c in seen.values():
        if c.drawing in conflict:
            continue
        group = used[c.side, c.task, c.positive]
        if c.family in group or len(group) >= BUDGET[c.side]:
            continue
        ordered.append(c)
        group.add(c.family)
        stats[c.task]["admit_" + c.side + "_" + ROLES[c.positive]] += 1
    assert len({c.drawing for c in ordered}) == len(ordered)
    assert all(c.side == side(c.family) for c in ordered)
    return ordered, len(conflict)


def report(rows):
    bysign = [{c.family for c in rows if c.positive == k} for k in range(2)]
    return dict(
        questions=len(rows),
        cells=sum(c.size for c in rows),
        families=len(bysign[0] | bysign[1]),
        opposite_role_families=len(bysign[0] & bysign[1]),
        actions={k: sum(c.positive == j for c in rows) for j, k in enumerate(ROLES)},
    )


def emit(rows, files, codec, source):
    for c in rows:
        q = recover(c, files, codec)
        raw = source.paper(q)
        assert bytes.fromhex(raw.fingerprint) == c.drawing
        yield dict(
            family=c.family.hex(),
            task=c.task,
            role=int(c.positive),
            index=c.index,
            surface=c.drawing.hex(),
            question=q,
        )


def ledger(tag):
    return LOCAL / (tag + ".jsonl.gz")


def roster(pin, tag, inputs):
    assert tag in BUDGET
    if sha(CORPUS) != pin:
        raise ValueError("Unexpected training panel")
    frame = read(CORPUS)
    assert frame["protocol"] == sha(PUBLIC / "protocol.md") == PROTOCOL
    assert frame["archive"] == ARCHIVE and frame["panel"] == PANEL
    assert frame["code"] == {f: sha(f) for f in CODE}
    n = 0
    for row in load_rows(ledger(tag), frame["rows"][tag]):
        assert side(bytes.fromhex(row["family"])) == tag
        assert row["role"] in (0, 1)
        image = inputs.paper(row["question"])
        assert image.fingerprint == row["surface"]
        n += 1
        yield row, image
    assert n == frame["counts"][tag]["questions"]


def main():
    from research.stream_written_cases import Sources
    from research.glyph_law.inputs import bounds, receipt

    start = perf_counter()
    cg = bounds(8, False)
    if CORPUS.exists() or any(ledger(t).exists() for t in BUDGET):
        raise FileExistsError("Preserve earlier panel")
    offsets, ids, denied = bind()
    files = {task: streams(task) for task in ids}
    codec = StreamCodec.load(CODEC)
    source = Sources()
    stats = {}
    chosen, bad = reserve(
        candidates(offsets, files, ids, denied, codec, fingerprint(source), stats), stats
    )
    groups = {t: [c for c in chosen if c.side == t] for t in BUDGET}
    assert {c.family for c in groups["fit"]}.isdisjoint(c.family for c in groups["check"])
    counts = {k: report(v) for k, v in groups.items()}
    hashes = {k: save_rows(ledger(k), emit(v, files, codec, source)) for k, v in groups.items()}
    cost = receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    write(
        CORPUS,
        dict(
            protocol=PROTOCOL,
            code={f: sha(f) for f in CODE},
            archive=ARCHIVE,
            panel=PANEL,
            stats=stats,
            absent=sorted(set(TASKS) - set(ids)),
            seed=SEED,
            conflicts=bad,
            denied_families=len(denied),
            counts=counts,
            rows=hashes,
            cost=cost,
        ),
    )
    print("terminal", sha(CORPUS), flush=True)


if __name__ == "__main__":
    main()
