"""Reopen genuine long supervision and fix the WikiQA input tape without reading relevance."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import json
import random
import sys

import numpy as np

from radial.stream_folio import Glyph, Folio, LIMIT
from radial.stream_thumbnail import Thumbnail
from radial.stream_attention_transfer import positions, SIDE
from research import count_reopened_pages as study, enroll_stream_parallel as old
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows

HOME = Path("evidence/stream-v1/ilm/evidence-sentence/")
LOCAL = Path(".local/stream-v1/ilm/evidence-sentence/")
BANK = LOCAL / "source"
META = HOME / "inputs.json"
PLAN = "006a8d7e89e416c39311ca44c378d0f16f3f2f09f608a8420f94229b444e9325"
WIKI = "467c13f9e104552c0a9c16f41836ca8d89f9c0cc4b6e4355e104d5c3109ffa45"
PARENT = "08733ba4c2fb6352ee74c691754ae6bd6d009642e8b6ad1038d1601308304cc4"
RAW = LOCAL / "WikiQACorpus.zip"
TAB = "WikiQACorpus/WikiQA-dev.tsv"
SEED = 604219
FILES = (
    "exam.gz",
    "palette.bin",
    "menu.json",
    "rows.npy",
    "index.bin",
    "positions.bin",
    "bank.npy",
    "training.gz",
)
MATERIAL = HOME.parent.parent / "page-encoder/extent-free/fit.json"
assert MATERIAL == Path("evidence/stream-v1/page-encoder/extent-free/fit.json")


def records():
    """Read only original input fields. The last column is never decoded."""
    if sha(RAW) != WIKI:
        raise ValueError("Unexpected archive")
    out = {}
    with ZipFile(RAW) as f, f.open(TAB) as rows:
        assert next(rows).decode("utf-8-sig").strip().split("\t") == [
            "QuestionID",
            "Question",
            "DocumentID",
            "DocumentTitle",
            "SentenceID",
            "Sentence",
            "Label",
        ]
        for line in rows:
            item = line.rstrip(b"\r\n").rsplit(b"\t", 1)[0]
            uid, q, doc, title, sid, s = item.decode("utf8").split("\t")
            if uid not in out:
                out[uid] = (q, doc, title, {})
            a, b, c, candidates = out[uid]
            assert (a, b, c) == (q, doc, title) and sid not in candidates and q and s
            candidates[sid] = s
    assert len(out) == 296 and sum(len(t[-1]) for t in out.values()) == 2733
    return out


def combine(candidates):
    text = []
    spans = []
    i = 0
    for s in candidates:
        if text:
            text.append(" ")
            i += 1
        text.append(s)
        spans.append((i, i + len(s)))
        i += len(s)
    result = "".join(text)
    assert tuple(result[a:b] for a, b in spans) == tuple(candidates)
    return result, spans


class Press:
    def __init__(self, mode):
        self.fonts = (old.paint.Face(mode), old.Second(mode))
        self.cache = {}
        self.seen = Counter()
        self.index = {}

    def add(self, ch):
        if ch not in self.cache:
            self.cache[ch] = None
            for j, f in enumerate(self.fonts):
                x = f.cell(ch)
                if x is not None:
                    assert x.width == x.height == 33
                    self.cache[ch] = self.index.setdefault(x.anonymous(), len(self.index) + 1)
                    self.seen[str(j)] += 1
                    break
            else:
                self.seen["missing"] += 1
        return self.cache[ch]

    def write(self, text):
        seq = [self.add(ch) for ch in text]
        if None in seq:
            return None
        return seq


def blocked(wiki):
    # Populate only an exclusion index. No labels are used in this step.
    screen = old.Screen(old.normalize)
    for query, _, title, lines in wiki.values():
        screen.add(title, query, combine(lines.values())[0])
    held = old.held
    for docs in [study.books("en_dev"), read(held.RAW / "xquad.en.json")["data"]]:
        old.immutable(old.named(docs), screen)
    with ZipFile(held.MLQA) as archive:
        for split in ("dev", "test"):
            path = f"MLQA_V1/{split}/{split}-context-en-question-en.json"
            old.immutable(old.named(json.loads(archive.read(path))["data"]), screen)
    return screen


def evaluation(wiki, folder):
    # Historical English exposure is an exclusion diagnostic only.
    screen = old.Screen(old.normalize)
    old.immutable(old.named(study.books("en_train")), screen)
    press = Press("eval")
    labels = {}
    failures = Counter()
    inputs = []
    for n, (question, d, title, lines) in enumerate(wiki.values()):
        page, spans = combine(lines.values())
        q = press.write(question)
        p = press.write(page)
        why = "ok"
        if q is None or p is None:
            why = "font"
        elif len(q) > 576 or len(p) > LIMIT:
            why = "length"
        failures[why] += 1
        inputs.append(
            dict(
                index=n,
                doc=labels.setdefault(d, len(labels)),
                bounds=spans,
                status=why,
                overlap=screen.match(title, [question], page),
                q=q if why == "ok" else None,
                p=p if why == "ok" else None,
            )
        )
    assert len(labels) == 293
    save_rows(folder / "exam.gz", inputs)
    with (folder / "palette.bin").open("xb") as f:
        for mark in press.index:
            f.write(mark.rgba)
    check = dict(
        pages=len(inputs),
        sentences=sum(len(x["bounds"]) for x in inputs),
        documents=len(labels),
        status=failures,
        characters=press.seen,
        shapes=len(press.index),
        overlap=Counter(x["overlap"] or "none" for x in inputs),
        maximum=max(b["bounds"][-1][1] for b in inputs),
    )
    screen.hit.cache_clear()
    return check


def training(wiki):
    screen = blocked(wiki)
    pool = defaultdict(lambda: defaultdict(list))
    stat = Counter()
    press = Press("teach")
    unique = set()
    for i, (title, para) in enumerate(old.named(study.books("en_train"))):
        text = para["context"]
        if len(text) >= 960:
            continue
        reason = screen.match(title, (), text)
        if reason:
            stat["paragraph_" + reason] += 1
            continue
        for qa in para["qas"]:
            q = qa["question"]
            width = len(q) + len(text)
            if not q or width > 960 or len(q) > 576:
                continue
            kind, spans = study.resolve(text, qa)
            if kind not in ("long", "short") or len(spans) != 1:
                continue
            a, b = spans[0]
            if screen.match(title, (q,), text) or (q, text) in unique:
                stat["question_blocked"] += 1
                continue
            unique.add((q, text))
            # At this point neither the input nor the target is held.
            if any(press.add(c) is None for c in q + text):
                stat["missing_" + kind] += 1
                continue
            bucket = (width + 63) // 64 * 64
            pool[bucket][kind].append((i, q, text, a, b, qa["id"]))
            stat[kind] += 1
    screen.hit.cache_clear()
    return pool, press, stat


def menu(pool, rng):
    items = []
    picks = []
    book = {}

    def put(x):
        if x[-1] not in book:
            book[x[-1]] = len(items)
            items.append(x)
        return book[x[-1]]

    for t, v in sorted(pool.items()):
        short = v["short"]
        if not short:
            continue
        same = defaultdict(list)
        for s in short:
            same[s[0]].append(s)
        for x in v["long"]:
            s = rng.choice(same[x[0]] or short)
            picks.append((t, put(x), put(s), x[0] == s[0]))
    if len(picks) < 512:
        raise ValueError("Insufficient distinct long questions")
    steps = []
    for epoch in range(4):
        grouped = defaultdict(list)
        for t, x, y, _ in picks:
            ordinary = [put(rng.choice(pool[t]["short"])) for j in range(7)]
            grouped[t].append([(x, y)] + [(j, j) for j in ordinary])
        rounds = []
        for t, all_rows in sorted(grouped.items()):
            rng.shuffle(all_rows)
            for i in range(0, len(all_rows), 4):
                batch = sum(all_rows[i : i + 4], [])
                rng.shuffle(batch)
                rounds.append(dict(pad=t, long=[x for x, y in batch], short=[y for x, y in batch]))
        rng.shuffle(rounds)
        steps.extend(rounds)
    detail = dict(
        pairs=len(picks),
        same=sum(int(k) for *_, k in picks),
        matches=len({s for _, _, s, _ in picks}),
        unique=len(items),
        steps=len(steps),
        requests=sum(len(x["long"]) for x in steps),
        padded=sum(x["pad"] * len(x["long"]) for x in steps),
    )
    assert detail["requests"] == len(picks) * 4 * 8
    return items, steps, detail


def materialize(wiki, folder):
    pool, press, census = training(wiki)
    items, steps, spec = menu(pool, random.Random(SEED))
    camera = Thumbnail(compiled=True)
    signals = camera(list(press.index))
    assert np.array_equal(signals, Thumbnail(compiled=False)(list(press.index)))
    bank = np.zeros((len(signals) + 1, 256), dtype="<f2")
    bank[1:] = signals.astype(np.float32) / 255
    np.save(folder / "bank.npy", bank, allow_pickle=False)
    here = 0
    rows = []
    with (folder / "index.bin").open("xb") as glyph, (folder / "positions.bin").open("xb") as features:
        for _, q, p, a, b, _ in items:
            x = np.asarray(press.write(q) + press.write(p), dtype="<u2")
            assert 0 < x.min() <= x.max() <= len(signals) < 65536 and 0 <= a < b <= len(p)
            assert p[a:b] and x.size == len(q) + len(p)
            pos = positions(x, len(q))
            assert pos.shape == (len(x), SIDE) and pos.itemsize == 1
            glyph.write(x.tobytes())
            features.write(pos.tobytes())
            rows.append((len(q), len(p), here, a + len(q), b - 1 + len(q)))
            here += len(x)
    array = np.asarray(rows, dtype="<i8")
    for task in steps:
        for k in ("long", "short"):
            idx = task[k]
            check = array[idx]
            widths = check[:, 4] + 1 - check[:, 3]
            assert (widths > 96).sum() == (len(idx) // 8 if k == "long" else 0)
            assert ((check[:, 0] + check[:, 1] + 63) // 64 * 64 == task["pad"]).all()
    np.save(folder / "rows.npy", array, allow_pickle=False)
    write(folder / "menu.json", steps)
    save_rows(
        folder / "training.gz", (dict(order=j, paragraph=x[0], id=x[-1]) for j, x in enumerate(items))
    )
    return dict(
        **spec,
        eligible=census,
        shapes=len(bank) - 1,
        cells=here,
        fonts=press.seen,
        min_width=min(x[4] - x[3] for x in items if x[4] - x[3] > 96),
        max_width=max(x[4] - x[3] for x in items),
    )


def require(pin, *, fit=False):
    if not __debug__ or sha(META) != pin:
        raise ValueError("Original input digest required")
    spec = read(META)
    assert spec["code"] == sha(Path(__file__)) and spec["plan"] == sha(HOME / "protocol.md") == PLAN
    names = FILES[2:-1] if fit else FILES[:2]
    for file in names:
        assert sha(BANK / file) == spec["files"][file]
    return spec


def inputs(pin):
    data = require(pin)
    block = 33 * 33 * 4
    raw = (BANK / "palette.bin").read_bytes()
    assert len(raw) == block * data["exam"]["shapes"]
    palette = [None] + [Glyph(33, 33, raw[i : i + block]) for i in range(0, len(raw), block)]
    for j, r in enumerate(load_rows(BANK / "exam.gz", data["files"]["exam.gz"])):
        assert r["index"] == j

        def restore(key):
            return Folio(tuple(palette[i] for i in r[key])) if r[key] is not None else None

        yield r, restore("q"), restore("p")


def main(plan):
    start = perf_counter()
    owner = cpu()
    if (
        plan != PLAN
        or sha(HOME / "protocol.md") != PLAN
        or sha(MATERIAL) != PARENT
        or not __debug__
        or META.exists()
        or BANK.exists()
    ):
        raise ValueError("Check source scope")
    wiki = records()
    with TemporaryDirectory(dir=LOCAL) as tmp:
        folder = Path(tmp)
        observed = evaluation(wiki, folder)
        print("inputs", observed, flush=True)
        course = materialize(wiki, folder)
        files = {f: sha(folder / f) for f in FILES}
        folder.rename(BANK)
    spec = dict(
        plan=plan,
        code=sha(Path(__file__)),
        parent=PARENT,
        files=files,
        seed=SEED,
        exam=observed,
        training=course,
        original=WIKI,
        control=sha(old.held.MLQA),
        additional=sha(old.held.RAW / "xquad.en.json"),
        squad={k: v for k, (_, v) in study.SOURCES.items() if k.startswith("en")},
        cost=receipt(owner, start),
    )
    write(META, spec)
    print(sha(META), course)


if __name__ == "__main__":
    main(*sys.argv[1:])
