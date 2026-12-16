"""Bilingual exercises with exact private source addresses and no named sign inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import combinations

import orjson
import numpy as np

from research.stream_turns import clean, key, read_index, norm
from research.native_copy_data import source_file
from research.glyph_law import inputs as src
from research.stream_legend import ROOT, EVIDENCE, read, sha

PUBLIC = src.PUBLIC / "quotation"
HOME = src.LOCAL / "quotation"
PARENT = "ed3c2ff3d74d79f7c1ca8f5e99b514ad7b0921dd761453efe66e6eb9b808369f"
PLAN = "b0a261f33e3e8f728e7bbf7c0e18320b2b7d1e7c7d8a7ccabc068e0f0a6efcd8"
PREP = PUBLIC / "material.json"
ENROLMENT = PUBLIC.parents[1] / "transfer/enrollment.json"
CONTROL = "27b3d850f27efe77f7365653931e647428a3e9c3f7b13468434fa43b9b042a9f"
SPANS = EVIDENCE / "chat/spans.json"
DOCS = "494d0ee922489f52b582cfeba07ce170e3a37ed06644c15d9563e76ebf911a00"
ORIGINAL = EVIDENCE / "glyph-dialogue/training.json"
ILLUSTRATIONS = "35520bd7aa3690ed6e308d1dee502ee7e515151f06af17c12055943008c94512"
MARKS = ROOT / "glyph-dialogue/training/ink.npy"
TITLES = {"zh": "cmrc", "en": "squad"}
LIMIT = 1024
PLATE = 1536
PRIVATE = HOME / "lessons.jsonl.gz"
MATERIAL = HOME / "pages.npz"
ARMS = ("plain", "switch")


def rank(*args):
    return sha256(orjson.dumps(("quotation/8125938", *args))).hexdigest()


def checked(path, pin):
    if not __debug__ or sha(path) != pin:
        raise ValueError("Material changed", path)
    return read(path)


def original(locale):
    group = TITLES[locale] + "-doc"
    return source_file(locale, "train"), ROOT / "chat/spans" / group


def verify():
    if not __debug__ or sha(PUBLIC / "protocol.md") != PLAN:
        raise ValueError("Quotation protocol mismatch")
    parent = checked(src.PUBLIC / "shared/fit.json", PARENT)
    if sha(src.LOCAL / "shared/writer.safetensors") != parent["weights"]:
        raise ValueError("Parent changed")
    census = checked(SPANS, DOCS)
    practice = checked(ORIGINAL, ILLUSTRATIONS)
    held = checked(ENROLMENT, CONTROL)
    assert sha(MARKS) == practice["assets"][MARKS.name]
    for lang, group in TITLES.items():
        path, home = original(lang)
        assert sha(path) == census["inputs"][str(path)]
        assert sha(home / "fit.idx") == census["files"][group + "-doc/fit.idx"]
    for code in (
        "research/stream_turns.py",
        "research/stream_reading.py",
        "research/native_copy_data.py",
    ):
        assert sha(code) == census["inputs"][code]
    return held


@dataclass(frozen=True)
class Item:
    family: str
    document: str
    id: str
    query: str
    answer: str
    text: str


@dataclass(frozen=True)
class Lesson:
    language: str
    layout: str
    articles: tuple
    families: tuple
    questions: tuple
    text: str
    answers: tuple
    ids: tuple
    marks: tuple = ()

    def views(self):
        if self.layout == "repeat":
            assert len(self.ids) == 1 and not self.marks
            yield tuple(self.text), tuple(tuple(t) for t in self.answers)
            return
        yield tuple(self.text), tuple(tuple(t) for t in self.answers)
        assert len(set(self.marks)) == 2
        offsets = [self.text.index(word) for word in self.answers]
        assert all(self.text.rfind(t) == k for t, k in zip(self.answers, offsets, strict=True))
        for targets in (self.marks, tuple(reversed(self.marks))):
            text = list(self.text)
            for pos, word, index in sorted(
                zip(offsets, self.answers, targets, strict=True), reverse=True
            ):
                assert "".join(text[pos : pos + len(word)]) == word
                text[pos : pos + len(word)] = [index]
            yield tuple(text), tuple((k,) for k in targets)


def _candidate(qa, text):
    q = clean(qa["question"])
    answer = next((a for a in (clean(v["text"]) for v in qa["answers"]) if a and a in text), None)
    if (
        not q
        or len(q) > 192
        or not answer
        or len(answer) > 48
        or answer in q
        or not 40 <= len(text) <= PLATE - 6 - len(q)
    ):
        return None
    return q, answer


def corpus(locale):
    name = TITLES[locale]
    path, folder = original(locale)
    physical = read_index(folder, "fit")
    wanted = {bytes(r["source"]): bytes(r["family"]) for r in physical}
    seen = set()
    assert len(wanted) == len(physical)
    for article in read(path)["data"]:
        title = article["title"]
        group = key((name, norm(title)))
        for i, p in enumerate(article["paragraphs"]):
            text = clean(p["context"])
            doc = rank("article", locale, title, i)
            for qa in p["qas"]:
                token = key((name, title, i, qa["id"]))
                if token not in wanted:
                    continue
                assert wanted[token] == group and token not in seen
                seen.add(token)
                pair = _candidate(qa, text)
                if pair is not None:
                    yield Item(group.hex(), doc, token.hex(), *pair, text)
    assert seen == set(wanted)


def pair(locale, layout, x, y):
    same = layout == "same"
    if same:
        assert x.document == y.document and x.text == y.text
        text = x.text
    else:
        if (
            x.family == y.family
            or len(x.text) + len(y.text) + 8 + max(len(x.query), len(y.query)) > PLATE
        ):
            return None
        text = x.text + "\n\n" + y.text
    a, b = x.answer, y.answer
    if x.query == y.query or a in y.query or b in x.query:
        return None
    i, j = text.index(a), text.index(b)
    if i != text.rfind(a) or j != text.rfind(b) or not (i + len(a) <= j or j + len(b) <= i):
        return None
    return Lesson(
        locale,
        layout,
        (x.document,) if same else (x.document, y.document),
        (x.family,) if same else (x.family, y.family),
        (x.query, y.query),
        text,
        (a, b),
        (x.id, y.id),
    )


def lessons(locale, items, limit=LIMIT):
    distinct = defaultdict(list)
    repeated = {}
    for x in sorted(items, key=lambda x: rank("request", x.id)):
        if x.text.find(x.answer) != x.text.rfind(x.answer):
            repeated.setdefault(x.document, x)
        else:
            distinct[x.document].append(x)
    groups = Counter()
    for doc in sorted(distinct, key=lambda d: rank("same", d)):
        for a, b in combinations(distinct[doc], 2):
            s = pair(locale, "same", a, b)
            if s:
                yield s
                groups["same"] += 1
                break
        if groups["same"] >= limit:
            break
    pool = sorted(distinct, key=lambda d: rank("separate", d))
    used = set()
    for i, left in enumerate(pool):
        if left in used:
            continue
        used.add(left)
        # Iterate candidate pages in original digest order, including short
        # ones when the first two pages do not fit side by side.
        for j in range(i + 1, len(pool)):
            right = pool[j]
            if right in used:
                continue
            if len(distinct[left][0].text) + len(distinct[right][0].text) + 8 > PLATE:
                continue
            s = None
            for a in distinct[left]:
                for b in distinct[right]:
                    s = pair(locale, "separate", a, b)
                    if s:
                        break
                if s:
                    break
            if s:
                yield s
                used.add(right)
                groups["separate"] += 1
                break
        if groups["separate"] >= limit:
            break
    for doc in sorted(repeated, key=lambda d: rank("repeat", d))[:limit]:
        x = repeated[doc]
        yield Lesson(locale, "repeat", (doc,), (x.family,), (x.query,), x.text, (x.answer,), (x.id,))


def card(row):
    return orjson.dumps(asdict(row), option=orjson.OPT_APPEND_NEWLINE)


def marked_views():
    view = np.load(MARKS, mmap_mode="r", allow_pickle=False)
    assert view.shape == (55829, 48, 48) and view.dtype == np.uint8
    return view
