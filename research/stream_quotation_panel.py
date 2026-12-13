"""New paired exact-quotation cohort. Reference coordinates are never part of input."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import shake_256
import time
import numpy as np
from radial.stream_actions import Spellings
from radial.stream_codec import StreamCodec
from radial.stream_raster import Tiles
from radial.stream_folio import Glyph, Folio
from radial.stream_shelf import normalized
from research.stream_legend import EVIDENCE, ROOT, sha, read, write
from research.stream_entry_pairs import (
    CHOICES,
    ASSETS,
    HAZARD,
    LOOP,
    patterns,
    pair,
    digest,
    donors,
    scan,
    SHELF,
    reader,
    LABELS,
    PUBLIC_DATA,
)
from research.emit_stream_inline import cpu, receipt

PUB = EVIDENCE / "quotation"
PRIVATE = ROOT / "quotation"
PLAN = PUB / "plan.md"
SEAL = PUB / "selection.json"
INPUT = PRIVATE / "questions.json"
TARGET = PRIVATE / "reference.json"
OLD = "8790841b42b1f7d3fcd359aa558e2f458b5e18be557c1d8f897af1e180cab56d"
SIGNED = "719bda4c87bf42eb551634a9406fc2dc5457b77d70d8ba7e56da0e9fc6965cce"
CAP = 24

ASK = (
    (
        "I need just the {f} for {t} in {s}. Can you quote the value exactly?",
        "Please consult {s} for {t}. What does the {f} field say? Return its text alone.",
        "Under {t}, give me the {f} value from {s} verbatim. Leave out the key.",
        "Find {t} in {s} and copy the text of {f}, nothing else.",
        "I'm checking the entry for {t}. What's listed in {s} under {f}? Just the value please.",
        "Looking up {t} in {s}, I want the original wording of {f} by itself.",
    ),
    (
        "我想对照一下{t}这条。麻烦把{s}里{f}的内容逐字抄下来，仅给原文。",
        "查查{s}对{t}的记录，{f}这一项填了什么？只要对应的值。",
        "到{s}里找{t}，把{f}那一栏按原文写出来吧，不加标题。",
        "能把{t}在{s}中标作{f}的内容抄给我吗？不要其他文字。",
        "我只想看{t}的{f}，请按{s}原样引录，别写字段名。",
        "帮我查一下{t}，直接引用{s}里{f}这一项的值。",
    ),
)


def rank(codec):
    old = read(PUBLIC_DATA)["splits"]
    assert sha(PUBLIC_DATA) == OLD
    names = {v["family"] for b in old.values() for v in b["cases"]}
    choices = defaultdict(list)
    previous = Counter()
    for key, page in scan(SHELF / "test.db"):
        text = page.text()
        if HAZARD.search(text) or LOOP.search(text) or "\x00" in text or "\ufffd" in text:
            continue
        for group in patterns(page.head):
            sample = pair(page, group, codec)
            if sample is None:
                continue
            previous[group] += 1
            if page.group not in names:
                choices[group].append(
                    (
                        digest(["entry-pair-1", "test", group, key]),
                        key,
                        page.group,
                        tuple(v["field"] for v in sample),
                    )
                )
    assert previous == old["test"]["eligible"]
    result = []
    for group in CHOICES:
        n = 0
        for r, key, family, names0 in sorted(choices[group]):
            if family not in names:
                names.add(family)
                result.append((group, r, key, family, names0))
                n += 1
                if n == CAP:
                    break
    return result


def mark(row, j):
    # Both colour and alpha, including hidden colour at zero alpha.
    raw = shake_256(f"quotation-mark-v1/{row}/{j}".encode()).digest(32 * 32 * 4)
    return Glyph(32, 32, raw)


def observed(doc):
    lines = [doc.head]
    fields = []
    offset = len(doc.head)
    for j, s in enumerate(doc.sections):
        title = f"[{j+1}] {s['title']}"
        lines.append(title)
        offset += len(title) + 1
        for k, v in s["facts"].items():
            line = k + " " + v
            lines.append(line)
            a = offset + 2 + len(k)
            fields.append((s["id"], k, v, a, a + len(v)))
            offset += len(line) + 1
    assert "\n".join(lines) == doc.text() and offset == len(doc.text())
    return fields


def bracket(t, i):
    return [t, "“" + t + "”", "「" + t + "」", t][i % 4]


def request(i, j, doc, rec):
    z = (i + j) % 2
    style = (i // 2 + 2 * j) % len(ASK[z])
    return (
        ASK[z][style].format(t=bracket(doc.head, i + j * 2), s=LABELS[rec["source"]], f=rec["field"]),
        z,
        style,
    )


def variants(ink, targets, i):
    a, b = targets
    assert a[0] >= 0 and b[0] >= 0
    (g, h), (lo, r) = sorted((a, b))
    assert g < h <= lo < r <= len(ink)
    swap = Folio(ink.cells[:g] + ink.cells[lo:r] + ink.cells[h:lo] + ink.cells[g:h] + ink.cells[r:])
    damaged = list(ink.cells)
    indices = []
    for j, (x, y) in enumerate(targets):
        at = next(u for u in range(x, y) if not ink.cells[u].text.isspace())
        damaged[at] = mark(i, j)
        indices.append(at)
    return swap, Folio(tuple(damaged)), indices


def prep():
    assert __debug__ and not SEAL.exists() and sha(PLAN) == SIGNED
    start = time.perf_counter()
    root = cpu()
    codec = StreamCodec.load(ASSETS / "bytes.json")
    spelling = Spellings(Tiles.load())
    roster = rank(codec)
    counts = Counter(r[0] for r in roster)
    print(len(roster), counts)
    assert len(roster) >= 96 and len(counts) >= 6
    asks = []
    refs = []
    publish = []
    fresh = set()
    lengths = defaultdict(list)
    with reader("test", pictures=False) as shelf:
        for i, (rec, donor) in enumerate(zip(roster, donors(roster), strict=True)):
            group, number, key, family, fields = rec
            doc = shelf.lookup(key)
            partner = shelf.lookup(roster[donor][2])
            assert family != partner.group
            page = doc.text()
            coords = observed(doc)
            a = pair(doc, group, codec)
            inputs = []
            spans = []
            facts = []
            receipts = []
            ink = spelling.render(page.encode())
            lengths["page"].append(len(ink))
            for j, item in enumerate(a):
                word = item["reference"]
                source = item["section"]
                k = item["field"]
                assert k == fields[j]
                begin, end = next(
                    (x, y)
                    for uid, label, s, x, y in coords
                    if uid == source and label == k and s == word
                )
                assert page[begin:end] == word
                span = ink.take(range(begin, end))
                assert spelling.bytes(span) == word.encode()
                q, z, style = request(i, j, doc, item)
                lengths["question"].append(len(q))
                lengths["answer"].append(len(word))
                lengths["prefix"].append(
                    len(codec.encode(q)) + len(codec.encode(page)) + len(codec.encode(doc.head))
                )
                receipts.append(
                    dict(
                        question=digest(q),
                        style=style,
                        language="zh" if z else "en",
                        label=k,
                        source=item["source"],
                        target=span.fingerprint,
                        chars=len(span),
                        in_question=normalized(word) in normalized(q),
                    )
                )
                inputs.append(q)
                facts.append(word)
                spans.append((begin, end))
            swap, alter, positions = variants(ink, spans, i)
            assert len(swap) == len(alter) == len(ink)
            original = {g.digest for g in ink.cells}
            for j, pos in enumerate(positions):
                sign = alter.cells[pos]
                assert sign.digest not in fresh | original and sign.text is None
                fresh.add(sign.digest)
                u, v = spans[j]
                receipts[j].update(mark=sign.digest, marked=alter.take(range(u, v)).fingerprint)
            obj = dict(
                i=i,
                group=group,
                family=family,
                rank=number,
                head=digest(doc.head),
                original=ink.fingerprint,
                exchanged=swap.fingerprint,
                marked=alter.fingerprint,
                donor=donor,
                questions=receipts,
            )
            asks.append(
                dict(
                    i=i,
                    title=doc.head,
                    questions=inputs,
                    page=page,
                    donor=partner.text(),
                    exchanged=swap.project(),
                    marks=positions,
                )
            )
            refs.append(dict(i=i, answers=facts, spans=spans))
            publish.append(obj)
    assert len(fresh) == len(roster) * 2 and len(set(x["family"] for x in publish)) == len(roster)
    write(INPUT, asks)
    write(TARGET, refs)
    write(
        SEAL,
        dict(
            plan=SIGNED,
            old=OLD,
            program=sha(__file__),
            private=sha(INPUT),
            key=sha(TARGET),
            test=sha(SHELF / "test.db"),
            sizes={
                k: dict(max=max(v), median=float(np.median(v)), total=sum(v)) for k, v in lengths.items()
            },
            groups=counts,
            cases=publish,
            resources=receipt(root, start),
        ),
    )
    print("sealed", sha(SEAL))


def read_inputs(pin):
    assert __debug__ and sha(SEAL) == pin
    s = read(SEAL)
    assert (
        s["private"] == sha(INPUT)
        and s["plan"] == SIGNED == sha(PLAN)
        and s["program"] == sha(__file__)
        and sha(SHELF / "test.db") == s["test"]
    )
    return read(INPUT)


if __name__ == "__main__":
    prep()
