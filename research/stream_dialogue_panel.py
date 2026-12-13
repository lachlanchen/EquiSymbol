"""Disjoint families and ordered question pairs. Public output has no names or source wording."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from time import perf_counter
import sys
import unicodedata
from PIL import Image
from radial.stream_edition import portfolio, CAPTIONS
from radial.stream_folio import Glyph
from radial.stream_atlas import normalize, luminance
from research import stream_referent_books as protect
from research import stream_edition_data as edition
from research import stream_history_pairs as history
from research import stream_referents as earlier
from research import stream_transfer_sources as cases
from research.stream_legend import EVIDENCE, ROOT, read, write, sha
from research.stream_shelf import reader, SHELF, scan, PUBLIC
from research.emit_stream_inline import cpu, receipt
from research.stream_history_pairs import h

OUT = EVIDENCE / "glyph-dialogue"
LOCAL = ROOT / "glyph-dialogue"
PLAN = OUT / "design.md"
PIN = "eb35ef5695654456c1e53aa859ac25847e1543543d34712e332b417dfca6a902"
REPORT = OUT / "panel.json"
ASK = LOCAL / "questions.json"
KEY = LOCAL / "protected.json"
PRIOR = edition.DIR / "fit.jsonl"

TARGET = 256
BINDINGS = (
    PLAN,
    PUBLIC / "fit.json",
    earlier.RESERVE,
    earlier.EXCLUSIONS,
    cases.HOLD,
    edition.CORPUS,
    "research/stream_dialogue_panel.py",
    "research/stream_edition_data.py",
    "research/stream_referent_books.py",
    "research/stream_history_pairs.py",
    "radial/stream_folio.py",
    "radial/stream_edition.py",
    "radial/stream_atlas.py",
)
FRAMES = (
    (
        "I'm writing about {c}. How is it pronounced? Print the character with its tone-marked pinyin, show its {a} and then its {b} form, and quote a line about its formation in English with the source number.",
        "I need an example of {a} followed by {b} for the character {c}. Put one image of each in your answer. Include {c}, pinyin with tone and an English quotation on how it was formed with the number of its source.",
        "Please trace the word {c} for me. Include the head and its tone in pinyin. Two images in order, {a} before {b}. Add a numbered English source quotation on its origin.",
        "When I see {c}, what do the old forms actually look like? {a} first, {b} next. Give the modern character, pinyin including the tone, and a short English quotation on the origin citing its source number.",
        "Could you put together an illustrated note on {c} for a learner? Give the character with tone marks on the pinyin, one {a} image and one {b} image in that order, plus an English quote about its construction with a source number.",
        "Can you help with a reading card? The character is {c}. Give it in print with marked pinyin and an English quote on its formation with the reference number. Show two original forms in sequence, {a}, {b}.",
        "Which drawings for {c} should I use to illustrate {a} and {b}, respectively? Show both in that order. Write the headword and Mandarin reading with its tone. Quote a numbered source about the origin in English.",
        "Let me see two early forms side by side in reading order. First {a}, then {b}. I mean the character {c}. Give the head, tone-marked pinyin and an English extract about its construction with the source number.",
    ),
    (
        "我在读古书，碰到一个{c}字。请把本字和带调拼音写出来，配两张原图，先{a}再{b}，并引一段英文构形说明，注明资料编号。",
        "做一张{c}的字源卡好吗？要有现代字形、标调拼音、{a}和{b}各一幅（按这个顺序），再用英文原文说明构字，附上出处编号。",
        "能给我看看{c}的旧字形吗？第一幅用{a}，第二幅用{b}。请写本字和带声调的拼音，另摘录英文来历并给出文献编号。",
        "想知道{c}怎么读又怎么写，麻烦把字和拼音声调注明。按{a}、{b}的顺序把两张真图放进答案里，并引用带来源编号的英文造字说明。",
        "要比较{a}跟{b}，查的字是「{c}」。依次展示两张原图，带上本字和有声调的汉语拼音，用英文摘录一条造字依据并标号。",
        "请引用一段介绍{c}来源的英文资料，附资料编号。写上这个字和标调拼音，再给我图，{a}排在{b}前面，各一幅。",
        "给初学者讲讲{c}这个字。配图先用{a}，后用{b}。列出本字、带调拼音和一段英文构形原文，带上来源编号。",
        "按顺序取两件字样，{a}一件，{b}一件。问的是{c}。把本字和标调拼音也发来，再引用带出处编号的英文字源资料。",
    ),
)


def views(shelf, images):
    output = []
    for pic in images:
        with Image.open(BytesIO(shelf.picture(pic))) as im:
            output.append(Glyph.from_image(im))
    return output


def plane(g):
    return h(normalize(luminance(g)).tobytes())


def bindings():
    if (
        not __debug__
        or sha(PLAN) != PIN
        or sha(PUBLIC / "fit.json") != history.FIXED[PUBLIC / "fit.json"]
    ):
        raise ValueError("Source intervention has not been registered")
    assert sha(earlier.RESERVE) == "7c407dd9ac6d04df3eae3a72d5a9c0c663952f41af2552dd2befb49dbf9c3d7b"
    assert (
        sha(cases.PANEL) == earlier.OLD
        and sha(edition.CORPUS) == "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8"
    )
    assert read(earlier.RESERVE)["exclusions"] == sha(earlier.EXCLUSIONS)
    assert read(cases.PANEL)["excluded"] == sha(cases.HOLD)
    assert sha(PRIOR) == read(edition.CORPUS)["archive"][PRIOR.name]
    return {str(p): sha(p) for p in BINDINGS}


def enroll():
    import orjson

    old = {orjson.loads(line)["group"] for line in PRIOR.open("rb")}
    blocked, prev, absent = protect.excluded()
    candidates = []
    counts = Counter()
    for key, p in scan(SHELF / "fit.db"):
        if (
            p.head != key
            or len(p.head) != 1
            or len(p.pictures) < 2
            or p.head != unicodedata.normalize("NFKC", p.head)
            or not p.head.isprintable()
        ):
            continue
        counts["several"] += 1
        if p.group in blocked or h(key) in absent:
            counts["blocked"] += 1
            continue
        tone, origin, _ = edition.references(p)
        if tone is None or origin is None or len(portfolio(p)) < 2:
            continue
        candidates.append((h("dialogue/842000/" + p.group + "/" + p.head), key))
    counts["eligible"] = len(candidates)
    keys, ask, report = [], [], []
    raw = set()
    marks = set()
    with reader() as shelf:
        for rank, key in sorted(candidates):
            p = shelf.lookup(key)
            if p.group in blocked:
                continue
            images = portfolio(p)
            assert p.head == key and all(x["c"] == p.head for x in images)
            crop = views(shelf, images)
            digests = [x.digest for x in crop]
            norm = list(map(plane, crop))
            if len(set(digests)) < len(images) or len(set(norm)) < len(images):
                counts["collision"] += 1
                continue
            if raw.intersection(digests) or marks.intersection(norm):
                counts["shared"] += 1
                continue
            tone, origin, _ = edition.references(p)
            k = len(keys)
            order = sorted(
                range(len(images)),
                key=lambda i: h("dialogue/842001/" + p.head + "/" + images[i]["stage"]),
            )[:2]
            tag = dict(
                index=k,
                record=h(p.text()),
                images=digests,
                planes=norm,
                rank=rank,
                order=order,
                prior=p.group in old,
            )
            keys.append(
                dict(**tag, head=key, family=p.group, pronunciation=tone.text, statement=origin.quote())
            )
            queries = []
            for z in range(2):
                f = (k + 3 * z) % 8
                for rev in range(2):
                    a, b = [CAPTIONS[images[j]["stage"]][z] for j in order[:: 1 - 2 * rev]]
                    query = FRAMES[z][f].format(c=p.head, a=a, b=b)
                    assert h(query) not in prev
                    prev.add(h(query))
                    row = dict(example=len(ask), index=k, language=z, form=f, reverse=rev, sha=h(query))
                    queries.append(row)
                    ask.append(dict(**row, question=query))
            report.append(dict(**tag, queries=queries))
            counts[origin.field] += 1
            counts["prior_writer_fit"] += int(tag["prior"])
            counts["illustrations"] += len(images)
            counts["families"] += 1
            blocked.add(p.group)
            raw.update(digests)
            marks.update(norm)
            if len(keys) == TARGET:
                break
    return keys, ask, report, dict(counts)


def inputs(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Expected an independent panel digest")
    info = read(REPORT)
    assert info["bindings"] == bindings() and info["eligible"]
    assert sha(ASK) == info["sources"]
    data = read(ASK)
    assert len(data) == info["counts"]["families"] * 4
    for row, meta in zip(data, (x for p in info["panel"] for x in p["queries"]), strict=True):
        assert {**meta, "question": row["question"]} == row and h(row["question"]) == row["sha"]
    return data


def exclude(pin):
    inputs(pin)
    info = read(REPORT)
    assert sha(KEY) == info["protected"]
    records = read(KEY)
    return (
        {p["family"] for p in records},
        {g for p in records for g in p["planes"]},
        {p["head"] for p in records},
    )


def main(pin):
    start = perf_counter()
    cg = cpu()
    assert pin == PIN and not any(p.exists() for p in (ASK, KEY, REPORT))
    sources = bindings()
    keys, questions, report, count = enroll()
    write(KEY, keys)
    write(ASK, questions)
    write(
        REPORT,
        dict(
            bindings=sources,
            protected=sha(KEY),
            sources=sha(ASK),
            counts=count,
            panel=report,
            eligible=len(keys) >= 64,
            cost=receipt(cg, start),
        ),
    )
    print(sha(REPORT), count, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
