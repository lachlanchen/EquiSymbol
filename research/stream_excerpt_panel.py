"""Bind titles and physical fields before fitting a new editorial model."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from time import perf_counter
import sys
import unicodedata
import orjson

from radial.stream_shelf import normalized
from radial.stream_edition import entry, portfolio, bind_plain, bind_page, CAPTIONS
from radial.stream_local_words import Line, lexicon
from radial.stream_codec import StreamCodec
from research import stream_dialogue_panel as previous
from research import stream_heritage as ink
from research import stream_illustrated_panel as older
from research import stream_edition_data as edition
from research.emit_stream_inline import cpu, receipt
from research.stream_questions import HAN
from research.stream_complete_sentences import facts
from research.stream_legend import EVIDENCE, ROOT, sha, write, read
from research.stream_history_pairs import h
from research.stream_shelf import SHELF, scan, reader

OUT = EVIDENCE / "excerpts"
HERE = ROOT / "excerpts"
PLAN = OUT / "selection.md"
REG = "93b215fee899134446526705afdf5cb230034e304d7dff44dabd5891ad83474f"
REPORT = OUT / "panel.json"
QUESTIONS = HERE / "questions.json"
ANSWER = HERE / "protected.json"
BLOCK = HERE / "blocks.json"
INK_REQ = EVIDENCE / "heritage/open/lookup/selection.json"
PUBLIC = {
    PLAN: REG,
    previous.REPORT: "a922b711b3fc6ab2add43186fc60b3d889271da0be295f21b467190f2da48ef0",
    INK_REQ: "c2210f5133747568f15d83f783da70a131510ee6d9d597d017c0d7b2eb8f3f6b",
    EVIDENCE / "shelf/fit.json": "22a5682db9ddd5c8e86d032b3d81c2679824e544545487446a95f1aec6c08cb6",
    older.PANEL: "37e2d2de593c755452f88ff253612ed9f8696bad915d23dd68b6685a28aad4f0",
    edition.CORPUS: "64933e3638d4883d7885697338b00a1019f9a7cda13681d918e3d55d74ce79d8",
}
FRAMES = (
    (
        "Help me read «@». $ I'd also like its marked pinyin, the character itself and a scan from every recorded stage in chronological order.",
        "I am looking at the character @. Can you give the head and its pronunciation in tone-marked Mandarin? $ Include a picture for each period, earliest first.",
        "For @, line up one real drawing per period from old to new. Add the head and pinyin with tones. $",
        "I'm making a card for @. I need the character, tone-marked pinyin and the full sequence of recorded forms in time order. $",
        "Please look up @ for me. $ I need to see how it was written at each stage from earliest to latest, plus the head and pronunciation with a tone mark.",
        "Take the case of @. Include a timeline using the actual pictures, the character and its Mandarin reading including tone. $",
        "Could I see every period of @ in pictures, oldest first, with the word itself and pinyin including tone? $",
        "$ My headword is @. Write it with its tone-marked pinyin and illustrate the timeline with one original example from each stage.",
    ),
    (
        "我们在做一张「@」的识字卡。$再把本字和标调拼音写上，按从古到今的顺序每个时期配一张原图。",
        "帮我查查@吧。标出这个字和普通话声调，把能查到的各阶段原图从早到晚排好。$",
        "我想了解一下@。$还需要本字、带调拼音、按年代先后排的各时期图片。",
        "请把@这个字的读音用带声调的拼音写在字旁边，再按时间顺序把收录的字形逐一给我看。$",
        "能不能给我讲讲@？$请附上本字和标调汉语拼音，再给个从古到今的图例，每个时代选一张。",
        "我查的汉字是@，需要本字、读音（带调）和一组按先后排的历史字形，别漏掉任何阶段。$",
        "$我说的是@字，回答时要有本字、标出声调的拼音和完整图集，请从最早的字形开始。",
        "@这个字我还不太熟，请给我看本字跟带声调的拼音，还想看看它各个时期的样子，用图依次展示。$",
    ),
)
TASK = (
    (
        (
            "For the meaning, quote the complete English Unihan definition with the source number.",
            "What does it mean? Give the full English definition from Unihan verbatim and cite its number.",
            "Please reproduce the Unihan definition in English with its reference number.",
            "Quote its English meaning exactly as Unihan gives it. Include the record number.",
        ),
        (
            "For the history of the form, quote the opening of Wiktionary's glyph origin in English with its source number.",
            "Where did its shape come from? Give the opening English sentences from Wiktionary on the glyph origin, quoting them with the record number.",
            "Please reproduce the beginning of the Wiktionary glyph origin passage in English with its reference number.",
            "Quote how Wiktionary introduces the origin of the written form in English. Include the record number.",
        ),
    ),
    (
        (
            "想知道它是什么意思，请引用完整的 Unihan 英文释义并附上来源编号。",
            "字义请用 Unihan 的英文定义原文，注明引用序号。",
            "这个字什么意思？请引 Unihan 的完整英文词义和资料号码。",
            "请摘录 Unihan 里解释字义的整条英文，带上出处编号。",
        ),
        (
            "想知道它的字形是怎么来的，请引用维基词典英文字源说明的开头并附上来源编号。",
            "字形的起源请用 Wiktionary 关于字源的开头几句英文原文，注明引用序号。",
            "这个字最初为什么写成这样？请引维基词典关于字形起源的英文开头和资料号码。",
            "请摘录 Wiktionary 里解释字形来历的开头几句英文，带上出处编号。",
        ),
    ),
)


def bindings():
    if not __debug__ or not all(sha(k) == v for k, v in PUBLIC.items()):
        raise ValueError("Unbound enrollment source")
    archived = read(ink.TEMP)["files"]
    assert sha(ink.TARGET / "test.jsonl") == archived["test.jsonl"]
    assert sha(ink.TARGET / "test.bits") == archived["test.bits"]
    assert sha(previous.PRIOR) == read(edition.CORPUS)["archive"][previous.PRIOR.name]
    assert sha(older.OMIT) == read(older.PANEL)["omitted"]
    return {
        str(k): sha(k)
        for k in [
            *PUBLIC,
            ink.TEMP,
            edition.CODEC,
            "research/stream_excerpt_panel.py",
            "research/stream_complete_sentences.py",
            "research/stream_heritage.py",
            "research/stream_dialogue_panel.py",
            "research/stream_referent_books.py",
            "research/stream_illustrated_panel.py",
            "research/stream_history_pairs.py",
            "research/stream_shelf.py",
            "radial/stream_edition.py",
            "radial/stream_local_words.py",
            "radial/stream_codec.py",
            "radial/stream_folio.py",
            "radial/stream_shelf.py",
        ]
    }


def excludes():
    """Only source fingerprints from concurrent studies. No pending keys or emissions.

    Use the pre-existing historical archive index to extend the public shape
    hashes to a removal list. Carry only hashes across that projection.
    """
    from radial.stream_folio import Glyph, png

    fam, asked, missing = previous.protect.excluded()
    other = read(older.OMIT)
    fam.update(other["families"])
    raw = set(other["images"])
    planes = set()
    records = set()
    prior = read(previous.REPORT)["panel"]
    for row in prior:
        raw.update(row["images"])
        planes.update(row["planes"])
        records.add(row["record"])
    ranks = {x["rank"]: x["image"] for x in read(INK_REQ)["ranks"]}
    omit = set()
    with (ink.TARGET / "test.bits").open("rb") as fp:
        for x in ink.roster("test"):
            k = h("ink-book/845001/" + x["sha"])
            if k not in ranks:
                continue
            original = ink.original(fp, x)
            el = Glyph.from_image(original)
            assert h(png(original)) == ranks.pop(k)
            omit.add(h(x["c"]))
            raw.add(el.digest)
            planes.add(previous.plane(el))
    assert not ranks and len(omit) == 256
    marks = set()
    with reader() as shelf:
        for _, p in scan(SHELF / "fit.db"):
            if not p.pictures:
                continue
            if h(p.head) in omit or h(p.text()) in records or p.group in fam or h(p.head) in missing:
                fam.add(p.group)
                marks.add(h(p.head))
                for el in previous.views(shelf, portfolio(p)):
                    raw.add(el.digest)
                    planes.add(previous.plane(el))
    assert omit <= marks
    return fam, missing | omit, raw, planes


def prompt(page, j, z, f):
    pattern = FRAMES[z][(j + z * 5) % 8]
    request = TASK[z][f][(j // 8 + z) % 4]
    return pattern.replace("@", page.head).replace("$", request)


def fits(encode, page, images, j, data):
    tone, meaning, origin = data
    prompt_len = answer_len = 0
    page_line = entry(page, images)
    for z in range(2):
        for f, target in enumerate((meaning, origin)):
            q = prompt(page, j, z, f)
            t = bind_plain(encode, q, answer=page.head, title=True)
            text = [page.head + " " + tone.cite()]
            for i, item in enumerate(images):
                text.extend(("\n" + CAPTIONS[item["stage"]][z] + " ", i))
            text.extend(("\n", target.cite()))
            a = bind_page(encode, q, page_line, Line(tuple(text)))
            prompt_len = max(prompt_len, len(a.prompt))
            answer_len = max(answer_len, len(a.target))
            if (
                len(t.prompt) + 95 > 1024
                or len(t.target) > 96
                or len(a.prompt) + 255 > 1024
                or len(a.target) > 256
            ):
                return None
    return prompt_len, answer_len


def available(blocked, absent, seen):
    stats = Counter()
    rows = [[], []]
    for title, page in scan(SHELF / "fit.db"):
        if not page.pictures:
            continue
        stats["pictures"] += 1
        if (
            page.head != title
            or not HAN.fullmatch(title)
            or normalized(title) != title
            or unicodedata.normalize("NFKC", title) != title
            or not portfolio(page)
        ):
            continue
        stats["one_han"] += 1
        tone, m, e = facts(page)
        stats["tone"] += int(tone is not None)
        stats["meaning"] += int(m is not None)
        stats["origin"] += int(e is not None)
        for sec in page.sections:
            if (
                sec["source"] == "glyph-origin"
                and sec["head"] == title
                and sec["facts"].get("glyph origin")
            ):
                clipped = "glyph origin" in sec["abridged"]
                stats["any_account"] += 1
                stats["shortened_account"] += int(clipped)
                stats["recovered_opening"] += int(clipped and e is not None and e.shortened)
                break
        if not (tone and m and e) or m.body in e.body and m.cite() in e.cite() or m.body == e.body:
            continue
        stats["all_fields"] += 1
        if page.group in blocked or h(title) in absent:
            stats["old"] += 1
            continue
        rank = h("excerpts/848101/" + page.group + "/" + title)
        rows[int(e.shortened)].append((page.group in seen, rank, title))
    for a in rows:
        a.sort()
    return rows, stats


def enroll():
    prior = {orjson.loads(line)["group"] for line in previous.PRIOR.open("rb")}
    blocked, absent, raw, units = excludes()
    pools, c = available(blocked, absent, prior)
    encode = lexicon(StreamCodec.load(edition.CODEC))
    order = []
    for L in pools:
        order.append(iter(L))
    keys, questions, public = [], [], []
    omit = {"families": set(blocked), "heads": set(absent), "planes": set(units), "raw": set(raw)}
    with reader() as shelf:

        def take(k):
            while True:
                spec = next(order[k], None)
                if spec is None:
                    return False
                seen, rank, title = spec
                p = shelf.lookup(title)
                if p.group in omit["families"]:
                    c["family_repeat"] += 1
                    continue
                data = facts(p)
                pictures = portfolio(p)
                tiles = previous.views(shelf, pictures)
                g = [x.digest for x in tiles]
                b = [previous.plane(x) for x in tiles]
                if (
                    len(set(g)) != len(g)
                    or len(set(b)) != len(b)
                    or omit["raw"].intersection(g)
                    or omit["planes"].intersection(b)
                ):
                    c["shared_picture"] += 1
                    continue
                j = len(keys)
                size = fits(encode, p, pictures, j, data)
                if size is None:
                    c["length"] += 1
                    continue
                req = []
                for z in range(2):
                    for f in range(2):
                        q = prompt(p, j, z, f)
                        msg = dict(id=len(questions), article=j, language=z, task=f, sha=h(q))
                        questions.append(dict(**msg, question=q))
                        req.append(msg)
                ident = dict(
                    index=j,
                    rank=rank,
                    prior=seen,
                    clipped=bool(k),
                    record=h(p.text()),
                    pictures=g,
                    planes=b,
                    prompt_max=size[0],
                    reply_max=size[1],
                )
                keys.append(
                    dict(
                        **ident,
                        head=title,
                        family=p.group,
                        tone=asdict(data[0]),
                        meaning=asdict(data[1]),
                        origin=asdict(data[2]),
                    )
                )
                public.append(dict(**ident, questions=req))
                omit["families"].add(p.group)
                omit["heads"].add(h(title))
                omit["planes"].update(b)
                omit["raw"].update(g)
                return True

        for _ in range(160):
            take(1)
            take(0)
        while len(keys) < 320 and (take(1) or take(0)):
            pass
    assert len({q["sha"] for q in questions}) == len(questions) == 4 * len(keys)
    result = dict(
        counts=dict(c),
        pool=[len(x) for x in pools],
        n=len(keys),
        eligible=len(keys) >= 64,
        requalified=sum(p["clipped"] for p in public),
        previous=sum(p["prior"] for p in public),
        pictures=sum(len(x["pictures"]) for x in keys),
        roster=public,
    )
    return result, questions, keys, {k: sorted(v) for k, v in omit.items()}


def sources(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Need an external digest")
    r = read(REPORT)
    assert (
        r["bindings"] == bindings()
        and r["eligible"]
        and sha(QUESTIONS) == r["questions"]
        and sha(BLOCK) == r["blocks"]
    )
    q = read(QUESTIONS)
    assert len(q) == 4 * r["n"]
    for a, x in zip(q, (t for row in r["roster"] for t in row["questions"]), strict=True):
        assert dict(**x, question=a["question"]) == a and h(a["question"]) == a["sha"]
    return r, q


def main(reg):
    start = perf_counter()
    cg = cpu()
    assert reg == REG and not any(p.exists() for p in (REPORT, QUESTIONS, ANSWER, BLOCK))
    startfiles = bindings()
    r, q, k, b = enroll()
    write(QUESTIONS, q)
    write(ANSWER, k)
    write(BLOCK, b)
    assert bindings() == startfiles
    r.update(
        bindings=startfiles,
        questions=sha(QUESTIONS),
        protected=sha(ANSWER),
        blocks=sha(BLOCK),
        cost=receipt(cg, start),
    )
    write(REPORT, r)
    print(
        "sealed",
        sha(REPORT),
        {i: x for i, x in r.items() if i not in ("roster", "bindings")},
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
