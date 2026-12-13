"""Prospective literal, absent, paired source and two-picture boundary tests."""

from __future__ import annotations
from collections import defaultdict, Counter
from time import perf_counter
import re
from research import stream_phrase_panel as previous
from research import stream_quotation_panel as quotes
from research import stream_phrase_queries as real
from research.stream_legend import read, write, sha
from research.stream_shelf import scan, reader, SHELF, PUBLIC as INDEX, LABELS
from research.stream_illustrated_panel import OMIT
from research.stream_history_pairs import h, STAGES
from research.emit_stream_inline import cpu, receipt
from radial.stream_shelf import normalized
from radial.stream_codec import StreamCodec
from radial.stream_actions import Spellings
from radial.stream_raster import Tiles

HOME = previous.HOME.parent / "boundaries"
PUB = previous.PUB.parent / "boundaries"
PANEL = PUB / "selection.json"
INPUT = HOME / "inputs.json"
TRUTH = HOME / "answers.json"
HOLD = HOME / "excluded.json"
POLICY = "ad68f7be1087f6afdf03d98441f2aabe87b96dd726dee5ddf4c05aac35dd0574"
ANCHOR = "693e1acd479fd8eecc1b3ba2632d39d01bc16980b7b8bec5b20107073e720e54"
PAIRS = "0b55b81327ac15ad4766f6c4fc876ecba1e909737b255759426448b3968d1b9b"
PRACTICE = ("direct", "drawing", "first", "last")
ENGLISH = ("word-en", "word-zh")
SEARCH = ("listed", "absent")
Q = ("quotation-a", "quotation-b")
SECTIONS = SEARCH + Q + ENGLISH + PRACTICE
ASSETS = [
    "research/stream_boundary_panel.py",
    "research/stream_quotation_panel.py",
    "research/stream_entry_pairs.py",
    "research/stream_history_pairs.py",
    "research/stream_phrase_panel.py",
    "research/stream_phrase_queries.py",
    "research/stream_illustrated_panel.py",
    "research/stream_shelf.py",
    "radial/stream_shelf.py",
    str(INDEX / "test.json"),
    str(INDEX / "fit.json"),
    "models/glyph-stream/bytes.json",
]

HISTORY = (
    (
        "I'm making a note on {t}. Which modern character and tone-marked pinyin belong here? Show its {a} and then its {b} form. Include how it came about.",
        "Please name {t} in modern Chinese, with the tone in pinyin. I'd like pictures in sequence, {a} followed by {b}, and a line on the origin.",
        "How would you write {t} today? Include its pinyin with tone and tell me its origin, with {a} and {b} pictures in that order.",
        "I wonder how {t} got its shape. Give the character, pinyin with tone and forms in this order, {a} then {b}.",
    ),
    (
        "想弄懂{t}的演变。请列出现代字和带声调的拼音，配上{a}和{b}两张原图，依次排好，再说说字源。",
        "对照{a}再看{b}，给我{t}的这两幅图，写明今字、带调拼音和造字来历。",
        "我在查{t}，想知道它的现代写法和拼音声调。给我看{a}、{b}的图片，按这个顺序放，再讲一下来源。",
        "能否介绍一下{t}的来历？现代汉字和标调的读音都请写出来，再依次给{a}与{b}的图。",
    ),
)
LEX = (
    (
        "Can you explain where {w} comes from?",
        "How far back does the story of {w} go?",
        "I wonder how {w} came to mean what it does.",
        "Which language did the word {w} originally belong to?",
        "When did {w} become a word in English?",
        "Could I get a little background on {w} as a word?",
        "Is there much known about the ancestry of {w}?",
        "What lies behind the English term {w}?",
    ),
    (
        "能谈谈英语里为什么会有{w}这个词吗？",
        "我想弄清{w}这个英语单词的历史。",
        "{w}一词在英语里是怎么出现的？",
        "可以解释英文单词{w}的来源吗？",
        "英语中{w}是不是外来词？",
        "想查查{w}的英语词源。",
        "请讲一讲英文的{w}一词从何而来。",
        "英语词汇{w}最初出自哪种语言？",
    ),
)
EXCERPTS = (
    (
        "In the entry on {w}, what does {s} give for {f}? Copy that field exactly.",
        "I am checking {s}. Quote {f} from its entry for {w} without a heading.",
        "Read the {s} entry for {w} and give just the complete wording of {f}.",
        "For {w}, please transcribe {f} from {s}. Return the words in this field alone.",
    ),
    (
        "麻烦查一下{s}中{w}这一条，只抄出{f}栏的原文。",
        "想核对{w}的记载，逐字引用{s}里的{f}即可。",
        "找出{s}所载的{w}，别加说明，照抄其中的{f}。",
        "翻到{w}这条，把{s}里的{f}那一项按原文摘出来。",
    ),
)


def bindings():
    prev = previous.verify(ANCHOR)
    assert __debug__ and sha(PUB / "plan.md") == POLICY
    assert sha(quotes.SEAL) == PAIRS and sha(quotes.PUBLIC_DATA) == quotes.OLD
    for s in ("fit", "test"):
        assert sha(SHELF / (s + ".db")) == read(INDEX / (s + ".json"))["index"]
    return dict(
        policy=POLICY,
        preceding=ANCHOR,
        quotations=PAIRS,
        old=quotes.OLD,
        omitted=prev["excluded"],
        original=real.ORIGINAL,
        files={str(k): sha(k) for k in ASSETS},
    )


def screens():
    state = read(previous.BLOCK)
    blocked = set(state["families"])
    used = set(state["queries"])
    for s in read(quotes.PUBLIC_DATA)["splits"].values():
        for item in s["cases"]:
            blocked.add(item["family"])
            used.update(v["question_sha"] for v in item["questions"])
    for item in read(quotes.SEAL)["cases"]:
        blocked.add(item["family"])
        used.update(v["question"] for v in item["questions"])
    return blocked, used


def natural(shelf, blocked, used):
    best = [{}, {}]
    stat = Counter()
    for origin, i, qid, s in real.records("en"):
        stat["all"] += 1
        found = real.literal("en", s)
        if not found or h(s) in used:
            continue
        word, start, rule = found
        assert s[start : start + len(word)] == word
        page = shelf.lookup(word)
        key = normalized(word)
        family = page.group if page else h("missing-title/" + key)
        if family in blocked:
            continue
        rank = h("readers-v1/en/" + key + "/" + origin + "/" + qid)
        part = int(page is None)
        stat[SEARCH[part]] += 1
        item = (rank, word, s, origin, i, qid, rule, start)
        best[part][family] = min(best[part].get(family, item), item)
    output = {}
    for route, tbl in zip(SEARCH, best, strict=True):
        stat[route + "_families"] = len(tbl)
        output[route] = sorted((item, fam) for fam, item in tbl.items())[:128]
    return output, stat


def second(codec, blocked):
    pools = defaultdict(list)
    for name, page in scan(SHELF / "test.db"):
        text = page.text()
        if (
            page.group in blocked
            or quotes.HAZARD.search(text)
            or quotes.LOOP.search(text)
            or "\x00" in text
            or "\ufffd" in text
        ):
            continue
        for kind in quotes.patterns(page.head):
            pieces = quotes.pair(page, kind, codec)
            if pieces:
                rank = quotes.digest(["entry-pair-1", "test", kind, name])
                pools[kind].append((rank, name, page.group, tuple(v["field"] for v in pieces)))
    unavailable = set(blocked)
    output = []
    for kind in quotes.CHOICES:
        n = 0
        for row in sorted(pools[kind]):
            if row[2] in unavailable:
                continue
            unavailable.add(row[2])
            output.append((kind, *row))
            n += 1
            if n == 24:
                break
    return output


def lexical(blocked):
    best = {}
    for name, page in scan(SHELF / "test.db"):
        if page.group in blocked or not re.fullmatch("[a-zA-Z]{3,24}", page.head):
            continue
        if any(
            s["head"] == page.head
            and s["source"] == "english-history"
            and s["facts"].get("origin")
            and "origin" not in s["abridged"]
            for s in page.sections
        ):
            rank = (h("boundary-word/" + name), page.head)
            best[page.group] = min(rank, best.get(page.group, rank))
    return sorted((r, name, fam) for fam, (r, name) in best.items())


def pictures(shelf, blocked):
    from research.stream_phrase_panel import old

    names = {v["family"] for part in read(old.EXCLUDED)["splits"].values() for v in part["cases"]}
    names.update(p.group for c in "山人日水明馬马保" if (p := shelf.lookup(c)))
    rows, counts = old.enroll(shelf, old.roster("test"), names)
    assert counts == previous.validate(previous.OLD)["initial"]
    used = set(read(OMIT)["images"])
    for prior in read(previous.PANEL)["illustrated"]:
        used.update([prior["rgba"], *prior["target_sha"]])
    seen = set()
    picks = []
    with (old.TARGET / "test.bits").open("rb") as fp:
        for row in sorted(
            rows, key=lambda r: int(h("illustrated-calibration-v1/" + r["family"])[:8], 16) % 20 != 0
        ):
            if row["family"] in blocked or row["family"] in seen:
                continue
            i = len(picks)
            source, answer, item = old.make(shelf, fp, i, row)
            if used.intersection([item["rgba"], *item["target_sha"]]):
                continue
            used.update([item["rgba"], *item["target_sha"]])
            seen.add(row["family"])
            d = -1 if i & 2 else 1
            # Make fresh lists to avoid aliasing the key and the public record.
            public = dict(
                item, target_sha=item["target_sha"][::d], answer_classes=item["answer_classes"][::d]
            )
            key = dict(answer, items=answer["items"][::d], targets=answer["targets"][::d])
            assert public["target_sha"] == key["targets"]
            assert public["answer_classes"] == [v["stage"] for v in key["items"]]
            picks.append((source, key, public))
            if len(picks) == 128:
                break
    return picks


def inputs(pin):
    if not pin or sha(PANEL) != pin:
        raise ValueError("Unrecognised selection")
    info = read(PANEL)
    assert info["bindings"] == bindings()
    assert info["inputs"] == sha(INPUT) and info["blocks"] == sha(HOLD)
    values = read(INPUT)
    for expected, actual in zip(info["cases"], values, strict=True):
        tag = actual["tag"]
        assert all(expected[k] == v for k, v in tag.items())
        body = actual["body"]
        assert expected["sha"] == h(body.get("sentence", body.get("question")))
        assert expected["image"] == body.get("rgba")
    return values


def main():
    begin = perf_counter()
    cpu_limit = cpu()
    assert not PANEL.exists() and not HOME.exists()
    pins = bindings()
    blocked, held = screens()
    earlier = set(held)
    cases = []
    obs = []
    truth = []
    public = []
    addresses = []
    refs = []
    widths = Counter()
    codec = StreamCodec.load("models/glyph-stream/bytes.json")
    spelling = Spellings(Tiles.load())

    def reserve(route, i, z, group, question, word, *, img=None, **details):
        side = "test" if route in ENGLISH + Q else "fit"
        assert question.isprintable() and 0 < len(question) <= 256 and h(question) not in earlier
        if img is None:
            assert h(question) not in held
        held.add(h(question))
        tag = dict(route=route, ordinal=i, language=z, group=group, view="drawing" if img else "direct")
        extra = previous.image(img) if img else {}
        body = dict(question=question, **extra) if img else dict(sentence=question)
        cases.append(
            dict(**tag, index=side, sha=h(question), image=extra.get("rgba"), title=h(word), **details)
        )
        obs.append(dict(tag=tag, body=body))
        truth.append(word)
        widths[route] = max(widths[route], len(question))

    with reader() as shelf:
        searches, stat = natural(shelf, blocked, held)
        for kind, members in searches.items():
            for j, ((rank, word, q, origin, index, qid, rule, start), family) in enumerate(members):
                assert family not in blocked and bool(shelf.lookup(word)) == (kind == "listed")
                blocked.add(family)
                reserve(
                    kind,
                    j,
                    "en",
                    family,
                    q,
                    word,
                    rank=rank,
                    origin=origin,
                    index_in_source=index,
                    id=h(qid),
                    rule=rule,
                    start=start,
                )
        print("search", stat, flush=True)
        roster = second(codec, blocked)
        groups = Counter()
        with reader("test", pictures=False) as other:
            for n, (row, donor) in enumerate(zip(roster, quotes.donors(roster), strict=True)):
                kind, rank, key, fam, fields = row
                doc = other.lookup(key)
                alternate = other.lookup(roster[donor][2])
                assert fam == doc.group and fam not in blocked
                blocked.add(fam)
                groups[kind] += 1
                page = doc.text()
                ink = spelling.render(page.encode())
                spans = []
                words = []
                meta = []
                prompts = []
                i = 170 + n
                for j, r in enumerate(quotes.pair(doc, kind, codec)):
                    t = (n + j) % 2
                    field = r["field"]
                    source = r["source"]
                    assert field == fields[j]
                    word = r["reference"]
                    a, b = next(
                        (x, y)
                        for uid, label, value, x, y in quotes.observed(doc)
                        if uid == r["section"] and field == label and value == word
                    )
                    target = ink.take(range(a, b))
                    assert spelling.bytes(target) == word.encode()
                    spans.append([a, b])
                    words.append(word)
                    q = EXCERPTS[t][(n // 2 + 2 * j) % 4].format(
                        w=quotes.bracket(doc.head, n + j * 2), s=LABELS[source], f=field
                    )
                    reserve(Q[j], n, ["en", "zh"][t], fam, q, doc.head)
                    prompts.append(q)
                    meta.append(
                        dict(
                            question=h(q),
                            label=field,
                            source=source,
                            target=target.fingerprint,
                            in_prompt=normalized(word) in normalized(q),
                        )
                    )
                exchanged, marked, indices = quotes.variants(ink, spans, i)
                for r, (a, b) in zip(meta, spans, strict=True):
                    r["marked"] = marked.take(range(a, b)).fingerprint
                public.append(
                    dict(
                        i=i,
                        group=kind,
                        family=fam,
                        rank=rank,
                        head=h(doc.head),
                        original=ink.fingerprint,
                        exchanged=exchanged.fingerprint,
                        marked=marked.fingerprint,
                        donor=donor,
                        questions=meta,
                    )
                )
                addresses.append(
                    dict(
                        i=i,
                        title=doc.head,
                        questions=prompts,
                        page=page,
                        exchanged=exchanged.project(),
                        marks=indices,
                        donor=alternate.text(),
                    )
                )
                refs.append(dict(i=i, answers=words, spans=spans))
            print("paired", groups, flush=True)
            pool = lexical(blocked)
            for i, (rank, word, fam) in enumerate(pool[:128]):
                assert fam not in blocked and other.lookup(word).group == fam
                blocked.add(fam)
                for j, kind in enumerate(ENGLISH):
                    q = LEX[j][i % len(LEX[j])].format(w=word)
                    reserve(kind, i, ["en", "zh"][j], fam, q, word, rank=rank)

        art = pictures(shelf, blocked)
        src = []
        gallery = []
        for i, (x, g, v) in enumerate(art):
            w = x["typed"]
            z = i % 2
            family = v["family"]
            nextw = art[(i + 1) % len(art)][0]["typed"]
            assert family not in blocked and w != nextw and family == shelf.lookup(w).group
            blocked.add(family)
            a, b = [STAGES[s][z] for s in v["answer_classes"]]
            style = HISTORY[z][i // 4 % 4]
            d = ("the pictured character", "图片里的字")[z]
            text = style.format(t=w, a=a, b=b)
            prompt = style.format(t=d, a=a, b=b)
            reserve("direct", i, v["language"], family, text, w)
            reserve("drawing", i, v["language"], family, prompt, w, img=x)
            for k, kind in enumerate(("first", "last")):
                label = (("first", "second"), ("第一个", "第二个"))[z][k]
                request = (
                    f"Of {w} and {nextw}, whose form do I mean if I ask for the {label} one? Tell me its history."
                    if not z
                    else f"{w}和{nextw}这两个字，我关心的是{label}。它的字形是怎么演变的？"
                )
                reserve(kind, i, v["language"], family, request, [w, nextw][k])
            src.append(g)
            gallery.append(
                {
                    k: v[k]
                    for k in (
                        "id",
                        "family",
                        "rgba",
                        "sha",
                        "original_source",
                        "original_class",
                        "answer_classes",
                        "target_sha",
                        "match_rank",
                    )
                }
            )
        print("origins", len(pool), "illustrated", len(art), flush=True)
    assert len(cases) == len(set((i["sha"], i["image"]) for i in cases)) == len(truth)
    assert pins == bindings()
    n = Counter(m["route"] for m in cases)
    HOME.mkdir(parents=True)
    write(INPUT, obs)
    write(
        HOLD,
        dict(
            families=sorted(blocked),
            queries=sorted(held),
            unavailable=sorted(
                h(normalized(w)) for w, m in zip(truth, cases, strict=True) if m["route"] == "absent"
            ),
        ),
    )
    write(TRUTH, dict(words=truth, addresses=addresses, spans=refs, art=src))
    write(
        PANEL,
        dict(
            bindings=pins,
            inputs=sha(INPUT),
            blocks=sha(HOLD),
            truth=sha(TRUTH),
            search=stat,
            eligible_origins=len(pool),
            paired=groups,
            lengths=widths,
            counts=n,
            repeated_drawing_prompts=len(cases) - len({i["sha"] for i in cases}),
            quotations=public,
            illustrated=gallery,
            cases=cases,
            resources=receipt(cpu_limit, begin),
        ),
    )
    print("sealed", sha(PANEL), n, flush=True)


if __name__ == "__main__":
    main()
