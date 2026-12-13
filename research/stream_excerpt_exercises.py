"""Teacher material for a native dictionary writer. Never imported by the runtime."""

from __future__ import annotations
from dataclasses import dataclass
import random

from radial.stream_edition import CAPTIONS, portfolio
from radial.stream_local_words import Line
from radial.stream_shelf import normalized
from research.stream_questions import Fact, available, prompt, subject, HAN, HISTORY
from research.stream_complete_sentences import facts
from research.stream_edition_data import Exercise, exercises, sections
from research.stream_history_pairs import h
from research.stream_entry_pairs import pair, patterns
from research.stream_shelf import LABELS


@dataclass(frozen=True)
class Lesson:
    split: str
    example: Exercise
    cut: bool = False


EXACT = (
    (
        "I want {w}, {s}. Please copy the {f} field, nothing else.",
        "Give the exact value of {f} from {s} for {w}. Omit the heading.",
        "In {w} under {s}, what does “{f}” say? Just the value.",
        "Could you return only the {f} text in {s} under {w}?",
        "{w} / {s} / {f}. Verbatim with no additions.",
        "Get {s} for {w}. Reproduce the {f} by itself, just as printed.",
        "How does {s} list {f} for {w}? I want only the field contents.",
    ),
    (
        "找一下{w}的{s}条目，只抄出{f}的值，不要标题。",
        "麻烦你把{s}下{w}的「{f}」原样写出，其他都不要。",
        "{w}，{s}，{f}。只要原文。",
        "请查{w}的{s}资料，请把“{f}”的内容照抄出来，别加说明。",
        "给我{s}中{w}条目{f}一项的值，不附加其他内容。",
        "想看字典里的{w}。从{s}提取{f}，只留原文。",
        "帮我原样写出{w}的{s}记录中{f}这部分，不要加栏名。",
    ),
)
SOUND = (
    (
        "Show me the word {w} and its Mandarin reading with tones.",
        "For {w}, include the character with tone-marked pinyin.",
        "The head is {w}. Give it with its pronunciation in pinyin.",
        "I also need to know how {w} is read, with the tone.",
        "Show both {w} and its pinyin with tone marks.",
        "Please write {w} along with its Mandarin sound.",
    ),
    (
        "请写本字{w}和标调的汉语拼音。",
        "帮我查一下{w}，需要汉字和读音（注上声调）。",
        "想学{w}，写上这个字和带声调的拼音。",
        "同时写出{w}及其普通话读音。",
        "查{w}，注明本字与拼音声调。",
        "请教一下{w}怎么读？请在字旁标出拼音和声调。",
    ),
)
TIMELINE = (
    (
        "Illustrate its history with one original form per stage.",
        "Arrange all its pictures in historical order.",
        "Include one original picture from each period, oldest to newest.",
        "Let me see one drawing for every age, in order.",
        "Show the script history with all the pictures, in sequence.",
        "Please illustrate each period from the earliest one to the latest.",
    ),
    (
        "请把各个时期的字形按年代顺序配上原图。",
        "把字形照时间排好，每个时期一幅。",
        "希望看到完整的演变图，从早期到晚期依次排列。",
        "把图片按历史顺序排一下。",
        "各个朝代的写法都用图表示，按顺序来。",
        "字形演变要配图，每个阶段用一张，从早到晚。",
    ),
)
REQUEST = (
    (
        (
            "Quote its meaning from Unihan.",
            "What does it mean according to Unihan? Copy the definition.",
            "I'd like its exact English definition.",
            "Please quote the entire English meaning from this dictionary.",
            "Give its English definition exactly as the Unihan entry has it.",
            "Copy the meaning in English as it appears in the record.",
        ),
        (
            "Quote the start of Wiktionary's account of its formation.",
            "How did this glyph originate? Reproduce the opening sentences in English.",
            "Give me an excerpt on the glyph origin, starting from the beginning.",
            "How did the character get its shape? Quote the first part of the description in Wiktionary.",
            "Please excerpt the English opening of the glyph origin field.",
            "Why was it written this way? Start with the first lines on its origin in English.",
        ),
    ),
    (
        (
            "摘出它在 Unihan 中的意思。",
            "它的字义是什么？照抄英文定义。",
            "麻烦把完整的英文释义原样写出来。",
            "我需要 Unihan 里对这个字的英文解释，照原文写。",
            "请完整摘抄英文含义。",
            "请提供 Unihan 释义全文。",
        ),
        (
            "请引用维基词典字源记载的前一两句。",
            "为什么会有这样的写法？请引出一开始解释字形的英文原文。",
            "字形怎么来的？用最前面的一两句英文原文解释。",
            "我想看 Wiktionary 的英文字源分析开头。",
            "请先从 Wiktionary 英文原文里摘录最初的造字说明。",
            "把英文字形来历的头几句抄给我。",
        ),
    ),
)
NUMBER = (
    (
        " Give the number of that source.",
        " Add the citation number.",
        " Include a numbered reference.",
        " Use the record's original number.",
    ),
    ("需要附资料序号。", "请标出出处号。", "带上来源编号。", "加上引文编号。"),
)
STORY = (
    (
        "Tell me about the history of {w} with pictures.",
        "Can I see {w} through the ages?",
        "Where do we get the character {w} from?",
        "How was {w} formed?",
        "How do you pronounce {w} and what are its origins?",
        "I'd like to see pictures of how {w} evolved.",
    ),
    (
        "给我讲讲{w}字是怎么造出来的。",
        "想知道{w}字的演变历史。",
        "{w}的汉字起源",
        "你知道{w}这个汉字是怎么演化来的吗？",
        "{w}字怎么读，又是怎样写成今天这个样子的？",
        "能画出{w}的演变过程吗？",
    ),
)


def ready(page, codec, rng):
    for key in patterns(page.head):
        result = pair(page, key, codec)
        if result:
            out = []
            for d in result:
                j, s = next(
                    (j, s)
                    for j, s in enumerate(page.sections, 1)
                    if s["source"] == d["source"]
                    and s["id"] == d["section"]
                    and s["facts"].get(d["field"]) == d["reference"]
                )
                out.append(Fact(d["field"], d["reference"], j, d["source"], s["title"]))
            return out
    options = []
    for j, s in enumerate(page.sections, 1):
        for k, t in s["facts"].items():
            if (
                t
                and not t.startswith(("???", "/Meaning"))
                and k not in s["abridged"]
                and "\ufffc" not in t
                and normalized(t)
                and len(codec.encode(t)) < 250
            ):
                options.append(Fact(k, t, j, s["source"], s["title"]))
    rng.shuffle(options)
    out = []
    for f in options:
        if all(y.text != f.text and y.field != f.field for y in out):
            out.append(f)
        if len(out) == 2:
            break
    return out


def fields(page, pictures, codec, rng):
    z = rng.randrange(2)
    choices = available(page)
    for i, f in enumerate(ready(page, codec, rng)):
        zh = (i + z) % 2
        name = LABELS.get(f.source, f.title)
        w = subject(page.head, zh, rng, False)
        cite = choices.get(f.field) == f and rng.random() < 0.32
        if cite:
            q = prompt(f, page.head, zh, rng) + rng.choice(NUMBER[zh])
            text = f.quote()
        else:
            q = rng.choice(EXACT[zh]).format(f=f.field, s=name, w=w)
            text = f.text
        kind = "source" if cite else "verbatim"
        yield Lesson(kind, Exercise(None, q, "field", Line((text,)), pictures, zh, (), (f,)))


def strip(page, pictures, z, tone, rng):
    wanted = tuple(p["stage"] for p in pictures)
    shown = list(pictures)
    if rng.random() < 0.55:
        rng.shuffle(shown)
    where = {p["stage"]: j for j, p in enumerate(shown)}
    answer = [page.head + (" " + tone.cite() if tone else "")]
    for t in wanted:
        answer.extend(("\n" + CAPTIONS[t][z] + " ", where[t]))
    return tuple(shown), answer, wanted


def source(page, f):
    s = page.sections[f.section - 1]
    which = next(
        k
        for k, t in s["facts"].items()
        if t.startswith(f.body) and k in ("definition", "Mandarin", "glyph origin")
    )
    return Fact(which, f.body, f.section, s["source"], s["title"], f.shortened)


def dual(page, pictures, rng):
    if not HAN.fullmatch(page.head):
        return
    tone, meaning, origin = facts(page)
    if tone:
        for z in range(2):
            # The pair share layout, voice and subject. The request changes.
            shown, prefix, order = strip(page, pictures, z, tone, rng)
            w = subject(page.head, z, rng, False)
            context = [rng.choice(SOUND[z]).format(w=w), rng.choice(TIMELINE[z])]
            method = rng.randrange(3)
            num = rng.choice(NUMBER[z])
            for j, q in enumerate((meaning, origin)):
                if not q:
                    continue
                parts = context.copy()
                parts.insert(method, rng.choice(REQUEST[z][j]) + num)
                question = ("" if z else " ").join(parts)
                label = (("Meaning", "Glyph origin"), ("英文释义", "字源摘录"))[z][j]
                a = Line((*prefix, "\n" + label + " — " + q.cite()))
                uses = (source(page, tone), source(page, q))
                e = Exercise(None, question, "series", a, shown, z, order, uses)
                yield Lesson(("meaning", "opening")[j], e, q.shortened)
    if not origin:
        return
    for z in range(2):
        shown, reply, order = strip(page, pictures, z, tone, rng)
        who = subject(page.head, z, rng, False)
        q = rng.choice((*STORY[z], *(s.replace("@", "{w}") for s in HISTORY[z]))).format(w=who)
        uses = [source(page, x) for x in (tone, meaning, origin) if x]
        if meaning:
            reply.append("\n" + ("英文释义" if z else "Meaning") + " — " + meaning.cite())
        reply.append("\n" + ("字源摘录" if z else "Glyph origin") + " — " + origin.cite())
        record = next(sections(page, (("shuowen", "說文"),)), None)
        if z and record and len(record.text.encode()) <= 144:
            reply.append("\n《说文解字》 " + record.quote())
            uses.append(record)
        e = Exercise(None, q, "series", Line(tuple(reply)), shown, z, order, tuple(uses))
        yield Lesson("history", e, origin.shortened)


def lessons(page, codec, rehearsal):
    bank = portfolio(page)
    rng = random.Random(int(h("excerpts/848104/" + page.head)[:16], 16))
    yield from fields(page, bank, codec, rng)
    if bank:
        yield from dual(page, bank, rng)
    if not rehearsal:
        return
    has = facts(page)[-1] if bank else None
    for e in exercises(page, not bank):
        if has and e.kind in ("series", "pair"):
            previous = next((f for f in e.facts if f.source == "glyph-origin"), None)
            if not previous:
                # Retain both orders, but replace the old fallback lesson.
                if e.kind == "series":
                    continue
                sound = next((f for f in e.facts if f.field == "Mandarin"), None)
                upto = max(j for j, x in enumerate(e.answer.pieces) if isinstance(x, int)) + 1
                a = Line((*e.answer.pieces[:upto], "\nOrigin — " + has.cite()))
                record = tuple(([sound] if sound else []) + [source(page, has)])
                e = Exercise(e.subject, e.question, e.kind, a, e.images, e.language, e.used, record)
                yield Lesson("revised", e, has.shortened)
                continue
        yield Lesson("practice", e)
