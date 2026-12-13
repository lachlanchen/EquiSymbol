"""Seal prompts without consulting the answer ledger or running any reader."""

import re
import time
from collections import Counter
from radial.stream_shelf import normalized
from research.stream_illustrated_panel import (
    PUBLIC as PARENT,
    LOCAL as PRIVATE,
    inputs,
    validate,
    protect,
    partition,
)
from research.stream_history_pairs import STAGES, h
from research.stream_shelf import reader, scan, SHELF
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUB = PARENT / "address"
HOME = PRIVATE / "address"
PLAN = PUB / "plan.md"
PANEL = PUB / "selection.json"
ROWS = HOME / "questions.json"
BLOCK = HOME / "hold.json"
OLD = "37e2d2de593c755452f88ff253612ed9f8696bad915d23dd68b6685a28aad4f0"
PREREG = "68e4051d6dd93278c7a23784587cd294f69b20c25c9495f758d55391e2f8df28"
AUTH = "a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9"
VIEWS = ("direct", "drawing", "first", "last", "english")
STYLES = (
    (
        "Could you trace {w} for me? I'd like its Mandarin reading with tone, a {a} example, then a {b} example, and a brief account of how it came about.",
        "How does {w} get its shape and how do I pronounce it? Mark the tone and show me pictures in this order, {a} and {b}.",
        "What's the story behind {w}? Show {a} followed by {b} in pictures and give the pinyin with its tone.",
        "Please illustrate {w} as {a} and then as {b}. I also want to know its origin and the Mandarin pronunciation, tone included.",
        "For {w} can you show the {a} form before the {b} form, and explain the origin? Please give the marked pinyin too.",
        "Where did {w} come from, and how do you read it in Mandarin? Include the tone and examples in {a}, then {b}.",
        "I want to learn about {w}. Can I get the pinyin with the tone, images from {a} and then {b}, and a short account of the origin?",
        "How was {w} written in {a} and in {b}, in that order? Add pictures, explain the history and give the tone in pinyin.",
    ),
    (
        "想了解一下{w}字的由来和读法，能先给我看{a}，然后给我看{b}吗？拼音要标调。",
        "麻烦讲讲{w}的字源，再标上拼音和声调，{a}、{b}的图按这个顺序给我看看。",
        "{w}字是怎么来的啊，念什么音？拼音加上声调，配图先放{a}，再放{b}。",
        "说说{w}这个字吧。先看{a}再看{b}，要有图，也想知道它的来历和带声调的拼音。",
        "能说下{w}字的来历吗？请附读音，别漏声调，再依次配上{a}和{b}的图片。",
        "能从{a}、{b}这两种写法给我讲一下{w}吗？想看这两张图和字源，还想知道它的读音和声调。",
        "我查的是{w}字，能帮我弄明白它为什么这样写吗？标好拼音和声调，顺便看看{a}和{b}的图，按我写的次序。",
        "想知道{w}的字形怎么来的，还有准确的读音，拼音标下声调。图的话先要{a}的，然后是{b}的。",
    ),
)
ENGLISH = (
    (
        "What's the earliest history you can find for {w}?",
        "I came across {w} in a book. Where does it come from?",
        "Could you trace {w} back to its origin?",
        "What can you tell me about the origin of {w} in English?",
    ),
    (
        "我看到一个词叫{w}，这个词是从哪儿来的？",
        "能帮我追溯一下{w}这个单词的来历吗？",
        "麻烦给我讲讲英文里{w}的来源吧。",
        "想知道{w}的词源，能给我查一下吗？",
    ),
)


def label(i):
    return i % 2, bool(i // 2 % 2), i // 4 % 8


def asks(i, head, stages, photo=False):
    z, rev, k = label(i)
    pairs = stages[::-1] if rev else stages[:]
    a, b = (STAGES[v][z] for v in pairs)
    s = STYLES[z][k]
    if photo:
        if z:
            s = s.replace("{w}这个字", "{w}").replace("{w}字", "{w}")
        head = ("the character in the image", "图上这个字")[z]
    return s.format(w=head, a=a, b=b), pairs


def contrast(i, head, other, first):
    lead = (f"I see {head} and {other}. ", f"这里有{head}和{other}两个字。")[i % 2]
    which = (("first", "second"), ("前", "后"))[i % 2][int(not first)]
    return lead + (f"Look up the origin of the {which} one.", f"帮我查查{which}一个的字源。")[i % 2]


def titles(blocked):
    titles = {}
    for name, p in scan(SHELF / "fit.db"):
        if partition(p, blocked) != "dev" or not re.fullmatch("[a-zA-Z]{3,24}", p.head):
            continue
        if not any(
            sec["head"] == p.head
            and sec["source"] == "english-history"
            and sec["facts"].get("origin")
            and "origin" not in sec["abridged"]
            for sec in p.sections
        ):
            continue
        assert normalized(p.head) == name
        rank = h("spot-en-v1/" + name)
        sample = (rank, p.head, p.group)
        titles[p.group] = min(titles.get(p.group, sample), sample)
    return sorted(titles.values())


def sealed(pin):
    if not __debug__ or sha(PANEL) != pin:
        raise ValueError("Missing title screen pin")
    r = read(PANEL)
    if not (
        sha(PLAN) == r["plan"] == PREREG
        and r["author"] == AUTH == sha(PARENT / "choice.json")
        and r["program"] == sha(__file__)
        and r["private"] == sha(ROWS)
        and sha(BLOCK) == r["excluded"]
        and r["old"] == OLD
    ):
        raise ValueError("Changed image or title inputs")
    return r


def prepare():
    since = time.perf_counter()
    env = cpu()
    assert (
        __debug__ and sha(PLAN) == PREREG and not PANEL.exists() and sha(PARENT / "choice.json") == AUTH
    )
    p = validate(OLD)["samples"]["reserve"]
    qs = inputs(OLD, "reserve")
    blocked, _ = protect(OLD)
    en = titles(blocked)
    print("eligible", len(en), flush=True)
    assert len(qs) == 128 <= len(en)
    rows = []
    details = []
    split = Counter()
    with reader() as shelf:
        for i, (q, v, (rank, title, group)) in enumerate(zip(qs, p["cases"], en[:128], strict=True)):
            assert v["family"] in blocked and group not in blocked and shelf.lookup(title).group == group
            word = q["typed"]
            assert shelf.lookup(word).group == v["family"]
            donor = next(
                qs[j % 128]["typed"]
                for j in range(i + 1, i + 128)
                if normalized(qs[j % 128]["typed"]) != normalized(word)
            )
            first = asks(i, word, v["answer_classes"])
            drawing = asks(i, None, v["answer_classes"], True)
            z, rv, k = label(i)
            split[f"{z}-{rv}"] += 1
            fields = {
                "direct": first[0],
                "drawing": drawing[0],
                "first": contrast(i, word, donor, True),
                "last": contrast(i, word, donor, False),
                "english": ENGLISH[z][(i // 2) % 4].format(w=title),
            }
            assert drawing[1] == first[1] and list(fields) == list(VIEWS)
            rows.append(
                dict(id=v["id"], ordinal=i, head=word, donor=donor, english=title, questions=fields)
            )
            details.append(
                dict(
                    ordinal=i,
                    id=v["id"],
                    source=v["rgba"],
                    group=v["family"],
                    language=("en", "zh")[z],
                    reverse=rv,
                    style=k,
                    stages=first[1],
                    english_group=group,
                    rank=rank,
                    questions={k: h(s) for k, s in fields.items()},
                )
            )
    assert len(split) == 4 and set(split.values()) == {32}
    held = {x["english_group"] for x in details}
    assert len(held) == 128 == len({x["group"] for x in details})
    write(ROWS, rows)
    write(BLOCK, sorted(blocked | held))
    write(
        PANEL,
        dict(
            program=sha(__file__),
            plan=sha(PLAN),
            old=OLD,
            author=AUTH,
            cases=details,
            eligible_english=len(en),
            private=sha(ROWS),
            excluded=sha(BLOCK),
            counts=split,
            resources=receipt(env, since),
        ),
    )
    sealed(sha(PANEL))
    print("sealed", sha(PANEL))


if __name__ == "__main__":
    prepare()
