"""Produce spatial supervision from typesetting. No book addresses or answer labels."""

from collections import Counter
import random
import sys
import numpy as np
from equisymbol.visual_dialogue import point_and_read as gaze, ink
from equisymbol.document_eye.history import thin_line
from research.point_and_read import render
from . import study as h, turns
from .study import c

HALF = 12288
ISOLATED = 2048
COURSES = ("common", "single", "pair")
LANGUAGES = ("en", "zh")

# The marker is used in a second typesetting pass only. Neither it nor
# a target marker of any kind is printed in the actual training image.
DIRECT = {
    "en": (
        "How was ○ written before?",
        "What is the origin of ○?",
        "Could I see ○ in the writing of different ages?",
        "Where can I find ○ and its earlier spellings?",
        "Do we have a printed history of ○?",
        "Look up ○ and draw the stages in order.",
        "I'd like to understand how ○ evolved.",
        "How did the character ○ come about?",
        "Find the pictures for ○ wherever it occurs in that volume.",
        "Can you show me old versions of ○ from your dictionary?",
        "Have you seen the way people wrote ○ in the old days?",
        "The drawing I want to trace is ○. Do you have it?",
        "Please show the development of the symbol ○.",
        "Give me that page on ○.",
        "I want the origin and evolution of ○ from the scanned book.",
        "○. I'd like a picture of each stage in the book.",
        "Can you trace the printed lineage of ○ for me?",
        "I'm looking for the sign written ○. How did it change?",
        "Find a history of the mark ○ with illustrations.",
        "○ is the character I'd like to see. Give me the old drawings.",
        "Find the column about ○.",
    ),
    "zh": (
        "○的字形演变过程是什么？",
        "○字在古代是怎样写的？",
        "○是如何演变的？给我看看图片。",
        "能帮忙查查○的写法吗？",
        "我想知道○最开始的样子。",
        "只要○在书里的图，按顺序给我就行。",
        "古人写○和今天的人一样吗？",
        "找出哪个字头下面有○的字形。",
        "能展示一下○字的不同字体吗？",
        "从起源到现在○是怎么变过来的？",
        "如何查看○的不同字形？",
        "请把表示○的全部图例单独取出来。",
        "我在研究○的由来，把那页发给我。",
        "帮我翻一翻图解字典里关于○的条目。",
        "把○字在这套书中的各种写法展示出来。",
        "画个○字的历史演变表给我看看。",
        "查○的古字形。",
        "字源图中有○吗？",
        "能否按时间顺序列一列○的形体？",
        "我要抄一下○的写法。请给出字形图。",
        "字形的发展历史，选○为例。",
        "我有个学生问到○，能把历代形体找出来吗？",
        "老版本的那本字源书中是怎么介绍○的？",
        "看看○是在哪一页，能帮我提取字形吗？",
    ),
}
PREFACE = {
    "en": (
        "",
        "",
        "As a favour, ",
        "In this book, ",
        "For the next page, ",
        "For my lesson, ",
        "For this entry, ",
        "Here's what I'd like. ",
        "Drawing exercise. ",
        "Once more, ",
        "A question about character forms. ",
        "In the old script, ",
        "For now, ",
    ),
    "zh": (
        "",
        "",
        "请帮我查一下，",
        "按顺序，",
        "再来一组。",
        "关于这些字形，",
        "对照书本，",
        "这是另外一条，",
        "找一找，",
        "明天讲课用，",
        "先翻一下老版字书，",
        "麻烦你了，",
    ),
}
AFTER = {
    "en": (
        "",
        "",
        " Thanks for the help.",
        " I just need the original figures.",
        " I'm working on this for school.",
        " Could I have a copy of the page too?",
        " Keep the original labels.",
        " I only want pictures.",
        " Take them from the book.",
    ),
    "zh": (
        "",
        "",
        "谢谢你。",
        "能只给图吗？",
        "一定要原书上的图。",
        "要这个字的全部写法。",
        "有图的话请附上。",
        "保留说明文字。",
        "不需要增加解释。",
        "请把字形都放进来。",
    ),
}
# Each frame has one imperative affecting each name, in either direction.
WORDS = {
    "en": (
        ("keep", "omit"),
        ("copy", "skip"),
        ("show me", "leave out"),
        ("show", "ignore"),
        ("get", "drop"),
        ("give me", "skip"),
        ("include", "ignore"),
        ("show", "exclude"),
        ("supply", "omit"),
        ("use", "set aside"),
        ("look up", "pass over"),
        ("return", "discard"),
        ("add", "remove"),
        ("pull up", "skip"),
        ("display", "leave out"),
        ("keep", "set aside"),
        ("get", "do not get"),
        ("copy", "don't copy"),
        ("include", "do not include"),
        ("find", "don't look up"),
        ("show me", "don't show me"),
        ("show", "hide"),
        ("save", "delete"),
    ),
    "zh": (
        ("列出", "跳过"),
        ("只看", "不看"),
        ("查找", "略过"),
        ("取出", "省去"),
        ("请看", "别看"),
        ("留下", "去掉"),
        ("请给出", "请忽略"),
        ("展示", "不展示"),
        ("保留", "删除"),
        ("选", "舍弃"),
        ("选取", "排除"),
        ("需要", "不需要"),
        ("要", "不要"),
        ("要看", "不看"),
        ("给我", "别给我"),
        ("放上", "别放"),
        ("看一下", "略去"),
        ("请给我", "请跳过"),
        ("要查", "不查"),
        ("发我", "不用发"),
        ("给出", "跳过"),
        ("选用", "不用"),
        ("放入", "去掉"),
        ("请抄下", "不要写"),
    ),
}
OBJECT = {
    "en": (
        "{}",
        "{}",
        "{}",
        "the character {}",
        "the sign {}",
        "the old forms for {}",
        "the drawings for {}",
        "the page on {}",
        "the history of {}",
        "the entry for {}",
        "the figures under {}",
        "the column on {}",
        "the symbol {}",
        "the pictures of {}",
    ),
    "zh": (
        "{}",
        "{}",
        "{}",
        "{}字",
        "{}的图",
        "{}的字形",
        "{}的演变",
        "{}的写法",
        "{}这个字",
        "{}的形体",
        "{}的图解",
        "{}的图表",
        "{}这一页",
        "{}那组图",
        "{}字的演化",
    ),
}


def frames(lang, rng):
    a, b = rng.choice(WORDS[lang])
    prefix = rng.choice(PREFACE[lang])
    suffix = rng.choice(AFTER[lang])
    name = rng.choice(OBJECT[lang])
    if lang == "en":
        link = rng.choice([", and ", ", ", " and ", " but ", ", then ", ". ", " / "])
        space, end = " ", "."
        if link == ". ":
            if prefix and not prefix.endswith(". "):
                prefix = "For a new task. "
        elif not prefix or prefix.endswith(". "):
            prefix += "Please "
    else:
        link = rng.choice(["，", "，", "，然后", "。", "；"])
        space, end = "", "。"

    def clause(w, i, start):
        if start:
            w = w[0].upper() + w[1:]
        return w + space + name.format(i)

    return tuple(
        prefix
        + clause(f, "△", not prefix or prefix.endswith(". "))
        + link
        + clause(s, "□", link == ". ")
        + end
        + suffix
        for f, s in ((a, b), (b, a))
    )


def sentence(lang, rng):
    given = rng.choice(DIRECT[lang])
    lead = (
        rng.choice(PREFACE[lang])
        if lang == "zh"
        else rng.choice(
            ("", "", "Can you help? ", "Hi. ", "One thing. ", "Another question. ")
        )
    )
    return lead + given + rng.choice(AFTER[lang])


def view(rng):
    return (
        rng.choice((False, True)),
        rng.choice((0, 0, rng.randint(1, 26), rng.randint(1, 26))),
        rng.choice((740, 832, 928, 928, 928, 1056)),
    )


def population(excluded):
    return [
        chr(x)
        for x in range(0x4E00, 0x9FA6)
        if chr(x) not in excluded
        and all(ink.supported(chr(x), f) for f in (False, True))
    ]


def plan(excluded):
    rng = random.Random(h.SEED)
    bank = population(excluded)
    if len(bank) < 20000:
        raise ValueError("Unexpected loss of printable characters")

    def example(lang, frame, letter, settings, twin=None):
        s, damage, w = settings
        assert (
            frame.count("○") == 1
            and "△" not in frame
            and "□" not in frame
            and letter not in excluded
        )
        assert ink.supported(frame.replace("○", letter), s)
        return dict(
            language=lang,
            head=letter,
            frame=frame,
            serif=s,
            damage=damage,
            width=w,
            twin=twin,
        )

    common, single, pair = [], [], []
    for _ in range(ISOLATED):
        common.append(example("isolated", "○", rng.choice(bank), view(rng)))
    for i in range(HALF - ISOLATED):
        lang = LANGUAGES[i % 2]
        frame = sentence(lang, rng)
        assert frame.replace("○", "△") not in turns.DIRECT[lang]
        common.append(example(lang, frame, rng.choice(bank), view(rng)))
    for i in range(HALF // 2):
        lang = LANGUAGES[i % 2]
        first, second = rng.sample(bank, 2)
        style = view(rng)
        rows = frames(lang, rng)
        assert Counter(rows[0]) == Counter(rows[1])
        assert all(
            rows != turns.directed(lang, j, "△", "□")
            for j in range(len(turns.TWIN[lang]))
        )
        for j, target in enumerate((first, second)):
            one = sentence(lang, rng)
            assert one.replace("○", "△") not in turns.DIRECT[lang]
            two = (
                rows[j]
                .replace("△", first if j else "○")
                .replace("□", "○" if j else second)
            )
            single.append(example(lang, one, target, style, i))
            pair.append(example(lang, two, target, style, i))
    assert len(common) == len(single) == len(pair) == HALF
    return bank, dict(common=common, single=single, pair=pair)


def expose(case, recoveries=None):
    text, clean, box = render.printed(
        case["frame"], case["head"], case["serif"], case["width"]
    )
    photo, point = render.photograph(clean, box, case["damage"])
    strip = gaze.unroll(photo)
    if not strip.lines:
        strip = thin_line(strip)
        if recoveries is not None:
            recoveries.append(c.digest(text))
    uv = strip.target(*point)
    assert np.isfinite(uv).all()
    return text, photo.size, strip.ink, uv


def compose(name, cases):
    inputs = np.empty((len(cases), gaze.HEIGHT, gaze.WIDTH), np.uint8)
    xy = np.empty((len(cases), 2), np.float32)
    total = lit = wrap = 0
    texts = set()
    thin = []
    for i, ex in enumerate(cases):
        text, size, inputs[i], xy[i] = expose(ex, thin)
        texts.add(text)
        total += size[0] * size[1]
        lit += int(np.count_nonzero(inputs[i]))
        wrap += size[1] > 112
        if (i + 1) % 2048 == 0:
            print(name, i + 1, flush=True)
    fn = name + ".npz"
    c.install(h.W / fn, lambda fd: np.savez(fd, frames=inputs, xy=xy))
    return dict(
        count=len(cases),
        thin=len(thin),
        orig_pixels=total,
        active_input_pixels=lit,
        density_grid_pixels=int(inputs.size),
        above_112_height=wrap,
        types=len(texts),
        distinct_headings=len({r["head"] for r in cases}),
        languages=dict(Counter(r["language"] for r in cases)),
    )


def main(review):
    tick, bind = h.begin(
        "lessons",
        h.path("review"),
        h.R / "lessons.py",
        h.R / "turns.py",
        h.A / "method.md",
        h.A / "projection.md",
        h.S / "history.py",
        "research/point_and_read/render.py",
        h.V / "point_and_read.py",
        h.V / "ink.py",
    )
    locked = h.read("review", review)
    excluded = c.read(h.file(locked, "excluded.json"))
    bank, courses = plan(set(excluded))
    plan_file = h.W / "lessons.json"
    if not plan_file.exists():
        c.save(plan_file, courses)
    assert (
        c.read(
            plan_file,
            "a4d8d0a119aac94ffee6ab2e8e69eae51e94a8fa051418e9e188cd0a882ca856",
        )
        == courses
    )
    parts = {name: compose(name, courses[name]) for name in COURSES}
    h.publish(
        "lessons",
        tick,
        bind,
        review=review,
        files=h.seal("lessons.json", *(name + ".npz" for name in COURSES)),
        seed=h.SEED,
        excluded=len(excluded),
        positive_pool=len(bank),
        parts=parts,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
