"""Fixed, authored queries for the public witnesses. These are excluded from fitting."""

from __future__ import annotations

from collections import Counter
import itertools
import string

# Braces are address annotations and disappear when the prompt is printed.
PROMPTS = {
    "en": {
        "overview": [
            "Could I see the evolution of the character {x}?",
            "What did {x} look like over the centuries?",
            "Trace the written history of {x} with pictures.",
            "How has the shape of {x} changed over time?",
            "Show all the surviving forms you have for {x}.",
            "Can you show how people used to write {x}?",
            "I'd love to compare the different historical forms of {x}.",
            "From earliest to latest, show me {x}.",
        ],
        "pair": [
            "For {x}, put {a} first, then {b}.",
            "I'd like to see {x} in {a} and then in {b}.",
            "How was the character {x} written in {a} and {b}, in that order?",
            "Compare {a} with {b} for the character {x}.",
            "Can you show two examples of {x}, one in {a} and one in {b}?",
            "Starting with {a}, could you show {x} and follow it with {b}?",
            "Put two drawings of {x} side by side, {a} on the left and {b} on the right.",
            "Show me the {a} form of {x} followed by its {b} form.",
        ],
        "single": [
            "What would {x} look like in {a}?",
            "For {x}, could you give me just the {a} example?",
            "How do you write the Chinese character {x} in {a}?",
            "Could you find the {a} picture for {x}?",
            "Do you have an example of {x} in {a}?",
            "Which {a} form do you have for {x}?",
            "I'd like a picture of the character {x} written in {a}.",
            "Just the {a} version of {x}, please.",
        ],
        "contrast": [
            "For {x} I want {a}, not {b}.",
            "Please leave out {b} and show me {x} in {a} only.",
            "Can you show {x} in {a} rather than {b}?",
            "I don't need {b}. Show the {a} form of {x}.",
            "Of the two, {a} and {b}, give me only {a} for {x}.",
            "Skip {b}. Could you give me the {a} example for {x}?",
            "I'd prefer the {a} version of {x} to the {b} version.",
            "For the character {x}, show just {a}. Please omit {b}.",
        ],
    },
    "zh": {
        "overview": [
            "能给我看看{x}字是怎么一步步演变的吗？",
            "把{x}从古到今的不同写法排出来看看。",
            "{x}这个字以前长什么样？",
            "我想知道汉字{x}的演变过程，最好有图。",
            "请列出你收录的所有{x}字古文字形。",
            "能用图片说明一下{x}字的演化吗？",
            "古人是怎样写{x}这个字的？",
            "我想看看「{x}」在各个时期的样子。",
        ],
        "pair": [
            "想看看{x}的{a}和{b}，按这个顺序。",
            "能把{x}字的{a}放前面，{b}放后面吗？",
            "{x}在{a}和{b}里分别怎么写？",
            "帮我比较{a}与{b}中的「{x}」字。",
            "请把{x}的两种写法并排放，左边{a}，右边{b}。",
            "先看{a}的{x}，然后再看{b}的。",
            "我想要两张{x}字的图，第一张{a}，第二张{b}。",
            "写个{x}字给我看，先用{a}，再用{b}。",
        ],
        "single": [
            "{x}这个字用{a}怎么写？",
            "给我看一眼{x}的{a}字形吧。",
            "有没有一张{a}的{x}字图片？",
            "我想知道{a}里面的{x}长什么样。",
            "{a}中的「{x}」是怎样写的？",
            "请找一下{x}字的{a}写法。",
            "只用{a}给我写一个{x}字。",
            "能展示{x}的{a}原形吗？",
        ],
        "contrast": [
            "我要看的是{x}的{a}，不是{b}。",
            "{b}就算了，只看{x}的{a}。",
            "给我一张{x}的{a}图片，别放{b}。",
            "不要{b}了，帮我找找{a}里的{x}字。",
            "{x}字有{a}和{b}两种吗？只给我看{a}。",
            "先不看{b}，这次只要{x}字的{a}。",
            "比起{b}，我更想看{x}的{a}写法。",
            "请只放{a}的{x}字，把{b}去掉。",
        ],
    },
}

LABELS = {
    "en": [
        ("oracle bone script", "oracle bone"),
        ("bronze script", "bronze inscriptions"),
        ("Spring and Autumn script", "Spring and Autumn writing"),
        ("Warring States script", "Warring States writing"),
        ("small seal script", "seal script"),
        ("clerical script", "clerical writing"),
    ],
    "zh": [
        ("甲骨文", "甲骨文"),
        ("金文", "钟鼎文"),
        ("春秋文字", "春秋文"),
        ("战国文字", "战国文"),
        ("小篆", "篆书"),
        ("隶书", "隶书"),
    ],
}


def position(pattern, **data):
    a, b = pattern.split("{x}")
    left = a.format(**data)
    return left + data["x"] + b.format(**data), len(left)


def possible():
    for lang, items in PROMPTS.items():
        labels = list(itertools.chain.from_iterable(LABELS[lang]))
        for p in itertools.chain.from_iterable(items.values()):
            names = {k for _, k, *_ in string.Formatter().parse(p) if k in ("a", "b")}
            for vals in itertools.product(labels, repeat=len(names)):
                yield p.format(x="§", **dict(zip(sorted(names), vals)))


def prompts(cases, split):
    seen = Counter()
    for number, (title, enabled) in enumerate(cases):
        n = seen[len(enabled)]
        seen[len(enabled)] += 1
        yield dict(
            split=split,
            id=f"{split}-{number:03}-bare",
            lang="bare",
            rank=number,
            kind="bare",
            template=0,
            question=title,
            at=0,
            request=enabled,
        )
        for k, lang in enumerate(("en", "zh")):
            # Two-stage and three-stage pairs use only available pictures. Every
            # singleton also requests one absent field. Singles span all six slots.
            a = enabled[(n + k) % len(enabled)] if enabled else (number + k) % 6
            unused = [x for x in range(6) if x != a]
            b = (
                enabled[(n + k + 1) % len(enabled)]
                if len(enabled) > 1
                else unused[(n // 2 + k) % len(unused)]
            )
            if (n // 3 + k) % 2:
                a, b = b, a
            for j, (kind, u, v) in enumerate(
                (
                    ("overview", a, b),
                    ("pair", a, b),
                    ("reverse", b, a),
                    ("single", (n + k) % 6, b),
                    ("contrast", a, b),
                )
            ):
                template = (n + 3 * k + min(j, 1) + (j if j > 2 else 0)) % 8
                forms = PROMPTS[lang]["pair" if kind == "reverse" else kind]
                names = [options[(n // 8 + p + k) % 2] for p, options in enumerate(LABELS[lang])]
                q, at = position(forms[template], x=title, a=names[u], b=names[v])
                wanted = (
                    enabled if kind == "overview" else [u, v] if kind in ("pair", "reverse") else [u]
                )
                assert q[at] == title
                yield dict(
                    split=split,
                    id=f"{split}-{number:03}-{lang}-{kind}",
                    lang=lang,
                    rank=number,
                    kind=kind,
                    template=template,
                    question=q,
                    at=at,
                    request=wanted,
                )
