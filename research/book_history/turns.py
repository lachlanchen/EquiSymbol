"""Held sentence forms. Never imported by the production reader.

A role twin keeps the entire character inventory and both displayed names in
the same order. The actions exchange positions. The same photograph operator
is used for both members of the pair.
"""

from collections import Counter

DIRECT = {
    "zh": (
        "我想弄明白△是怎么演变来的，给我看看书里的图。",
        "这个字△最初长什么样？能把几种写法列给我吗？",
        "翻到讲△那一页，让我看看它历代的样子。",
        "以前的人会怎样写△？把各时期的字形排出来吧。",
        "我做字源笔记要用到△的演变图。能从书里找出来吗？",
        "古书里△是这个写法吗？我想看看那一列字形。",
        "打印一份△字的演变过程给我参考。",
        "哪个条目能看出△字的变化？请把图也带上。",
    ),
    "en": (
        "What did △ look like over time? I'd like the pictures from the book.",
        "I'm trying to trace △. Could you lay out its historical forms?",
        "Can I see the whole column of drawings in the entry for △?",
        "I'm making a class handout on △. Find the original sequence of forms.",
        "Which entry shows how △ changed? I'd like the actual drawings.",
        "I came across △ today. How did people write it in the past?",
        "Please look up △ and show me its different written forms together.",
        "I want to compare the early and late shapes of △, including the ones in between.",
    ),
}

TWIN = {
    "zh": (
        ("我在做字源笔记，{}△的沿革，{}□的沿革。", "请列出", "先略过"),
        ("今天{}△字的演变，{}□字的演变。", "需要看", "不用看"),
        ("我想对照原图。{}△，{}□。", "请展示", "请跳过"),
        ("从书里找字形演变，{}△，{}□。", "我选", "不选"),
        ("按书里的顺序给我图。{}△，{}□。", "保留", "略去"),
        ("整理古文字的图片，{}△那一栏，{}□那一栏。", "请给我", "不要给我"),
        ("{}△的演变图，{}□的演变图。谢谢。", "发来", "省去"),
        ("这一回，{}△的历史字形，{}□的历史字形。", "要看", "别放"),
    ),
    "en": (
        (
            "For my handout, please {} the history of △ and {} the history of □.",
            "include",
            "omit",
        ),
        ("In the book, {} the column for △ and {} the one for □.", "show me", "skip"),
        ("I'd like the drawings. Please {} △ but {} □.", "keep", "leave out"),
        ("Which shapes came first? {} △. {} □.", "Show", "Ignore"),
        (
            "For this comparison, {} the forms of △ and {} the forms of □.",
            "return",
            "exclude",
        ),
        (
            "I'm taking notes on how characters developed. {} △ and {} □.",
            "Give me",
            "Set aside",
        ),
        ("Please {} the entry for △, then {} the entry for □.", "pull up", "pass over"),
        (
            "Get the form history. I {} the images for △ and I {} the images for □.",
            "want",
            "don't want",
        ),
    ),
}


def directed(lang, index, first, second):
    frame, show, omit = TWIN[lang][index % len(TWIN[lang])]
    rows = [frame.format(*words) for words in [(show, omit), (omit, show)]]
    assert Counter(rows[0]) == Counter(rows[1])
    assert all(
        r.count("△") == r.count("□") == 1 and r.index("△") < r.index("□") for r in rows
    )
    return tuple(r.replace("△", first).replace("□", second) for r in rows)


def lines(rows):
    groups = {}
    for r in rows:
        if r["eligible"]:
            groups.setdefault(r["book"], []).append(r)
    for edition, roster in groups.items():
        for i, row in enumerate(roster):
            ch = row["head"]
            for lang in ("zh", "en", "glyph"):
                text = ch if lang == "glyph" else DIRECT[lang][i % 8].replace("△", ch)
                yield (edition, None, "direct", lang, row["ordinal"], text, i)
        for j, (a, b) in enumerate(zip(roster[::2], roster[1::2])):
            for lang in ("zh", "en"):
                for target, text in zip(
                    (a, b), directed(lang, j, a["head"], b["head"]), strict=True
                ):
                    yield (edition, j, "pair", lang, target["ordinal"], text, j)


def schedule(rows):
    for edition, pair, kind, lang, ordinal, text, i in lines(rows):
        for mode in ("standard", "camera"):
            yield dict(
                edition=edition,
                pair=pair,
                kind=kind,
                language=lang,
                target=ordinal,
                text=text,
                print=mode,
                damage=0 if mode == "standard" else (i % 26) + 1,
            )
