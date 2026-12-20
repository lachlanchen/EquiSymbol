"""The authored evaluation questions. No pages, predictions or training imports."""

from hashlib import sha256
from itertools import product
from research.scan_alphabet import choose as previous

# Fixed semantic addresses at the scoring boundary only. Pick names without
# consulting the two books, even when a given form is absent.
LABELS = ("甲骨文", "金文", "小篆", "隶书", "楷书", "简化字", "行书", "草书")
NUMBER = (1, 2, 3, -2, -1)
SUBJECTS = {
    "zh": (
        ("甲骨文", "青铜器上的金文", "小篆", "隶书", "楷书", "简化字", "行书", "草书"),
        ("甲骨上刻的字", "金文", "秦小篆", "汉隶", "正楷", "简体字", "行书体", "草体"),
    ),
    "en": (
        (
            "oracle bone script",
            "bronze script",
            "small seal",
            "clerical script",
            "regular script",
            "simplified Chinese",
            "running script",
            "cursive script",
        ),
        (
            "oracle bones",
            "bronze inscriptions",
            "small seal script",
            "clerical writing",
            "regular hand",
            "the simplified form",
            "running hand",
            "cursive writing",
        ),
    ),
}
PLACES = {
    "en": (
        (
            "the first entry",
            "the second row",
            "the third example",
            "the second to last row",
            "the final entry",
        ),
        (
            "the top drawing",
            "the second one down",
            "number three from the top",
            "the penultimate item",
            "the bottom one",
        ),
    ),
    "zh": (
        ("第一格", "第二个字样", "第三行", "倒数第二项", "最后一种写法"),
        (
            "最上面一幅",
            "由上往下数第二张",
            "从上数第三个",
            "倒数第二幅",
            "最下边的例字",
        ),
    ),
}
UNITS = {
    "en": {
        "drawing": (
            "show the actual drawing",
            "send me the glyph image",
            "cut out the original character",
            "give me the printed example as a picture",
            "include the form itself as an image",
            "put in a picture of the character",
            "show the figure as printed",
            "reproduce the drawing",
        ),
        "label": (
            "clip its caption as an image",
            "keep a picture of the label",
            "show the original caption as printed",
            "include the actual label in the scan",
            "give me the strip with its name on it",
            "copy the heading as a picture",
            "send the label without retyping it",
            "cut out the Chinese label",
        ),
        "type": (
            "let me copy the caption as text",
            "type out the Chinese heading",
            "write the label in Chinese",
            "give me its name in editable text",
            "transcribe the printed label",
            "type the original Chinese caption",
            "return its caption as individual letters",
            "spell out the Chinese label for me",
        ),
    },
    "zh": {
        "drawing": (
            "给我例字的原图",
            "附上字形的截图",
            "把书里那个字截出来",
            "发来字形本身的图片",
            "把原字样剪下来",
            "贴上字形那一块图",
            "把例图照原样给我",
            "放上扫描页中的字形",
        ),
        "label": (
            "把题签裁成小图",
            "用图片保留旁边的名称",
            "附上原书标签的截图",
            "摘出题签那一条图像",
            "照原样剪下字旁的题签",
            "把标签的原图也给我",
            "给一张书体名称的照片",
            "把标签那一小块图留下",
        ),
        "type": (
            "把题签打成文字",
            "把标注用中文写出来",
            "给我可以复制的标签文字",
            "用键盘打出它的书体名称",
            "把字旁的题签逐字录入",
            "将标签转成可编辑的汉字",
            "把名称抄成文本",
            "用文字写出这个标签",
        ),
    },
}
CARRIERS = {
    "en": (
        "Can you {a} and then {b} for {s}?",
        "For {s}, please {a}. Next, {b}.",
        "I am studying {s}. Could you {a} before you {b}?",
        "In the case of {s}, first {a} and then {b}.",
        "I picked {s} for a card. Please {a}, followed by this step: {b}.",
        "Please {a}, then {b}. Use {s} for both.",
        "Looking at {s}, could you {a} and afterwards {b}?",
        "My notes on {s} need two things in order. Please {a}, then {b}.",
    ),
    "zh": (
        "就拿{s}来说，能不能先{a}，随后{b}？",
        "我在看{s}，请{a}，下一步{b}。",
        "关于{s}，得先{a}，再{b}。",
        "我选的是{s}。麻烦先{a}，然后{b}。",
        "请{a}，接着{b}。两样都取自{s}。",
        "用{s}做一张卡片吧。先{a}，之后{b}。",
        "帮我把{s}整理一下，顺序是先{a}再{b}。",
        "能用{s}做示范吗？请先{a}，最后{b}。",
    ),
}


def digest(text):
    return sha256(text.encode()).hexdigest()


def layout(j):
    """Eight comparisons crossed within a page. One of each order per comparison."""
    for h, (language, unit, named) in enumerate(
        product(("en", "zh"), ("type", "label"), (False, True))
    ):
        k = j + 3 * h
        if named:
            address = LABELS[k % 8]
            subject = SUBJECTS[language][(k // 8) % 2][k % 8]
        else:
            address = NUMBER[k % 5]
            subject = PLACES[language][(k // 5) % 2][k % 5]
        # Vary the three constituents independently of the ink they ask for.
        form = CARRIERS[language][(k * 5 + j // 8) % 8]
        draw = UNITS[language]["drawing"][(j + 2 * h + j // 4) % 8]
        label = UNITS[language][unit][(3 * j + h + j // 3) % 8]
        for order in (("drawing", unit), (unit, "drawing")):
            a, b = (draw, label) if order[0] == "drawing" else (label, draw)
            question = form.format(a=a, b=b, s=subject)
            yield dict(
                kind="mixed",
                language=language,
                scope="named" if named else "position",
                address=address,
                order=order,
                unit=unit,
                pair=h,
                question=question,
                prompt=digest(question),
                face=("sans", "serif")[
                    int(digest(f"paired-ink/style/{j}/{h}"), 16) % 2
                ],
            )


def questions(page, earlier=False):
    legacy = previous.questions(page)
    for q in legacy[:6]:
        yield dict(
            **q,
            scope="named",
            unit="drawing",
            order=("drawing",),
            pair=None,
            face="legacy",
        )
    if earlier:
        for j, q in enumerate(legacy[6:]):
            yield dict(
                **q,
                scope="position",
                address=(1, -1)[j],
                unit="type",
                pair=None,
                order=(("type", "drawing"), ("drawing", "type"))[j],
                face="legacy",
            )
    else:
        yield from layout(page)


def relation(page):
    """Keep the unit mentions in place. Only a temporal connective changes."""
    for h, (language, unit) in enumerate(product(("en", "zh"), ("type", "label"))):
        k = page + 3 * h
        place = PLACES[language][(k // 5) % 2][k % 5]
        item = NUMBER[k % 5]
        first = ("drawing", unit) if (k // 3) % 2 else (unit, "drawing")
        if language == "en":
            names = {
                "drawing": "copy the drawing",
                "type": "type the caption",
                "label": "crop the original label",
            }
            frame = "I would like to see " + place + ". Please {a} {rel} you {b}."
            links = ("before", "after")
        else:
            names = {
                "drawing": "字形原图",
                "type": "可编辑的标签文字",
                "label": "题签原图",
            }
            frame = "我选" + place + "，把{a}放在{b}{rel}。"
            links = ("之前", "之后")
        for r, link in enumerate(links):
            q = frame.format(a=names[first[0]], b=names[first[1]], rel=link)
            yield dict(
                kind="relation",
                language=language,
                scope="position",
                unit=unit,
                address=item,
                pair=h,
                question=q,
                prompt=digest(q),
                order=first[::-1] if r else first,
                face=("sans", "serif")[
                    int(digest(f"paired-ink/relation/{page}/{h}"), 16) % 2
                ],
            )


def panel(i, prior=False):
    yield from questions(i, prior)
    if not prior:
        yield from relation(i)
