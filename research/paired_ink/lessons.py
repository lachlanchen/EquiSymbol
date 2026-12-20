"""Synthetic training on the form of an instruction. No document text or responses."""

from random import Random
import unicodedata

COUNT = 49152
SEED = 1200376
LOC = (0, 1, 2, 3, -2, -1)
FORMS = (
    ("drawing",),
    ("label",),
    ("type",),
    ("drawing", "label"),
    ("label", "drawing"),
    ("drawing", "type"),
    ("type", "drawing"),
)
SCOPE = {
    "en": {
        0: (
            "seal writing",
            "the oracle form",
            "an example of clerical script",
            "the small seal glyph",
            "bronze script",
            "the regular form",
            "this character in running script",
            "cursive script",
            "the common simplified form",
            "the bronze drawing",
            "the oracle bones",
            "clerical hand",
            "regular script",
            "cursive writing",
            "the semi-cursive example",
            "the Qin character",
            "the old inscription",
            "the cursive and clerical examples",
            "the seal and running hands",
            "the two bronze forms",
            "the row in small seal script",
            "all the entries",
            "the bronze script twice",
            "this entire column",
        ),
        1: (
            "the top image",
            "the first character",
            "the first example",
            "the first drawing",
            "the first of the rows",
            "number one",
            "the very first item",
            "the one at the top",
            "the top row",
            "the first line",
            "the first one down",
        ),
        2: (
            "the second picture",
            "the second drawing",
            "the second script",
            "entry number two",
            "the second from the top",
            "row two",
            "the second example",
            "the second one down",
            "number two from the top",
            "the second item",
        ),
        3: (
            "the third row",
            "the third image",
            "the third drawing",
            "the third entry",
            "the third from the top",
            "number three",
            "row three",
            "the third script",
            "the third one down",
            "example number three from the top",
        ),
        -2: (
            "the second to last",
            "the second from last",
            "the penultimate row",
            "the second from the bottom",
            "the next-to-last example",
            "the second up",
            "the penultimate drawing",
            "the second one up",
            "the second last line",
        ),
        -1: (
            "the final row",
            "the last image",
            "the bottom entry",
            "the one at the bottom",
            "the last original drawing",
            "the last one",
            "the last line",
            "the final picture",
            "the bottom character",
            "the last example",
        ),
    },
    "zh": {
        0: (
            "甲骨文",
            "金文",
            "小篆",
            "隶书",
            "行书",
            "草书",
            "楷书",
            "简体字",
            "金文跟楷书",
            "甲骨上的字",
            "铜器铭文",
            "简化字",
            "隶体",
            "秦小篆",
            "正楷",
            "金文和小篆",
            "这一页所有例字",
            "楷书和草书",
            "两个时代",
            "所有字形",
            "甲骨文这个阶段",
            "篆字",
            "同一个草书两遍",
            "整列",
        ),
        1: (
            "第一个",
            "第一种字形",
            "第一行",
            "第一张",
            "头一个字",
            "第一个例字",
            "第一幅图",
            "最上面那个",
            "第一项",
            "最上边的图",
            "最上方一格",
            "第一种",
            "从上数第一张",
        ),
        2: (
            "第二张",
            "第二个",
            "第二格",
            "第二行",
            "第二项",
            "第二例",
            "第二种写法",
            "第二幅",
            "从上数第二行",
            "上边第二个",
            "从上往下第二个",
        ),
        3: (
            "第三个",
            "第三幅",
            "第三格",
            "第三张",
            "第三种",
            "第三个字",
            "由上往下第三个",
            "第三个写法",
            "第三项",
            "从上数第三格",
            "第三幅图",
        ),
        -2: (
            "倒数第二个字形",
            "倒数第二个",
            "从下数第二个",
            "倒数第二行",
            "下面第二个",
            "倒数第二格",
            "倒数第二种",
            "倒数第二张",
            "从下往上第二幅",
        ),
        -1: (
            "最后一个字",
            "最后的例子",
            "最下方字样",
            "最下面那行",
            "最下边的图",
            "最后一个字形",
            "最后一幅",
            "最后一项",
            "最下面那个",
            "最后一张图",
            "末尾的例字",
            "最底下的字",
        ),
    },
}
ACTION = {
    "en": {
        "drawing": (
            "show the original drawing",
            "give me the picture",
            "show the example",
            "use the actual printed character",
            "copy the handwritten character",
            "include its glyph",
            "cut out the drawing",
            "give me the original glyph",
            "extract the form itself",
            "show the original character",
            "paste its image",
            "clip out the drawing",
            "get the example",
            "send the drawing",
            "return a picture of the form itself",
            "reproduce the original image",
            "take the shape as a picture",
            "show it as printed",
            "send the glyph on the page",
            "show the character",
        ),
        "label": (
            "give a photo of the label",
            "cut out the caption",
            "copy the caption as it appears",
            "show the original label",
            "return a picture of its caption",
            "clip its label",
            "leave the label as an image",
            "send the original title strip",
            "paste a picture of its name",
            "copy the strip beside it",
            "include the printed caption strip",
            "include its name as a photo",
            "show the caption without retyping it",
            "send a strip with its label on it",
            "copy the caption as a picture",
            "show the label as printed",
            "keep its label as an image",
            "cut out the heading",
            "get the original title as a picture",
        ),
        "type": (
            "type its Chinese caption",
            "spell the caption",
            "write its name in Chinese",
            "convert the label to text",
            "type the script name",
            "type its heading",
            "supply the label as editable type",
            "type out its name",
            "give me a transcript of the title",
            "write down the caption",
            "give the caption in editable letters",
            "transcribe its label",
            "put the label into text",
            "send the script name as text",
            "type the caption word for word",
            "turn the heading into individual letters",
            "transcribe the Chinese title",
            "print its name as text",
            "give the caption as selectable text",
            "enter its name in characters",
        ),
    },
    "zh": {
        "drawing": (
            "把这个字形给我",
            "把字形单独裁出来",
            "给我字形图片",
            "最好把例图放上",
            "发一下原来的字形",
            "附上原字",
            "剪出例图",
            "把书上的字形贴过来",
            "给我一张字形图",
            "发来字形图像",
            "请放上原字形",
            "把例字本身贴出来",
            "返回这幅字图",
            "给我这张字形原图",
            "放上字形原图",
            "取出原字图片",
            "附一张这个字的截图",
            "给我例字图",
            "把例子裁出来",
            "取字形截图",
        ),
        "label": (
            "附上题签的截图",
            "把书体名称裁成图",
            "配上书里的原始标签",
            "把名称原图贴上",
            "给我看题签的图",
            "截取标题原图",
            "把标签作为图片",
            "保留原书的题签图",
            "把原始标签截出来",
            "发名称的扫描图",
            "附题签原图",
            "把书体的名称剪下来",
            "发一下题签照片",
            "把标签照原样剪下来",
            "把名称那部分原样给我",
            "用原图表示名称",
            "保留书体标题原貌",
            "发标签的截图",
            "把旁边的题签做成小图",
        ),
        "type": (
            "把题签打出来",
            "把旁边的中文题签打出来",
            "写明书体的名称",
            "录入标签",
            "给我标签文本",
            "将题签打成汉字",
            "给出标题文字",
            "逐字抄写旁边的标签",
            "写出标签文字",
            "用中文打出名称",
            "转写图旁的题签",
            "打出书上的标注",
            "输一下书体名称",
            "用文字告诉我名称",
            "把题签转为可编辑文字",
            "发标签的文字版",
            "给我题签的文本",
            "把名称录成汉字",
            "给一份能复制的标签",
            "逐字键入名称",
        ),
    },
}


def simple(r, language, n):
    p = r.choice
    if language == "en":
        return p(
            (
                "I need a picture of {}.",
                "May I see {}?",
                "Draw just {} for me.",
                "Is there an example of {}?",
                "Find {} on the page.",
                "I'd like to see {} on its own.",
                "Give me {}.",
                "Could I copy {} here?",
                "Let me have {}.",
                "I want {} please.",
                "Can you show me {} in this book?",
                "I'm interested in {}.",
                "Just {} please.",
            )
        ).format(n)
    return p(
        (
            "能不能拿{}给我？",
            "我要{}。",
            "有没有{}？",
            "我想单看看{}呢。",
            "{}可以看一下吗？",
            "把{}找出来呗。",
            "帮我看看{}。",
            "挑出{}吧。",
            "能贴个{}让我练习吗？",
            "我只用{}。",
            "临摹{}用。",
            "{}有吗？",
            "请问能给我发一下{}吗？",
        )
    ).format(n)


def clause(r, language, order, reverse):
    p = r.choice
    a = p(ACTION[language][order[0]])
    if len(order) == 1:
        return a
    b = p(ACTION[language][order[1]])
    if reverse:
        if language == "en":
            return p(
                (
                    "{b} after you {a}",
                    "{b} only after you {a}",
                    "{b} once you {a}",
                    "{b} after you have done this: {a}",
                )
            ).format(a=a, b=b)
        return p(
            (
                "在{b}之前，{a}",
                "想要{b}，在这之前先{a}",
                "{b}要排在{a}之后",
                "{b}放在{a}后面",
            )
        ).format(a=a, b=b)
    if language == "en":
        how = p(
            (
                "{a} and {b}",
                "{a} first, then {b}",
                "{a}, followed by the next step: {b}",
                "{a} and then {b}",
                "{a}. Next, {b}",
                "{a} before you {b}",
                "{a}, then {b}",
                "{a}. After that, {b}",
                "{a} and finally {b}",
                "{a} and afterwards {b}",
                "{a} followed by this: {b}",
                "{a} before you {b}",
            )
        )
    else:
        how = p(
            (
                "{a}，再{b}",
                "{a}，其次{b}",
                "先{a}，然后{b}",
                "第一步{a}，第二步{b}",
                "{a}，接着{b}",
                "先{a}再{b}",
                "先{a}，再{b}",
                "{a}，随后{b}",
                "{a}。下一步{b}",
                "{a}，最后{b}",
                "先{a}，之后{b}",
                "{a}放在{b}前面",
                "{a}要排在{b}之前",
                "{a}，并且{b}",
            )
        )
    return how.format(a=a, b=b)


def question(r, language, scope, order, reverse):
    p = r.choice
    name = p(SCOPE[language][scope])
    if order == ("drawing",) and r.random() < 0.26:
        return simple(r, language, name)
    action = clause(r, language, order, reverse)
    if language == "zh":
        whole = p(
            (
                "拿{s}来说，{a}",
                "我说的是{s}。请{a}",
                "{s}的话能不能{a}",
                "我想要{s}，{a}",
                "要是有{s}，能{a}吗",
                "{a}，我用的是{s}",
                "从{s}那里{a}",
                "{s}，{a}",
                "关于{s}，{a}",
                "{a}。只用{s}",
                "{a}，说的是{s}",
                "就看{s}吧，请{a}",
                "帮我看看{s}，{a}",
                "以{s}为例，{a}",
                "我在意{s}，{a}",
                "{s}。麻烦{a}",
            )
        )
        return (
            p(
                (
                    "",
                    "请",
                    "麻烦",
                    "帮忙",
                    "请帮我",
                    "就这张图，",
                    "帮我",
                    "想做对照，",
                    "请问",
                    "能否",
                )
            )
            + whole.format(a=action, s=name)
            + p(("。", "！", "。", "行吗？", "，谢谢！", "？", "吧。", ""))
        )
    whole = p(
        (
            "For {s}, {a}",
            "{a} for {s}",
            "use {s} and {a}",
            "{a}. I need {s}",
            "I am looking at {s}. Can you {a}",
            "please {a} from {s}",
            "I'm studying {s}. Could you {a}",
            "{a}. I'm interested in {s}",
            "regarding {s}, {a}",
            "can you {a} for {s}",
            "would you {a} using {s}",
            "{s} is the one. Please {a}",
            "I need {s}. Please {a}",
            "looking at {s}, {a}",
            "{a}. My choice is {s}",
            "can you take {s} and {a}",
            "with {s} in mind, {a}",
            "I'd like {s}. Please {a}",
            "{a}. Use {s} for this",
        )
    )
    x = p(
        (
            "",
            "please ",
            "could you ",
            "for my notebook, ",
            "",
            "if possible, ",
            "in your reply, ",
            "for a lesson, ",
            "",
        )
    ) + whole.format(a=action, s=name)
    return (
        x[:1].upper()
        + x[1:]
        + p((".", "?", "!", " please.", ", thanks.", ".", " for me.", " if you can."))
    )


def fold(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum()
    )


def lessons(n=COUNT):
    r = Random(SEED)
    seen = set()
    for i in range(n):
        lang = r.choice(("en", "zh"))
        scope = r.choice(LOC + (0, 0, 0, 0))
        order = r.choice(FORMS + (FORMS[0],) * 3 + FORMS[3:])
        reverse = len(order) == 2 and r.random() < 0.25
        for _ in range(2000):
            text = question(r, lang, scope, order, reverse)
            key = fold(text)
            if key not in seen and len(text) <= 190:
                seen.add(key)
                face = r.choice(("legacy", "sans", "serif"))
                yield dict(
                    question=text,
                    language=lang,
                    location=scope,
                    units=order,
                    face=face,
                    reverse=reverse,
                )
                break
        else:
            raise RuntimeError("Training vocabulary exhausted")
