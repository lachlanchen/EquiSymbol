"""Synthetic bilingual supervision for visual addressing. Never imported by inference."""

from __future__ import annotations

from collections import namedtuple
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from radial.stream_drawing import patch

# These are terms in prompts, not a table available to the program that reads the scans.
VOCAB = {
    "甲骨文": (
        ("甲骨文", "甲骨文", "甲骨文字", "殷墟的甲骨文", "甲骨上的字", "甲骨卜辞", "甲骨上的写法"),
        (
            "oracle bones",
            "oracle bone example",
            "oracle-bone script",
            "oracle bone script",
            "writing on oracle bones",
            "oracle bone",
            "oracle bone characters",
        ),
    ),
    "金文": (
        ("金文", "金文", "青铜器上的铭文", "青铜铭文", "鐘鼎文", "钟鼎文", "金文字形"),
        (
            "bronze script",
            "bronze inscriptions",
            "bronze",
            "writing on bronzes",
            "bronze lettering",
            "bronze examples",
            "bronze inscription",
        ),
    ),
    "小篆": (
        ("小篆", "小篆", "小篆体", "小篆书", "篆字", "秦小篆", "秦篆", "小篆體"),
        (
            "seal script",
            "small seal",
            "lesser seal script",
            "small seal script",
            "small-seal",
            "the Qin seal form",
            "small seal writing",
        ),
    ),
    "隶书": (
        ("隶书", "隶书", "隸書", "隶字", "隶体", "隸體", "隸书"),
        (
            "clerical script",
            "clerical hand",
            "the clerical one",
            "clerk's script",
            "clerical",
            "official script",
            "clerical style",
        ),
    ),
    "楷书": (
        ("楷体", "楷書", "楷书", "楷书", "楷字", "楷體", "正楷"),
        (
            "regular script",
            "regular",
            "standard script",
            "standard writing",
            "regular style",
            "regular handwriting",
            "regular script",
        ),
    ),
    "草书": (
        ("草书", "草书", "草體", "草体", "草書", "草书体", "草字"),
        (
            "cursive hand",
            "cursive",
            "cursive writing",
            "cursive style",
            "cursive script",
            "the cursive example",
            "caoshu",
        ),
    ),
    "行书": (
        ("行书", "行书", "行書", "行书体", "行書體", "行字样式"),
        (
            "running script",
            "running writing",
            "running style",
            "running hand",
            "running",
            "semi-cursive writing",
            "semi cursive",
            "semi-cursive",
        ),
    ),
    "简化字": (
        ("简体", "简化字", "简体字", "簡體字", "簡化字", "简化的字", "简化后的写法"),
        (
            "simplified",
            "simplified characters",
            "the simplified form",
            "simplification",
            "simplified spelling",
            "simplified character",
            "simplified Chinese",
        ),
    ),
    "战国文字": (
        ("战国文字", "战国时期的字", "戰國文字"),
        ("Warring States writing", "Warring States script", "Warring States"),
    ),
    "古玺文": (("古玺文", "古璽文"), ("ancient stamp inscription", "ancient stamp writing")),
    "籀文": (("籀文", "籀書"), ("zhou script", "zhouwen", "large seal writing")),
}
PREFIX = (
    (
        "",
        "",
        "再给一下",
        "查一下",
        "图里有",
        "我想对照",
        "如果这一页有",
        "帮忙取出",
        "该字的",
        "麻烦把",
        "这里能找到",
        "给我看",
        "找一找",
        "我想看那个",
        "先看",
        "请拿到",
        "希望了解",
        "能否截取",
        "可不可以把该页上的",
        "我想练习",
        "请按我说的顺序给我",
        "帮我挑出",
    ),
    (
        "",
        "",
        "extract ",
        "i need ",
        "take ",
        "show me ",
        "give me ",
        "return ",
        "which is ",
        "on this scan i want ",
        "this book shows ",
        "please take the ",
        "do you see ",
        "locate ",
        "have you got ",
        "print ",
        "i am looking for ",
        "collect ",
        "what about ",
        "is there ",
        "in my notes i want the ",
        "if possible, send me ",
        "could i get ",
        "clip the ",
    ),
)
SUFFIX = (
    (
        "",
        "",
        "长什么样",
        "的形状",
        "给我瞧瞧",
        "那个印刷样本",
        "分别给我截图",
        "怎么写",
        "的例字",
        "单独一张",
        "复制出来",
        "好吗",
        "的原图",
        "看清楚点",
        "的图片",
        "放在后面",
        "我看看",
        "这一栏",
        "截下来",
        "那一行",
        "可以吗",
        "在图里是哪个",
    ),
    (
        "",
        "",
        " on this page",
        " shapes",
        " examples",
        " if available",
        " in this book",
        " by itself",
        " here",
        " in the scan",
        " for comparison",
        " as pictures",
        " form",
        " only",
        " in sequence",
        " in this order",
        " from this page",
        " please",
        " without explanations",
        " for me",
    ),
)
JOIN = (
    ("再到", "，然后", "、", "，", "后面是", "与", "和", "然后要", "跟", "以及", "和后面的"),
    (
        ", then ",
        ", ",
        " and ",
        " followed by ",
        "; next ",
        " before ",
        " then ",
        " plus ",
        " together with ",
        " as well as ",
    ),
)
ALL = (
    (
        "全部",
        "这页所有字形",
        "每一种字形",
        "所有的字形",
        "这一列的图",
        "完整的演变顺序",
        "字形的演变",
        "全部图",
        "所有写法",
        "书里的整列字形",
        "每个阶段",
        "不同历史时期的形体",
        "历代字形",
        "演化过程",
        "从头到尾的演变",
        "全套形体",
        "每个字的样子",
        "一整列",
        "该字的历史演变",
        "全部字样",
    ),
    (
        "all forms",
        "all of the drawings",
        "every example",
        "the whole column",
        "all the pictures",
        "each of the forms",
        "all stages",
        "every version",
        "the whole page",
        "full sequence",
        "the entire sequence",
        "history in images",
        "each shape",
        "the evolution",
        "every one",
        "all scripts",
        "the complete series",
        "all examples on the page",
        "its evolution",
        "each script",
    ),
)
NONE = (
    (
        "什么字",
        "年代",
        "意思",
        "下面的注释",
        "下一页",
        "页码",
        "图的出处",
        "书名",
        "书后索引",
        "几个字",
        "它的用法",
        "印刷年份",
        "偏旁是什么",
        "希腊字母",
        "页边的注解",
        "书中原文",
        "解释",
        "手写签名",
        "右边",
        "这个汉字的读音",
    ),
    (
        "the meaning",
        "text only",
        "a page number",
        "the number of shapes",
        "a rhyme",
        "publication year",
        "the title",
        "title page",
        "historical dates",
        "author",
        "provenance",
        "pronunciation",
        "a translation",
        "etymology in words",
        "paper size",
        "definitions",
        "a poem",
        "an explanation",
        "the original text",
        "the other book",
    ),
)
FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
)
Example = namedtuple("Example", "question page order targets language kind")


def sample(rng, rows, i, dev):
    def pick(seq):
        return seq[int(rng.integers(len(seq)))]

    lang = i % 2 if dev else int(rng.integers(2))
    b = int(rng.integers(len(rows)))
    names = rows[b]
    ids = list(range(len(names)))
    if not dev:
        rng.shuffle(ids)
        if rng.random() < 0.47 and len(ids) >= 4:
            ids = ids[int(rng.integers(1, min(4, len(ids) - 1))) :]
    keys = [names[k] for k in ids]
    p = rng.random()
    if p < 0.14:
        kind = "all"
        text = pick(ALL[lang])
        aim = [1]
    elif p < 0.21:
        kind = "outside"
        text = pick(NONE[lang])
        aim = []
    else:
        kind = "named"
        active = [k for k in keys if k in VOCAB]
        n = min(len(active), 1 + int(p > 0.68) + int(p > 0.94))
        rng.shuffle(active)
        focus = active[:n]
        if not focus or rng.random() < 0.22:
            focus = [pick(tuple(VOCAB)[:8])]
        aim = [keys.index(w) + 2 for w in focus if w in keys]
        words = [pick(VOCAB[w][lang]) for w in focus]
        text = pick(JOIN[lang]).join(words)
    if dev:
        left = (
            pick(("我打算存一份", "请出示", "希望能看到"))
            if not lang
            else pick(("could you provide ", "on display, ", "i would appreciate "))
        )
        right = (
            pick(("的截图行吗", "这项的展示", "就好啦"))
            if not lang
            else pick((" to save", " in picture format", " on its own"))
        )
    else:
        left = pick(PREFIX[lang])
        right = pick(SUFFIX[lang])
    end = pick(("", ".", "?", "!")) if lang else pick(("", "。", "？", "。谢谢", "！"))
    msg = left + text + right + end
    if lang and rng.random() < 0.57:
        msg = msg[0].upper() + msg[1:]
    if lang and rng.random() < 0.12:
        msg = msg.title()
    return Example(msg, b, tuple(ids), tuple(aim), lang, kind)


@lru_cache(maxsize=16)
def font(k):
    return ImageFont.truetype(FONTS[k], 34, index=(2 if k < 3 else 0))


def specimen(g, k):
    if ord(g) > 0x2FF:
        k = k % 3
    f = font(k)
    a, b, r, v = f.getbbox(g)
    pic = Image.new("L", (max(r - a, 1) + 6, max(v - b, 1) + 6), 255)
    ImageDraw.Draw(pic).text((3 - a, 3 - b), g, font=f, fill=0)
    return patch(pic)


def palette(letters, tiles):
    table = np.empty((len(FONTS) + 1, len(letters) + 1, 16, 16), dtype="f4")
    table[:, 0] = 0
    for i, c in enumerate(letters, 1):
        table[0, i] = patch(Image.fromarray(tiles.tile(c)))
        for k in range(len(FONTS)):
            table[1 + k, i] = specimen(c, k)
    return table
