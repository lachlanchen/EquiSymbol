"""Print the fitting questions and find their latent target cells by paired rendering."""

from __future__ import annotations
from functools import lru_cache
from PIL import Image, ImageChops

from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import ink
from research.visual_library.phrasing import marked

# For the new fit only. Use the earlier catalogue's unmodified photographed
# questions as well, including its negatives in both languages.
OPEN = (
    (
        "",
        "",
        "",
        "",
        "I have a sketch here. ",
        "In an old book I found a character. ",
        "Could you help me read this? ",
        "While reading an inscription, ",
        "Please help. ",
        "I'm studying the history of writing. ",
        "I need a dictionary entry. ",
        "One thing puzzles me. ",
    ),
    (
        "",
        "",
        "",
        "",
        "今天读书的时候，",
        "不太明白，",
        "老师，请问",
        "刚刚在书里碰到一个字。",
        "能帮个忙吗？",
        "找了很久也不清楚。",
        "有人问过，",
        "请问一下，",
        "我想弄清楚一件事。",
        "我在整理有关文字起源的材料。",
        "看到一个生僻字，",
        "我在看碑帖。",
        "想请教一下。",
    ),
)
FRAME = (
    (
        "How did @ evolve?",
        "Would you show me the development of @?",
        "Can you explain @?",
        "How would a scribe write @ in each period?",
        "When did @ change its shape?",
        "Which forms are attested for @?",
        "What's the history of @?",
        "Tell me about @.",
        "Show me @ in older scripts.",
        "How do you say @?",
        "What are the early versions of @?",
        "With @ as the subject, how did it change?",
        "@ in the past and today?",
        "Where did @ come from?",
        "I'd love to see @ as it appears in books on Chinese writing.",
        "Can you tell me how to read @?",
        "@: what is the earliest shape?",
        "Draw @ as it appears in bronze.",
        "Could you put the early drawings of @ in order?",
        "I've never seen @ before.",
        "@",
    ),
    (
        "@怎么来的？",
        "能讲讲@的历史吗？",
        "查@。",
        "以前的人是怎样写@的？",
        "这个@是个什么字？",
        "这个字@怎么念？",
        "把@的演化过程画出来。",
        "我只认识@现在的样子。",
        "关于@，你知道哪些字形？",
        "一直没弄懂@到底是怎么演化来的。",
        "如何解释@的字源？",
        "古代的@跟现在差别大不大？",
        "汉字@的起源是什么？",
        "帮忙看看@在字典中的解释。",
        "大家常说的@原来是什么样的呢？",
        "讲一讲@从古到今的变化。",
        "想知道@最早的形态。",
        "谁能给出@在不同时期写法的例子？",
        "找得到@这个汉字吗？",
        "@原来的形状是什么？",
        "能不能解释一下@？",
        "我看到@时不知道它的读音。",
        "旧书里出现的@要怎么念？",
        "把@在不同朝代的写法按时间排出来。",
        "读音和字形变化都列一下，查的是@。",
        "怎么读@？",
        "帮我查@吧。",
        "汉字@",
        "@的本义和读音。",
        "@的演變過程是什麼？",
        "@字源",
        "@是怎麼來的？",
        "@。",
        "@起源",
        "@的演化",
        "@",
    ),
)
TAIL = (
    (
        "",
        "",
        "",
        " Please also include the Mandarin pronunciation.",
        " Give the seal and bronze forms in order.",
        " I'd like the originals in the book.",
        " Start with the oldest example and add the modern reading.",
        " Include the pinyin if you can.",
        " I would like the seal and clerical scripts, and then the reading.",
    ),
    (
        "",
        "",
        "",
        "顺便注上拼音。",
        "能不能再给我看看出土文字的图？",
        "金文和篆书的写法也想看看。",
        "我需要一个演变的时间线。",
        "同时给出白话解释吧。",
        "我要先看隶书，再看甲骨文，末尾加拼音。",
        "把篆书和金文按顺序排好，再写拼音。",
        "想知道拼音和英语怎么说。",
        "可以直接放原图吗？",
        "按年代列出甲骨文、金文和小篆。",
        "能给出繁体字吗？",
        "最后告诉我怎么发音。",
    ),
)
WORD = (
    (
        "What's the root of @?",
        "Find the earliest record of @.",
        "What does the prefix in @ mean?",
        "Can you give me the origin of @?",
        "@, meaning and origin please.",
        "Where did English get @?",
    ),
    (
        "@的词根是什么意思？",
        "可否解释一下@这个单词的来源？",
        "我对英语单词@的来历很好奇。",
        "告诉我@怎么构成的。",
        "@有几个词缀？",
        "我在阅读英文故事时发现了@。",
    ),
)


def format_new(title, sign, zh, rng):
    token = marked("@", rng.randrange(4), zh)
    s = rng.choice(OPEN[zh]) + rng.choice((FRAME if sign else WORD)[zh]).replace(
        "@", token
    )
    if sign:
        s += rng.choice(TAIL[zh])
    assert s.count("@") == 1
    return s.replace("@", title), s.index("@") if sign else None


@lru_cache(maxsize=32)
def red(w, h):
    return Glyph.from_image(Image.new("RGB", (w, h), (255, 0, 0)))


def imprint(s, serif, damage, slot=None, insert=None, width=928):
    """Locations are labels kept outside the rendered surface."""
    folio = ink.typeset(s, serif)
    target = None
    if slot is not None:
        if not 0 <= slot < len(folio.cells) or s[slot] != ink.CLUSTERS.findall(s)[slot]:
            raise ValueError("Unaligned address")
        cell = folio.cells[slot]
        size = (cell.width, cell.height)

        def replace(g):
            a = folio.cells
            return Folio(a[:slot] + (g,) + a[slot + 1 :])

        label = ink.compose(replace(red(*size)), width)
        mask = ImageChops.subtract(label.getchannel("R"), label.getchannel("G"))
        box = mask.getbbox()
        if box is None or (box[2] - box[0], box[3] - box[1]) != size:
            raise ValueError("Unreproducible marking")
        if insert is not None:
            # Put an actual, uncoded ink sample in the very same cell.
            g = Image.new("RGB", size, ink.WHITE)
            x = insert.original()
            x.thumbnail(size, Image.Resampling.LANCZOS)
            g.paste(
                x,
                ((g.width - x.width) // 2, (g.height - x.height) // 2),
                x.getchannel("A"),
            )
            folio = replace(Glyph.from_image(g))
        if damage:
            angle = (1 - 2 * (damage % 2)) * (0.35 + 0.14 * (damage % 6))
            mask = mask.rotate(angle, Image.Resampling.NEAREST, expand=True)
        x0, y0, x1, y1 = mask.getbbox()
        target = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    elif insert is not None:
        raise ValueError("An insertion needs a slot")
    if width == 928:
        photo = ink.snapshot(folio, damage=damage)
    else:
        # snapshot accepts actual file bytes as a photograph as well.
        from radial.stream_folio import png

        photo = ink.snapshot(png(ink.compose(folio, width)), damage=damage)
    if target is not None and mask.size != photo.size:
        raise ValueError("Moved layout")
    return photo, target
