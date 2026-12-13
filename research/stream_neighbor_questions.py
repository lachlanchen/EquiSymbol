"""Bilingual questions. Each tuple orders before, self, after. No question lookup in inference."""

from radial.stream_local_words import Line, Message
from radial.stream_neighbor import bind

TRAIN = (
    (
        (
            "Please show the character before @.",
            "Show the sign @ as it appears here.",
            "Please show the character after @.",
        ),
        ("What comes immediately before @?", "Find @ in the text.", "What comes immediately after @?"),
        (
            "Give the picture preceding @.",
            "Copy the picture matching @.",
            "Give the picture following @.",
        ),
        (
            "Copy the previous character at @.",
            "Copy the character for @.",
            "Copy the next character at @.",
        ),
        (
            "Which symbol is before @ on this page?",
            "Which symbol on this page matches @?",
            "Which symbol is after @ on this page?",
        ),
        (
            "Return the image right before @.",
            "Return the page image of @.",
            "Return the image right after @.",
        ),
    ),
    (
        ("给我@前面的一个字。", "给我和@对应的那个字。", "给我@后面的一个字。"),
        ("@的上一个字是什么？", "@在这页里怎么写？", "@的下一个字是什么？"),
        ("找出@之前紧挨着的字。", "在这页找出@。", "找出@之后紧挨着的字。"),
        ("抄一下@前一字的原图。", "抄一下@的原图。", "抄一下@后一字的原图。"),
        ("看看书页，@之前是什么字？", "看看书页，哪一个字是@？", "看看书页，@之后是什么字？"),
        ("图中哪个字排在@的前面？", "图中哪个字和@写法相同？", "图中哪个字排在@的后面？"),
    ),
)
EXTERNAL = (
    (
        (
            "On this page, copy the sign just before @.",
            "On this page, copy the sign that matches @.",
            "On this page, copy the sign just after @.",
        ),
        (
            "Find @ and give me the previous glyph.",
            "Find @ and give me the matching glyph.",
            "Find @ and give me the next glyph.",
        ),
    ),
    (
        ("把书里@前一个字抄给我。", "把书里和@相同的字抄给我。", "把书里@后一个字抄给我。"),
        (
            "找到@，请给我它的前一个字。",
            "找到@，请给我这个字在本页的原图。",
            "找到@，请给我它的后一个字。",
        ),
    ),
)


def line(index, zh, variant, role, *, test=False):
    question = (EXTERNAL if test else TRAIN)[zh][variant][role]
    a, b = question.split("@")
    return Line((a, index, b))


def sample(lookup, page, photo, zh, variant, role, *, target=None, test=False):
    a = line(photo, zh, variant, role, test=test)
    b = Line(tuple(page))
    reply = Line((target,)) if target is not None else None
    return bind(Message(a, b, reply), lookup)
