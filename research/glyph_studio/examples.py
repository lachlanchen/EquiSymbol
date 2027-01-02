"""Separate authored inputs. The model receives the full page and a question."""

from io import BytesIO

from PIL import Image
from equisymbol.visual_dialogue.ink_slots import grey
from research.ink_in_context import press
from research.studio_ink import cases, study
from research.visual_dialogue.common import digest

MESSAGES = {
    "en": (cases.MESSAGE, cases.ASK, "artlatin"),
    "zh": (
        "北門的印記為{1}，南門的印記為{2}。",
        ("北門的印記是什麼？", "南門的印記是什麼？"),
        "arthan",
    ),
}
CALCULATIONS = {
    "en": (
        "The library has 14 boxes of 8 books each. It lends 37 books. How many books are left?",
        75,
    ),
    "zh": ("书店有18盒铅笔，每盒12支。上午卖掉59支后，还剩多少支铅笔？", 157),
}
VIETNAMESE = (
    "Chuyến tàu buổi sáng đến Hà Nội. Chuyến tàu buổi tối đến Huế.",
    "Chuyến tàu buổi tối đến đâu?",
)


def marks():
    tiles = [press.stroke(grey(g.original()), 24) for g in study.drawings()]
    assert len(tiles) == 2 and all(x is not None for x in tiles)
    for lang, (message, questions, method) in MESSAGES.items():
        spans = [
            (message.index(token), message.index(token) + len(token))
            for token in ("{1}", "{2}")
        ]
        doc = dict(key=digest(message), page=message, lang=lang)
        plain, _ = press.compose(
            dict(doc, page=message.replace("{1}", "A").replace("{2}", "B")),
            [],
            [],
            False,
        )
        for i, letters in enumerate((tiles, tiles[::-1])):
            photo, boxes = press.compose(doc, spans, letters, False)
            yield lang, i, method, photo, boxes, questions, plain


def latin():
    for text in VIETNAMESE:
        result, _ = press.compose(
            dict(key=digest(text), page=text, lang="vi"), [], [], False
        )
        yield result


def picture(raw):
    with Image.open(BytesIO(raw), formats=("PNG",)) as photo:
        return photo.copy()


def typed_check(result):
    from equisymbol.paired_stream import PairedStrip

    for part in [
        result.source,
        result.question,
        result.reply,
        getattr(result, "citation", None),
    ]:
        if part:
            raw = part.eqr
            opened = PairedStrip.loads(raw)
            assert opened.eqr == raw and len(opened) == part.record["count"]
            assert digest(raw) == part.record["eqr_sha256"]
