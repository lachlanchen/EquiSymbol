"""A reference page made of ordinary characters and open image positions.

A position is allocated by the visible page. No possible reply, spelling
hint or stage selection depends on the question here.
"""

from __future__ import annotations

from .stream_local_words import Bound, Line, Message
from .stream_codec import ASSISTANT, PICTURE, READ, USER, START, END

CAPTIONS = {
    "oracle": ("oracle bone", "甲骨文"),
    "bronze": ("bronze inscription", "金文"),
    "spring_autumn": ("Spring and Autumn", "春秋文字"),
    "warring_states": ("Warring States", "战国文字"),
    "seal": ("seal script", "篆文"),
    "clerical": ("clerical script", "隶书"),
}


def portfolio(page):
    slots = {}
    for item in page.pictures:
        if item["c"] == page.head and item["stage"] in CAPTIONS:
            slots.setdefault(item["stage"], item)
    return tuple(slots[k] for k in CAPTIONS if k in slots)


def entry(page, images):
    if page is None:
        if images:
            raise ValueError("Pictures without a source")
        return Line(("[ ]",))
    parts = [page.text()]
    for j, item in enumerate(images):
        en, zh = CAPTIONS[item["stage"]]
        parts.extend((f"\n{en} / {zh} ", j))
    return Line(tuple(parts))


def bind_plain(lookup, question, evidence=None, answer=None, *, title=False):
    parts = [START]
    if evidence is not None:
        parts.extend([PICTURE, *lookup(evidence), END])
    parts.extend([USER, *lookup(question), END, READ if title else ASSISTANT])
    target = () if answer is None else (*lookup(answer), END)
    return Bound(tuple(parts), target, ())


def bind_page(lookup, question, page, reply=None):
    if any(isinstance(x, int) for x in page.pieces):
        return Message(Line((question,)), page, reply).bind(lookup)
    return bind_plain(
        lookup,
        question,
        "".join(page.pieces),
        None if reply is None else "".join(reply.pieces),
    )
