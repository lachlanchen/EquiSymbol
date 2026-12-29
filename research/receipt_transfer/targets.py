"""Money-word supervision from partial transcriptions, withheld from the camera."""

from __future__ import annotations

import re

from equisymbol.visual_dialogue.receipt_transfer import ALPHABET
from research.amount_reader.amounts import RUN

WORD = re.compile(r"(?:(?:RM|\$) ?)?" + RUN.pattern)
LIMIT = 15


def place(text, box, w, h):
    a, b, x, y = box
    good = 0 <= a < x <= w and 0 <= b < y <= h
    geo = (
        [(x + a) / (2 * w), (y + b) / (2 * h), (x - a) / w, (y - b) / h, 0.0]
        if good
        else None
    )
    return dict(amount=text, box=list(box) if good else None, geometry=geo)


def combine(mark, span):
    x, y, r, z = mark
    a, b, c, d = span
    height = max(z - y, d - b)
    if (
        min(z, d) - max(y, b) >= 0.5 * height
        and x < a
        and -0.15 * height <= a - r <= 1.5 * height
    ):
        return [x, min(y, b), c, max(z, d)]
    return None


def view(item, w, h):
    pairs = list(zip(item["words"], item["bboxes"], strict=True))
    total = item["entities"]["total"] or ""
    words = []
    ids = []
    for word, box in pairs:
        if len(word) <= LIMIT and WORD.fullmatch(word):
            x = place(word, box, w, h)
            if x["geometry"] is not None:
                if word == total:
                    ids.append(len(words))
                words.append(x)
    single = words[ids[0]]["box"] if len(ids) == 1 else None
    # Join only split prefixes and numbers. Keep the old word address as well.
    for (prefix, left), (num, r) in zip(pairs, pairs[1:]):
        if prefix not in {"RM", "$"} or not RUN.fullmatch(num):
            continue
        box = combine(left, r)
        full = prefix + " " + num
        if box is None or len(full) > LIMIT:
            continue
        x = place(full, box, w, h)
        if x["geometry"] is None:
            continue
        if total == full:
            ids.append(len(words))
        words.append(x)
    if not all(set(u["amount"]) <= set(ALPHABET) for u in words):
        raise ValueError("Unsupported training mark")
    # Additional scans teach no detector role, even if spelling is unique.
    return dict(
        size=[w, h],
        candidates=words,
        answers=ids,
        total=total,
        exact_box=single,
        values=[],
    )
