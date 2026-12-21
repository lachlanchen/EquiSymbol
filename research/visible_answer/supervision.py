"""Training alignment and post-freeze score helpers. No inference imports this file."""

from __future__ import annotations

from decimal import Decimal
import re
import unicodedata

PATTERN = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def clean(s):
    return unicodedata.normalize("NFKC", s).replace("−", "-")


def number(s):
    a = clean(s).strip()
    if len(a) < 96 and PATTERN.fullmatch(a):
        return Decimal(a.replace(",", ""))
    return None


def short(text, group, truth):
    if group == "science":
        return text.strip() == truth
    if group not in ("en", "zh") or number(str(truth)) is None:
        raise ValueError("A reference number or a label is required")
    return number(text) == number(str(truth))


def targets(text, group, truth):
    """All whole occurrences in original cell coordinates, before outer spaces."""
    if group == "science":
        if not isinstance(truth, str) or not truth:
            raise ValueError("Missing label")
        return [
            (m.start(), m.end())
            for m in re.finditer(
                r"(?<![^\W_])" + re.escape(truth) + r"(?![^\W_])", text
            )
        ]
    expected = number(str(truth))
    if group not in ("en", "zh") or expected is None:
        raise ValueError("Bad group or non-numeric label")
    # Originals can be one digit spanning several normalized characters.
    pieces = [clean(t) for t in text]
    raw = "".join(pieces)
    ends = {0: 0}
    length = 0
    for i, v in enumerate(pieces):
        length += len(v)
        ends[length] = i + 1
    hits = []
    for m in PATTERN.finditer(raw):
        i, j = m.span()
        if i not in ends or j not in ends or number(m.group()) != expected:
            continue
        if i and raw[i - 1].isdigit() and raw[i] not in "+-":
            continue
        if j < len(raw) and raw[j].isdigit():
            continue
        # Do not use a fractional part or a subgroup of malformed punctuation.
        if (
            i
            and raw[i - 1] == "."
            or i >= 2
            and raw[i - 1] == ","
            and raw[i - 2].isdigit()
        ):
            continue
        if j + 1 < len(raw) and raw[j] in ".," and raw[j + 1].isdigit():
            continue
        a, b = ends[i], ends[j]
        if number(text[a:b]) == expected:
            hits.append((a, b))
    return hits
