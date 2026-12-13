"""Verbatim opening passages for the training corpus and its independent test.

This module has no connection to generation, the language server or its search.
"""

from dataclasses import dataclass
import re

PAIRS = dict(zip("([{（【「『《“", ")]}）】」』》”", strict=True))
BREAKS = ".!?。？！"
SHORT = re.compile(
    r"(?:^|[^a-z])(?:etc|incl|esp|orig|e\.g|i\.e|cf|lit|fig|q\.v|see also|phon|trad|abbr|prob|No|ca|vol|pp?|c|viz|vs|[a-z])\.$",
    re.I,
)
TRAIL = re.compile(r"(?:…|\.{2,}|\ufffd|\ufffc)")


def opening(text: str, clipped: bool, *, limit: int = 260) -> str | None:
    """Return one exact prefix ending at an allowed boundary, with no merging."""
    if not text or text != text.strip() or text.startswith(("???", "/Meaning")):
        return None
    stack = []
    stops = []
    for i, ch in enumerate(text, 1):
        if ch in PAIRS:
            stack.append(PAIRS[ch])
        elif ch in PAIRS.values():
            if not stack or stack.pop() != ch:
                break
        elif ch == '"':
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                stack.append(ch)
        if stack or ch not in BREAKS:
            continue
        if i != len(text) and ch in ".?!" and not text[i].isspace():
            continue
        if ch == "." and (SHORT.search(text[:i]) or (i > 1 and text[i - 2] == ".")):
            continue
        stops.append(i)
        if len(stops) == 2:
            break
    else:
        if not clipped and not stack and len(text) not in stops:
            stops.append(len(text))
    for end in reversed(stops):
        s = text[:end]
        if len(s.encode()) <= limit and not TRAIL.search(s) and any(c.isalpha() for c in s):
            return s
    return None


@dataclass(frozen=True)
class Quote:
    body: str
    section: int
    shortened: bool

    def cite(self):
        return f"{self.body} [{self.section}]"


def field(page, source, name, *, passage=False):
    """Require the exact head on the evidence. A variant can occupy another section."""
    for j, s in enumerate(page.sections, 1):
        if s["source"] != source or page.head != s["head"]:
            continue
        original = s["facts"].get(name)
        if not original:
            continue
        clipped = name in s["abridged"]
        if passage:
            excerpt = opening(original, clipped)
            if excerpt is None:
                continue
        else:
            if clipped or TRAIL.search(original) or not original.strip():
                continue
            excerpt = original
        assert original.startswith(excerpt)
        return Quote(excerpt, j, clipped)
    return None


def facts(page):
    return (
        field(page, "unihan", "Mandarin"),
        field(page, "unihan", "definition"),
        field(page, "glyph-origin", "glyph origin", passage=True),
    )
