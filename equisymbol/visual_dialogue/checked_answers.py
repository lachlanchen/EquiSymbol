"""Check a reply under changes to both the reader and the question's medium.

The caller supplies fresh responses or immutable observations. No answer label,
reference bank or benchmark-specific normalization enters the decision.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from typing import Callable

VIEWS = ("photograph", "typed")
SETTINGS = ("ink", "original", "answer")
Cell = tuple[str, str]
Key = tuple[str, str]


def vote(record: dict) -> Key | None:
    """Compare the final visible strip and exact, unnormalized readback."""
    text = record["text"]
    if record["stop"] not in ("stop", "close") or not text or not text.strip():
        return None
    ink = record["visible"]
    if not isinstance(ink, str) or not ink:
        raise ValueError("Missing physical answer")
    return ink, text


@dataclass(frozen=True)
class Decision:
    calls: tuple[Cell, ...]
    matches: tuple[Cell, ...]
    two_views: bool

    @property
    def selected(self):
        return self.matches[0] if self.matches else None

    @property
    def status(self):
        if not self.matches:
            return "review"
        return "crossed" if self.two_views else "one_view_only"


def decide(
    read: Callable[[str, str], dict], *, full=False, two_views=True, settings=SETTINGS
):
    """Ask the pictured question first. Empty replies never agree.

    In the first row no reply can win when the top count plus the
    unobserved settings is below two. In the second only that row's
    winner can still be eligible. A diagnostic run can request every cell.
    """
    if len(settings) != 3 or len(set(settings)) != 3:
        raise ValueError("Supply three distinct reading settings")
    seen: dict[Cell, Key | None] = {}

    def run(view, name):
        rec = vote(read(view, name))
        seen[(view, name)] = rec
        return rec

    goal = None
    counts = Counter()
    for i, name in enumerate(settings):
        key = run(VIEWS[0], name)
        if key is not None:
            counts[key] += 1
            if counts[key] == 2:
                goal = key
                break
        if max(counts.values(), default=0) + (2 - i) < 2:
            break
    if two_views and goal is not None:
        yes = 0
        for i, name in enumerate(settings):
            yes += run(VIEWS[1], name) == goal
            if yes >= 2:
                break
            if yes + (2 - i) < 2:
                goal = None
                break
    views = VIEWS if two_views else VIEWS[:1]
    if full:
        for view in views:
            for name in settings:
                if (view, name) not in seen:
                    run(view, name)
    matches = tuple(
        (v, a)
        for v in views
        for a in settings
        if goal is not None and seen.get((v, a)) == goal
    )
    if goal is not None and any(sum(row == v for row, _ in matches) < 2 for v in views):
        raise AssertionError("Incomplete witness")
    return Decision(tuple(seen), matches, two_views)
