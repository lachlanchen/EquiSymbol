"""Independent prompt enumeration for the visual-memory service checks."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from equisymbol.visual_dialogue import exchange

BASE = Path("evidence/stream-v1")
ARM = ("original", "level", "detail")
ORDER = (
    ("ordinary", "compiled"),
    ("compiled", "ordinary"),
    ("compiled", "ordinary"),
    ("ordinary", "compiled"),
)
PARCEL = dict(
    en="Which mark was placed on the parcel at dispatch?",
    zh="发货时在包裹上盖了哪个图章？",
)
TRAIN = (
    "Two trains leave at 09:15 and 09:43. How many minutes apart? Give only the number."
)
LATER = "If the later train is delayed by ten minutes, how many minutes apart now? Give just the number."
LIBRARY = "Explain the difference between a library and a bookstore to a child in two short sentences."
MOON = "简要解释为什么月亮有时在白天也能看到。"
WATER = "图中的说明提到了哪两种书体？请按出现的顺序用中文只写名称。"
LOOK = "How are the two drawings different? Mention one visible feature."


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    cap: int = 128
    source: Path | None = None
    kind: str = "image"
    printed: bool = True

    def options(self, history):
        follow = self.name == "later" and history is not None
        return dict(
            page=exchange.read(self.kind, self.source) if self.source else None,
            sight=self.printed,
            limit=self.cap,
            history=history if follow else None,
            follow=follow,
        )


PANEL = tuple(
    Case(f"{language}-{i}", q, 32, BASE / "reading-desk" / f"parcel-{language}-{i}.png")
    for language, q in PARCEL.items()
    for i in (0, 1)
) + (
    Case("train", TRAIN, 48),
    Case("later", LATER, 48),
    Case("library", LIBRARY),
    Case("moon", MOON),
    Case("water", WATER, 96, BASE / "ink-spacing/water/paragraph/sheet.png"),
    Case("look", LOOK, 128, BASE / "reading-edition/samples/water.eqg", "glyphs"),
    Case("letters", LIBRARY, printed=False),
    Case("moon-letters", MOON, printed=False),
)
