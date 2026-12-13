"""The actual pictured record presented to the language network."""

from __future__ import annotations

from dataclasses import dataclass

from .stream_dialogue_page import printed, article
from .stream_edition import portfolio
from .stream_folio import Folio
from .stream_foreign_words import bind
from .stream_illustrated_writer import image
from .stream_local_words import prepare
from .stream_open_model import history_rows

LAYOUTS = ("intact", "reverse", "substitute")


@dataclass(frozen=True)
class Edition:
    surface: Folio
    originals: Folio
    captions: tuple[str, ...]
    source_ids: tuple[str, ...]
    layout: str


def display(joint, shelf, page, layout="intact"):
    """No question, prediction, lookup hint or answer is used to organize the page."""
    if layout not in LAYOUTS or page is None:
        raise ValueError("Need a source record and a supported layout")
    items = portfolio(page)
    spelling = joint.alphabet.spelling
    if layout == "reverse":
        items = items[::-1]
    # Only the experimental substitution moves drawings without their labels.
    drawings = (items[1:] + items[:1]) if layout == "substitute" else items
    cells = tuple(image(shelf, k) for k in drawings) if items else (printed(page.head, spelling),)
    surface = article(page, items).render(spelling, cells.__getitem__)
    return Edition(
        surface,
        Folio(cells),
        tuple(x["stage"] for x in items),
        tuple(x["sha"] for x in drawings),
        layout,
    )


def exchange(joint, other, source, question=None, *, history=(), handles=False):
    """Ingest the carrier. Recover text only when consecutive cells have a spelling."""
    env = prepare(joint, source, question)
    r = bind(other.alphabet.encode, env.message, handles=handles, history=history_rows(history))
    if r.objects != tuple(range(len(env.images))) or r.target:
        raise RuntimeError("Changed image binding")
    return env, r
