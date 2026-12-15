"""An illustrated dictionary on the same visual stream as a caller's own documents."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory

from radial.ilm.paper import BookInput
from radial.ilm.library import Collection, Library
from .edition import Edition, Consultation
from .library import HERE, collection
from .consult import _dump

CORRECTION = (
    HERE / "full.safetensors",
    "e639be633562f9fcf570309a6b3828bce8286e0dddbe1a78374bc4d41ce13352",
)


def index(pages, layer):
    """Accept a read-only visual lookup, a local manifest or in-memory pairs.

    Render both sides exactly once. Different documents at indistinguishable
    keys are ambiguous, even when their Unicode spellings differ.
    """
    if callable(pages):
        return pages
    if isinstance(pages, (str, PathLike)):
        return collection(pages, layer=layer)
    if isinstance(pages, Mapping):
        pages = pages.items()

    def picture(part):
        return layer.stream(part).visual

    return Collection((picture(title), picture(content)) for title, content in pages)


@dataclass(frozen=True)
class Result:
    """Everything needed to check a reply. Missing pages have no generated answer."""

    query: Consultation
    answer: object | None
    _model: object = field(repr=False, compare=False)
    _anonymous: bool = False

    @property
    def observed(self):
        return self.query.observed

    @property
    def subject(self):
        return self.query.visit.reference.title

    @property
    def page(self):
        entry = self.query.visit.entry
        return None if entry is None else entry.page

    @property
    def status(self):
        if self.page is None:
            return "absent"
        return "located" if self.answer is None else "generated"

    def bundle(self):
        """Return JSON-compatible provenance and lossless stream bytes."""
        return self.query.bundle(self._model, self.answer, pictures_only=self._anonymous)

    def save(self, folder):
        """Publish the complete evidence together under a fresh local name."""
        path = Path(folder)
        if path.exists() or path.is_symlink():
            raise FileExistsError("Use a fresh directory")
        info, files = self.bundle()
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            root = Path(tmp)
            for name, data in files.items():
                (root / name).write_bytes(data)
            (root / "result.json").write_text(_dump(info), encoding="utf8")
            root.rename(path)
        return info


class Desk(Edition):
    """One load, one subject prediction and at most one lookup per question.

    Supply a mapping, pairs, manifest path, or a callable taking a Folio.
    The optional writer enables free output from a located document. By
    default it applies the full citation correction for illustrated entries.
    Calling with no writer only opens documents. The writer and dictionary
    are local. No fallback service supplies a missing answer.
    """

    def __init__(self, pages, *, writer=None, correct=True, layer=None, optics=None, device="cpu"):
        if not isinstance(correct, bool):
            raise TypeError("Use a boolean correction flag")
        if layer is None:
            layer = BookInput("trained")
        super().__init__(
            index(pages, layer),
            folder=writer,
            device=device,
            layer=layer,
            optics=optics,
            emission=CORRECTION if correct and writer is not None else None,
        )

    def with_pages(self, pages):
        """Change only the collection. Share all weights and the alphabet when present."""
        from copy import copy

        other = copy(self)
        other.reader = Library(self.reader.pointer, index(pages, self.model.input), model=self.model)
        return other

    def stream(self, *parts):
        return self.model.stream(*parts)

    def ask(self, *parts, match=False, maximum=128, pictures_only=False, locate_only=False):
        """Mix text, token pieces, photos, glyphs and stored streams in reading order."""
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 128:
            raise ValueError("Choose one to 128 decisions")
        if not isinstance(pictures_only, bool) or not isinstance(locate_only, bool):
            raise TypeError("Use boolean output flags")
        result = self.open(*parts, match=match)
        reply = None
        if self.writable and not locate_only and result.visit.entry is not None:
            reply = self.write(result, maximum=maximum, project=not pictures_only)
        return Result(result, reply, self.model, pictures_only)
