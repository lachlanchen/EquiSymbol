"""An illustrated answer drawn strictly from the currently displayed page."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from radial.stream_folio import png
from . import ink

ROOT = Path(__file__).resolve().parents[2]


def available(reader):
    return (
        reader is not None
        and getattr(reader, "update", None) is not None
        and (ROOT / "evidence/stream-v1/book-plates/mount.json").is_file()
    )


@lru_cache(maxsize=1)
def camera():
    from equisymbol.scan_alphabet import Camera

    return Camera.load()


def unturn(box, size, n):
    """Map a half-open upright rectangle back into the upload's coordinate system."""
    left, top, right, bottom = box
    w, h = size
    for _ in range(n):
        left, top, right, bottom = h - bottom, left, h - top, right
        w, h = h, w
    if not 0 <= left < right <= w or not 0 <= top < bottom <= h:
        raise ValueError("Crop outside the displayed image")
    return [left, top, right, bottom]


@dataclass(frozen=True)
class Quotation:
    source: str
    leaf: object
    board: object | None
    request: object | None
    reply: object | None
    mixed: bool
    elapsed: dict

    @property
    def page(self):
        return self.board.table if self.board is not None else None

    @property
    def rectangles(self):
        return [
            unturn(it.original.box, self.leaf.plane.size, self.leaf.turns)
            for it in self.leaf.items
        ]

    def export(self, about):
        from equisymbol import scan_alphabet as s

        record, assets = s.materials(self.leaf, self.board)
        record.update(
            reader={k: about.get(k) for k in ("base", "revision", "weights", "inline")},
            input_rgb=self.source,
            source_boxes=self.rectangles,
            camera=s.EXPECTED,
            camera_parameters=camera().parameters,
            elapsed=self.elapsed,
            mixed=self.mixed,
            lookup=False,
        )
        if self.reply is not None:
            extra, files = s.reply_files(self.board, self.request, self.reply)
            record.update(extra)
            assets.update(files)
        record["files"] = {k: sha256(data).hexdigest() for k, data in assets.items()}
        return record, assets


def quote(reader, source, question, *, mixed, mark_event=None):
    from equisymbol import scan_alphabet as s
    from radial.stream_routing import orient

    if not available(reader):
        raise ValueError("Install the local book and scan readers")
    if source.positions is None:
        raise ValueError("Open a picture of a character evolution page first")
    if mixed and reader.writer is None:
        raise ValueError("No mixed writer installed")
    start = perf_counter()
    with reader.model.lock:
        leaf = camera().read(png(source.picture))
        board = leaf.arrange() if leaf.status == "ready" else None
        cut = perf_counter()
        view = out = None
        if board is not None:
            [(view, out)] = s.write(
                reader.model,
                reader.update,
                reader.writer,
                board,
                [question],
                mixed=mixed,
                before_feedback=mark_event,
            )
    elapsed = dict(camera_s=cut - start, total_s=perf_counter() - start)
    result = Quotation(source.hash, leaf, board, view, out, mixed, elapsed)
    for it, box in zip(leaf.items, result.rectangles, strict=True):
        patch = source.picture.crop(box)
        # A rotated original is returned upright. It must still be the very same ink.
        if ink.visual_hash(orient(patch, leaf.turns)) != ink.visual_hash(
            it.original.original()
        ):
            raise ValueError("Changed drawing at the display boundary")
    return result
