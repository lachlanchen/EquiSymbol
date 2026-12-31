"""Read a batch of independent pages through one private Lines camera.

Retain the operation schedule across requests, never the reading of an earlier page.
"""

from __future__ import annotations

from pathlib import Path
import threading

from PIL import Image
import torch

from . import line_replay as replay, reading_switch as sw


def field(value):
    if isinstance(value, Path):
        if not 0 < value.stat().st_size <= 32 << 20:
            raise ValueError("Use a file up to 32 MiB")
        value = value.read_bytes()
    pic = replay.png(value)
    if pic is None:
        return sw.observe(value)
    # An RGB input can itself be a framed glyph packet. Its ticks carry
    # positions which a line detector must not be allowed to discard.
    if (
        pic.width >= 10
        and pic.height >= 10
        and pic.crop((0, 0, 4, 2)).convert("RGBA").tobytes() == sw.TAG.tobytes()
    ):
        return sw.observe(pic)
    # This marker is local to the decoded image. The general image path
    # clears all caller metadata and never receives the marker.
    pic.info[_SCREEN] = True
    return sw.Field(pic)


_SCREEN = object()


class Camera(replay.Reader):
    @torch.inference_mode()
    def read(self, source):
        if isinstance(source, Image.Image) and source.info.get(_SCREEN):
            with self.lock:
                self.rgb += 1
                return self.capture(replay.packet(self.sensor, source))
        return super().read(source)


class Viewer:
    """A GPU-only native reader with a reversible glyph interface."""

    def __init__(self, reader):
        self.reader = reader
        self.lock = threading.RLock()

    @classmethod
    def load(cls):
        # The same release and numerical settings as the screen comparison.
        original = sw.Reader.load(native_only=True, device="cuda:0", graphs=True)
        original.native = Camera(
            original.native.base, original.native.sensor, graphs=True
        )
        return cls(original)

    @torch.inference_mode()
    def ask(self, question, page):
        with self.lock:
            q, p = field(question), field(page)
            if q.marks is not None and len(q.marks.ink) > 2048:
                raise ValueError("Use a question up to 2048 signs")
            h = sw.tag(q.marks.payload) if q.marks is not None else None
            return sw.Reading(self.reader._native(q, p), None, "replay", h)

    def usage(self):
        with self.lock:
            return self.reader.native.usage()
