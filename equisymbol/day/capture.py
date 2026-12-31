"""Convert an unframed picture to located marks with the local camera.

The two EQG files are unedited observations and proposals. A displayed square is
a placeholder for missing spelling only. It never replaces a cell in either file.
"""

from time import perf_counter
from .. import immediate as wire


class Inspect:
    def __init__(self):
        self.camera = None

    def __call__(self, obj):
        from PIL import Image
        from .. import draft_reader as reader
        from ..reading_switch import observe, png

        if not isinstance(obj, dict) or obj.get("kind") != "pixels":
            raise ValueError("input")
        field = observe(wire.field(obj))
        if field.marks:
            raise ValueError("framed")
        photo = field.picture()
        original = photo.size
        started = perf_counter()
        if self.camera is None:
            self.camera = reader.load()
        result = reader.capture(self.camera, photo)
        if (
            len(result.ink.payload) > wire.LIMIT
            or len(result.proposal.payload) > wire.LIMIT
        ):
            raise ValueError("size")
        pic = photo.copy()
        pic.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
        return dict(
            camera=reader.HANDS,
            width=original[0],
            height=original[1],
            preview=wire.encode(png(pic)),
            observed=wire.encode(result.ink.payload),
            proposed=wire.encode(result.proposal.payload),
            draft=result.record(),
            ms=(perf_counter() - started) * 1000,
        )
