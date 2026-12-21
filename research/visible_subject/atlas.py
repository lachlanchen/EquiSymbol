"""Render the opening alphabet entirely from installed typefaces."""

import sys
import numpy as np
from equisymbol.visual_dialogue import subject_patches as p
from . import study as s
from .study import c

CACHE = s.W / "printed.npz"


def main(pin):
    start = s.begin("alphabet")
    _, bound = s.load("sources", pin)
    bound.update(
        c.pins(
            [
                s.R / "atlas.py",
                c.M / "subject_patches.py",
                c.M / "shape_names.py",
                c.M / "ink.py",
            ]
        )
    )
    candidates, digest = p.create(CACHE)
    eye = p.load(CACHE, digest)
    types = len(set(eye.names))
    basic = sum(0x4E00 <= ord(x) < 0xA000 for x in set(eye.names))
    assert types >= basic >= 20000
    s.publish(
        "alphabet",
        start,
        bound,
        candidates=candidates,
        letters=types,
        ordinary=basic,
        types=len(eye.names),
        ambiguous=len(eye.aliases),
        digest=digest,
        file=c.sha(CACHE),
        bytes=CACHE.stat().st_size,
        arrays=sum(x.nbytes for x in (eye.face, eye.shapes, eye.keys)),
        opencv=p.shape_names.cv2.__version__,
        numpy=np.__version__,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
