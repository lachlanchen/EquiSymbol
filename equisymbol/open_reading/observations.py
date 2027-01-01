"""Short visual measurements for a bank of registered ink.

The public reader needs no trained embedding table for individual glyphs.
It folds its first affine transform over these maps once at export time.
"""

import numpy as np


def local_ink(image):
    """16 by 16 coverage and two 8 by 8 maps of unsigned edge contrast."""
    x = np.asarray(image)
    if x.dtype != np.uint8 or x.shape[-2:] != (32, 32):
        raise ValueError("Expected 32-pixel square ink masks")
    x = x.astype(np.float32) / 255

    def pool(z, factor):
        side = 32 // factor
        return (
            z.reshape(*x.shape[:-2], side, factor, side, factor)
            .mean((-3, -1))
            .reshape(*x.shape[:-2], -1)
        )

    return np.concatenate(
        [
            pool(x, 2),
            *[
                pool(np.abs(np.diff(x, axis=k, prepend=np.float32(0))), 4)
                for k in (-2, -1)
            ],
        ],
        -1,
    )


def tiles(grid):
    """Zero is unregistered. The escape key also carries zero measured ink."""
    out = np.zeros((len(grid.glyphs), 32, 32), np.uint8)
    for i, g in enumerate(grid.glyphs):
        if g is not None:
            a = np.frombuffer(g.rgba, np.uint8).reshape(32, 32, 4)
            if not (a[..., 3] == 255).all() or not (a[..., :3] == a[..., :1]).all():
                raise ValueError("A registered glyph must be opaque and grayscale")
            out[i] = 255 - a[..., 0]
    return out


def display_order(grid):
    """Index zero of the display plane is a space, 95 a literal crop.

    The optical camera retains its physical order. The conversion between
    the two permutations is explicit and reversible on observed marks.
    """
    from equisymbol.visual_grid import EXT

    keys = [grid.codes[chr(i)] for i in range(32, 127)] + [0]
    keys += [k for k in range(EXT, len(grid.keys)) if k != grid.escape]
    if len(keys) != len(grid.keys) - 1 or len(set(keys)) != len(keys):
        raise ValueError("Wrong shape inventory")
    inverse = {k: i for i, k in enumerate(keys)}
    return keys, [inverse.get(k, -1) if k else -1 for k in range(len(grid.keys))]
