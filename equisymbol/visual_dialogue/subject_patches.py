"""A physical alphabet of typeable Han marks independent of all book editions."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import numpy as np
from . import ink, volume, shape_names


def ready():
    keys = set().union(*(ink.face(index)[1] for index in range(len(ink.FACES))))
    return tuple(chr(n) for n in sorted(keys) if volume.han(chr(n)))


def patches(chars):
    labels, faces, tiles = zip(*shape_names.printed(chars), strict=True)
    return dict(
        names=np.array([ord(t) for t in labels], np.int32),
        face=np.asarray(faces, np.bool_),
        shapes=np.stack(tiles),
    )


def signature(data):
    h = hashlib.sha256()
    for key in ("names", "face", "shapes"):
        x = np.ascontiguousarray(data[key])
        h.update(repr((key, x.dtype.str, x.shape)).encode())
        h.update(x)
    return h.hexdigest()


def load(path, expected):
    with np.load(path, allow_pickle=False) as content:
        data = {k: content[k] for k in ("names", "face", "shapes")}
    if not expected or signature(data) != expected:
        raise ValueError("Expected the identical name and glyph inventory")
    return shape_names.Alphabet.make(
        [chr(x) for x in data["names"].tolist()], data["face"], data["shapes"]
    )


def create(path, expected=None):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    names = ready()
    data = patches(names)
    digest = signature(data)
    if expected is not None and expected != digest:
        raise ValueError(
            "Typefaces rendered differently. Check font files and rasterizer."
        )
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as out:
        np.savez_compressed(out, **data)
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, path)
    return len(names), digest


def restore(path, expected):
    if not expected:
        raise ValueError("Expected a pinned release")
    if not Path(path).exists():
        try:
            create(path, expected)
        except FileExistsError:
            pass
    return load(path, expected)
