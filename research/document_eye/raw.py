"""Read the nested release as streams. No archive paths are extracted."""

from io import BytesIO
from pathlib import PurePosixPath
import os
import struct
import tarfile

from PIL import Image
from .study import c

BOUND = 64_000_000
SIDE = 32768


def rows(archive, split):
    assert split in ("dev", "train")
    member = "dureader_vis_docvqa/docvqa_" + split + ".json"
    with tarfile.open(archive, mode="r|gz", bufsize=2**19) as outer:
        for entry in outer:
            if entry.name == member:
                with outer.extractfile(entry) as stream:
                    for i, line in enumerate(stream):
                        yield i, c.digest(line), c.orjson.loads(line)
                return
    raise OSError(member)


def blocks(archive, splits=("dev", "train")):
    """Yield one original page without staging the nested .tar files."""
    missing = set(splits)
    assert missing and missing <= {"dev", "train"}
    with tarfile.open(archive, mode="r|gz", bufsize=2**19) as outer:
        for top in outer:
            if not top.isfile() or not top.name.endswith("_images.tar.gz"):
                continue
            middle = os.path.basename(top.name).split("_")
            split = middle[-2]
            if split not in missing:
                continue
            count = 0
            with outer.extractfile(top) as stream, tarfile.open(
                fileobj=stream, mode="r|gz", bufsize=2**18
            ) as pages:
                for entry in pages:
                    if not entry.isfile():
                        continue
                    name = PurePosixPath(entry.name)
                    if name.name.startswith("."):
                        continue
                    if name.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                        raise ValueError("Unexpected file type", name.suffix)
                    with pages.extractfile(entry) as f:
                        data = f.read()
                    if len(data) != entry.size:
                        raise IOError("Short original")
                    yield split, name.stem, data
                    count += 1
            assert count > 0
            missing.remove(split)
            if not missing:
                return
    raise IOError("Missing split", missing)


def shape(data):
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        return struct.unpack(">II", data[16:24])
    with Image.open(BytesIO(data)) as im:
        return im.size


def viewable(size):
    w, h = size
    return 0 < w <= SIDE and 0 < h <= SIDE and w * h <= BOUND


def decode(data, color="RGB"):
    wh = shape(data)
    if not viewable(wh):
        raise ValueError("Page size")
    with Image.open(BytesIO(data)) as im:
        assert im.size == wh
        im.load()
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            under = Image.new("RGB", im.size, "white")
            under.paste(rgba, mask=rgba.getchannel("A"))
            return under.convert(color)
        return im.convert(color)
