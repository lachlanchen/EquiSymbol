"""Expanded sources for interactive reading. Never selected by an experiment loader."""

from __future__ import annotations

from dataclasses import replace
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
from PIL import Image

from radial.stream_shelf import file_hash, Shelf

INDEX = "evidence/stream-v1/desk/reading-room/index.json"
ADDITIONS = ".local/stream-v1/desk/reading-room/"
STAGES = ("oracle", "bronze", "spring_autumn", "warring_states", "seal", "clerical", "liushutong")


def bound(path, identity):
    if not identity or file_hash(path) != identity:
        raise ValueError("The reading room has a changed source")
    return path


class ReadingRoom:
    """One exact-title query, followed by image joins on the literal edition head."""

    def __init__(self, shelves, archives, extra, identity):
        self.sources = tuple(shelves)
        self.archives = dict(archives)
        self.extra = extra
        self.tiles = self.sources[0].tiles
        self.identity = identity

    @classmethod
    def extend(cls, original, root, expected):
        root = Path(root)
        card = json.loads(bound(root / INDEX, expected).read_bytes())
        if card["purpose"] != "interactive" or card["indices"]["fit"] != original.identity:
            raise ValueError("Expected an unmodified fit shelf and a serving index")
        local = root / ADDITIONS
        p = bound(local / "extra.json.gz", card["extra"])
        with gzip.open(p, "rt", encoding="utf-8") as fp:
            extra = json.load(fp)
        archives = {
            k: bound(root / ".local/stream-v1/heritage" / (k + ".bits"), card["rasters"][k])
            for k in ("dev", "test")
        }
        archives["supplement"] = bound(local / "extra.bits", card["rasters"]["supplement"])
        if file_hash(original.tiles) != card["rasters"]["fit"]:
            raise ValueError("Original picture set changed")
        shelves = [original]
        try:
            for split in ("dev", "test"):
                shelves.append(
                    Shelf(
                        root / ".local/stream-v1/shelf" / (split + ".db"), sha256=card["indices"][split]
                    )
                )
            return cls(shelves, archives, extra, expected)
        except BaseException:
            for s in shelves[1:]:
                s.close()
            raise

    def lookup(self, head, field="entry"):
        for index in self.sources:
            page = index.lookup(head, field)
            if page is not None:
                additions = self.extra.get(page.head)
                if not additions:
                    return page
                items = {item["stage"]: item for item in page.pictures if item["c"] == page.head}
                for item in additions:
                    if (
                        item["c"] != page.head
                        or item["stage"] not in STAGES
                        or item["archive"] not in self.archives
                    ):
                        raise ValueError("Cross-title illustration")
                    if item["stage"] in items:
                        raise ValueError("Stage would replace an original")
                    items[item["stage"]] = dict(item)
                return replace(page, pictures=tuple(items[k] for k in STAGES if k in items))
        return None

    def picture(self, item):
        if "archive" not in item:
            return self.sources[0].picture(item)
        side = {128: 32, 512: 64}.get(item["size"])
        offset = item["offset"]
        path = self.archives.get(item["archive"])
        if side is None or path is None or type(offset) != int or offset < 0:
            raise ValueError("Invalid visual address")
        with path.open("rb") as f:
            f.seek(offset)
            data = f.read(item["size"])
        if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha"]:
            raise ValueError("Bad source image")
        out = BytesIO()
        Image.frombytes("1", (side, side), bytes(b ^ 255 for b in data)).save(out, format="PNG")
        return out.getvalue()

    def close(self):
        for book in self.sources:
            book.close()
