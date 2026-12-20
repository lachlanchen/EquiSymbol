"""A second, opt-in set of exact character headings for private reading."""

from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path

from radial.stream_shelf import Shelf
from . import volume

ROOT = volume.BASE / ".local/stream-v1/visual-library/characters"
FORMAT = "equisymbol.local.characters.v1"


class Characters:
    """Open the wider edition first, keeping all pictures in their source book."""

    def __init__(self, regular, extra, pin):
        self.regular = regular
        self.extra = extra
        self.edition = pin

    @classmethod
    def open(cls, regular, pin: str, root: Path = ROOT):
        raw = (root / "edition.json").read_bytes()
        if not pin or sha256(raw).hexdigest() != pin:
            raise ValueError("Different local edition requested")
        meta = json.loads(raw)
        if meta["format"] != FORMAT or meta["use"] != "private interactive reference":
            raise ValueError("Unrecognized local edition")
        book = Shelf(
            root / "catalogue.db",
            sha256=meta["index"],
            tiles=root / "pictures.bits",
            tile_hash=meta["tiles"],
        )
        return cls(regular, book, pin)

    def lookup(self, head, field="entry"):
        if isinstance(head, str) and field == "entry":
            key = head.strip()
            if volume.han(key):
                page = self.extra.lookup(key)
                if page is not None and page.head == key:
                    return page
        return self.regular.lookup(head, field)

    def picture(self, item):
        if item.get("edition") == FORMAT:
            return self.extra.picture(item)
        return self.regular.picture(item)

    def close(self):
        try:
            self.extra.close()
        finally:
            self.regular.close()
