"""Match a drawing to a record by a learned direction and one opaque row address.

The model emits a slot. The association is built at enrollment, when source
identities are available. At query time no transcription, prompt or external
identifier is used to locate an article. The input sign is retained intact.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import numpy as np

from .glyph_sign import CATEGORIES, PRINT
from .stream_example_bank import Observation, observe, manifest, restore, ROOT, PATH
from .stream_shelf import Page, normalized, file_hash
from .stream_open_sign import Dictionary, Match, CODE_BYTES

UNKNOWN = 2**32 - 1
TABLE = "directions.u3"
ROWS = "addresses.u32"


def addresses(shelf, labels):
    """Compile once from known training labels. The file holds no character names."""
    index = {}
    for i, k in enumerate(labels):
        b = normalized(k)
        index.setdefault(b, []).append(i)
    dest = np.full(len(labels), UNKNOWN, dtype="<u4")
    for ordinal, (key,) in enumerate(shelf.db.execute("select name from pages order by name")):
        if key in index:
            for row in index[key]:
                dest[row] = ordinal
    return dest.tobytes()


def fetch(shelf, raw):
    """Materialize only linked compressed records in memory, in anonymous slot order."""
    slots = np.frombuffer(raw, "<u4")
    ids = {int(k) for k in slots if k != UNKNOWN}
    data = {}
    for i, (page,) in enumerate(shelf.db.execute("select payload from pages order by name")):
        if i in ids:
            data[i] = page
    if len(data) != len(ids):
        raise ValueError("Unresolved article pointer")
    return tuple(data.get(int(k)) for k in slots)


def fingerprint(page):
    return sha256(page.text().encode("utf8")).hexdigest() if page else None


@dataclass(frozen=True)
class Suggestion:
    source: Observation
    match: Match | None
    confidence: float
    kind: str | None
    status: str
    page: Page | None

    @property
    def accepted(self):
        return self.status == "linked"

    def report(self):
        return dict(
            source=self.source.original.digest,
            box=self.source.box,
            match=asdict(self.match) if self.match else None,
            confidence=self.confidence,
            kind=self.kind,
            status=self.status,
            head=self.page.head if self.page else None,
            article=fingerprint(self.page),
        )


class Book:
    def __init__(self, eye, codes, cut, documents):
        self.eye = eye
        self.dictionary = Dictionary(codes)
        if (
            eye.training
            or len(self.dictionary.centers) != len(documents)
            or (cut is not None and not 0 <= cut <= 1)
        ):
            raise ValueError("Bad document index")
        self.threshold = cut
        self.documents = tuple(documents)

    @classmethod
    def load(cls, shelf, expected, root=ROOT):
        cfg = manifest(root, expected)["global"]
        if shelf.identity != cfg["catalogue"]:
            raise ValueError("Use the library from enrollment")
        files = [Path(root) / PATH / q for q in (TABLE, ROWS)]
        if any(file_hash(path) != cfg["files"][path.name] for path in files):
            raise ValueError("Replaced example dictionary or address file")
        table, links = [k.read_bytes() for k in files]
        n = cfg["slots"]
        if len(table) != n * CODE_BYTES or len(links) != n * 4:
            raise ValueError("Invalid row lengths")
        return cls(restore(root, "all", cfg), table, cfg["threshold"], fetch(shelf, links))

    def locate(self, source):
        if source.feature is None:
            return Suggestion(source, None, 0.0, None, "blank", None)
        threshold = self.threshold
        record = self.dictionary.read(source.feature, threshold if threshold is not None else 1.0)
        category = int(np.argmax(source.probabilities))
        kind = (*CATEGORIES, "print", "multiple")[category]
        confidence = record.probability * sum(source.probabilities[:PRINT])
        if category >= PRINT:
            status = "outside"
        elif threshold is None:
            status = "no_cutoff"
        elif confidence < threshold:
            status = "low_confidence"
        elif record.cosine <= record.next_cosine:
            status = "ambiguous"
        elif self.documents[record.slot] is None:
            status = "no_article"
        else:
            status = "linked"
        return Suggestion(
            source,
            record,
            confidence,
            kind,
            status,
            self.page_at(record.slot) if status == "linked" else None,
        )

    def page_at(self, slot):
        """Diagnostic access. A caller bypassing abstention must report it explicitly."""
        if (not isinstance(slot, int) or isinstance(slot, bool)) or not 0 <= slot < len(self.documents):
            raise ValueError("Missing document row")
        payload = self.documents[slot]
        return Page.from_bytes(payload) if payload is not None else None

    def read(self, image, *, joint=None):
        return self.locate(observe(self.eye, image, joint))
