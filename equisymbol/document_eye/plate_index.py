"""Index trusted, upright dictionary scans through printed plates alone.

No address names enter the classifier. The page detector sees only grey pixels.
The resulting directory contains no text layer, page labels or teacher crops.
"""

from contextlib import contextmanager
from hashlib import sha256
from json import loads, dumps
from math import isfinite
from pathlib import Path
from threading import RLock
import gzip
import re

import numpy as np
from radial.stream_column import Column, _prob
from radial.stream_illustrator import Viewfinder, HERE
from equisymbol import scan_alphabet
from equisymbol.visual_dialogue import shape_names as names
from . import history as m


LOCK = RLock()
SPEC = "EquiSymbol/VisualColumn/1"


def safe(data):
    return loads(dumps(data, ensure_ascii=False, allow_nan=False))


@contextmanager
def opened(path, pages=2048):
    """Keep PyMuPDF work on one thread at a time."""
    import fitz

    with LOCK, fitz.open(path) as doc:
        if not doc.is_pdf or doc.needs_pass or not 1 <= len(doc) <= pages:
            raise ValueError("Use an unlocked PDF of up to 2048 pages")
        yield doc


def picture(doc, n):
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= len(doc):
        raise ValueError("Invalid PDF page")
    x, y = doc[n - 1].rect[2:]
    if not all(isfinite(v) and 0.001 < v < 1e7 for v in (x, y)) or y / x > 23:
        raise ValueError("Unsupported page dimensions")
    return m.manuscript(doc, n)


def camera():
    return scan_alphabet.Camera.load(recognize=True)


def model():
    eye = Viewfinder.load(HERE).camera
    path = Path(HERE) / scan_alphabet.MOUNT
    data = path.read_bytes()
    if sha256(data).hexdigest() != scan_alphabet.EXPECTED:
        raise ValueError("Unexpected plate optics")
    location = loads(data)["assets"]["subject"]
    return Column.load(eye, Path(HERE) / location["file"], location["sha256"])


def print_alphabet(symbols):
    """Prepare an optical reference for every printable single-character name."""
    bank = list(names.printed([s for s in symbols if len(s) == 1]))
    keys, serif, shape = zip(*bank, strict=True)
    return names.Alphabet.make(keys, np.asarray(serif, dtype=bool), np.stack(shape))


def save_alphabet(fd, letters):
    np.savez_compressed(
        fd,
        names=np.array([ord(k) for k in letters.names], np.int32),
        face=letters.face,
        shapes=letters.shapes,
    )


def interpret(column, leaf):
    observation = column.measure(m.column(leaf))
    return tuple(
        _prob(t.features() @ column.weights)
        for t in (observation, observation.subset([-1]))
    )


def visit(doc, name, reader, column):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,90}", name):
        raise ValueError("Provide a short label for the edition")
    for page in range(1, len(doc) + 1):
        pic = picture(doc, page)
        leaf, record = m.observe(reader, pic)
        result = dict(edition=name, page=page, record=safe(record))
        fields = {}
        if leaf.status == "ready":
            for k, weights in zip(
                ("all", "last"), interpret(column, leaf), strict=True
            ):
                result[k] = m.reduced(column.names, weights)
                fields[k] = weights
        yield result, fields


def compress(tables):
    return gzip.compress(
        dumps(
            tables, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode(),
        compresslevel=5,
        mtime=0,
    )


class Catalog:
    """Only admitted rows enter the ranking. A failed observation keeps its address."""

    def __init__(self, tables, labels):
        self.by_id = {}
        self.books = set()
        self.names = tuple(labels)
        if len(self.names) != len(set(labels)) or not all(
            isinstance(n, str) and n for n in labels
        ):
            raise ValueError("Unexpected repertoire")
        if not tables or len(tables) > 32768:
            raise ValueError("Invalid number of pages")
        ready = []
        page = 0
        current = None
        allowed = set(labels)
        for sample in tables:
            ed, n, meta = sample["edition"], sample["page"], sample["record"]
            if current != ed:
                if ed in self.books:
                    raise ValueError("Repeated volume")
                current, page = ed, 0
                self.books.add(ed)
            if isinstance(n, bool) or not isinstance(n, int) or n != page + 1:
                raise ValueError("Gap in scan")
            self.by_id[ed, n] = sample
            page = n
            if meta["status"] == "ready":
                if not meta["items"] or any(
                    not set(sample[k]["probability"]) <= allowed
                    for k in ("all", "last")
                ):
                    raise ValueError("Unsupported plate name")
                ready.append(sample)
        self.layers = {
            k: m.Directory(
                [
                    dict(edition=row["edition"], page=row["page"], **row[k])
                    for row in ready
                ],
                len(labels),
            )
            for k in ("all", "last")
        }

    def rank(self, request, edition=None, mode="all"):
        if edition is not None and edition not in self.books:
            raise ValueError("Unknown collection")
        if mode not in self.layers:
            raise ValueError("Unknown column representation")
        return self.layers[mode].rank(request, edition)

    def originals(self, reader, pdf, edition, n):
        target = self.by_id[edition, n]["record"]
        with opened(pdf) as doc:
            pic = picture(doc, n)
        if m.pages.identity(pic) != target["raster"]:
            raise ValueError("The source page has changed")
        leaf, restored = m.observe(reader, pic)
        if safe(restored) != target:
            raise ValueError("Detected drawings differ from index")
        return pic, leaf, restored

    def issue(self, reader, pdfs, request, match):
        if match["status"] != "ready" or match["answer"] is None:
            raise ValueError("No selected plate")
        choice = match["answer"]
        key = choice["edition"]
        page = choice["page"]
        pic, leaf, metadata = self.originals(reader, pdfs[key], key, page)
        return pic, m.export(leaf, metadata, request, match)
